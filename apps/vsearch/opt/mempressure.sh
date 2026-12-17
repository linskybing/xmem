#!/usr/bin/env bash
# Memory-pressure experiment (opt/xmem-opt-notes.md): QPS of uring V2 Records, gpu V2 and xcache V2 on DEEP10M while
# membw (opt/membw.c) loads host memory bandwidth from CPU cores vsearch does not use.
#   cd <repo root> && bash apps/vsearch/opt/mempressure.sh
# env: MBW (membw binary, ~/apple/membw), REF10 (E16 reference dump), OUT (/dev/shm/mp), REPS (3), LEVELS (membw threads,
#      default "0 2 4 8 <all background CPUs>")
# Stages: A exact comparison of xcache V2 against REF10 (stops on a mismatch); B membw alone (ceiling) and the
# calibration: at each background level, a 4-thread probe on vsearch's cores measures the bandwidth left to them;
# C the pressure runs, each background level with its own membw samples (100 ms, wall clock) for alignment.
# Safety (~/README.md): xmem-sn850x only, resolved by label; not on the root drive; no mount point on that drive;
# /tmp/sky-box-lock held throughout and released on any exit; reads only (vsearch never writes, membw touches only its
# own memory); every background membw is stopped on any exit.
set -u
REPO=$(pwd)
app=$REPO/build/apps/vsearch/vsearch
CMP=$REPO/apps/vsearch/compare_results.py
REPORT=$REPO/apps/vsearch/opt/mempressure_report.py
MBW=${MBW:-$HOME/apple/membw}
D=$HOME/deps/data
SRC=$D/deep10M.packed
REF10=${REF10:-$HOME/apple/logs/e16-dump-10M-vram-V1-pages.tsv}
OUT=${OUT:-/dev/shm/mp}
REPS=${REPS:-3}
LOCK=/tmp/sky-box-lock
LOCKED=0
BG=

cleanup() {
    [ -n "$BG" ] && kill -TERM "$BG" 2>/dev/null && wait "$BG" 2>/dev/null
    BG=
    [ "$LOCKED" = 1 ] && rmdir "$LOCK" && echo "lock released"
    LOCKED=0
}
trap cleanup EXIT
trap 'echo "interrupted"; exit 130' INT TERM

for f in "$app" "$MBW" "$CMP" "$REPORT" "$REF10" "$SRC"; do [ -e "$f" ] || { echo "STOP: missing $f"; exit 1; }; done

# vsearch: every logical CPU of physical cores 0-3; membw: the rest
VS=$(lscpu -p=CPU,CORE | grep -v '^#' | awk -F, '$2<4{print $1}' | paste -sd,)
ST=$(lscpu -p=CPU,CORE | grep -v '^#' | awk -F, '$2>=4{print $1}' | paste -sd,)
NST=$(echo "$ST" | tr ',' '\n' | grep -c .)
[ "$NST" -ge 2 ] || { echo "STOP: fewer than 2 CPUs left for membw"; exit 1; }
LEVELS=${LEVELS:-$(echo 0 2 4 8 "$NST" | tr ' ' '\n' | awk -v m="$NST" '$1<=m' | sort -nu | xargs)}
echo "CPU: $(lscpu | grep 'Model name' | cut -d: -f2 | xargs)"
echo "memory: $(free -g | awk '/Mem:/{print $2" GiB, available "$7" GiB"}')"
echo "vsearch CPUs: $VS   membw CPUs: $ST ($NST)   levels: $LEVELS   reps: $REPS"
# membw holds 2 x 256 MiB per thread: the largest level plus the 4-thread probe, with 4 GiB to spare, must fit in
# MemAvailable (a shared machine: never push other users' processes toward the OOM killer)
MAXT=$(echo $LEVELS | tr ' ' '\n' | sort -n | tail -1)
NEED=$(( (MAXT + 4) * 512 + 4096 ))
AVAIL=$(awk '/MemAvailable/{print int($2 / 1024)}' /proc/meminfo)
[ -n "$AVAIL" ] && [ "$AVAIL" -ge "$NEED" ] || { echo "STOP: membw needs ${NEED} MiB, MemAvailable is ${AVAIL:-?} MiB"; exit 1; }

fail() { echo "STOP: $*"; exit 1; }
# Every value must come from a command that succeeded: an empty result never counts as a pass.
[ -e /dev/disk/by-partlabel/xmem-sn850x ] || fail "partition label xmem-sn850x missing"
SN=$(basename "$(readlink -f /dev/disk/by-partlabel/xmem-sn850x)")
PK=$(lsblk -no PKNAME "/dev/$SN") || fail "lsblk /dev/$SN"
RSRC=$(findmnt -n -o SOURCE /) || fail "findmnt /"
ROOTS=$(lsblk -s -nro NAME,TYPE "$RSRC" | awk '$2=="disk"{print $1}') || fail "lsblk -s $RSRC"  # every disk under / (LVM, dm too)
MNT=$(lsblk -nro MOUNTPOINT "/dev/$PK") || fail "lsblk mount points of $PK"
MNT=$(echo "$MNT" | tr -d '[:space:]')
echo "SN=$SN (drive $PK)  root on [$(echo $ROOTS)]  mount points on that drive=[$MNT]"
for v in SN PK ROOTS; do [ -n "${!v}" ] || fail "$v is empty"; done
[ -b "/dev/$PK" ] || fail "/dev/$PK is not a block device"
echo "$ROOTS" | grep -qx "$PK" && fail "xmem-sn850x is on the root drive"
[ -z "$MNT" ] || fail "a partition of $PK is mounted"

COMMON="OMP_NUM_THREADS=2 VSEARCH_PIPELINE=2 VSEARCH_BATCH=100 VSEARCH_R=60 VSEARCH_NPROBE=128 VSEARCH_QPS=0 VSEARCH_DEPTH=256 VSEARCH_RINGS=1 VSEARCH_CHUNK=1024 VSEARCH_FIXED=0 XMEM_QUEUES=8"
M10="VSEARCH_INDEX=$D/deep10M.ivf65536_pq32.faissindex VSEARCH_QUERIES=$D/query.public.10K.fbin VSEARCH_GT=$D/gt10M-top100.bin"
run() {  # $1 arm  $2 copy  $3 warm  $4 batches  $5 log  $6... extra env
    local arm=$1 cp=$2 w=$3 n=$4 log=$5
    shift 5
    sudo timeout 600 taskset -c "$VS" env $COMMON $M10 VSEARCH_COPY="$cp" VSEARCH_WARM="$w" VSEARCH_BATCHES="$n" "$@" \
        XMEM_PART="$SN" stdbuf -oL "$app" "$arm" 0 4096000000 > "$log" 2>&1
}
ok() {
    local st
    st="$(for f in /sys/class/nvme/nvme*/state; do echo -n "$(<"$f") "; done)"
    case "$st" in *dead*|*connecting*|*resetting*) echo "STOP: nvme $st"; return 1;; esac
    grep -q '^summary' "$1" || { echo "STOP: no summary ($1)"; tail -5 "$1"; return 1; }
    grep -q 'ssd_writes=[1-9]' "$1" && { echo "STOP: ssd_writes not 0"; return 1; }
    return 0
}
bg_start() {  # $1 threads  $2 samples file
    BG=
    [ "$1" -gt 0 ] || return 0
    taskset -c "$ST" "$MBW" "$1" 0 256 100 > "$2.mean" 2> "$2" &
    BG=$!
    sleep 3  # buffers filled, rate settled
    # a level without its load is not that level: stop if membw died (OOM, allocation failure) or never started copying
    kill -0 "$BG" 2>/dev/null && grep -q '^membw t=' "$2" || { echo "STOP: membw ($1 threads) not running, see $2"; exit 1; }
}
bg_stop() { [ -n "$BG" ] && kill -TERM "$BG" 2>/dev/null && wait "$BG" 2>/dev/null; BG=; }

sudo -v || exit 1
mkdir "$LOCK" || { echo "STOP: $LOCK exists (someone else is running)"; exit 1; }
LOCKED=1
ls /dev/xmem >/dev/null 2>&1 || sudo insmod "$HOME/xmem/build/kmod/xmem.ko"
ls /dev/xmem >/dev/null 2>&1 || { echo "STOP: /dev/xmem missing"; exit 1; }
mkdir -p "$OUT" && rm -rf "${OUT:?}"/*

echo "== A. exact comparison: xcache V2 against $REF10"
run xcache pages 2 10 "$OUT/a.log" VSEARCH_RESULT_DUMP="$OUT/a.tsv"
ok "$OUT/a.log" || exit 1
sudo chown "$USER:$USER" "$OUT/a.tsv"
python3 "$CMP" "$REF10" "$OUT/a.tsv" > "$OUT/a.cmp" 2>&1 || { echo "STOP: mismatch, see $OUT/a.cmp"; exit 1; }
echo "identical: $(tail -1 "$OUT/a.cmp")"

echo "== B1. membw alone on the background CPUs (5 s each)"
for T in $(echo 1 2 4 8 "$NST" | tr ' ' '\n' | awk -v m="$NST" '$1<=m' | sort -nu); do
    taskset -c "$ST" "$MBW" "$T" 5 256 100 2> "$OUT/ceiling-$T.samples" | tee "$OUT/ceiling-$T.mean"
done
echo "== B2. calibration: bandwidth left to vsearch's cores (4-thread probe, 3 s) at each background level"
for T in $LEVELS; do
    bg_start "$T" "$OUT/cal-bg-$T.samples"
    taskset -c "$VS" "$MBW" 4 3 256 100 > "$OUT/cal-probe-$T.mean" 2> "$OUT/cal-probe-$T.samples"
    bg_stop
    echo "level $T: probe $(cat "$OUT/cal-probe-$T.mean")"
done

echo "== C. pressure runs: uring V2 Records, gpu V2, xcache V2 at each level, $REPS reps interleaved"
ARMS=("uring records" "gpu pages" "xcache pages")
for rep in $(seq 1 "$REPS"); do
    for T in $LEVELS; do
        bg_start "$T" "$OUT/bg-$T-$rep.samples"
        for i in 0 1 2; do  # arm order rotates with the rep
            set -- ${ARMS[$(( (i + rep) % 3 ))]}
            L="$OUT/run-$T-$1-$rep.log"
            run "$1" "$2" 5 100 "$L"
            ok "$L" || exit 1
            grep '^summary' "$L" | awk -v t="$T" -v a="$1" '{print "level " t, a, "QPS=" $10, "recall=" $25 "/" $26, "bad=" $27}'
        done
        bg_stop
    done
done

sudo chown -R "$USER:$USER" "$OUT"
python3 "$REPORT" "$OUT" | tee "$OUT/report.txt"
echo "== 10M data check (no write happened)"
sudo cmp -n 4096000000 "/dev/$SN" "$SRC" && echo "10M data unchanged"
mkdir -p "$HOME/apple/logs/mempressure" && cp -r "$OUT"/. "$HOME/apple/logs/mempressure/" && echo "copied to ~/apple/logs/mempressure"
