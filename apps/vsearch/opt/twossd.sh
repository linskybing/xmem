#!/usr/bin/env bash
# Two-SSD experiment (opt/xmem-opt-notes.md): the replicated layout at a different offset on each drive
# (VSEARCH_FIRSTS), with no data written. Both copies are checked against the source file here first.
#   DEEP10M  (default):    xmem-sn850x at 0 GiB (our copy), xmem at 8 GiB (the senior's copy)
#   DEEP100M (DATASET=100M): xmem-sn850x at 8 GiB (our copy), xmem at 16 GiB (opt/copy100m_xmem.sh, 12/19)
#   DATASET=20M|30M|40M|50M: the first 20-50M vectors of those same DEEP100M copies (nothing new on the drives), with Jessie's
#                          index and truth of that size (docs/DATASET.md 2.1, 7). No E16 dump exists: A2 makes its
#                          reference first (uring, one drive, V1, pages, as E16's for 100M).
#   cd <repo root> && make -j"$(nproc)" vsearch build/bench/ssd && bash apps/vsearch/opt/twossd.sh
# env: DATASET (10M | 20M | 30M | 40M | 50M | 100M), REF (E16 reference dump of that dataset; REF10 is the old name for 10M),
#      OUT (/dev/shm/two, two100, two30M ...), REPS (3), LOGS (copy to ~/apple/logs/LOGS; twossd, twossd-100M ...),
#      CFGS (B's configurations, ";"-separated "arm copy drives rings depth [VAR=value ...]"; depth is VSEARCH_DEPTH, per
#      ring for uring, unused by xcache; the optional VAR=value are passed to that configuration's runs, only
#      VSEARCH_FETCH_THREADS, VSEARCH_FETCH_BLOCK, VSEARCH_CACHE_PAGES, VSEARCH_L2_PAGES (numbers), VSEARCH_FETCH_OVERLAP
#      (0 | 2 | 3), VSEARCH_READ_PRIORITY (high | normal) or VSEARCH_XCACHE_CHAIN (gpu | host: host re-reads a page
#      evicted between its batch's fetch and re-rank, which a small VSEARCH_CACHE_PAGES allows; gpu stops on it)), SKIP_A2 (1: no exact comparison; else the four standard runs
#      and every CFGS entry with VAR=value are compared, and in A3 every entry with VSEARCH_FETCH_OVERLAP,
#      VSEARCH_CACHE_PAGES or VSEARCH_L2_PAGES over all 105 batches, against uring on one drive: 10 batches never fill a
#      cache, so only A3 reaches evictions and L2 hits). An entry whose
#      VSEARCH_FETCH_BLOCK the kernel does not allow is dropped in A2. A1 runs whenever a GPU-issued read will touch the
#      xmem drive.
#      LOADS (empty: none of this): busy-host experiment, B repeated under each background load in the list, e.g.
#      LOADS="none ram cpu both max". vsearch is pinned to physical cores 0-3. ram: 8 membw threads (opt/membw.c) on the other
#      CPUs; cpu: one endless loop on each of vsearch's CPUs; both: ram + cpu; max: membw on every CPU of the machine. Loads
#      run in B only, at normal priority, and stop on any exit. MBW (membw binary, ~/apple/membw). OUT, LOGS get "-busy".
#      L2EXP=1: the host-RAM tier experiment (12/21), CFGS preset below: VRAM cache 256 MiB with and without a 4 GiB L2
#      (both VSEARCH_XCACHE_CHAIN=host: 12/21, 30M, a 256 MiB cache evicted a page before its re-rank under gpu), against
#      io_uring and the default 4 GiB VRAM cache; OUT, LOGS get "-l2". Each run's l1/l2 hits, SSD reads and re-fetches
#      are printed at the end.
#
# The xmem partition shares its drive with /. ~/README.md: "never on xmem" for GPU-issued I/O (a hung controller takes
# the system down). The senior allowed two SSDs on 12/18; this script runs GPU-issued reads there only after the
# read-only ssd io check (A1) passes, and stops at the first error. Checks: each partition resolved by label; the two on
# different drives; xmem-sn850x's drive has no mount point; the xmem partition itself is not mounted (its drive holds /,
# by design); /tmp/sky-box-lock held throughout and released on any exit; reads only (vsearch never writes; ssd io only
# reads; cmp only reads).
set -u
REPO=$(pwd)
app=$REPO/build/apps/vsearch/vsearch
ssd=$REPO/build/bench/ssd
CMP=$REPO/apps/vsearch/compare_results.py
D=$HOME/deps/data
R=$HOME/vsearch-baseline/datasets/deep-scalability-v1
DATASET=${DATASET:-10M}
LOADS=${LOADS:-}
MBW=${MBW:-$HOME/apple/membw}
L2EXP=${L2EXP:-0}
BZ=${LOADS:+-busy}
[ "$L2EXP" = 1 ] && BZ="$BZ-l2"
case "$DATASET" in
10M)  SRC=$D/deep10M.packed; LEN=4096000000
      F_SN=0           # xmem-sn850x: our copy at 0 GiB (README: apple, 0 - 4)
      F_XM=8589934592  # xmem: the senior's copy at 8 GiB (README: ~/sky, 8 - 12), read only
      REF=${REF:-${REF10:-$HOME/apple/logs/e16-dump-10M-vram-V1-pages.tsv}}
      IDX=$D/deep10M.ivf65536_pq32.faissindex; Q=$D/query.public.10K.fbin; GT=$D/gt10M-top100.bin
      RECALL=0.9582/0.9583
      OUT=${OUT:-/dev/shm/two$BZ}; LOGS=${LOGS:-twossd$BZ};;
20M|30M|40M|50M)
      N=${DATASET%M}000000; SRC=$R/packed/data; LEN=$((N / 10 * 4096))  # 10 vectors per 4 KiB page
      F_SN=8589934592; F_XM=17179869184  # the starts of the DEEP100M copies below
      REF=${REF:-}                       # empty: made in A2
      IDX=$R/index-$N/data; Q=$R/queries/data; GT=$R/truth-$N/data
      # ID / tie recall that Jessie measured (docs/EXPERIMENTS.md 15, E13: the same 100 batches, R and nprobe)
      case "$DATASET" in 20M) RECALL=0.9613/0.9615;; 30M) RECALL=0.9655/0.9657;; 40M) RECALL=0.9673/0.9674;; 50M) RECALL=0.9689/0.9691;; esac
      OUT=${OUT:-/dev/shm/two${DATASET}$BZ}; LOGS=${LOGS:-twossd-${DATASET}$BZ};;
100M) SRC=$R/packed/data; LEN=40960000000
      F_SN=8589934592   # xmem-sn850x: our copy at 8 GiB (README: apple, 8 - 48)
      F_XM=17179869184  # xmem: our copy at 16 GiB (opt/copy100m_xmem.sh; README 16 - 55), read only here
      REF=${REF:-$HOME/apple/logs/e16-dump-100M-uring-V1-pages.tsv}
      IDX=$R/index-100000000/data; Q=$R/queries/data; GT=$R/truth-100000000/data
      RECALL=0.9725/0.9732
      OUT=${OUT:-/dev/shm/two100$BZ}; LOGS=${LOGS:-twossd-100M$BZ};;
*)    echo "STOP: DATASET must be 10M, 20M, 30M, 40M, 50M or 100M"; exit 1;;
esac
MDATA="VSEARCH_INDEX=$IDX VSEARCH_QUERIES=$Q VSEARCH_GT=$GT"
REPS=${REPS:-3}
SKIP_A2=${SKIP_A2:-0}
L1S=65536 L2S=1048576  # L2EXP: 256 MiB of VRAM cache, 4 GiB of host RAM
[ "$L2EXP" = 1 ] && CFGS=${CFGS:-"uring records 2 4 256;xcache pages 2 1 256;xcache pages 2 1 256 VSEARCH_CACHE_PAGES=$L1S VSEARCH_XCACHE_CHAIN=host;xcache pages 2 1 256 VSEARCH_CACHE_PAGES=$L1S VSEARCH_L2_PAGES=$L2S VSEARCH_XCACHE_CHAIN=host"}
[ -z "$LOADS" ] || CFGS=${CFGS:-"uring records 2 4 256;xcache pages 2 1 256;xcache pages 2 1 256 VSEARCH_FETCH_OVERLAP=3 VSEARCH_FETCH_THREADS=1024"}
CFGS=${CFGS:-"uring records 1 1 256;uring records 2 1 256;uring records 2 2 256;gpu pages 1 1 256;xcache pages 1 1 256;xcache pages 2 1 256"}
LOCK=/tmp/sky-box-lock
LOCKED=0

BG=()   # the background load's processes, each started here under timeout: gone after 30 min even if this script is killed
PIN=()  # B under LOADS: taskset to vsearch's CPUs
bg_stop() {
    [ ${#BG[@]} -eq 0 ] || { kill -TERM "${BG[@]}" 2>/dev/null; wait "${BG[@]}" 2>/dev/null; }
    BG=()
}
cleanup() { bg_stop; [ "$LOCKED" = 1 ] && rmdir "$LOCK" && echo "lock released"; LOCKED=0; }
trap cleanup EXIT
trap 'echo "interrupted"; exit 130' INT TERM

for f in "$app" "$ssd" "$CMP" ${REF:+"$REF"} "$SRC" "$IDX" "$Q" "$GT"; do [ -e "$f" ] || { echo "STOP: missing $f"; exit 1; }; done
fail() { echo "STOP: $*"; exit 1; }
if [ -n "$LOADS" ]; then
    for l in $LOADS; do [[ "$l" =~ ^(none|ram|cpu|both|max)$ ]] || fail "LOADS: \"$l\" is not none, ram, cpu, both or max"; done
    for f in "$MBW" "$REPO/apps/vsearch/opt/cpusample.py" "$REPO/apps/vsearch/opt/busyhost_report.py"; do [ -e "$f" ] || fail "missing $f"; done
    VS=$(lscpu -p=CPU,CORE | grep -v '^#' | awk -F, '$2<4{print $1}' | paste -sd,)
    ST=$(lscpu -p=CPU,CORE | grep -v '^#' | awk -F, '$2>=4{print $1}' | paste -sd,)
    NVS=$(echo "$VS" | tr ',' '\n' | grep -c .); NST=$(echo "$ST" | tr ',' '\n' | grep -c .)
    [ "$NVS" -ge 4 ] && [ "$NST" -ge 2 ] || fail "too few CPUs to split (vsearch [$VS], others [$ST])"
    # never push a shared machine toward the OOM killer: 512 MiB per membw thread (every CPU, and the 4-thread probe),
    # 8 GiB for vsearch (index, pinned staging), 4 GiB to spare
    NEED=$(( (NVS + NST + 4) * 512 + 8192 + 4096 ))
    AVAIL=$(awk '/MemAvailable/{print int($2 / 1024)}' /proc/meminfo)
    [ -n "$AVAIL" ] && [ "$AVAIL" -ge "$NEED" ] || fail "the loads need ${NEED} MiB, MemAvailable is ${AVAIL:-?} MiB"
    echo "loads: $LOADS   vsearch CPUs: $VS   other CPUs: $ST   MemAvailable ${AVAIL} MiB (needed ${NEED})"
fi
bg_start() {  # $1 load
    BG=()
    local c n=8
    [ "${NST:-0}" -ge 8 ] || n=${NST:-0}
    case "$1" in ram|both) taskset -c "$ST" timeout 1800 "$MBW" "$n" 0 > /dev/null 2>&1 & BG+=($!);; esac
    case "$1" in cpu|both)
        for c in ${VS//,/ }; do taskset -c "$c" timeout 1800 bash -c 'while :; do :; done' & BG+=($!); done;;
    esac
    case "$1" in max)
        taskset -c "$ST" timeout 1800 "$MBW" "$NST" 0 > /dev/null 2>&1 & BG+=($!)
        taskset -c "$VS" timeout 1800 "$MBW" "$NVS" 0 > /dev/null 2>&1 & BG+=($!);;
    esac
    [ "$1" = none ] || sleep 3  # membw's buffers filled, rate settled
    bg_alive
}
bg_alive() {  # a load that died is not that load
    local p
    for p in "${BG[@]}"; do kill -0 "$p" 2>/dev/null || { echo "STOP: a background load process died"; return 1; }; done
}
# Every value must come from a command that succeeded: an empty result never counts as a pass.
[ -e /dev/disk/by-partlabel/xmem-sn850x ] && [ -e /dev/disk/by-partlabel/xmem ] || fail "partition label missing"
SN=$(basename "$(readlink -f /dev/disk/by-partlabel/xmem-sn850x)")
XM=$(basename "$(readlink -f /dev/disk/by-partlabel/xmem)")
SNK=$(lsblk -no PKNAME "/dev/$SN") || fail "lsblk /dev/$SN"
XMK=$(lsblk -no PKNAME "/dev/$XM") || fail "lsblk /dev/$XM"
RSRC=$(findmnt -n -o SOURCE /) || fail "findmnt /"
ROOTS=$(lsblk -s -nro NAME,TYPE "$RSRC" | awk '$2=="disk"{print $1}') || fail "lsblk -s $RSRC"  # every disk under / (LVM, dm too)
SNMNT=$(lsblk -nro MOUNTPOINT "/dev/$SNK") || fail "lsblk mount points of $SNK"
XMMNT=$(lsblk -nro MOUNTPOINT "/dev/$XM") || fail "lsblk mount point of $XM"
SNMNT=$(echo "$SNMNT" | tr -d '[:space:]'); XMMNT=$(echo "$XMMNT" | tr -d '[:space:]')
echo "dataset: $DATASET   copies: xmem-sn850x at $F_SN, xmem at $F_XM, $LEN B each   reference: ${REF:-made in A2}"
echo "xmem-sn850x=$SN (drive $SNK, mounts [$SNMNT])   xmem=$XM (drive $XMK, partition mounted [$XMMNT])   root on [$(echo $ROOTS)]"
for v in SN XM SNK XMK ROOTS; do [ -n "${!v}" ] || fail "$v is empty"; done
[ -b "/dev/$SNK" ] && [ -b "/dev/$XMK" ] || fail "drives are not block devices"
[ "$SNK" != "$XMK" ] || fail "the two partitions are on the same drive"
echo "$ROOTS" | grep -qx "$SNK" && fail "xmem-sn850x is on the root drive"
[ -z "$SNMNT" ] || fail "a partition of $SNK is mounted"
[ -z "$XMMNT" ] || fail "the xmem partition is mounted"

COMMON="OMP_NUM_THREADS=2 VSEARCH_PIPELINE=2 VSEARCH_BATCH=100 VSEARCH_R=60 VSEARCH_NPROBE=128 VSEARCH_QPS=0 VSEARCH_CHUNK=1024 VSEARCH_FIXED=0 XMEM_QUEUES=8"
run() {  # $1 arm  $2 copy  $3 drives (1|2)  $4 rings  $5 depth  $6 warm  $7 batches  $8 log  $9... extra env
    local arm=$1 cp=$2 nd=$3 rings=$4 depth=$5 w=$6 n=$7 log=$8
    shift 8
    local parts=$SN firsts=$F_SN
    [ "$nd" = 2 ] && parts=$SN,$XM firsts=$F_SN,$F_XM
    sudo timeout 600 "${PIN[@]}" env $COMMON $MDATA VSEARCH_COPY="$cp" VSEARCH_RINGS="$rings" VSEARCH_DEPTH="$depth" VSEARCH_WARM="$w" \
        VSEARCH_BATCHES="$n" "$@" XMEM_PART="$parts" VSEARCH_FIRSTS="$firsts" stdbuf -oL "$app" "$arm" "$F_SN" "$LEN" > "$log" 2>&1
}
IFS=';' read -r -a CFGA <<< "$CFGS"
L2MAX=0  # the largest L2 of any entry, in pages: pinned host RAM, checked against MemAvailable below
for c in "${CFGA[@]}"; do  # each "arm copy drives rings depth [VAR=value ...]"
    set -- $c
    [ $# -ge 5 ] && [[ "$1" =~ ^(uring|gpu|xcache)$ ]] && [[ "$3" =~ ^[12]$ ]] && [[ "$4$5" =~ ^[0-9]+$ ]] ||
        { echo "STOP: bad CFGS entry \"$c\" (arm copy drives rings depth [VAR=value ...])"; exit 1; }
    for e in "${@:6}"; do
        [[ "$e" =~ ^(VSEARCH_FETCH_(THREADS|BLOCK)=[0-9]+|VSEARCH_(CACHE|L2)_PAGES=[0-9]+|VSEARCH_FETCH_OVERLAP=[023]|VSEARCH_READ_PRIORITY=(high|normal)|VSEARCH_XCACHE_CHAIN=(gpu|host))$ ]] ||
            { echo "STOP: CFGS entry \"$c\": only VSEARCH_FETCH_THREADS=N, VSEARCH_FETCH_BLOCK=N, VSEARCH_CACHE_PAGES=N, VSEARCH_L2_PAGES=N, VSEARCH_FETCH_OVERLAP=0|2|3, VSEARCH_READ_PRIORITY=high|normal or VSEARCH_XCACHE_CHAIN=gpu|host may follow"; exit 1; }
        [[ "$e" =~ ^VSEARCH_L2_PAGES=([0-9]+)$ ]] && [ "${BASH_REMATCH[1]}" -gt "$L2MAX" ] && L2MAX=${BASH_REMATCH[1]}
    done
    [ "$1" = gpu ] && [ "$3" = 2 ] && { echo "STOP: the gpu arm reads one drive"; exit 1; }
done
if [ "$L2MAX" -gt 0 ]; then  # L2 is pinned (cudaHostAlloc): leave 8 GiB, and the loads' share, to the rest of the machine
    avail=$(awk '/^MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)
    need=$(( L2MAX * 4 / 1024 + 8192 ))
    [ "$avail" -ge "$need" ] || { echo "STOP: L2 of $((L2MAX * 4 / 1024)) MiB: MemAvailable $avail MiB, want $need"; exit 1; }
    echo "L2 up to $((L2MAX * 4 / 1024)) MiB pinned; MemAvailable $avail MiB"
fi
# A1 guards every GPU-issued read on the xmem drive (the root drive): A2's two-drive xcache, or any such entry in CFGS
NEED_A1=0
[ "$SKIP_A2" = 1 ] || NEED_A1=1
for c in "${CFGA[@]}"; do set -- $c; [ "$1" != uring ] && [ "$3" = 2 ] && NEED_A1=1; done
live() {
    local st
    st="$(for f in /sys/class/nvme/nvme*/state; do echo -n "$(<"$f") "; done)"
    case "$st" in *dead*|*connecting*|*resetting*) echo "STOP: nvme $st"; return 1;; esac
    return 0
}
ok() {
    live || return 1
    grep -q '^summary' "$1" || { echo "STOP: no summary ($1)"; tail -5 "$1"; return 1; }
    grep -q 'ssd_writes=[1-9]' "$1" && { echo "STOP: ssd_writes not 0"; return 1; }
    return 0
}

sudo -v || exit 1
mkdir "$LOCK" || { echo "STOP: $LOCK exists (someone else is running)"; exit 1; }
LOCKED=1
ls /dev/xmem >/dev/null 2>&1 || sudo insmod "$HOME/xmem/build/kmod/xmem.ko"
ls /dev/xmem >/dev/null 2>&1 || { echo "STOP: /dev/xmem missing"; exit 1; }
mkdir -p "$OUT" && rm -rf "${OUT:?}"/*

echo "== A0. both copies against $SRC (whole, read only)"
sudo cmp -n $LEN -i $F_SN:0 "/dev/$SN" "$SRC" || { echo "STOP: xmem-sn850x copy differs"; exit 1; }
sudo cmp -n $LEN -i $F_XM:0 "/dev/$XM" "$SRC" || { echo "STOP: xmem copy differs"; exit 1; }
echo "both identical"

if [ "$NEED_A1" = 1 ]; then
    echo "== A1. GPU-issued reads on the xmem partition (ssd io, batch doorbells, read only, inside the $DATASET copy)"
    # 504 = XMEM_QUEUES (8) x 63 ids: the most reads xcache can keep in flight on one drive, whatever VSEARCH_FETCH_THREADS
    for cfg in "32 5" "256 10" "504 10"; do
        set -- $cfg
        line=$(sudo timeout 60 env XMEM_PART="$XM" XMEM_QUEUES=8 XMEM_IO_BELL=batch "$ssd" io "$1" "$2" $F_XM $LEN 1 2>&1 | tail -1)
        echo "xmem depth $1: $line"
        live || exit 1
        [ "${line##*,}" = 0 ] || { echo "STOP: ssd io errors on xmem"; exit 1; }
    done
    line=$(sudo timeout 60 env XMEM_PART="$SN" XMEM_QUEUES=8 XMEM_IO_BELL=batch "$ssd" io 256 10 $F_SN $LEN 1 2>&1 | tail -1)
    echo "xmem-sn850x depth 256 (same session, for comparison): $line"
    live || exit 1
else
    echo "== A1 skipped: no GPU-issued read on the xmem drive in this run"
fi

if [ "$SKIP_A2" != 1 ]; then
    if [ -z "$REF" ]; then
        REF="$OUT/ref-uring-V1-pages.tsv"
        run uring pages 1 1 256 2 10 "${REF%.tsv}.log" VSEARCH_PIPELINE=1 VSEARCH_RESULT_DUMP="$REF"  # the later value wins
        ok "${REF%.tsv}.log" || exit 1
        sudo chown "$USER:$USER" "$REF"
    fi
    echo "== A2. exact comparison against $REF (one drive: this build unchanged; two drives: VSEARCH_FIRSTS)"
    for cfg in "uring records 1" "xcache pages 1" "uring records 2" "xcache pages 2"; do
        set -- $cfg
        T="$OUT/a-$1-$3.tsv"
        run "$1" "$2" "$3" 1 256 2 10 "${T%.tsv}.log" VSEARCH_RESULT_DUMP="$T"
        ok "${T%.tsv}.log" || exit 1
        sudo chown "$USER:$USER" "$T"
        python3 "$CMP" "$REF" "$T" > "${T%.tsv}.cmp" 2>&1 || { echo "STOP: $1 on $3 drive(s) differs, see ${T%.tsv}.cmp"; exit 1; }
        echo "$1 on $3 drive(s): identical ($(tail -1 "${T%.tsv}.cmp"))"
    done
    KEEP=()
    for c in "${CFGA[@]}"; do  # the entries with their own settings, compared with those settings
        set -- $c
        [ $# -gt 5 ] || { KEEP+=("$c"); continue; }
        extra=("${@:6}")
        tag=$(IFS=,; echo "${extra[*]}" | sed 's/VSEARCH_//g')
        T="$OUT/a-$1-$2-d$3-r$4-q$5-$tag.tsv"
        run "$1" "$2" "$3" "$4" "$5" 2 10 "${T%.tsv}.log" "${extra[@]}" VSEARCH_RESULT_DUMP="$T"
        if grep -q 'VSEARCH_FETCH_BLOCK too large' "${T%.tsv}.log"; then
            echo "$1 on $3 drive(s) $tag: DROPPED, $(grep -o 'this kernel allows.*' "${T%.tsv}.log")"
            live || exit 1
            continue
        fi
        ok "${T%.tsv}.log" || exit 1
        sudo chown "$USER:$USER" "$T"
        python3 "$CMP" "$REF" "$T" > "${T%.tsv}.cmp" 2>&1 || { echo "STOP: $tag differs, see ${T%.tsv}.cmp"; exit 1; }
        echo "$1 on $3 drive(s) $tag: identical ($(tail -1 "${T%.tsv}.cmp"))"
        KEEP+=("$c")
    done
    CFGA=("${KEEP[@]}")

    FULL=""  # A3: the batches of B (5 + 100), every candidate, result ID and distance bit
    for c in "${CFGA[@]}"; do
        [[ "$c" =~ VSEARCH_FETCH_OVERLAP=[23]|VSEARCH_CACHE_PAGES=|VSEARCH_L2_PAGES= ]] || continue
        if [ -z "$FULL" ]; then
            echo "== A3. overlapping fetches, small caches, L2: all 105 batches against uring on one drive"
            FULL="$OUT/full-uring.tsv"
            run uring records 1 1 256 5 100 "${FULL%.tsv}.log" VSEARCH_RESULT_DUMP="$FULL"
            ok "${FULL%.tsv}.log" || exit 1
            sudo chown "$USER:$USER" "$FULL"
        fi
        set -- $c
        extra=("${@:6}")
        tag=$(IFS=,; echo "${extra[*]}" | sed 's/VSEARCH_//g')
        T="$OUT/full-$1-$2-d$3-$tag.tsv"
        run "$1" "$2" "$3" "$4" "$5" 5 100 "${T%.tsv}.log" "${extra[@]}" VSEARCH_RESULT_DUMP="$T"
        ok "${T%.tsv}.log" || exit 1
        [[ "$c" =~ VSEARCH_FETCH_OVERLAP=[23] ]] && ! grep -q 'fetch_overlap=[23]' "${T%.tsv}.log" &&
            { echo "STOP: $tag did not overlap (old build?)"; exit 1; }
        [[ "$c" =~ VSEARCH_L2_PAGES=[1-9] ]] && ! grep -q 'l2_pages=[1-9]' "${T%.tsv}.log" &&
            { echo "STOP: $tag ran without L2 (old build?)"; exit 1; }
        sudo chown "$USER:$USER" "$T"
        python3 "$CMP" "$FULL" "$T" > "${T%.tsv}.cmp" 2>&1 || { echo "STOP: $tag differs, see ${T%.tsv}.cmp"; exit 1; }
        echo "$1 on $3 drive(s) $tag, 105 batches: identical ($(tail -1 "${T%.tsv}.cmp")); $(grep -o 'l1_hits=.*' "${T%.tsv}.log")"
        rm -f "$T"
    done
    [ -z "$FULL" ] || rm -f "$FULL"
fi

[ -z "$LOADS" ] || PIN=(taskset -c "$VS")
if [ -n "$LOADS" ]; then
    echo "== B0. memory bandwidth left to vsearch's CPUs under each load (4-thread membw probe, 3 s)"
    for load in $LOADS; do
        bg_start "$load" || exit 1
        taskset -c "$VS" "$MBW" 4 3 > "$OUT/probe-$load.mean" 2>/dev/null || { echo "STOP: the probe failed"; exit 1; }
        bg_alive || exit 1
        bg_stop
        echo "$load: $(cat "$OUT/probe-$load.mean")"
    done
fi
echo "== B. ${#CFGA[@]} configurations${LOADS:+ under each of: $LOADS}, $REPS reps interleaved"
for rep in $(seq 1 "$REPS"); do
  for load in ${LOADS:--}; do  # "-": no LOADS
    [ "$load" = - ] || bg_start "$load" || exit 1
    for i in "${!CFGA[@]}"; do
        [ "$load" = - ] || i=$(( (i + rep) % ${#CFGA[@]} ))  # the order rotates with the rep
        c=${CFGA[$i]}
        set -- $c
        extra=("${@:6}")
        tag=$(IFS=,; echo "${extra[*]:-}" | sed 's/VSEARCH_//g')  # e.g. FETCH_THREADS=1024; empty: none
        name="$1 $2 drives=$3 rings=$4 depth=$5 env=${tag:--}"
        L="$OUT/run-$1-$2-d$3-r$4-q$5${tag:+-$tag}-$rep.log"
        if [ "$load" != - ]; then
            L="${L%.log}-$load.log"
            timeout 600 python3 "$REPO/apps/vsearch/opt/cpusample.py" "$app" "${L%.log}.cpu" &
            SAMPLER=$!
        fi
        run "$1" "$2" "$3" "$4" "$5" 5 100 "$L" "${extra[@]}"
        if [ "$load" != - ]; then
            # it ends with vsearch; if vsearch never started, the kill ends it
            grep -q '^window_start_epoch' "$L" || kill "$SAMPLER" 2>/dev/null
            wait "$SAMPLER" 2>/dev/null
            bg_alive || exit 1
        fi
        ok "$L" || exit 1
        got=$(grep '^summary' "$L" | awk '{print $25 "/" $26 " bad=" $27}')
        [ "$got" = "$RECALL bad=0" ] || { echo "STOP: recall $got, expected $RECALL bad=0 ($L)"; exit 1; }
        if [ "$load" != - ]; then
            printf '%s\t%s\t%s\n' "$load" "$1 drives=$3 rings=$4 ${tag:--}" "$(basename "$L")" >> "$OUT/runs.txt"
            name="$name,load=$load"
        fi
        grep '^summary' "$L" | awk -v a="$name" \
            '{print a, $10, $11, $12, $18, $22, $24, $25 "/" $26, $27, $14, $16}' |
            tee -a "$OUT/b.txt"
    done
    bg_stop
  done
done

echo "== medians over $REPS reps"
python3 - "$OUT/b.txt" <<'PY'
import sys, statistics as st
rows, order = {}, []
for line in open(sys.argv[1]):
    f = line.split()
    key = " ".join(f[:6])
    if key not in rows: rows[key] = []; order.append(key)
    rows[key].append(f[6:])
print("%-62s %8s %7s %7s %6s %6s %6s %6s %8s %-13s %s" % ("version", "QPS", "p50", "p99", "search", "pages", "read", "pg/b", "hostB/q", "recall", "bad(n)"))
for k in order:
    r = rows[k]; m = lambda i: st.median(float(x[i]) for x in r)
    print("%-62s %8.0f %7.2f %7.2f %6.2f %6.2f %6.2f %6.0f %8.0f %-13s %d(%d)" % (k, m(0), m(1), m(2), m(8), m(9), m(3), m(4), m(5), r[0][6], sum(int(x[7]) for x in r), len(r)))
PY

echo "== cache (xcache runs, medians over reps; all 105 batches, warm-up included)"
python3 - "$OUT" <<'PY'
import sys, re, glob, os, statistics as st
groups = {}
for f in sorted(glob.glob(os.path.join(sys.argv[1], "run-xcache-*.log"))):
    m = re.search(r"l1_hits=(\d+) l2_hits=(\d+) ssd_reads=(\d+) ssd_writes=\d+ retries=(\d+)", open(f, errors="replace").read())
    if m: groups.setdefault(re.sub(r"-\d+(-\w+)?\.log$", r"\1", os.path.basename(f)), []).append([int(x) for x in m.groups()])
print("%-90s %10s %10s %10s %8s" % ("run", "l1_hits", "l2_hits", "ssd_reads", "refetch"))
for k, v in groups.items():
    print("%-90s %10d %10d %10d %8d" % (k, *(st.median(x[i] for x in v) for i in range(4))))
PY

[ -z "$LOADS" ] || { echo "== busy host"; python3 "$REPO/apps/vsearch/opt/busyhost_report.py" "$OUT" | tee "$OUT/busyhost.txt"; }

echo "== both copies again (nothing was written)"
sudo cmp -n $LEN -i $F_SN:0 "/dev/$SN" "$SRC" && sudo cmp -n $LEN -i $F_XM:0 "/dev/$XM" "$SRC" && echo "both unchanged"
sudo chown -R "$USER:$USER" "$OUT"
mkdir -p "$HOME/apple/logs/$LOGS" && cp -r "$OUT"/. "$HOME/apple/logs/$LOGS/" && echo "copied to ~/apple/logs/$LOGS"
