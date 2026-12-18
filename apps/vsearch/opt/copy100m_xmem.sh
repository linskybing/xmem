#!/usr/bin/env bash
# Puts DEEP100M (Jessie's deep-scalability-v1 packed/data, 40,960,000,000 B, the copy E16 and xmem-sn850x use) onto
# the xmem partition at 16 GiB, for the two-SSD 100M runs (opt/twossd.sh DATASET=100M).
#   cd <repo root> && bash apps/vsearch/opt/copy100m_xmem.sh            checks only: reads, writes nothing
#   cd <repo root> && WRITE=1 bash apps/vsearch/opt/copy100m_xmem.sh    checks, writes, verifies
# The xmem partition shares its drive with /. The senior allowed overwriting it (12/19); ~/README.md lists 16 - 55 GiB
# as ~/sky's own 100M (other data), and the copy ends at 54.15 GiB, inside it. Nothing outside [16 GiB, 54.15 GiB) of
# that one partition is written, which the checks below show before and after:
# - the target is the partition labelled xmem (re-resolved just before the write), a partition and not a whole drive,
#   128 GiB, not mounted, not swap, no holder (dm, md), no filesystem signature, not the device of /
# - the copy fits in the README range and the partition; the source is exactly LEN bytes and equals the copy on
#   xmem-sn850x at 8 GiB (the one every 100M run so far read)
# - guards hashed before and compared after: the 64 MiB before 16 GiB, the 64 MiB right after the copy's end, the first
#   256 MiB at 60 GiB (README: a baseline's on-disk index); the senior's 10M at 8 GiB compared whole with deep10M.packed
# - /tmp/sky-box-lock held throughout, released on any exit; no vsearch, ssd or dd running; both NVMe controllers live
# After the write: the whole copy compared byte by byte with the source, the guards again, the controllers again.
set -u
SRC=$HOME/vsearch-baseline/datasets/deep-scalability-v1/packed/data
SRC10=$HOME/deps/data/deep10M.packed
LEN=40960000000                 # 10,000,000 pages of 4096 B
OFF=17179869184                 # 16 GiB
OFF_MIB=16384
END=$((OFF + LEN))              # 58,139,869,184 B = 54.15 GiB
README_END=$((55 * 1073741824)) # README row 16 - 55
PSIZE=137438953472              # 128 GiB
F_SN=8589934592                 # the 100M copy on xmem-sn850x (README: apple, 8 - 48)
F_10M=8589934592                # the senior's 10M on xmem (README: ~/sky, 8 - 12)
LEN_10M=4096000000
LOCK=/tmp/sky-box-lock
LOCKED=0
WRITE=${WRITE:-0}
HT=$(mktemp -d) || { echo "STOP: mktemp"; exit 1; }  # dd's messages for hash_at

cleanup() { rm -rf "$HT"; [ "$LOCKED" = 1 ] && rmdir "$LOCK" && echo "lock released"; LOCKED=0; }
trap cleanup EXIT
trap 'echo "interrupted"; exit 130' INT TERM
fail() { echo "STOP: $*"; exit 1; }
live() {
    local st
    st="$(for f in /sys/class/nvme/nvme*/state; do echo -n "$(<"$f") "; done)"
    echo "nvme: $st"
    case "$st" in *dead*|*connecting*|*resetting*) return 1;; esac
    [ -n "$st" ]
}
hash_at() {  # $1 device  $2 byte offset (multiple of 4096)  $3 bytes (multiple of 4096): sha256 of that range
    # Fails (empty output, status 1) if dd fails or reads fewer bytes: a failed read must never yield a hash
    # (sha256 of nothing is a valid-looking 64-digit hash).
    local out n
    out=$(set -o pipefail; sudo env LC_ALL=C dd if="$1" bs=4096 skip=$(($2 / 4096)) count=$(($3 / 4096)) iflag=direct \
          2> "$HT/err" | sha256sum) || return 1
    n=$(awk '/bytes/ {print $1; exit}' "$HT/err")  # dd's own count of bytes copied (C locale: "N bytes ... copied")
    [ "$n" = "$3" ] || return 1
    out=${out:0:64}
    [[ "$out" =~ ^[0-9a-f]{64}$ ]] || return 1
    echo "$out"
}

echo "== checks (read only)"
for f in "$SRC" "$SRC10"; do [ -f "$f" ] || fail "missing $f"; done
[ "$(stat -Lc %s "$SRC")" = "$LEN" ] || fail "$SRC is not exactly $LEN bytes"
[ "$END" -le "$README_END" ] && [ "$END" -le "$PSIZE" ] || fail "the copy does not fit in 16 - 55 GiB"
[ -e /dev/disk/by-partlabel/xmem ] && [ -e /dev/disk/by-partlabel/xmem-sn850x ] || fail "partition label missing"
XM=$(basename "$(readlink -f /dev/disk/by-partlabel/xmem)")
SN=$(basename "$(readlink -f /dev/disk/by-partlabel/xmem-sn850x)")
[ -n "$XM" ] && [ -n "$SN" ] && [ "$XM" != "$SN" ] || fail "labels resolve to nothing or to the same device"
[ -b "/dev/$XM" ] && [ -f "/sys/class/block/$XM/partition" ] || fail "/dev/$XM is not a partition"
LABEL=$(lsblk -no PARTLABEL "/dev/$XM") || fail "lsblk PARTLABEL"
[ "$LABEL" = xmem ] || fail "/dev/$XM is labelled [$LABEL], not xmem"
SIZE=$(lsblk -bno SIZE "/dev/$XM") || fail "lsblk SIZE"
[ "$SIZE" = "$PSIZE" ] || fail "/dev/$XM is $SIZE bytes, not 128 GiB"
XMK=$(lsblk -no PKNAME "/dev/$XM") || fail "lsblk PKNAME"
[ -n "$XMK" ] || fail "no parent drive for $XM"
MNT=$(findmnt -rn -S "/dev/$XM" -o TARGET || true)
[ -z "$MNT" ] || fail "/dev/$XM is mounted on $MNT"
[ -z "$(lsblk -nro MOUNTPOINT "/dev/$XM" | tr -d '[:space:]')" ] || fail "/dev/$XM has a mount point"
RSRC=$(findmnt -n -o SOURCE /) || fail "findmnt /"
[ "$(readlink -f "$RSRC")" != "/dev/$XM" ] || fail "/ is on /dev/$XM"
swapon --show=NAME --noheadings 2>/dev/null | xargs -r -n1 readlink -f | grep -qx "/dev/$XM" && fail "/dev/$XM is swap"
[ -z "$(ls -A "/sys/class/block/$XM/holders" 2>/dev/null)" ] || fail "/dev/$XM has holders: $(ls "/sys/class/block/$XM/holders")"
sudo -v || exit 1
SIG=$(sudo blkid -p -o value -s TYPE "/dev/$XM" 2>/dev/null || true)
[ -z "$SIG" ] || fail "/dev/$XM holds a $SIG signature"
echo "target: /dev/$XM (label $LABEL, $SIZE B, on drive $XMK; / is on $RSRC)   source: $SRC"
echo "write:  bytes [$OFF, $END) of /dev/$XM = GiB [16, $(awk -v e=$END 'BEGIN{printf "%.2f", e/2^30}'))"

mkdir "$LOCK" || fail "$LOCK exists (someone else is running)"
LOCKED=1
pgrep -a -f 'apps/vsearch/vsearch|bench/ssd|dd if=' && fail "a vsearch, ssd or dd process is running"
live || fail "an NVMe controller is not live"

echo "== source equals the 100M copy on xmem-sn850x at 8 GiB (whole, read only)"
sudo cmp -n "$LEN" -i "$F_SN:0" "/dev/$SN" "$SRC" || fail "source differs from the xmem-sn850x copy"
echo "identical"
echo "== the senior's 10M at 8 GiB (whole, read only)"
sudo cmp -n "$LEN_10M" -i "$F_10M:0" "/dev/$XM" "$SRC10" || fail "the 10M on xmem differs before any write"
echo "identical"
echo "== guards before"
G1=$(hash_at "/dev/$XM" $((OFF - 67108864)) 67108864) || fail "guard hash failed (64 MiB before 16 GiB)"
G2=$(hash_at "/dev/$XM" "$END" 67108864) || fail "guard hash failed (64 MiB after the end)"
G3=$(hash_at "/dev/$XM" $((60 * 1073741824)) 268435456) || fail "guard hash failed (256 MiB at 60 GiB)"
echo "64 MiB before 16 GiB: $G1"; echo "64 MiB after the end: $G2"; echo "256 MiB at 60 GiB:    $G3"
echo "== already there?"
if sudo cmp -s -n "$LEN" -i "$OFF:0" "/dev/$XM" "$SRC"; then echo "the copy is already in place: nothing to write"; exit 0; fi
echo "not yet"

[ "$WRITE" = 1 ] || { echo "== checks passed; nothing written (WRITE=1 to write)"; exit 0; }

echo "== write (oflag=direct)"
[ "$(basename "$(readlink -f /dev/disk/by-partlabel/xmem)")" = "$XM" ] || fail "the xmem label moved"
sudo dd if="$SRC" of="/dev/$XM" bs=1M seek="$OFF_MIB" iflag=count_bytes count="$LEN" oflag=direct conv=notrunc status=progress ||
    fail "dd failed: the range [16 GiB, $END) may be partly written; rerun to write it again"
sync
live || fail "an NVMe controller is not live after the write"

echo "== verify: the whole copy against the source (read only)"
sudo cmp -n "$LEN" -i "$OFF:0" "/dev/$XM" "$SRC" || fail "the copy differs from the source"
echo "identical"
echo "== verify: guards and the 10M"
[ "$(hash_at "/dev/$XM" $((OFF - 67108864)) 67108864)" = "$G1" ] || fail "the 64 MiB before 16 GiB changed"
[ "$(hash_at "/dev/$XM" "$END" 67108864)" = "$G2" ] || fail "the 64 MiB after the end changed"
[ "$(hash_at "/dev/$XM" $((60 * 1073741824)) 268435456)" = "$G3" ] || fail "the 256 MiB at 60 GiB changed"
sudo cmp -n "$LEN_10M" -i "$F_10M:0" "/dev/$XM" "$SRC10" || fail "the 10M on xmem changed"
echo "guards unchanged, 10M unchanged"
live || fail "an NVMe controller is not live"
echo "== done: DEEP100M at bytes [$OFF, $END) of the xmem partition"
