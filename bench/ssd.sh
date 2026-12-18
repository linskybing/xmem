#!/usr/bin/env bash
# xmem on a machine with an NVMe SSD, in one run: checks the setup, builds the tests and benches, then prints one log
# with the machine, the tests and, per page size, fill / check / random reads on the partition (overwritten).
# Load the patched modules first (README, Build and run). Run as root:
#   sudo -E bench/ssd.sh | tee ssd.log
# Environment: XMEM_PART (required, e.g. nvme0n1p3; several, comma-separated, stripe the array), XMEM_QUEUES
# (docs/configuration.md), PAGES ("4096 8192 16384"), SIZE_MIB (4096, the array), L1_MIB (128) and L2_MIB (512; equal
# bytes at every page size; keep L1_MIB at >= 8192 slots of the largest page, two per fill/check warp), REPS (3),
# NVCC (nvcc), XMEM_ROOT_DRIVE (0; 1 allows a partition on the drive that holds /).
set -euo pipefail
export CUDA_MODULE_LOADING=EAGER  # the programs refuse lazy loading (a kernel first loaded beside a running one stalls)
trap 'echo "ssd.sh: failed at line $LINENO" >&2' ERR
repo=$(cd "$(dirname "$0")/.." && pwd)
fail() { echo "ssd.sh: $*" >&2; exit 1; }
: "${XMEM_PART:?set XMEM_PART to a partition no filesystem uses, e.g. nvme0n1p3}"
pages=${PAGES:-4096 8192 16384} size=$((${SIZE_MIB:-4096} << 20)) reps=${REPS:-3} nvcc=${NVCC:-nvcc}
l1=$((${L1_MIB:-128} << 20)) l2=$((${L2_MIB:-512} << 20))

parts=${XMEM_PART//,/ } drives=$(wc -w <<< "${XMEM_PART//,/ }")
[ "$(id -u)" = 0 ] || fail "run as root (sudo -E)"
drive_pci() {  # the PCI functions of the drives under block device $1 (also through LVM, md or dm); none if unknown
    local d
    for d in $(lsblk -snro NAME,TYPE "$1" 2>/dev/null | awk '$2 == "disk" {print $1}'); do
        readlink -f "/sys/class/block/$d/device/device" || true
    done
}
root_pci=$(drive_pci "$(findmnt -nvo SOURCE / || true)")
for part in $parts; do
    sys=/sys/class/block/$part
    [ -e "$sys" ] || fail "no block device $part"
    ! grep -q "^/dev/$part " /proc/mounts || fail "$part is mounted"
    [ "${XMEM_ROOT_DRIVE:-0}" = 1 ] || ! grep -qxFf <(drive_pci "/dev/$part") <<< "$root_pci" ||
        fail "$part is on the drive that holds /: a hung controller would take the system down (XMEM_ROOT_DRIVE=1 runs anyway)"
    [ $(($(cat "$sys/size") * 512 * drives)) -ge "$size" ] || fail "$part is smaller than its share of SIZE_MIB"
done
[ -e /dev/xmem ] || fail "/dev/xmem missing: insmod kernel/xmem.ko"
grep -qw nvidia_p2p_get_pages_fd /proc/kallsyms || fail "nvidia.ko lacks kernel/0002-nvidia-p2p-get-pages-fd.patch"
rq=$(cat /sys/module/nvme/parameters/reserved_queues 2>/dev/null || echo 0)
[ "$rq" -ge "${XMEM_QUEUES:-1}" ] || fail "nvme reserved_queues=$rq: fewer than XMEM_QUEUES (kernel/0001 patch; how many: docs/configuration.md)"
command -v "$nvcc" > /dev/null || fail "no $nvcc: set NVCC"

echo "# xmem $(git -c safe.directory="$repo" -C "$repo" describe --always --dirty 2>/dev/null || echo '?'), $(date -u +%FT%TZ)"
echo "# kernel $(uname -r): $(cat /proc/cmdline)"
echo "# gpu $(nvidia-smi --query-gpu=name,driver_version,pcie.link.gen.max,pcie.link.width.max --format=csv,noheader)"
echo "# bar1 $(nvidia-smi -q -d MEMORY | awk '/BAR1/ {b = 1} b && /Total/ {print $3, $4; exit}')"
for part in $parts; do
    disk=/sys/class/block/$part/.. bdf=$(basename "$(readlink -f "/sys/class/block/$part/../device/device")")
    echo "# ssd $(xargs 2>/dev/null < "$disk/device/model") fw $(xargs 2>/dev/null < "$disk/device/firmware_rev") at $bdf," \
         "lba $(cat "$disk/queue/logical_block_size") B, max transfer $(cat "$disk/queue/max_hw_sectors_kb") KiB," \
         "iommu $(cat "/sys/bus/pci/devices/$bdf/iommu_group/type" 2>/dev/null || echo off)"
done
echo "# array $((size >> 20)) MiB over $drives SSDs, L1 $((l1 >> 20)) MiB, L2 $((l2 >> 20)) MiB, ${XMEM_QUEUES:-default} queues each, pages: $pages"

build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
pids=()
for f in tests/kernel/pins tests/cache/nvme_soft tests/cache/cache_soft bench/vm bench/ssd; do
    "$nvcc" -O3 -arch=native -I"$repo/include" "$repo/$f.cu" -lcuda -o "$build/${f#*/}" &
    pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || fail "build failed"; done

echo "## tests"
"$build/pins" 64
"$build/nvme_soft" | tail -n 1
for page in $pages; do
    r=$(XMEM_PAGE=$page "$build/cache_soft" | tail -n 1) && echo "cache_soft $page: $r" || fail "cache_soft $page: $r"
done
# the stress check with the GPU-played SSD (bench/vm.cu): field 16 counts wrong reads
XMEM_PAGE=4096 "$build/vm" mixw 4096 16384 262144 16384 16 8 60000 5 1000000 7000 |
    awk -F, '{w += $16; e = e || $17 != "0x0"} END {print "stress: wrong reads " w; exit w || e}'

echo "## ssd: fill and check PAGES L1 L2; rand,page,rep,pages,l1,l2,threads,reads,us,reads_per_s,l1_hits,l2_hits,ssd_reads,ssd_writes,error"
for page in $pages; do
    export XMEM_PAGE=$page
    n=$((size / page)) n1=$((l1 / page)) n2=$((l2 / page))
    "$build/ssd" fill "$n" "$n1" "$n2" | sed "s/^/page $page: /"
    for rep in $(seq "$reps"); do
        "$build/ssd" check "$n" "$n1" "$n2" | sed "s/^/page $page: /"
        for host in 0 "$n2"; do  # without and with the host tier
            "$build/ssd" rand "$n" "$n1" "$host" 16384 256 50 | sed "s/^/rand,$page,$rep,/"
        done
    done
done
echo "# done"
