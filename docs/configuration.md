# Configuration

```sh
# Partition that holds the array; overwritten, and refused if mounted. Several on different SSDs, comma-separated,
# stripe the array by page: page p is page p / N of SSD p % N.
# XMEM_PART=nvme0n1p3   (default: unset)
# GPU queues per SSD, 32 over all SSDs at most (default: 8, or 16 / SSDs if fewer). Queue ids start at the first id
# whose doorbells share no 128-byte block with Linux's: the next multiple of 16 above Linux's I/O queue count L (16
# Linux queues: id 32), so nvme's reserved_queues must be at least that id - 1 - L + XMEM_QUEUES + XMEM_STREAM_QUEUES
# (16 Linux queues, 8 GPU queues: 23; docs/design.md, NVMe queues).
XMEM_QUEUES=8
# Host-issued stream queues per SSD, placed above the GPU queues (default: 0).
XMEM_STREAM_QUEUES=0
# Page bytes, a power of two from 512 to 65536, not below the drive's block.
# Numbers here and in XMEM_PATHS are decimal or 0x-prefixed; 010 is ten, and signs, blanks or trailing text are refused.
XMEM_PAGE=4096
# Controller PCI address and first queue ID (xmem.ko refuses ids below the first clear of Linux's doorbells: ERANGE),
# where sysfs lacks them (multipath), one per SSD in XMEM_PART's order, comma-separated; an empty item, or none, takes
# sysfs's.
# XMEM_NVME, XMEM_QID   (default: unset)
# A claim's node (/dev/xmem-<uid>) in place of /dev/xmem, for the one partition in XMEM_PART on the claim's drive: the
# partition's block device and the controller's resource0 are not opened, and XMEM_QID defaults to the claim's first id.
# XMEM_DEV              (default: unset)
# xmem::store: 1 runs an SSD played by the GPU over host RAM (70 us, 330 K IOPS, 680 MB/s); 0 or 1, not with XMEM_PART.
# Its kernel never ends, so kernels must be loaded before it starts: set CUDA_MODULE_LOADING=EAGER (checked).
XMEM_EMU=0
# xmem::store's tiers in bytes (whole pages): L1 in VRAM, L2 in pinned host RAM; unset: from free VRAM and MemAvailable.
# XMEM_L1_BYTES, XMEM_L2_BYTES   (default: unset)
# bench/ssd: any value (even 0) turns it on; it lets a CPU thread play the controller on any block device.
# XMEM_SOFT=1           (default: unset)
# Path instances, name:key=value,...;name:... (e.g. emu:page=16384,slots=64); read by entry points only.
# XMEM_PATHS=...        (default: unset)
```

`XMEM_PATHS` also takes `resources:` entries, which are not paths: capacities (`resources:dimm:0=34.3e9`) and alone
rates (`resources:id=<reader>,rate=...`) for `split/model.h`. `tests/paths/conformance` also takes `write=1` per entry: it
may overwrite the first pages of that source.

`XMEM_TIMEOUT_NS` (default 10 s) is set at build time.

The library reads these in one place (`xmem/options.h`: `options::from_env`, or `options::parse` over any lookup) and
never writes the environment. The soft-controller tests and the emulator benchmarks also need `CUDA_MODULE_LOADING=EAGER`.
