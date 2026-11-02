# xmem: GPU-initiated extended memory (VRAM + host RAM + SSD) on consumer GPUs

GPU threads read and write a large array whose pages live in VRAM, host RAM or an NVMe SSD. The SSD keeps its
Linux filesystem; the CPU sets things up and stays off the per-request path.

## Data path

| Access | Path |
|---|---|
| VRAM hit (L1) | GPU memory |
| VRAM miss, RAM hit (L2) | the lanes read or write the element in pinned host RAM over PCIe (in place; a write marks the page dirty); after 64 such accesses the warp copies the page into VRAM and the RAM slot stays as its shadow |
| RAM miss | a GPU thread writes an NVMe read into its own queue and rings the doorbell; the SSD DMAs into the VRAM page through its BAR1 bus address and posts the completion into VRAM, where the GPU polls it |
| VRAM eviction | the page goes to RAM (victim tier): back to its shadow if it has one (copied only if written), else to a free or evicted RAM slot (clock; a page hit since the hand passed gets a second chance), unless it is clean and accessed less often than the page at the hand, which stays (frequency admission; the page is still on the SSD); dirty RAM pages are written to the SSD from RAM |

Lanes of a warp look up their pages together; the warp copies pages between tiers (lanes interleaved, so PCIe sees
whole 128-byte requests) and keeps several SSD reads in flight. `xmem::cursor` keeps each lane's page referenced
across consecutive reads (no lookup, no atomics while the lane stays on its page; lanes may diverge);
`cursor::page(idx)` hands out the held page's address for the caller's own loads (16-byte vectors over a whole page:
97% of plain VRAM when everything fits in L1), and `cursor::try_page(idx)` the same only if the page is in L1 now
(nullptr otherwise), so a kernel can work on those while some of its warps bring in the rest (a warp copies a page
with the lanes that ask: let all of them ask). Call `xmem::access(c, idx, v, store)` once for lanes that read and
lanes that write: lanes split across separate read and write calls copy pages with fewer lanes and wait apart.
`xmem::flush` writes every dirty page to the SSD and then sends an NVMe Flush, so the data survives power loss; no
filesystem is involved, the array is the partition's blocks.
I/O errors are never silent: the first failed command's status stays in the cache until it is rebuilt
(`xmem::error(c)`, `store::error()`; apps check it after their kernels). A read that fails (after two retries) leaves
its page marked bad: served as it is until it leaves L1, then dropped, never kept in L2 or written back. A write that
fails leaves its page dirty in L2 (flush tries it again; eviction passes dirty pages over once there is an error, and
drops one unwritten only after two turns of the hand find nothing else); without a host tier a failed eviction write
drops the page. A command with no completion within 10 s marks its queue dead: later commands on it fail at once (also
one written but not yet sent to the SSD), and the slot it was reading into or writing from is never reused (the SSD may
still access it; a page whose write timed out stays there, dirty, in L1, and is dropped from L2); the controller then
needs a reset. So does a completion naming no command of its queue. Once every slot is kept so, a warp that finds none
for 10 s gives up: its access changes nothing, `cursor::page` and `fill` return nullptr, and a dirty page leaving L1
with no L2 slot left is dropped. An index past the array changes nothing and reports OUT_OF_RANGE.

Writes leave from host RAM because a peer read of VRAM through BAR1 may not be routed by consumer root complexes,
while peer writes into BAR1 are the common case; for the same reason each submission queue is one 4 KiB page of host
RAM (the SSD reads it) and each completion queue is in VRAM (the SSD writes it). CPU role: reserve queues, pin memory,
create queues, prefetch into RAM when useful, revoke, handle errors.

## Why this works on GeForce

`nvidia_p2p_get_pages_persistent` finds memory by GPU virtual address through a third-party P2P object in the
owning client; the CUDA user-space driver creates none on GeForce, so the call fails with -EINVAL.
`0002-nvidia-p2p-get-pages-fd.patch` adds `nvidia_p2p_get_pages_fd`: it takes the fd from
`cuMemExportToShareableHandle` (or a Vulkan OPAQUE_FD export), imports the memory into the GPU's internal RM client
and maps it through the BAR1 P2P object RM already keeps per GPU. `xmem.ko` pins that way and returns the bus
addresses, so a peer device can write into VRAM (`tests/pins.cu`).
Linux keeps the SSD: `0001-nvme-pci-reserve-io-queues.patch` asks the controller for `reserved_queues` extra I/O
queues that Linux never creates, and `nvme_pci_peer_queue()` creates a pair on one of those IDs with interrupts off.
`xmem.ko` calls it only for rings inside memory the same open file pinned, and deletes the queues before unpinning
when the file is closed (also when the process dies).

## Layout

| Dir | Contents |
|---|---|
| `kernel/` | `xmem.c` (pin VRAM and host pages, create GPU queues), `0001-nvme-pci-reserve-io-queues.patch` (Linux 7.3), `0002-nvidia-p2p-get-pages-fd.patch` (open-gpu-kernel-modules 595.112.07), `Makefile` |
| `include/xmem/` | `nvme.cuh` (GPU threads submit NVMe commands and wait for them), `cache.cuh` (L1/L2/SSD pages behind `xmem::access` / `read` / `write` / `cursor`, `xmem::flush`), `host.h` (`xmem::device`: pins, queues and doorbells for a partition), `emu.cuh` (an NVMe controller played by the GPU, for machines without an SSD), `store.h` (`xmem::store`: the high-level object: SSD from the environment, L1/L2 sized from free VRAM and RAM, data put before the cache goes to L2 and reaches the SSD only if L2 is too small) |
| `bench/` | `ssd.cu` (fill / check / random reads on a real SSD); `vm.cu`, `bfs.cu` (tiers, queues and BFS against an NVMe controller played by the GPU, with a set latency, IOPS and bandwidth ceiling, for machines without an SSD) |
| `tests/` | `pins.cu` (bus addresses of pinned VRAM and host pages; refused requests), `nvme_soft.cu`, `cache_soft.cu` + `softnvme.h` (queue protocol and the three tiers against a CPU-emulated controller, for machines without an SSD) |

## Build and run

```sh
# NVSRC = open-gpu-kernel-modules 595.112.07, same version as the installed driver
patch -d $NVSRC -p1 < kernel/0002-nvidia-p2p-get-pages-fd.patch && make -C $NVSRC modules -j
make -C kernel NVSRC=$NVSRC KSRC=/path/to/linux-7.3   # kernel/nvme/*.ko and kernel/xmem.ko
sudo rmmod nvidia_drm nvidia_modeset nvidia_uvm nvidia
sudo insmod $NVSRC/kernel-open/nvidia.ko && sudo insmod $NVSRC/kernel-open/nvidia-uvm.ko
sudo insmod kernel/nvme/nvme-core.ko && sudo insmod kernel/nvme/nvme.ko reserved_queues=8   # after modprobe nvme_auth
sudo insmod kernel/xmem.ko
nvcc -O2 -arch=native tests/pins.cu -lcuda -o pins && sudo ./pins 64       # MiB of VRAM to test
nvcc -O2 -arch=native -Iinclude tests/nvme_soft.cu -lcuda -o nvme_soft && ./nvme_soft
nvcc -O2 -arch=native -Iinclude tests/cache_soft.cu -lcuda -o cache_soft && ./cache_soft   # args: L1 L2 pages threads reads
nvcc -O3 -arch=native -Iinclude bench/vm.cu -lcuda -o vm      # stress checks (field "wrong" must be 0):
./vm mixw 4096 16384 262144 16384 16 8 60000 20 1000000 7000    # 20% writes, 60 us, 1M IOPS, 7 GB/s
./vm page 4096 16384 262144 16384 16 8 60000 5 1000000 7000     # whole pages through cursor::page
nvcc -O3 -arch=native -Iinclude bench/bfs.cu -lcuda -o bfs && ./bfs 22 16 8192 32768 8 60000 1000000 2 1024 7000
XMEM_PAGE=16384 ./bfs 22 16 512 2048 8 60000 1000000 2         # 4096 warps on 512 L1 slots
```

If the root filesystem is on the SSD, the nvme modules cannot be reloaded: install them, rebuild the initramfs and
boot with `nvme.reserved_queues=N`.

On the SSD (`fill` overwrites the partition; `xmem::device` refuses a mounted one or an array larger than it):

```sh
nvcc -O2 -arch=native -Iinclude bench/ssd.cu -lcuda -o ssd
export XMEM_PART=nvme0n1p3 XMEM_QUEUES=8     # a partition no filesystem uses; reserved_queues >= XMEM_QUEUES
export XMEM_PAGE=4096                        # page bytes, 512 to 65536; benches and tests read it too
sudo -E ./ssd fill 262144 && sudo -E ./ssd check 262144 4096 16384      # 1 GiB
sudo -E ./ssd rand 262144 4096 0 && sudo -E ./ssd rand 262144 4096 16384  # without and with the host tier
```

Without an NVMe SSD, `XMEM_SOFT=1` lets a CPU thread play the controller (`tests/softnvme.h`) on any block device:
the GPU side is unchanged and the pages really reach the disk, but timings are the CPU's, not an SSD's.

```sh
sudo -E env XMEM_SOFT=1 XMEM_PART=loop0p2 ./ssd fill 131072 && sudo -E env XMEM_SOFT=1 XMEM_PART=loop0p2 ./ssd check 131072 4096 16384
```

`bench/ssd.sh` runs the setup checks, the tests and fill / check / rand per page size in one go and prints the
machine's details with them (environment: see the script): `sudo -E bench/ssd.sh | tee ssd.log`.

## Limits

- Pinned VRAM at any time is bounded by BAR1 (256 MiB without Resizable BAR; all of VRAM with it).
- Addresses are mapped for the SSD (`nvidia_p2p_dma_map_pages`, `dma_map_page`), so the IOMMU may stay on; checked on
  the dev VM only without an IOMMU (there they equal the bus addresses).
- A controller reset deletes the GPU's queues; the GPU sees timeouts.
- Pages are 512 B to 64 KiB (`XMEM_PAGE`, not below the drive's block; under 4 KiB slots share 4 KiB pieces, over
  8 KiB each slot has a PRP list in host RAM, read by the SSD). With
  fewer L1 slots than warps that access the cache, warps wait for slots: correct, but far slower.
- The page table is in VRAM, 9 bytes per page of the array (2.25 GiB for 1 TiB of 4 KiB pages).
- The direct path trusts the GPU program, which builds NVMe commands; untrusted programs use the broker in `bam`.
