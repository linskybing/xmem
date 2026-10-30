# xmem: GPU-initiated extended memory (VRAM + host RAM + SSD) on consumer GPUs

GPU threads read and write a large array whose pages live in VRAM, host RAM or an NVMe SSD. The SSD keeps its
Linux filesystem; the CPU sets things up and stays off the per-request path.

## Data path

| Access | Path |
|---|---|
| VRAM hit (L1) | GPU memory |
| VRAM miss, RAM hit (L2) | a warp copies the page from pinned host RAM |
| RAM miss | a GPU thread writes an NVMe read into its own queue and rings the doorbell; the SSD DMAs into the VRAM page through its BAR1 bus address and posts the completion into VRAM, where the GPU polls it |
| VRAM eviction | the page goes to RAM (exclusive victim tier); dirty RAM pages are written to the SSD from RAM |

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
| `include/xmem/` | `nvme.cuh` (GPU threads submit NVMe commands and wait for them), `cache.cuh` (L1/L2/SSD pages behind `xmem::read` / `xmem::write`, `xmem::flush`), `host.h` (`xmem::device`: pins, queues and doorbells for a partition) |
| `bench/` | `ssd.cu` (fill / check / random reads on a real SSD) |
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
```

If the root filesystem is on the SSD, the nvme modules cannot be reloaded: install them, rebuild the initramfs and
boot with `nvme.reserved_queues=N`.

On the SSD (`fill` overwrites the partition; `xmem::device` refuses a mounted one or an array larger than it):

```sh
nvcc -O2 -arch=native -Iinclude bench/ssd.cu -lcuda -o ssd
export XMEM_PART=nvme0n1p3 XMEM_QUEUES=8     # a partition no filesystem uses; reserved_queues >= XMEM_QUEUES
sudo -E ./ssd fill 262144 && sudo -E ./ssd check 262144 4096 16384      # 1 GiB
sudo -E ./ssd rand 262144 4096 0 && sudo -E ./ssd rand 262144 4096 16384  # without and with the host tier
```

## Limits

- Pinned VRAM at any time is bounded by BAR1 (256 MiB without Resizable BAR; all of VRAM with it).
- Bus address = physical address only with the IOMMU off or in passthrough (`iommu=pt`); otherwise the pages must be
  mapped for the SSD (`nvidia_p2p_dma_map_pages`, `dma_map_page`), not done yet.
- A controller reset deletes the GPU's queues; the GPU sees timeouts.
- Pages are 4 KiB (one PRP entry); L1 needs more slots than resident warps that access the cache.
- The direct path trusts the GPU program, which builds NVMe commands; untrusted programs use the broker in `bam`.
