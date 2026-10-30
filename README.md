# xmem: GPU-initiated extended memory (VRAM + host RAM + SSD) on consumer GPUs

GPU threads read and write a large array whose pages live in VRAM, host RAM or an NVMe SSD. The SSD keeps its
Linux filesystem; the CPU sets things up and stays off the per-request path.

## Data path

| Access | Path |
|---|---|
| VRAM hit (L1) | GPU memory |
| VRAM miss, RAM hit (L2) | a warp copies the page from pinned host RAM |
| RAM miss | the GPU writes an NVMe read into its own queue (in host RAM) and rings the doorbell; the SSD DMAs into the VRAM page through its BAR1 bus address |
| VRAM eviction | the page goes to RAM (exclusive victim tier); dirty RAM pages are written to the SSD from RAM |

Writes leave from host RAM because a peer read of VRAM through BAR1 may not be routed by consumer root complexes,
while peer writes into BAR1 are the common case. CPU role: reserve queues, map memory, create queues, prefetch into
RAM when useful, revoke, handle errors.

## Why this works on GeForce

`nvidia_p2p_get_pages_persistent` finds memory by GPU virtual address through a third-party P2P object in the
owning client; the CUDA user-space driver creates none on GeForce, so the call fails with -EINVAL.
`0002-nvidia-p2p-get-pages-fd.patch` adds `nvidia_p2p_get_pages_fd`: it takes the fd from
`cuMemExportToShareableHandle` (or a Vulkan OPAQUE_FD export), imports the memory into the GPU's internal RM client
and maps it through the BAR1 P2P object RM already keeps per GPU. `xmem.ko` pins that way and returns the bus
addresses, so a peer device can write into VRAM (`tests/vram_pin.cu`).
Linux keeps the SSD: `0001-nvme-pci-reserve-io-queues.patch` asks the controller for `reserved_queues` extra I/O
queues that Linux never creates; the GPU gets those queue IDs.

## Layout

| Dir | Contents |
|---|---|
| `kernel/` | `xmem.c` (pin exported VRAM, return BAR1 bus addresses), `0001-nvme-pci-reserve-io-queues.patch` (Linux 7.3), `0002-nvidia-p2p-get-pages-fd.patch` (open-gpu-kernel-modules 595.112.07), `Makefile` |
| `tests/` | `vram_pin.cu` (writes at the bus addresses reach CUDA, and back; bad fds and ranges refused) |

## Build and run

```sh
# NVSRC = open-gpu-kernel-modules 595.112.07, same version as the installed driver
patch -d $NVSRC -p1 < kernel/0002-nvidia-p2p-get-pages-fd.patch && make -C $NVSRC modules -j
sudo rmmod nvidia_drm nvidia_modeset nvidia_uvm nvidia
sudo insmod $NVSRC/kernel-open/nvidia.ko && sudo insmod $NVSRC/kernel-open/nvidia-uvm.ko
make -C kernel NVSRC=$NVSRC                       # xmem.ko
make -C kernel nvme KSRC=/path/to/linux-7.3       # patched nvme modules; load nvme with reserved_queues=N
nvcc -O2 -arch=native tests/vram_pin.cu -lcuda -o vram_pin
sudo insmod kernel/xmem.ko && sudo ./vram_pin 64  # MiB of VRAM to test
```

## Limits

- Pinned VRAM at any time is bounded by BAR1 (256 MiB without Resizable BAR; all of VRAM with it).
- Bus address = physical address only with the IOMMU off or in passthrough; otherwise the pages must be mapped for
  the SSD with `nvidia_p2p_dma_map_pages`, not done yet.
- The direct path trusts the GPU program, which builds NVMe commands; untrusted programs use the broker in `bam`.
