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

`nvidia_p2p_get_pages` fails on GeForce: RM finds no third-party P2P object for CUDA allocations there (the CUDA
user-space driver creates none). Vulkan exposes VRAM through BAR1 ("device local + host visible"), CUDA imports that
memory, and `xmem.ko` reports its bus addresses, so a peer device can write into VRAM (`tests/vram_bar.cu`).
Linux keeps the SSD: `0001-nvme-pci-reserve-io-queues.patch` asks the controller for `reserved_queues` extra I/O
queues that Linux never creates; the GPU gets those queue IDs.

## Layout

| Dir | Contents |
|---|---|
| `kernel/` | `xmem.c` (bus addresses of BAR1-mapped VRAM), `0001-nvme-pci-reserve-io-queues.patch` (Linux 7.3), `Makefile` |
| `tests/` | `vram_bar.cu` (writes at the bus addresses reach CUDA, and back) |

## Build and run

```sh
make -C kernel                                    # xmem.ko
make -C kernel nvme KSRC=/path/to/linux-7.3       # patched nvme modules; load nvme with reserved_queues=N
nvcc -O2 -arch=native tests/vram_bar.cu -lvulkan -o vram_bar
sudo insmod kernel/xmem.ko && sudo ./vram_bar 64  # MiB of VRAM to test
```

## Limits

- VRAM reachable by peers = the device-local host-visible heap (BAR1); Resizable BAR makes it all of VRAM.
- Bus address = physical address only with the IOMMU off or in passthrough; otherwise the range must be mapped for
  the SSD (`dma_map_resource`), not done yet.
- The direct path trusts the GPU program, which builds NVMe commands; untrusted programs use the broker in `bam`.
