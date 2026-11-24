# xmem

GPU-initiated extended memory for CUDA: GPU threads read and write an array larger than VRAM whose pages live in
VRAM, pinned host RAM or an NVMe SSD, and submit the SSD's commands themselves.

xmem works on GeForce GPUs, and Linux keeps the SSD and its other partitions.

## How it works

```mermaid
flowchart LR
    T["GPU threads"] -->|hit| L1["L1: VRAM"]
    L1 -->|miss| L2["L2: pinned host RAM"]
    L2 -->|"64 accesses: promote"| L1
    L1 -->|evict| L2
    L2 -->|"miss: NVMe read on a GPU-owned queue"| SSD[("NVMe SSD")]
    SSD -->|"DMA into VRAM"| L1
    L2 -->|"dirty: NVMe write"| SSD
```

- L2 pages are read and written in place over PCIe; after 64 accesses a page moves to L1 and keeps its L2 slot as a
  shadow, so evicting it again costs nothing unless it was written.
- On a miss, a GPU thread writes an NVMe read into its own submission queue and rings the doorbell; the SSD writes the
  page and the completion straight into VRAM, where the GPU polls for it.
- L2 evicts by clock with a second chance and frequency admission; dirty pages are written to the SSD from host RAM,
  or from VRAM when there is no L2.
- Submission queues are in host RAM and completion queues in VRAM, because root complexes route peer writes into GPU
  memory more widely than peer reads of it.
- The CPU sets up memory and queues, then stays off the request path.

Kernel side:

| File | Role |
|---|---|
| `kernel/0001-nvme-pci-reserve-io-queues.patch` | Linux 7.3 `nvme`: `reserved_queues=N` asks the controller for I/O queues Linux never uses; `nvme_pci_peer_queue()` creates a polled queue pair on one of them. |
| `kernel/0002-nvidia-p2p-get-pages-fd.patch` | open-gpu-kernel-modules 595.112.07: `nvidia_p2p_get_pages_fd()` pins VRAM exported as an fd, which works on GeForce where `nvidia_p2p_get_pages_persistent()` returns `-EINVAL`. |
| `kernel/xmem.c` | `/dev/xmem`: pins VRAM and host pages for the SSD, creates queues only in memory the same file pinned, and deletes them when the file closes. |

## Layout

| Path | Contents |
|---|---|
| `include/xmem/` | The header-only library: `cache.cuh` (tiers and device API), `nvme.cuh` (GPU NVMe queues), `host.h` (`xmem::device`: pins, queues and doorbells for a partition), `store.h` (`xmem::store`), `emu.cuh` (an NVMe controller played by the GPU). |
| `kernel/` | The patches and the `xmem` module. |
| `tests/` | Correctness tests; `softnvme.h` is an NVMe controller played by a CPU thread. |
| `bench/` | Benchmarks on a real or emulated SSD. |

## Requirements

- Linux 7.3 source, and open-gpu-kernel-modules 595.112.07 source matching the installed driver.
- CUDA toolkit.
- An NVMe SSD with a partition no filesystem uses, or none (see `XMEM_EMU` and `XMEM_SOFT`).

## Build

`NVSRC` and `LINUX_SRC` are the two source trees above.

```sh
patch -d "$NVSRC" -p1 < kernel/0002-nvidia-p2p-get-pages-fd.patch && make -C "$NVSRC" modules -j
make -C kernel NVSRC="$NVSRC" KSRC="$LINUX_SRC"   # kernel/nvme/*.ko and kernel/xmem.ko
make                                               # tests and benchmarks into build/
```

Load the modules:

```sh
sudo rmmod nvidia_drm nvidia_modeset nvidia_uvm nvidia
sudo insmod "$NVSRC/kernel-open/nvidia.ko" && sudo insmod "$NVSRC/kernel-open/nvidia-uvm.ko"
sudo modprobe nvme_auth
sudo insmod kernel/nvme/nvme-core.ko && sudo insmod kernel/nvme/nvme.ko reserved_queues=8
sudo insmod kernel/xmem.ko
```

If the root filesystem is on the SSD, install the nvme modules, rebuild the initramfs and boot with
`nvme.reserved_queues=N` instead.

With a stock nvidia.ko (data-center GPUs, `make -C kernel STOCK=1`), xmem.ko pins VRAM with
`nvidia_p2p_get_pages_persistent` by CUDA virtual address. That call returns EINVAL for `cuMemCreate` memory unless the
allocation sets `allocFlags.gpuDirectRDMACapable = 1` (H100, driver 595.45.04); `include/xmem/host.h` sets it.
`cudaMalloc` memory pins without it. `tests/pins` does not pass the address yet, so it fails under STOCK=1.

## Usage

```cpp
#include "xmem/store.h"

__global__ void fill(xmem::cache c, uint64_t n)
{
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        xmem::write<uint64_t>(c, i, i);
}

int main()
{
    setenv("CUDA_MODULE_LOADING", "EAGER", 1);  // XMEM_EMU=1: the emulator's kernel never ends, so load ours first
    cudaFree(0);
    const uint64_t pages = 1 << 20;
    xmem::store st(pages);  // the SSD from XMEM_PART or XMEM_EMU=1; L1 and L2 sized from free VRAM and RAM
    cudaStream_t s;
    cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    st.open();
    st.start();
    fill<<<256, 256, 0, s>>>(st.get(), pages * xmem::page_bytes(st.get()) / sizeof(uint64_t));
    xmem::flush(st.get(), s);  // dirty pages to the SSD, then an NVMe Flush
    cudaStreamSynchronize(s);
    const unsigned err = st.error();
    st.stop();
    return err != 0;
}
```

Device API (`cache.cuh`):

| Call | Use |
|---|---|
| `xmem::read<T>(c, i)`, `xmem::write<T>(c, i, v)` | One element. |
| `xmem::access<T>(c, i, v, store)` | Lanes that read and lanes that write, in one call; separate calls copy pages with fewer lanes. |
| `xmem::cursor` | Keeps each lane's page across accesses; `page(i)` returns the whole page for the caller's own loads, `try_page(i)` only if it is in L1. |
| `xmem::flush(c, stream)` | Writes every dirty page, then sends an NVMe Flush. |
| `xmem::error(c)` | The first failed command's status, 0 if none. |

`xmem::store` puts data made before the cache in L2 (`put`, `commit`) and writes it to the SSD only if L2 is too
small; `tests/store.cu` shows the whole sequence. With neither `XMEM_PART` nor `XMEM_EMU` there is no SSD, and every
page must be put before `open()`.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `XMEM_PART` | | Partition that holds the array, e.g. `nvme0n1p3`; overwritten, and refused if mounted. |
| `XMEM_QUEUES` | 8 | GPU queues; at most `reserved_queues`. |
| `XMEM_PAGE` | 4096 | Page bytes, a power of two from 512 to 65536, not below the drive's block. |
| `XMEM_NVME`, `XMEM_QID` | from sysfs | Controller PCI address and first free queue ID, where sysfs lacks them (multipath). |
| `XMEM_EMU` | 0 | `xmem::store`: 1 runs an SSD played by the GPU over host RAM, with `XMEM_EMU_LAT_NS`, `XMEM_EMU_IOPS`, `XMEM_EMU_MBPS`. |
| `XMEM_HOST_RESERVE_GIB` | 4 | `xmem::store`: host RAM left free when sizing L2. |
| `XMEM_VRAM_RESERVE_MIB` | 512 | `xmem::store`: VRAM left free when sizing L1. |
| `XMEM_SOFT` | 0 | `bench/ssd`: 1 lets a CPU thread play the controller on any block device. |

`XMEM_TIMEOUT_NS` (default 10 s) is set at build time.

## Tests and benchmarks

| Command | Checks |
|---|---|
| `sudo build/tests/pins 64` | Bus addresses of pinned VRAM and host pages, and refused requests (needs the modules). |
| `build/tests/nvme_soft` | The GPU queue protocol against a CPU-played controller. |
| `build/tests/cache_soft` | The three tiers, warm start and fault handling against a CPU-played controller. |
| `build/tests/store 65536` | `xmem::store` end to end, on the SSD the environment names (none, `XMEM_EMU` or `XMEM_PART`). |
| `sudo -E build/bench/ssd fill\|check\|rand ...` | Fill, check and random reads on `XMEM_PART`. |
| `build/bench/vm ...`, `build/bench/bfs ...` | Tiers, queues and BFS against a GPU-played SSD with a set latency, IOPS and bandwidth. |
| `sudo -E bench/ssd.sh` | Setup checks, tests and SSD runs per page size, in one log. |

Each program's arguments are in its header comment. A stress check:
`build/bench/vm mixw 4096 16384 262144 16384 16 8 60000 20 1000000 7000` must report 0 in the `wrong` column.

## Errors

- The first failed command's status stays in the cache; check `xmem::error` or `store::error()` after your kernels.
- A read that fails after two retries leaves its page bad: served until it leaves L1, then dropped.
- A write that fails leaves its page dirty, and `xmem::flush` tries it again.
- A command with no completion within `XMEM_TIMEOUT_NS`, or a completion for an unknown command, marks its queue dead:
  later commands on it fail at once, slots the SSD may still access are never reused, and the controller needs a reset.
- After an error, eviction may drop dirty pages unwritten, and a warp that finds no free slot for `XMEM_TIMEOUT_NS`
  gives up: its access changes nothing and `cursor::page` returns `nullptr`.
- An index past the array changes nothing and reports `OUT_OF_RANGE`.

## Limits

- Pinned VRAM is bounded by BAR1: 256 MiB without Resizable BAR.
- Bus addresses go through the DMA API, but only systems without an IOMMU have been tested.
- A controller reset deletes the GPU's queues.
- With fewer L1 slots than warps using the cache, warps wait for slots.
- The page table takes 9 bytes of VRAM per page.
- The GPU program builds NVMe commands itself, so it must be trusted.

Tested on an RTX 4070 SUPER with a WD SN850, including NVMe writes from VRAM.

Known issue (H100 box, 2026-11-24, not fixed): GPU threads that wait in `nvme_take` for completions not yet posted can
hit the 10 s command timeout when many wait at once (`nvme_io` with 8 blocks x 63 threads per drive at 3 drives; one
persistent block with 18 lanes each taking its own queue; once at 1 drive, 16 KiB). The stream-ordered path (take only
after `nvme_wait`) has not shown it. Cause unknown; see xmem-3tier EXP-H2 prereg-h3.md change e and
raw/comp-b-single-sm-20261124.txt.
