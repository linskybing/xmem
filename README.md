# xmem

GPU-initiated extended memory for CUDA: GPU threads read and write an array larger than VRAM whose pages live in
VRAM, pinned host RAM or an NVMe SSD, and submit the SSD's commands themselves.

xmem works on GeForce GPUs, and Linux keeps the SSD and its other partitions.

## About

xmem is a header-only CUDA library with a small Linux kernel side:

- Three tiers: L1 in VRAM, L2 in pinned host RAM, and an NVMe SSD; hot pages move up, cold pages are evicted down.
- GPU threads submit NVMe commands on queues the GPU owns; the SSD DMAs pages straight into VRAM, and the CPU stays off
  the request path.
- GeForce support: patches to Linux `nvme` and open-gpu-kernel-modules pin VRAM and reserve I/O queues the kernel
  never uses.
- Path plugins add other sources (an emulated source, RDMA) behind one contract, with a conformance kit.
- `xmem::split` divides a step's work among readers (GPU streams, CPU threads, paths), tuning the division from measured
  times; `split/model.h` plans it over all readers from PCIe routes, resource capacities and the neighbours' load.

See [design](docs/design.md) for the diagram and the kernel side.

## Getting Started

Requirements: Linux 7.3 source, open-gpu-kernel-modules 595.112.07 source matching the installed driver, the CUDA
toolkit, and an NVMe SSD with a partition no filesystem uses (or none: see `XMEM_EMU` and `XMEM_SOFT`).
`NVSRC` and `LINUX_SRC` are the two source trees.

```sh
patch -d "$NVSRC" -p1 < kernel/0002-nvidia-p2p-get-pages-fd.patch && make -C "$NVSRC" modules -j
make -C kernel NVSRC="$NVSRC" KSRC="$LINUX_SRC"   # kernel/nvme/*.ko and kernel/xmem.ko
make                                               # tests and benchmarks into build/
```

Load the modules, build the RDMA path, or boot with the reserved queues when the root filesystem is on the SSD:
[build](docs/build.md).

Quick start:

```cpp
#include <vector>

#include "xmem/store.h"

__global__ void scale(xmem::array<const float> in, xmem::array<float> out)
{
    for (uint64_t i = blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x; i < in.size(); i += static_cast<uint64_t>(gridDim.x) * blockDim.x)
        out[i] = 2 * in[i];
}

int main()
{
    const uint64_t n = uint64_t{1} << 28;
    std::vector<float> host(n, 1.0f);
    xmem::store st;  // an SSD from XMEM_PART or XMEM_EMU=1, else none: host RAM then holds what VRAM does not
    auto in = st.allocate<float>(n), out = st.allocate<float>(n);
    st.open();
    const auto s = st.stream();
    xmem::copy(host, in, s);
    scale<<<1024, 256, 0, s.get()>>>(in.view(), out.view());
    xmem::copy(out, host, s);
    if (const std::error_code e = st.status())  // an I/O error, or a checked access outside its array
        throw std::system_error(e);
}
```

Arrays, pins, the cache's own calls and error handling are in [usage](docs/usage.md) and
[errors and limits](docs/errors-and-limits.md).

## Configuration

xmem reads environment variables; the main ones:

- `XMEM_PART`: partition that holds the array, e.g. `nvme0n1p3`; overwritten, and refused if mounted. Several on
  different SSDs, comma-separated, stripe the array.
- `XMEM_EMU=1`: an SSD played by the GPU over host RAM, for trying xmem without a spare partition (with
  `CUDA_MODULE_LOADING=EAGER`: its kernel never ends, so kernels must be loaded before it starts).
- `XMEM_QUEUES`, `XMEM_PAGE`: GPU queues per SSD (default 8) and page bytes (default 4096).
- `XMEM_PATHS`: path instances, `name:key=value,...;name:...`.

All variables, with defaults: [configuration](docs/configuration.md).

## Tests

```sh
export CUDA_MODULE_LOADING=EAGER  # the GPU programs refuse lazy loading
make check-host          # path registry and conformance kit; no CUDA, no device
build/tests/nvme_soft    # the GPU queue protocol against a CPU-played controller
build/tests/cache_soft   # the three tiers against a CPU-played controller
build/tests/store 65536  # xmem::store end to end, on the SSD the environment names
```

Every test and benchmark: [tests](docs/tests.md).

## Layout

- `include/xmem/`: the header-only library
- `kernel/`: the patches and the `xmem` module
- `tools/`: `rdma_export.cpp`
- `tests/`, `bench/`: correctness tests and benchmarks
- `docs/`: design, build, usage, configuration, tests, errors and limits, [porting](docs/porting.md) to other GPUs;
  file-level layout in [layout](docs/layout.md)

Tested on an RTX 4070 SUPER with a WD SN850, including NVMe writes from VRAM. Limits:
[errors and limits](docs/errors-and-limits.md).
