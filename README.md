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

Requirements and the full build: [build](docs/build.md). `NVSRC` and `LINUX_SRC` are the open-gpu-kernel-modules and
Linux source trees.

```sh
patch -d "$NVSRC" -p1 < kernel/0002-nvidia-p2p-get-pages-fd.patch && make -C "$NVSRC" modules -j
make -C kernel NVSRC="$NVSRC" KSRC="$LINUX_SRC"   # kernel/nvme/*.ko and kernel/xmem.ko
sudo insmod kernel/xmem.ko                         # creates /dev/xmem (load once NVMe + NVIDIA modules are active)
make                                               # tests and benchmarks into build/
```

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

Build an out-of-tree CUDA application against an unpacked or cloned `xmem` tree (`XMEM_DIR`):

```sh
make -C "$XMEM_DIR" cccl
CCCL=$(make -C "$XMEM_DIR" -s print-cccl)
nvcc -O3 -std=c++17 -arch=native -Xcompiler -pthread \
  -I"$CCCL/libcudacxx/include" -I"$CCCL/cub" -I"$CCCL/thrust" \
  -I"$XMEM_DIR/include" app.cu -lcuda -o app
```

For CMake, PyTorch extensions, arbiter clients, and apps such as `vsearch`, see [build](docs/build.md).

## Configuration

xmem reads environment variables (`XMEM_PART`, `XMEM_EMU`, `XMEM_PATHS`, ...): [configuration](docs/configuration.md).

## Tests

```sh
make check-host    # no CUDA, no device
```

Every test and benchmark: [tests](docs/tests.md).

## Layout

- `include/xmem/`: the header-only library
- `kernel/`: the patches and the `xmem` module
- `arbiter/`: node-level P2P issue point ([arbiter/README.md](arbiter/README.md))
- `tools/`: `rdma_export.cpp` (exports host memory to path `rdma` readers), `rules.sh` (repository rules, run by `make check-host`), `regs.sh` and `sass.py` (register and SASS comparison of two trees)
- `tests/`, `bench/`: correctness tests and benchmarks
- `docs/`: design, build, usage, configuration, tests, errors and limits, [porting](docs/porting.md) to other GPUs;
  file-level layout in [layout](docs/layout.md)

Limits: [errors and limits](docs/errors-and-limits.md).
