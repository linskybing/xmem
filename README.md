# xmem

GPU-initiated extended memory for CUDA: GPU threads read and write arrays larger than VRAM whose pages live in VRAM,
pinned host RAM or an NVMe SSD, and send the SSD's commands themselves. Works on GeForce GPUs; Linux keeps the SSD and
its other partitions.

- Three tiers: VRAM (L1), pinned host RAM (L2), NVMe SSD; hot pages move up, cold pages are evicted down.
- GPU-owned NVMe queues: the SSD DMAs pages straight into VRAM, no CPU on the request path.
- Node-level issue point (`arbiter/`): tenants share a drive through one P2P issue point; data still moves SSD <-> VRAM.
- Path plugins (emulated source, RDMA) behind one contract with a conformance kit; `xmem::split` divides work among readers.

Design and kernel side: [design](docs/design.md).

## Build

Requirements, module loading and out-of-tree builds: [build](docs/build.md).

```sh
patch -d "$NVSRC" -p1 < kernel/0002-nvidia-p2p-get-pages-fd.patch && make -C "$NVSRC" modules -j
make -C kernel NVSRC="$NVSRC" KSRC="$LINUX_SRC"   # kernel/nvme/*.ko and kernel/xmem.ko
sudo insmod kernel/xmem.ko                         # /dev/xmem, after the NVMe and NVIDIA modules
make                                               # tests and benchmarks into build/
```

## Example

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

[Usage](docs/usage.md), [configuration](docs/configuration.md) (`XMEM_PART`, `XMEM_EMU`, ...),
[errors and limits](docs/errors-and-limits.md).

## Tests

```sh
make check-host    # no CUDA, no device
```

All tests and benchmarks: [tests](docs/tests.md).

## Layout

- `include/xmem/`: the header-only library
- `kernel/`: the patches and the `xmem` module
- `arbiter/`: node-level P2P issue point ([arbiter/README.md](arbiter/README.md))
- `apps/`: applications on xmem ([vsearch](apps/vsearch/README.md), vector search)
- `tests/`, `bench/`: correctness tests and benchmarks
- `tools/`: repository rules, mutant tests, register and SASS comparison, RDMA export
- `docs/`: design, build, usage, configuration, tests, [porting](docs/porting.md); files: [layout](docs/layout.md)
