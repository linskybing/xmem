# Requirements and build

## Requirements

- Linux 7.3 source, and the open-gpu-kernel-modules source of the installed driver's version (the kernel module must match
  the user-space driver). `0002-nvidia-p2p-get-pages-fd.patch` is made against 595.112.07; tested with 615.71.09.
- CUDA toolkit.
- An NVMe SSD with a partition no filesystem uses, or none (see `XMEM_EMU` and `XMEM_SOFT`).

## Build

`NVSRC` and `LINUX_SRC` are the two source trees above.

```sh
patch -d "$NVSRC" -p1 < kernel/0002-nvidia-p2p-get-pages-fd.patch && make -C "$NVSRC" modules -j
make -C kernel NVSRC="$NVSRC" KSRC="$LINUX_SRC"   # kernel/nvme/*.ko and kernel/xmem.ko
make                                               # tests and benchmarks into build/
make check-host                                    # path registry and conformance kit; no CUDA, no device
make rdma                                          # Linux, rdma-core + CUDA: path rdma, tools/rdma_export, its kit
```

Optional kernel flags (e.g. data-center GPUs with stock `nvidia.ko` and side-by-side NVMe driver):

- `STOCK=1`: pin GPU pages via `nvidia_p2p_get_pages_persistent` on stock `nvidia.ko` (no `0002-nvidia-p2p-get-pages-fd.patch` needed). The call refuses `cuMemCreate` memory (EINVAL) unless it was
  allocated with `allocFlags.gpuDirectRDMACapable`; `host.h` sets it where the GPU reports support.
- `ALT=1`: build the reserved-queue driver as `xmem_nvme.ko` beside the stock `nvme.ko` so only selected drives bind to it (patches provided for Linux 7.3 and 6.19-rc1; for 6.19-rc1 pass `PATCH=0001-nvme-pci-reserve-io-queues-6.19-rc1.patch`, the default is the 7.3 one).

Load the modules:

```sh
sudo rmmod nvidia_drm nvidia_modeset nvidia_uvm nvidia
sudo insmod "$NVSRC/kernel-open/nvidia.ko" && sudo insmod "$NVSRC/kernel-open/nvidia-uvm.ko"
sudo modprobe nvme_auth
sudo insmod kernel/nvme/nvme-core.ko && sudo insmod kernel/nvme/nvme.ko reserved_queues=N  # N: configuration.md, XMEM_QUEUES
sudo insmod kernel/xmem.ko
```

If the root filesystem is on the SSD, install the nvme modules, rebuild the initramfs and boot with
`nvme.reserved_queues=N` instead (with `iommu=pt` when an IOMMU is enabled). `N` must cover Linux's queues rounded
up to the next 16-queue doorbell block (`doorbell.h`) plus the requested `XMEM_QUEUES` and `XMEM_STREAM_QUEUES` (e.g.,
16 Linux queues place the first safe GPU queue at ID 32, requiring `reserved_queues=32` when using queues `32..47`).

## Creating and compiling an application

With the patched modules loaded (or `XMEM_EMU=1` / host-only paths), `xmem` is header-only (`include/xmem/`). Point
out-of-tree builds at an unpacked or cloned `xmem` tree rather than editing shared copies directly.

### 1. Check the kernel and device side

```sh
ls -l /dev/xmem                                # root-only (or /dev/xmem-<uid> for claim tenants)
cat /sys/module/nvme/parameters/reserved_queues   # > 0 (xmem_nvme with ALT=1)
sudo build/tests/kernel/pins 64                       # pinned VRAM and host pages; needs the modules
```

### 2. Fetch or point to CCCL

`nvcc` builds need CCCL (`libcudacxx`, `cub`, `thrust`; tested with `3.5.0`). Fetch it once inside the `xmem` tree or
reuse an existing checkout:

```sh
make -C "$XMEM_DIR" cccl                       # downloads pinned CCCL into $XMEM_DIR/build/_deps/cccl-3.5.0
CCCL=$(make -C "$XMEM_DIR" -s print-cccl)      # or set CCCL=/path/to/cccl-3.5.0 (relative paths from XMEM_DIR resolved if rooted)
```

If `CCCL` is relative inside `xmem`, resolve it to an absolute path (for example `CCCL=$XMEM_DIR/build/_deps/cccl-3.5.0`)
before building out of tree.

### 3. Build an out-of-tree application

Core CUDA application (`xmem::store`, `xmem::array`, `xmem::stream`):

```sh
nvcc -O3 -std=c++17 -arch=native -Xcompiler -pthread \
  -I"$CCCL/libcudacxx/include" -I"$CCCL/cub" -I"$CCCL/thrust" \
  -I"$XMEM_DIR/include" app.cu -lcuda -o app
```

Host-only application or plugin test (`xmem::split`, `xmem::paths`, host arbiter without CUDA):

```sh
c++ -O2 -std=c++17 -Wall -Wextra -pthread \
  -I"$XMEM_DIR/include" -I"$XMEM_DIR/arbiter" app.cpp -o app
```

Arbiter or mediated P2P client (`arbiter/serve/tenant.h`, `arbiter/serve/client.h`, `arbiter/serve/stream_client.h`): add `-I"$XMEM_DIR/arbiter"`
(and `-lcublas` if linking `bench_multireader`-style GEMM helpers). Unprivileged tenants connect to `ARB_SOCK` using a
per-tenant claim node `XMEM_DEV=/dev/xmem-<uid>`, and should set `CUDA_DEVICE_MAX_CONNECTIONS=32` when running more than
8 concurrent CUDA streams.

Minimal out-of-tree `Makefile`:

```make
XMEM_DIR ?= /path/to/xmem
CCCL     ?= $(XMEM_DIR)/build/_deps/cccl-3.5.0
CCCL_INC := -I$(CCCL)/libcudacxx/include -I$(CCCL)/cub -I$(CCCL)/thrust

app: app.cu
	nvcc -O3 -std=c++17 -arch=native -Xcompiler -pthread $(CCCL_INC) -I$(XMEM_DIR)/include $< -lcuda -o $@
```

Minimal out-of-tree `CMakeLists.txt` (`cmake -S . -B build -DXMEM_DIR=/path/to/xmem`):

```cmake
cmake_minimum_required(VERSION 3.24)
project(my_xmem_app LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

set(XMEM_DIR "/path/to/xmem" CACHE PATH "Path to xmem tree")
set(CCCL_DIR "${XMEM_DIR}/build/_deps/cccl-3.5.0" CACHE PATH "Path to CCCL checkout")

find_package(CUDAToolkit REQUIRED)
add_executable(app app.cu)
target_include_directories(app PRIVATE
  "${XMEM_DIR}/include"
  "${CCCL_DIR}/libcudacxx/include"
  "${CCCL_DIR}/cub"
  "${CCCL_DIR}/thrust")
target_link_libraries(app PRIVATE CUDA::cuda_driver)
```

PyTorch / C++ extension integration (`torch.utils.cpp_extension.load`): pass `XMEM_DIR/include` and the three CCCL
include subdirectories in `extra_include_paths`, `-std=c++17` in `extra_cflags` / `extra_cuda_cflags`, and `-lcuda` in
`extra_ldflags`.

### 4. Apps with external C++/CUDA libraries (e.g., `apps/vsearch`: GPU FAISS + `liburing`)

The optional `vsearch` target links GPU FAISS C++ (`-lfaiss`), `liburing` (`-luring`), `cuBLAS`, and the CUDA driver API.
Install `liburing` development headers from your distro package manager (or build `liburing` from source and pass
`URING_DIR`), and build GPU FAISS C++ with CMake when system packages omit CUDA support:

```sh
# Debian/Ubuntu example for liburing + BLAS:
sudo apt-get install -y liburing-dev libopenblas-dev liblapack-dev

# Build GPU FAISS v1.16.1 (shared library for target SM architecture, e.g. 89 for Ada):
cmake -S faiss-1.16.1 -B build-faiss \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DBUILD_TESTING=OFF \
  -DFAISS_ENABLE_GPU=ON -DFAISS_ENABLE_CUVS=OFF -DFAISS_ENABLE_PYTHON=OFF \
  -DFAISS_ENABLE_EXTRAS=OFF -DFAISS_OPT_LEVEL=generic -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DBLA_VENDOR=OpenBLAS -DCMAKE_INSTALL_PREFIX=/path/to/faiss \
  -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON
cmake --build build-faiss -j"$(nproc)"
cmake --install build-faiss
```

Then build `vsearch` via `make` (omit `URING_DIR` if `liburing-dev` is on standard compiler paths):

```sh
make -C "$XMEM_DIR" vsearch \
  FAISS_DIR=/path/to/faiss \
  URING_DIR=/path/to/liburing \
  CCCL=/path/to/cccl-3.5.0
```

Or compile a standalone custom application with those same libraries:

```sh
nvcc -O3 -std=c++17 -arch=native -Xcompiler -pthread \
  -I"$CCCL/libcudacxx/include" -I"$CCCL/cub" -I"$CCCL/thrust" \
  -I"$XMEM_DIR/include" -I"$XMEM_DIR/arbiter" \
  -I/path/to/faiss/include -I/path/to/liburing/include \
  my_vsearch.cu \
  -L/path/to/faiss/lib -Xlinker -rpath=/path/to/faiss/lib \
  -L/path/to/liburing/lib -Xlinker -rpath=/path/to/liburing/lib \
  -lfaiss -luring -lcublas -lcuda -o my_vsearch
```

### 5. Run, test, and validate

- Pass kernel partition or namespace names in `XMEM_PART` (e.g. `XMEM_PART=nvme0n1p3` or `nvme0n1p3,nvme1n1p4`, not
  `/dev/...` paths). Partitions are opened `O_EXCL` (must not be mounted) and commands are bounds-checked against the
  partition's `xmem::lba_extent`. Because there is no partition allocator, coordinate byte ranges when sharing a raw
  partition.
- Without an SSD, `XMEM_EMU=1 CUDA_MODULE_LOADING=EAGER ./app` runs the same program on an emulated one. `CUDA_MODULE_LOADING=EAGER`
  is also required for soft-controller tests and `bench_multireader`.
- On GPUs without GPUDirect RDMA write ordering (`cudaDevAttrGPUDirectRDMAWritesOrdering == None`, such as GeForce),
  prefer host-mediated P2P paths (`arbiter/`, `xmem::ssd_reader`) that flush peer writes with
  `cudaDeviceFlushGPUDirectRDMAWrites` after completions, and avoid unbatched per-lane GPU doorbell issuing (`XMEM_IO_BELL=gpu`
  in `bench/ssd io`) on consumer drives.
- Check `st.status()` after kernels for I/O errors or checked-array misuses. Before trusting a new application or host
  setup, run `make check-host`, `make check-gpu-arbiter`, and the hardware validation in [tests](tests.md) (`bench/ssd`,
  `build/tests/store/store`, `build/tests/store/stream`).

The code is in [usage](usage.md); the variables are in [configuration](configuration.md).
