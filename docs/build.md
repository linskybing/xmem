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
`nvme.reserved_queues=N` instead.

## Use in an application

With the patched modules loaded (above), an application only needs the headers.

1. Check the kernel side:

   ```sh
   ls -l /dev/xmem                                # root-only
   cat /sys/module/nvme/parameters/reserved_queues   # > 0 (xmem_nvme with ALT=1)
   sudo build/tests/pins 64                       # pinned VRAM and host pages; needs the modules
   ```

2. Build. The library is `include/xmem/`; CCCL comes from `make build/tests/store` (`build/_deps/`) or `CCCL=DIR`.

   ```sh
   CCCL=build/_deps/cccl-3.5.0
   nvcc -O3 -arch=native -I$CCCL/libcudacxx/include -I$CCCL/cub -I$CCCL/thrust -I/path/to/xmem/include app.cu -lcuda -o app
   ```

3. Run on a partition no filesystem uses (it is overwritten), as root: `/dev/xmem` is root-only.

   ```sh
   sudo -E XMEM_PART=nvme0n1p3 ./app
   ```

   Without an SSD, `XMEM_EMU=1 CUDA_MODULE_LOADING=EAGER ./app` runs the same program on an emulated one.

4. Test. `st.status()` after the work reports I/O errors and checked accesses outside an array. Before trusting the
   application, run the hardware validation in [tests](tests.md) (`XMEM_PART=PART bench/ssd.sh`, `build/tests/store`);
   the application's own check is its output compared with the same computation on host memory.

The code is in [usage](usage.md); the variables are in [configuration](configuration.md).
