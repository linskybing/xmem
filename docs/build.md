# Requirements and build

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
sudo insmod kernel/nvme/nvme-core.ko && sudo insmod kernel/nvme/nvme.ko reserved_queues=8
sudo insmod kernel/xmem.ko
```

If the root filesystem is on the SSD, install the nvme modules, rebuild the initramfs and boot with
`nvme.reserved_queues=N` instead.
