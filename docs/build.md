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
