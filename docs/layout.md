# Layout

```
include/xmem/        the header-only library
  cache.cuh          tiers and device API
  nvme.cuh           GPU NVMe queues
  cuda_compat.h      what device code spells per GPU vendor (CUDA only; docs/porting.md)
  ptx.cuh            the inline PTX: lane and SM ids, the global timer, an acquire add
  policy.cuh         the cache's replacement, admission and promotion decisions
  drives.h           XMEM_PART and XMEM_QUEUES: the SSDs named and the queues on each
  host.h             xmem::device: pins, queues and doorbells for a partition
  store.h            xmem::store
  emu.cuh            an NVMe controller played by the GPU
  split.h            xmem::split: how work over data that a GPU and CPU threads both read in place is divided at each step
  split_run.cuh      xmem::split::runner: runs such work; the caller gives the GPU and CPU halves of each sync point,
                     the runner times them and tunes the division
  path.h             the contract of a path plugin: moves pages of a source into slots, declares the shared resources it uses
  registry.h         XMEM_PATH, xmem::open_path, XMEM_PATHS parsing
  paths/             path plugins; emu.h plays a source in host memory, rdma.h reads another host's memory into GPU or host slots by RDMA
  topology.h         PCIe routes and resource ids from a sysfs root
  split/model.h      the resource model: pairs, capacities, make_plan, the resources that bind
tools/               rdma_export.cpp: exports a region of host memory to rdma readers
kernel/              the patches and the xmem module
tests/               correctness tests; softnvme.h is an NVMe controller played by a CPU thread
bench/               benchmarks on a real or emulated SSD
```
