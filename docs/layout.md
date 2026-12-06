# Layout

```
include/xmem/        the header-only library
  cache.cuh          tiers and device API: basic_cache<Policy, Backend>
  backend.h          what the cache needs from a backend: the device operations, statuses, the wait limit
  nvme_backend.cuh   GPU-issued NVMe as a backend: striping, queue choice, PRP slot tables
  default_cache.cuh  xmem::cache, the clock policy over nvme_backend
  nvme.cuh           GPU NVMe queues
  cuda_compat.h      what device code spells per GPU vendor (CUDA only; docs/porting.md)
  ptx.cuh            the inline PTX (lane and SM ids, the global timer, acquire atomics) and vload
  policy.cuh         the cache's replacement, admission and promotion decisions
  options.h          the configuration: every variable the library reads, parsed and checked in one place
  drives.h           checks of the SSDs a configuration names, the queues on each, and number parsing
  doorbell.h         NVMe doorbell layout, shared with xmem.ko: the first queue id clear of Linux's doorbells
  host.h             xmem::device: pins, GPU and stream queues, and doorbells for a partition
  store.h            xmem::store
  stream.h           xmem::stream<T>: multi-home allocations (VRAM, pinned host, SSD) and split readers (copy_reader, path_reader, ssd_reader)
  array.cuh          xmem::array<T> and checked_array<T>: typed element access for kernels (an mdspan over the cache)
  error.h            xmem::errc and the error category of std::error_code / std::system_error
  main.h             xmem::guarded: runs a program's body and turns an escaping exception into a message and exit status 1
  process.h          process checks (eager module loading, GPUDirect write-ordering warning) and freeing in destructors
  ring.cuh           xmem::ring_backend and ring_device: Level A cache backend over path plugins via Copy Engine DMA
  ring_pump.h        xmem::ring_pump: host draining thread for Level A rings (slot-pipelined, load-following)
  emu.cuh            an NVMe controller played by the GPU
  split.h            xmem::split: how a step's work over data several readers can process is divided among them
  split_run.cuh      xmem::split runners: runner (a GPU stream and the calling thread) and reader_runner (any
                     split::reader); they report each step to the policy, with reader times if it reads them
  path.h             the contract of a path plugin: moves pages of a source into slots, declares the shared resources it uses
  registry.h         XMEM_PATH, xmem::open_path, XMEM_PATHS parsing
  paths/             path plugins; emu.h plays a source in host memory, rdma.h reads another host's memory into GPU or host slots by RDMA
  paths/rdma_core.h  the NIC-free part of path rdma: options, uses, connection message, TCP exchange, round loop
  paths/rdma_verbs.h libibverbs set-up shared by path rdma and tools/rdma_export.cpp
  topology.h         PCIe routes and resource ids from a sysfs root
  split/model.h      the resource model: pairs, capacities, neighbours' load, make_plan over all pairs (an LP),
                     plan_policy; split/lp.h: the small simplex make_plan uses; split/cache_load.h:
                     samples xmem::counters() deltas into neighbour load (model::load) for plan_policy
tools/               rdma_export.cpp: exports a region of host memory to rdma readers; rules.sh: the layering,
                     configuration and logging rules (make check-host); regs.sh, sass.py: registers and SASS of two trees
kernel/              the patches and the xmem module; claim.h: a claim's limits (also tests/claim.cpp)
arbiter/             node-level P2P issue point: arbiter/README.md
apps/vsearch/        vector search with the vectors on a drive, one read path per arm (FAISS, liburing; `make vsearch`)
tests/               correctness tests; softnvme.h is an NVMe controller played by a CPU thread
bench/               benchmarks on a real or emulated SSD
```
