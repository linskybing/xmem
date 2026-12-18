# Layout

```
include/xmem/          the header-only library; the top level is what a program includes
  cache.cuh            tiers and device API: basic_cache<Policy, Backend>
  policy.cuh           the cache's replacement, admission and promotion decisions
  default_cache.cuh    xmem::cache, the clock policy over nvme_backend
  array.cuh            xmem::array<T> and checked_array<T>: typed element access for kernels (an mdspan over the cache)
  store.h              xmem::store
  stream.h             xmem::stream<T>: multi-home allocations (VRAM, pinned host, SSD)
  options.h            the configuration: every variable the library reads, parsed and checked in one place
  error.h              xmem::errc and the error category of std::error_code / std::system_error
  main.h               xmem::guarded: runs a program's body and turns an escaping exception into a message and exit status 1
  core/                shared by every feature, includes none
    backend.h          what the cache needs from a backend: the device operations, statuses, the wait limit
    cuda_compat.h      what device code spells per GPU vendor (CUDA only; docs/porting.md)
    ptx.cuh            the inline PTX (lane and SM ids, the global timer, acquire atomics) and vload
    drives.h           checks of the SSDs a configuration names, the queues on each, and number parsing
    pages.h            the NVMe and GPU page sizes, and the bus address of a byte of pinned VRAM
    process.h          process checks (eager module loading) and freeing in destructors
    unique_fd.h        sole owner of a file descriptor
  nvme/                NVMe SSDs that Linux keeps, driven from the GPU or the host
    nvme.cuh           GPU NVMe queues
    nvme_backend.cuh   GPU-issued NVMe as a backend: striping, queue choice, PRP slot tables
    emu.cuh            an NVMe controller played by the GPU
    host.h             xmem::device: pins, GPU and stream queues, and doorbells for a partition; vram_block
    opcode.h           NVMe I/O opcodes (read, write, flush), for GPU, host and arbiter code
    queue_pair.h       one host-driven NVMe queue pair: entries, doorbells, completion reaping
    cq_mark.h          where a completion queue holds a ring position's completion, and its phase tag
    doorbell.h         NVMe doorbell layout, shared with xmem.ko: the first queue id clear of Linux's doorbells
    ioctl.h            the /dev/xmem interface, shared with xmem.ko
  paths/               path plugins and the cache backend that serves them
    path.h             the contract of a path plugin: moves pages of a source into slots, declares the shared resources it uses
    registry.h         XMEM_PATH, xmem::open_path, XMEM_PATHS parsing
    ring.cuh           xmem::ring_backend and ring_device: Level A cache backend over path plugins via Copy Engine DMA
    ring_pump.h        xmem::ring_pump: host draining thread for Level A rings (slot-pipelined, load-following)
    topology.h         PCIe routes and resource ids from a sysfs root
    emu.h, rdma*.h     plugins: a source in host memory; another host's memory read into GPU or host slots by RDMA
                       (rdma_core.h: the NIC-free part; rdma_verbs.h: libibverbs set-up shared with tools/rdma_export.cpp)
  stream/              split readers over a stream's homes: copy_reader (host RAM), path_reader (any path plugin),
                       ssd_reader (host-issued NVMe P2P on the device's stream queues); plan.h, where open() puts
                       each stream's homes and transfer pages
  split/               dividing a step's work among readers that can all reach the data
    split.h            xmem::split: the division and its policies
    split_run.cuh      runners: runner (a GPU stream and the calling thread) and reader_runner (any split::reader)
    model.h            the resource model: pairs, capacities, neighbours' load, make_plan over all pairs (an LP), plan_policy;
                       lp.h: the small simplex make_plan uses; cache_load.h: counters() deltas as neighbour load
tools/               rdma_export.cpp: exports a region of host memory to rdma readers; rules.sh: the layering,
                     configuration and logging rules (make check-host); regs.sh, sass.py: registers and SASS of two trees
kernel/              the patches and the xmem module; claim.h: a claim's limits (also tests/kernel/claim.cpp)
arbiter/             node-level P2P issue point (arbiter/README.md); folders include their own and lower layers only
  core/              the clock and pacing, polling threads (idle wait, CPU pinning), architecture primitives, CUDA guards; includes no other folder
  sched/             commands and their checks: tenant rings, extents, the fair queue per drive, the issuer interface
  issue/             issuers behind that interface: CPU-issued P2P on one or several drives, emulated, Linux I/O baseline
  check/             data checks: the block pattern, the check at completion time, the content check after a run
  serve/             the server and its tenants: cross-process protocol, hand-over, client adapters, arb_server, arb_tenant
  zerosm/            waves the GPU sizes, issued with zero SMs: done word, relay, wave issuer, stream channel, benches
    multireader/     bench_multireader's parts: one per method, shared context, co-scheduled GEMM
apps/vsearch/        vector search with the vectors on a drive, one read path per arm (FAISS, liburing; `make vsearch`)
  (top)              the program, its host self-test, and what every arm shares: data files, pages, recall, diagnostics
  read/              one reader per arm (VRAM, GPU queues, arbiter, CPU queue, io_uring) and host staging
  pipeline/          the double-buffered pipeline: batch schedule, I/O worker, its CUDA side
  dataset/           dataset preparation: SIFT / DEEP download, packing, FAISS index, exact ground truth (deep_exact.cu)
  experiments/       the experiment suite: workloads, runs, result collection and comparison
tests/               correctness tests, one folder per feature they test; shared: check.h, fake_sysfs.h, and
                     softnvme.h, an NVMe controller played by a CPU thread
  kernel/            the xmem module: claims, claim nodes, pins
  cache/             the GPU NVMe queues and the cache on the soft controller, and the backend contract
  store/             store, array and stream
  paths/             path registry, conformance kit, rdma without a NIC, topology, the Level A ring and its pump
  split/             split policies, runners, the resource model
  bench/             the benchmarks' latency summary and data checks
  tla/               TLA+ models of the NVMe queue and the ring (make check-model)
bench/               benchmarks on a real or emulated SSD
```
