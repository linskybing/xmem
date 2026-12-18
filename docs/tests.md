# Tests and benchmarks

The soft-controller tests and the emulator programs need `CUDA_MODULE_LOADING=EAGER` (they check it); `make check-gpu` runs
the GPU tests on the CPU-played controller and on the store without an SSD and with the emulated one.

```sh
sudo build/tests/kernel/pins 64 [BDF]  # bus addresses of pinned VRAM and host pages, and refused requests (needs the modules);
                             # with an NVMe controller's BDF, a claim's pin adopted from its node, uid and EBUSY, and
                             # a pin through a claim node (no queues) by the sudo user without privileges, adopted
sudo build/tests/kernel/claim_node BDF  # claims: create, list, destroy and their refusals; a claim node's drive, budgets,
                             # queue ids and doorbell pages; ids beside Linux's doorbells refused (needs xmem.ko and the
                             # NVMe controller at BDF driven by the patched nvme; no I/O)
build/tests/kernel/claim     # the claim limits xmem.ko checks (kernel/claim.h) and the first queue id clear of Linux's
                             # doorbells (xmem/nvme/doorbell.h) at every stride, no device
build/tests/cache/nvme_soft  # the GPU queue protocol against a CPU-played controller, a command's two halves
                             # (submit, take) around a stream-ordered wait, and reads behind reads nobody takes
build/tests/cache/cache_soft # the three tiers, warm start, striping over three drives, read-ahead, groups of one warp
                             # in the cache together and fault handling, against a CPU-played controller
build/tests/cache/cache_plain # cache_soft with another cache policy plugged in, checked (with_checks: warp protocol)
build/tests/cache/contract   # the cache over a backend written against backend.h alone (waits, read-ahead, flush)
build/tests/store/array      # xmem::array / pin through xmem::store: typed arrays through every tier, unchecked and
                             # checked (checked_array: misuse counted), zero pages, unaligned loads over several
                             # chunks, ordering, unwinding, two policies
build/tests/store/store 65536      # xmem::store end to end, on the SSD the environment names (none, XMEM_EMU or XMEM_PART)
build/tests/store/stream     # xmem::stream<T>: home reservation, views, copy_reader, path_reader over emu_path, and ssd_reader with XMEM_PART + XMEM_STREAM_QUEUES
build/tests/bench/io_verify  # the data check of `ssd io` on the CPU-played controller, 512 B and 4096 B blocks: a clean
                             # run, a byte changed on the drive, reads completed without their data
build/tests/bench/verify     # the page digest and its three references (bench/verify.h), no GPU
build/tests/split/split      # xmem::split policies on synthetic steps (no GPU work)
build/tests/paths/ring_pump  # the ring's pump with host threads as lanes over the path emulator (`make check-tsan`)
build/tests/paths/ring       # the ring when the plugin stops answering: TIMEOUT, then NOT_SENT, no hang
build/tests/paths/paths      # path registry, configuration parsing, emu faults and pacing
build/tests/paths/rdma_core  # path rdma without a NIC: options, uses, connection message, TCP exchange, round loop
build/tests/paths/topology   # routes on fake sysfs trees
build/tests/split/model      # the resource model on synthetic hosts; N readers against a grid; plan_policy
build/tests/paths/conformance # the path contract on every XMEM_PATHS entry, and each path's throughput
build/apps/vsearch/vsearch_host --selftest  # the vector-search application's packing, page list and recall scoring
build/tests/split/split_run  # xmem::split::runner: a GPU kernel and a CPU loop sum one pinned host array exactly,
                             # and the division converges; then two GPU streams and a CPU loop under plan_policy
```

The NVMe queue protocol (`nvme.cuh`) as a TLA+ model, checked with TLC (tla2tools.jar, Java 11 or newer): no deadlock,
its invariants, every command completes without timeouts, and with them every lane ends.

```sh
make check-model TLA2TOOLS=path/to/tla2tools.jar
```

A plugin is compiled into the conformance kit with `make KIT_PLUGINS=its.h host`. `make check-host` also runs
`tools/rules.sh` (layering, configuration and logging rules) and the arbiter host tests (`arbiter/sched/test_wfq`, `test_extent`, `test_serve`, `test_wave_done`, `test_wave_issuer` and their mutants, `tools/wave_mutants.sh`); `make check` adds the compile-fail cases (needs nvcc). On
a CUDA host, `tools/regs.sh A B` compares the registers of every kernel in two trees and `tools/sass.py` their SASS.

Memory and race checks before a merge: `compute-sanitizer --target-processes application-only --tool T` with T =
memcheck (`--leak-check full`), racecheck, initcheck and synccheck on nvme_soft, contract, store and array without an
SSD, and memcheck on a small cache_soft (`cache_soft 64 256 2048 512 8`). Emulator programs cannot run under it (the
sanitizer runs kernels one at a time and the emulator's never ends). Host code: `make check-host` built with
`-fsanitize=address,undefined`.

Path `rdma` against an exporter on another host (`nvidia_peermem` loaded for GPU slots):

```sh
build/tools/rdma_export mlx5_0 1 -1 HOST:PORT BYTES   # on the exporting host
# on the GPU host:
XMEM_PATHS='rdma:dev=mlx5_0,peer=HOST:PORT,page=16384,gpu=BDF,write=1;rdma:dev=mlx5_0,peer=HOST:PORT,page=16384,dest=host,write=1' build/tests/paths/conformance-rdma
```

Benchmarks:

```sh
sudo -E build/bench/ssd fill ...    # also check and rand: fill, check and random reads on XMEM_PART
sudo -E build/bench/ssd io DEPTH SECONDS FIRST LEN [WARM]   # per-read latency on the GPU's queues, cache off, reads only, in [FIRST, FIRST + LEN)
                                                            # XMEM_IO_VERIFY=1|fill|FILE: every read's bytes checked on the GPU (bench/ssd.cu)
build/bench/ssd digest FIRST LEN > FILE                     # the page digests of a range read through Linux, for XMEM_IO_VERIFY=FILE
build/bench/vm ...                  # tiers and queues against a GPU-played SSD with a set latency, IOPS and bandwidth
build/bench/bfs ...                 # BFS against the same GPU-played SSD
build/bench/store ELEMENTS REPS     # store open / load / fetch / zero reads / first writes / destroy, against pinned copies
build/bench/ring LANES READS PAGES LAT_NS MBPS BATCH REPS   # the Level A ring against the path emulator used directly (page size: XMEM_PAGE)
sudo -E bench/ssd.sh                          # setup checks, tests and SSD runs per page size, in one log
sudo -E build/bench/ssd_cpu ...               # CPU-issued P2P reads on one xmem queue into pinned VRAM, checked against O_DIRECT, per-read latency
sudo -E build/bench/ssd_cpu ... host          # the same queue into pinned host RAM, each read then copied to VRAM; bytes copied
                                              # (neither mode flushes GPUDirect RDMA writes; see its header)
```

`XMEM_PART` is one partition or a comma-separated list on different SSDs (a stripe). `bench/ssd.sh` refuses a partition on
the drive that holds `/` unless `XMEM_ROOT_DRIVE=1`: a hung controller there takes the whole system down.

Per-request latency (`ssd io`, `ssd_cpu`, and the other programs that name `bench/latency.h`) is printed as p50 / p99 / p99.9 in
microseconds; `XMEM_LAT_DUMP=FILE` also writes every sample (float32, in completion order) and `XMEM_LAT_SAMPLES` sizes
the store before the run (2^24; a run that needs more prints nan percentiles). The loops are closed (a request goes out when an
earlier one completes), so the tail an open-loop client would see is understated (coordinated omission). `ssd io` times
on the GPU's global timer, whose update step depends on the GPU (the dump shows it).

Validation on hardware, in order:

```sh
# 1. A GPU, no SSD.
build/tests/cache/nvme_soft                                              # NVME QUEUES OK
for p in 4096 8192 16384 65536; do XMEM_PAGE=$p build/tests/cache/cache_soft; done   # CACHE OK
build/bench/vm mixw 4096 16384 262144 16384 16 8 60000 20 1000000 7000   # column 16 (wrong) 0, column 17 (error) 0x0
XMEM_EMU=1 build/tests/store/store 65536                                       # STORE OK
for p in 512 4096 65536; do for e in 0 1; do XMEM_EMU=$e XMEM_PAGE=$p build/tests/store/array; done; done   # ARRAY OK
make check                                                               # compile-fail cases ok
# 2. One SSD.
sudo -E XMEM_PART=PART bench/ssd.sh                                      # wrong words 0, NVMe error 0x0 on every line
# 3. Two SSDs: a stripe, then what the GPU's queues wrote read back through Linux.
sudo -E XMEM_PART=PART_A,PART_B bench/ssd.sh
sudo -E XMEM_PART=PART_A,PART_B build/bench/ssd fill 262144 4096 16384
sudo -E XMEM_PART=PART_A,PART_B XMEM_SOFT=1 build/bench/ssd check 262144 4096 16384   # wrong words 0, NVMe error 0x0
sudo -E XMEM_PART=PART_A,PART_B build/tests/store/store 1048576 65536                       # STORE OK
```

Each program's arguments are in its header comment.
