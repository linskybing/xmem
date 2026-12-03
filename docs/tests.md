# Tests and benchmarks

```sh
sudo build/tests/pins 64     # bus addresses of pinned VRAM and host pages, and refused requests (needs the modules)
build/tests/nvme_soft        # the GPU queue protocol against a CPU-played controller, and a command's two halves
                             # (submit, take) around a stream-ordered wait
build/tests/cache_soft       # the three tiers, warm start, striping over three drives, read-ahead and fault handling
                             # against a CPU-played controller
build/tests/store 65536      # xmem::store end to end, on the SSD the environment names (none, XMEM_EMU or XMEM_PART)
build/tests/split            # xmem::split policies on synthetic steps (no GPU work)
build/tests/paths            # path registry, configuration parsing, emu faults and pacing
build/tests/rdma_core        # path rdma without a NIC: options, uses, connection message, TCP exchange, round loop
build/tests/topology         # routes on fake sysfs trees
build/tests/model            # the resource model on synthetic hosts
build/tests/conformance      # the path contract on every XMEM_PATHS entry, and each path's throughput
build/tests/split_run        # xmem::split::runner: a GPU kernel and a CPU loop sum one pinned host array exactly,
                             # and the division converges
```

A plugin is compiled into the conformance kit with `make KIT_PLUGINS=its.h host`.

Path `rdma` against an exporter on another host (`nvidia_peermem` loaded for GPU slots):

```sh
build/tools/rdma_export mlx5_0 1 -1 HOST:PORT BYTES   # on the exporting host
# on the GPU host:
XMEM_PATHS='rdma:dev=mlx5_0,peer=HOST:PORT,page=16384,gpu=BDF,write=1;rdma:dev=mlx5_0,peer=HOST:PORT,page=16384,dest=host,write=1' build/tests/conformance-rdma
```

Benchmarks:

```sh
sudo -E build/bench/ssd fill ...    # also check and rand: fill, check and random reads on XMEM_PART
build/bench/vm ...                  # tiers and queues against a GPU-played SSD with a set latency, IOPS and bandwidth
build/bench/bfs ...                 # BFS against the same GPU-played SSD
sudo -E bench/ssd.sh                          # setup checks, tests and SSD runs per page size, in one log
```

`XMEM_PART` is one partition or a comma-separated list on different SSDs (a stripe); `XMEM_QUEUES` times the SSDs
is at most 16.

Validation on hardware, in order; each step must end as shown:

```sh
# 1. A GPU, no SSD.
build/tests/nvme_soft                                   # submit, stream wait, take: 32 commands, 0 wrong / NVME QUEUES OK
for p in 4096 8192 16384 65536; do XMEM_PAGE=$p build/tests/cache_soft; done
                                                        # striped over 3 drives: wrong reads 0, wrong words in the files 0, flushes 1 1 1, NVMe error 0x0
                                                        # read-ahead: wrong words 0, L1 hits (at least 512), SSD reads (at least 1024), NVMe error 0x0
                                                        # read-ahead, 2048 at once: wrong words 0, SSD reads 2048, NVMe error 0x0
                                                        # CACHE OK
build/bench/vm mixw 4096 16384 262144 16384 16 8 60000 20 1000000 7000   # stress: column 16 (wrong) 0, column 17 (error) 0x0
XMEM_EMU=1 build/tests/store 65536 4096                 # STORE OK
# 2. One SSD: fill, check and random reads per page size.
sudo -E XMEM_PART=PART bench/ssd.sh                     # every fill and check line: wrong words 0, NVMe error 0x0; # done
# 3. Two SSDs with reserved queues each: the same on a stripe, then the pages the GPU's queues wrote read back through Linux.
sudo -E XMEM_PART=PART_A,PART_B bench/ssd.sh
sudo -E XMEM_PART=PART_A,PART_B build/bench/ssd fill 262144 4096 16384
sudo -E XMEM_PART=PART_A,PART_B XMEM_SOFT=1 build/bench/ssd check 262144 4096 16384    # wrong words 0, NVMe error 0x0
sudo -E XMEM_PART=PART_A,PART_B build/tests/store 1048576 65536                        # STORE OK, SSD reads above 0
```

Each program's arguments are in its header comment.
