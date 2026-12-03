# Tests and benchmarks

```sh
sudo build/tests/pins 64     # bus addresses of pinned VRAM and host pages, and refused requests (needs the modules)
build/tests/nvme_soft        # the GPU queue protocol against a CPU-played controller, and a command's two halves
                             # (submit, take) around a stream-ordered wait
build/tests/cache_soft       # the three tiers, warm start, striping over two drives, read-ahead and fault handling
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

Each program's arguments are in its header comment. A stress check:
`build/bench/vm mixw 4096 16384 262144 16384 16 8 60000 20 1000000 7000` must report 0 in the `wrong` column.
