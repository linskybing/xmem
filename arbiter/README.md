# arbiter: a node-level P2P issue point beside xmem

Tenants' NVMe commands for shared drives go through one issue point per node instead of each tenant ringing the drive
from its own kernels. Data still moves SSD <-> VRAM by P2P: a command carries VRAM bus addresses, and the arbiter never
touches the data. The xmem library (`include/xmem`) stays tenant-agnostic; this directory depends on it, not the reverse.

| File | What it is |
|---|---|
| `wfq.h` | Per-drive weighted fair queuing in device time (start-time fair queuing; cost = c0 + slope x bytes per class, a class being an op and a size bucket), a cap on commands in flight on the drive (`depth`), optional online calibration (EWMA of observed / predicted time per class, valid while the cap keeps the drive from queueing behind its channels), an in-flight budget in device time (`inflight_budget_us`), a FIFO baseline, and three switches for ablation: byte accounting, no lending (window cap), static partition (of the count slots and of the budget). |
| `config.h` | The configuration file format and parser (settings and cost classes; parameters are inputs, not code). |
| `placeholder.conf` | A configuration with placeholder values, not fitted on any drive. |
| `issuer.h` | The issuer interface (`submit` / `reap`), the slack rule that picks one, the loop step between arbiter and issuer, and `serve()`, the loop from tenant rings through the arbiter to the issuer and back (at most N requests read and N queued per tenant per poll; a full completion ring loses the completion, counted, and never stalls the loop). |
| `cli.h` | What the programs share: checked numbers from the environment and arguments, CPU pinning (default: the last CPUs the process may use). |
| `sim.h` | A trace-driven simulated drive (channels, a FIFO behind them, service time from its own cost classes; greedy, closed-loop QD-n and on / off tenants). |
| `ring.h` | Per-tenant request / completion rings (single producer, single consumer) for shared memory; requests name a registered extent and an offset, never a bus address. |
| `extent.h` | Tenants' registered VRAM extents (bus address per 64 KiB GPU page) and drive extents; every request is checked (owner, range, alignment, LBA range, size) before it becomes a command; PRP pieces from (extent, offset). |
| `cpu_issuer.h` | The CPU-issued P2P issuer on xmem's queues (SQ / CQ in pinned host RAM on reserved queue ids, BAR0 doorbells, a PRP-list page per slot). Extents are pinned under the issuer's own `/dev/xmem` file (`pin`, or `adopt` for a tenant's pin), so closing it, also on a crash, deletes the queues before any pin goes. A completion for no command in flight stops it (the controller is not trusted any more). |
| `bench_arbiter.cu` | One process: the issuer, the arbiter and tenants as threads (greedy, QD-n, idle); prints per-tenant IOPS, GB/s, p50 / p99, charged share, and per class dispatch -> completion. |
| `xproc.h`, `arb_server.cu`, `arb_tenant.cu` | Cross-process: the server owns the drive's issuer and the arbiter; each tenant process (an MPS client or not) allocates a VMM extent, pins it through its own `/dev/xmem` file, and passes the VRAM export fd and that xmem fd over a unix socket (0600, or open to all users when tenants name their uid, checked with SO_PEERCRED). The server moves the pin into the issuer's file (`XMEM_ADOPT`), which also returns the bus addresses: a tenant never names one. Requests and completions go through a shared-memory ring named per server. A tenant whose socket closes is dropped (queued requests discarded, in-flight ones complete into memory the server still maps and keeps pinned). |
| `test_extent.cpp` | Tests of the rings, the extent checks and the arbiter <-> issuer loop with a fake issuer. |
| `test_zerosm_ring.cpp` | Multi-reader host concurrency (tagged completion verification) and 3:1 WFQ fairness test for cache-line isolated `Ring` + `Extents` + `serve()`. |
| `cuda_raii.h` | Shared CUDA driver/runtime RAII guards, `FdGuard`, `MappedAtomicU64`, `lba_magic`, and bounded stream drain helpers used across the arbiter channel and benchmark tools. |
| `zerosm_channel.h` | Multi-reader CUDA stream I/O channel using Copy-Engine batch transfers and front-end `WriteValue64`/`WaitValue64` without SM kernels (`ZeroSmChannel` is the zero-SM control plane decoupled from the data path so multi-drive `CpuP2P` kernel-bypass Storage-to-VRAM P2P DMA can saturate multi-SSD bandwidth without consuming SMs). |
| `emu_issuer.h` | Emulated P2P SSD issuer enforcing drive channel parallelism and issuing coalesced H2D DMA checksum stamps. |
| `nvme_p2p_issuer.h` | Multi-drive `CpuP2P` kernel-bypass Storage-to-VRAM P2P DMA issuer (`MultiDriveCpuP2P`) and raw partition `lba_magic` seeder (`seed_nvme_pattern`) over `/dev/xmem` reserved queues. |
| `posix_io_baseline.h` | Traditional Linux CPU storage I/O baseline (`O_DIRECT pread` -> host bounce buffer -> `cudaMemcpyHtoDAsync` -> sync). |
| `bench_multireader.cu` | Multi-reader control-plane and real-SSD P2P throughput, tail-latency, consumer checksum, and co-scheduled FP16 GEMM (`--co_gemm 1`) benchmark comparing `zerosm` against `stream_submit`, `cpu_sync`, `persistent_2sm`, `copilot_split`, and `linux_cpu_io` across `--issuer emu|nvme`. |
| `test_wfq.cpp` | Tests against the simulated drive: weighted shares (read / read, read / write, 4 KiB / 128 KiB), the byte-accounting ablation, lending and a returning tenant, a depth-cap sweep (throughput and a QD1 tenant's p99 beside a greedy one), model mismatch with and without online calibration, read-under-write interference, the static-partition ablation, input validation. |

```sh
make check-host
make arbiter
CUDA_DEVICE_MAX_CONNECTIONS=32 CUDA_MODULE_LOADING=EAGER build/arbiter/bench_multireader \
  --mode readers --method zerosm --consumer kernel --readers 8 --batch 64 --depth 4
```

Set `CUDA_DEVICE_MAX_CONNECTIONS=32` when running `K >= 4` concurrent reader streams so Hyper-Q hardware work queues do not alias across readers.

## Setting `depth`: cap the drive's in-flight commands at its channel-saturation point

`depth` is the most commands the arbiter lets onto a drive at once. Set it to the smallest value that still gives the
drive's full rate (the knee of throughput against in-flight commands, measured per drive model), not to the drive's queue
limit. That one setting does two jobs:
- It bounds a light tenant's wait. Commands beyond the drive's internal parallelism queue inside the drive in arrival
  order, where the arbiter cannot reorder them; a light tenant's command waits behind all of them. In the test drive,
  a cap of 32 (its channels) keeps 97% of peak and a QD1 tenant's p99 at 0.08 ms beside a greedy one, against 50 ms with
  16384 in flight.
- It makes calibration valid. The arbiter sees dispatch -> completion time; that equals the command's device time only
  while nothing queues inside the drive, which the cap ensures.
Condition: the knee must exist and be stable for the drive and the command mix (a drive whose rate keeps rising with
depth up to its queue limit gives no such cap, and then calibration from completion times is biased by queueing).

## Charging interference: to the victim or to the cause

With `charge_to_cause 0` (the default; the ablation arm) calibration folds every observation into its class, so extra
time a read spends behind writes is charged to the reader. With `charge_to_cause 1` a read's base cost is calibrated
only from reads that complete while no write is in flight, and the extra time of reads that overlap a write is charged
to the writers as a per-write interference cost (EWMA). Only the read-behind-write pair is modelled.

## On the box (EXP-H2 K2, xmem-3tier prereg-k2.md; numbers there)

Run on one Gen4 drive of the H100 box with the CPU-issued issuer: the knee (504 in flight), the count cap and the in-flight
budget (B = 324 us of work in flight keeps 0.999 of fifo throughput with a light QD1 4 KiB tenant at ~9x its solo p99
beside a greedy 128 KiB one; 2x solo was not reachable at full throughput), ablations at that B, and the cross-process
server under MPS beside a GEMM tenant. Cost classes are work units fitted on that drive (1 / solo command rate).
Known limits: a static partition of the budget gave a lower light p99 than the fair queue on the W1 mix; calibration from
completion times did not hold on read / write mixes. Those runs took the tenants' bus addresses on trust and let a
command that did not fit the budget be passed over by smaller ones (both changed since, see below).

## Reserved floor with lending (`reserve`, `reserve_inflight`)

`reserve 1` gives each tenant a reserved slice B x w_t / sum(w) of in-flight cost that it may fill while it is not ahead
in virtual time, lends unused slices of tenants with nothing queued, and keeps WFQ order within each allowance: close to
mClock's reservation + share, in work units. A tenant ahead of its share waits its turn as without `reserve`; otherwise a
greedy small-command tenant would hold its slice beside a greedy large-command one and, since its commands finish sooner,
take more device time (sim, B0, 4 KiB vs 128 KiB greedy 1:1: 0.81 / 0.19 before, 0.50 / 0.50 now). The scheduler is not the GPU-specific part; the issue point is (one CPU-issued P2P path per drive that every
tenant process goes through). On a drive that queues behind its channels the sim shows `reserve` matching the plain budget
on a QD1 tenant's p99 (its slice is lent whenever its one command is in flight) and `reserve_inflight` matching the static
partition. On the box (EXP-H2 change d, 91 W1 reps): `reserve` equals the plain budget (620 vs 623 us), `reserve_inflight`
gives 422 us at 0.944 throughput, and the static partition lands on the budget's B = 162 point. Every arm measured lies on or
above the plain budget's frontier (light p99 against throughput): on this drive no issue-point policy gets below it; policies
only choose the operating point. B ~200-240 us is a better point than 324 (0.982 at 320 us, 0.997 at 384 us).

## Budget: no passing over

Under `inflight_budget_us` the next command in tag order waits for room; smaller commands of other tenants may not take
the room it waits for (they would refill every freed bit and a large command's start tag would stop mattering). Sim, B0,
greedy 4 KiB beside greedy 128 KiB, 1:1: device time 0.72 / 0.28 (32 channels) and 0.58 / 0.42 (8) when passing over was
allowed, 0.50 / 0.50 now; every other test row is unchanged.

## Pins and addresses

Requests name (extent, offset); the issuer builds every PRP from addresses the kernel gave it. In-process (bench) the
issuer pins the extents itself; cross-process the tenant pins (stock `nvidia_p2p_get_pages_persistent` refuses imported
VMM memory, so only the allocating process can pin) and the server adopts the pin (`XMEM_ADOPT`: the pins of the
tenant's `/dev/xmem` file, mapped for this controller and exactly the extent's size, move to the issuer's file and their
addresses come back from the kernel; a file with queues of its own is refused). A tenant can only aim the drive at memory
it pinned itself. Limit: the server maps the exported memory and DMAs into the adopted pin; a tenant that pins one of its
allocations and exports another hurts only itself (its data land in its own pinned memory).

Not written yet: the `Resident` issuer (a persistent block in a green context of reserved SMs) and `Stream` (wraps
`host.h`'s `nvme_wait` path).
