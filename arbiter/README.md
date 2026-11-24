# arbiter: a node-level P2P issue point beside xmem

Tenants' NVMe commands for shared drives go through one issue point per node instead of each tenant ringing the drive
from its own kernels. Data still moves SSD <-> VRAM by P2P: a command carries VRAM bus addresses, and the arbiter never
touches the data. The xmem library (`include/xmem`) stays tenant-agnostic; this directory depends on it, not the reverse.

| File | What it is |
|---|---|
| `wfq.h` | Per-drive weighted fair queuing in device time (start-time fair queuing; cost = c0 + slope x bytes per class, a class being an op and a size bucket), a cap on commands in flight on the drive (`depth`), optional online calibration (EWMA of observed / predicted time per class, valid while the cap keeps the drive from queueing behind its channels), and three switches for ablation: byte accounting, no lending (window cap), static queue partition. |
| `config.h` | The configuration file format and parser (settings and cost classes; parameters are inputs, not code). |
| `placeholder.conf` | A configuration with placeholder values, not fitted on any drive. |
| `issuer.h` | The issuer interface (`submit` / `reap`), the slack rule that picks one, and the loop step between arbiter and issuer. |
| `sim.h` | A trace-driven simulated drive (channels, a FIFO behind them, service time from its own cost classes; greedy, closed-loop QD-n and on / off tenants). |
| `ring.h` | Per-tenant request / completion rings (single producer, single consumer) for shared memory; requests name a registered extent and an offset, never a bus address. |
| `extent.h` | Tenants' registered VRAM extents (bus address per 64 KiB GPU page) and drive extents; every request is checked (owner, range, alignment, LBA range, size) before it becomes a command; PRP pieces from (extent, offset). |
| `cpu_issuer.h` | UNTESTED: the CPU-issued P2P issuer on xmem's queues (SQ / CQ in pinned host RAM on reserved queue ids, BAR0 doorbells, a PRP-list page per slot) and `serve()`, the loop from tenant rings through the arbiter to the issuer and back. Not compiled or run yet. |
| `test_extent.cpp` | Tests of the rings, the extent checks and the arbiter <-> issuer loop with a fake issuer. |
| `test_wfq.cpp` | Tests against the simulated drive: weighted shares (read / read, read / write, 4 KiB / 128 KiB), the byte-accounting ablation, lending and a returning tenant, a depth-cap sweep (throughput and a QD1 tenant's p99 beside a greedy one), model mismatch with and without online calibration, read-under-write interference, the static-partition ablation, input validation. |

```sh
c++ -std=c++17 -O2 arbiter/test_wfq.cpp -o /tmp/test_wfq && /tmp/test_wfq
c++ -std=c++17 -O2 arbiter/test_extent.cpp -o /tmp/test_extent && /tmp/test_extent
```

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

Not written yet: the `Resident` issuer (a persistent block in a green context of reserved SMs) and `Stream` (wraps
`host.h`'s `nvme_wait` path); the tenant side's import / pin of VRAM extents and the socket hand-over; calibration of
`Class` and `device_rate` from measured latency on a drive.
