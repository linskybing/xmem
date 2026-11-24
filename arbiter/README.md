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
| `test_wfq.cpp` | Tests against the simulated drive: weighted shares (read / read, read / write, 4 KiB / 128 KiB), the byte-accounting ablation, lending and a returning tenant, a depth-cap sweep (throughput and a QD1 tenant's p99 beside a greedy one), model mismatch with and without online calibration, read-under-write interference, the static-partition ablation, input validation. |

```sh
c++ -std=c++17 -O2 arbiter/test_wfq.cpp -o /tmp/test_wfq && /tmp/test_wfq
```

Not written yet: the issuers. `CpuP2P` reuses `bench/ssd_cpu.cu`'s queue setup (SQ / CQ in pinned host RAM on a reserved
queue id, data into pinned VRAM); `Resident` is a persistent block in a green context of reserved SMs; `Stream` wraps
`host.h`'s `nvme_wait` path. Also missing: the tenant side (a shared-memory ring per tenant process) and calibration of
`Class` and `device_rate` from measured latency.
