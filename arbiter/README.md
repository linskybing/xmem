# arbiter

A node-level P2P issue point beside xmem. Tenants' NVMe commands for a shared drive go through one issue point per
node; data still moves SSD <-> VRAM by P2P (a command carries VRAM bus addresses, the arbiter never touches the data).
`include/xmem` is tenant-agnostic; this directory depends on it, not the reverse. Doorbell batching, the GPU write flush
and the zero-SM channel's streams: [docs/zerosm-tuning.md](../docs/zerosm-tuning.md).

## Files

| File | What it is |
|---|---|
| `wfq.h` | Per-drive weighted fair queuing in device time, with an in-flight cap, an in-flight budget, optional online calibration, a FIFO baseline and ablation switches. |
| `config.h` | Parser of the configuration file (settings and cost classes). |
| `issuer.h` | The issuer interface (`submit`, `kick`, `reap`), the null issuer, the issuer kinds, `CommitRing<N>`, and `serve()` / `serve_ordered()`: tenant rings -> arbiter -> issuer -> completion rings. |
| `cli.h` | Shared program helpers: clock, pacing, the polling threads' idle wait (`IdleWait`), CPU pinning (`ARB_CORE`, `ARB_CORES`). |
| `sim.h` | A trace-driven simulated drive (channels, a FIFO behind them) for the tests. |
| `ring.h` | Per-tenant request and completion rings in shared memory, and the server's need-wakeup flag; a request names an extent and an offset, never a bus address. |
| `extent.h` | Registered VRAM (or, `Memory::host`, pinned host RAM) and drive extents; checks every request (owner, range, alignment, LBA range, size) and builds PRP pieces. |
| `cpu_issuer.h` | CPU-issued P2P issuer on xmem's reserved queues; pins extents under its own `/dev/xmem` file; one doorbell write per queue per batch; flushes peer writes before it returns completions on GPUs without write ordering (counted and timed). CQs in host RAM, or in VRAM for the relay arm. |
| `queue_pair.h` | One NVMe queue pair driven from the CPU (SQ entries, tail doorbell per batch, CQ phase and head doorbell), no CUDA. |
| `nvme_p2p_issuer.h` | Multi-drive CPU-issued P2P issuer (`MultiDriveCpuP2P`: one flush for the completions of all its drives; a queue set per instance, drives of mixed LBA size), the drives' exclusive hold (`HeldParts`) and the raw-partition seeder `seed_nvme_pattern`. |
| `drive_queues.h` | One fair queue per drive behind an arbiter thread that serves several drives (`DriveQueues`, Wfq's interface): a command waits for room on its own drive only. |
| `emu_issuer.h` | Emulated P2P SSD issuer with a set channel count. |
| `posix_io_baseline.h` | Linux CPU I/O baseline: `O_DIRECT pread`, host bounce buffer, `cudaMemcpyHtoDAsync`. |
| `wave_done.h` | Per-wave done word, host side, for waves the GPU sizes: wave slots' header (s, k), `done` / `err` / `used` words, completions keyed by (queue id, command id), in-order publication, timed-out commands holding their slot. |
| `wave_issuer.h` | The issuer's loop for waves the GPU sizes (`WaveIssuer<Dev>`, one thread): opens waves in order, checks each request against the extents (reads only), issues it keyed by (queue, command id), counts completions behind the flush, quarantines a command past its deadline. |
| `zerosm_channel.h` | Multi-reader CUDA stream channel: decoupled submit and wait streams (`WriteValue64` / `WaitValue64`), zero SM kernels; `WaveChannel`, the GPU half of `wave_done.h`: the deciding kernel's header store (k, then s, system-scope release), the consumer's wait on `done[w]` and write of `used[w]`, the producer's wait on `used[w]`, and a host-side bound on how far launches run ahead of the last published wave. |
| `cuda_raii.h` | CUDA RAII guards and bounded stream-drain helpers. |
| `tenant.h` | A tenant's side of the hand-over: its VRAM extent pinned through its node, the hello with both fds, the ring mapped (`arb_tenant`, `apps/vsearch`). |
| `xproc.h` | Cross-process protocol between `arb_server` and `arb_tenant`, and the server's loop `serve_live()` (liveness, busy time, spin-then-sleep idle path: `doze()`, `wake()`). |
| `bench_arbiter.cu` | One process: issuer, arbiter and tenants as threads. |
| `arb_server.cu`, `arb_tenant.cu` | Cross-process: the server owns the issuer and arbiter; each tenant is a process. |
| `bench_multireader.cu` | Multi-reader read benchmark over several methods and issuers. |
| `bench_wave.cu`, `wave_check.cuh` | The waves path on one drive (`WAVE_*`, file header): a deciding kernel sizes each wave, `WaveIssuer` over `MultiDriveCpuP2P` issues it, each consumer checks every word against a reference read through Linux (ok, stale = the slot's previous poison, wrong); refuses a zero or repeated reference block; io=ok needs every issued word compared, the flush as asked and no fault count, check=pass also no stale or wrong word; rate, timeline and release latency on the GPU clock (samples spread over the run, per second in `lw` lines); `WAVE_EARLY` sensitivity arms (ARB_FLUSH=1 only; slot retired on its own stream after done; pass needs stale words in a recycled slot, a recycled wrong word fails io; counts per cold / recycled wave); `WAVE_RELAY=1`: the relay arm (`wave_relay.h`), its CQs in VRAM, each consumer checking its wave's CQ entries before the payload, `host_cq_reads` 0; `WAVE_NAP_US`: idle host threads sleep instead of yielding; `wave_*_us`: a wave from its issue to its consumer, both arms; rc 0 whenever the summary is printed, also with `io=fail`. |
| `content_check.h` | After a run, each destination slot against the kernel's read of the same bytes: page verdicts (match, differs, unlanded, unproven, unreadable; zero and ambiguous counted apart), capped lines with the partition byte offset, the run's PASS / FAIL / INCONCLUSIVE. |
| `bench_serve.cpp` | The server's loop with the null issuer, no drive or GPU: requests/s, busy and CPU ns per request, latency p50 / p99 / p99.9 for 1, 4, 16 tenants; idle CPU; wake-up latency. |
| `arch.h` | Architecture bitwise primitives (`ctz64`, `clz32`, `blsr64`), relaxed spin hints, and startup-cost-gated hardware monotonic clock (`FastClock`). |
| `client.h` | Non-invasive host client adapters: blocking `read`/`write`, non-blocking `submit_batch`/`poll`/`io_batch`, `order_by_file_offset` (sort a batch by address first), and `ArbPath` (`xmem::path` + `xmem::writable`). |
| `stream_client.h` | Zero-SM CUDA stream-ordered drop-in adapter (`ArbStreamClient`) preserving application `CUstream`s and kernels via `cuStreamBatchMemOp` (`WaitValue64`/`WriteValue64`). |
| `test_wfq.cpp` | Fair-queue tests against the simulated drive. |
| `test_extent.cpp` | Ring, extent-check, arbiter-issuer loop and serving-loop tests with the null issuer; queue-pair doorbell tests with fake doorbells. |
| `test_client.cpp` | Drop-in `ArbClient`, `ArbPath` 8-rule conformance, 4-drive striping, and overhead tests against `MemIssuer`/`NullIssuer`. |
| `test_content_check.cpp` | `content_check.h` and `drive_lba` (`extent.h`, shared with `MultiDriveCpuP2P::submit`): mixed LBA sizes, two readers' 128 KiB requests past 4 GiB on temporary files, all-zero and duplicated drives, unreadable references, the result and the refusals. |
| `test_wave_done.cpp` | Threaded software model of `wave_done.h`: completions in any order across queues and waves, posted writes visible only after a flush (or late), timeouts with late completions, queue resets, 1-8 reapers that sleep when idle, one consumer per slot; `tools/wave_mutants.sh` checks that each broken rule fails it. |
| `test_wave_issuer.cpp` | `WaveIssuer` on a scripted device: one wave, queues full mid-wave, a request outside its extent or a write, a refused header, a deadline holding the slot until the late completion, completions out of wave order. |
| `test_wave_channel.cu`, `test_wave_host.h` | `WaveChannel` with `WaveIssuer` and `WaveDone` on the GPU, no drive: a fake drive thread completes the kernel-written requests in random order and delay into mapped host memory; the consumer checks every payload word and that it never starts before `done[w]`; back-pressure on `used[w]`, a failed launch, four negative controls (one: data landing after the completion), 512 slots with the launch bound at 16 and 512 waves, the destructor with waves never published; release latency on the GPU clock (`test_wave_channel [waves] [latency waves] [park us]`). |
| `test_zerosm_ring.cpp` | Multi-reader host concurrency, weighted-fairness, ordered-commit and lost-wakeup tests of `Ring`, `Extents`, `serve()`, `serve_ordered()` and the idle path. |

## Build and run

```sh
make check-host                       # test_wfq, test_extent, test_zerosm_ring, test_wave_done, test_wave_issuer + mutants; no CUDA, no device
build/arbiter/bench_serve 1 32        # SECONDS OUTSTANDING; built by make check-host, not run
make arbiter                          # test_zerosm_ring and bench_multireader
make build/arbiter/bench_arbiter      # likewise arb_server, arb_tenant (generic build/%: %.cu rule; needs nvcc)
CUDA_DEVICE_MAX_CONNECTIONS=32 CUDA_MODULE_LOADING=EAGER build/arbiter/bench_multireader \
  --mode readers --method zerosm --consumer kernel --readers 8 --batch 64 --depth 4
```

Set `CUDA_DEVICE_MAX_CONNECTIONS=32` when total concurrent streams exceed 8, and always for an MPS client (default 2): once
as many stream waits are parked as there are connections, no other stream of the process runs. A command that never completes
holds its wave slot and its consumer (queue resets are not wired into the wave issuer). `bench_arbiter` and `arb_server` run as
root, on a drive bound to `xmem_nvme`; their arguments are in the header comments.

`bench_multireader` flags (defaults in brackets):

```
--mode readers|mps_gemm [readers]      --method zerosm|stream_submit|cpu_sync|persistent_2sm|copilot_split|linux_cpu_io [zerosm]
--issuer emu|nvme [emu]                --parts P1,P2,...  (else ARB_PART)
--workload scale|qos [scale]           --pattern seq|rand [seq]
--consumer none|kernel [none]
--readers 1..16 [4]  --batch 1..128 [4]  --depth 1..16 [4]  --req_bytes 4096..131072 [4096]
--delay_us 0..10000 [0]  --dur_ms 50..60000 [2500]  --warm_ms 0..10000 [300]
--dma_payload 0|1 [0]  --seed_ssd 0|1 [0]  --check 0|1 [0]  --check_nonzero_pct 0..100 [100]  --check_ambiguous_pct 0..100 [0]  --co_gemm 0|1 [0]  --n 128..16384 [4096]  --out FILE [stdout]
```

`--check 1` (`--issuer nvme --method zerosm --consumer none --workload scale`): the slots are filled with 0xa5 before
the run; after it, every slot is copied back and compared with an `O_DIRECT` read of its block, and each matched page
with the same offset on the other drives. `content_result` in the JSON: FAIL on a bad or unreadable page or a page
count other than readers x depth x batch x bytes / 4 KiB; INCONCLUSIVE below `--check_nonzero_pct` pages on non-zero
blocks or above `--check_ambiguous_pct` pages another drive also holds; else PASS; exit 2 unless PASS. At most 64
`content,...` lines on stderr, then their count. The zero-SM window sits between `cudaProfilerStart` and
`cudaProfilerStop` (`nsys profile --capture-range=cudaProfilerApi` traces only it; stopped on a throw too).

## Environment

| Variable | Meaning (default) |
|---|---|
| `ARB_PART` | Partition or namespace of the drive, not mounted; a comma-separated list for `bench_multireader`. |
| `ARB_QUEUES` | Reserved queues the issuer uses (6), from the first id clear of Linux's doorbells (`xmem/doorbell.h`); in `bench_multireader`, per arbiter thread, thread w on ids `w x ARB_QUEUES` further. |
| `ARB_QDEPTH` | Queue depth (63, at most `IDS`). |
| `ARB_CORE` | CPU of the serving thread in `arb_server`, of the process in `arb_tenant` (unset: not pinned), of the issuer thread in `bench_wave` (unset: the last CPU allowed). |
| `ARB_TIMEOUT_MS` | `bench_wave`: a command's deadline from its submission (1000); past it the wave fails and the command holds its slot until its completion. `WAVE_RELAY=1`: a wave's deadline; past it the run ends, as only closing `/dev/xmem`, which deletes the queues, gives its command ids back. |
| `ARB_CORES` | Comma-separated CPUs for the arbiter threads, then the tenants (default: the last CPUs the process may use). |
| `ARB_WORKERS` | `bench_multireader`: arbiter threads, each with its own fair queue and queues on every drive, serving readers w, w + W, ... (default: one per drive, at most one per reader; 1 with `--issuer emu`). |
| `ARB_READER_DRIVE` | `bench_multireader --method zerosm --consumer none`: 1 binds reader r to drive r mod N (its blocks moved into that drive's stripes of its span), as one tenant per drive (0). |
| `EMU_DRIVES` | `bench_multireader --issuer emu`: drives the emulated issuer stripes over as the real one, 32 channels each; with `--delay_us` a thread keeps at most 32 in flight per drive (1). |
| `EMU_SLOW` | `bench_multireader --issuer emu`: service-time factor of the last emulated drive (1). |
| `ARB_EXTENT_MB` | `arb_tenant`: VRAM extent size in MiB (64). |
| `ARB_SOCK` | `arb_server`, `arb_tenant`: unix socket path (required). |
| `ARB_WARM` | `arb_server`, `arb_tenant`: seconds before measuring (2). |
| `ARB_LIVENESS_MS` | `arb_server`, `bench_serve`: how often the tenants' sockets are checked for a dead tenant (100); a dead tenant is found within it, meanwhile at most `XRING` of its requests run. |
| `ARB_NULL` | `arb_server`: 1 serves with the null issuer (pins as usual, no command reaches the drive) (0). |
| `ARB_FLUSH` | `arb_server`, `bench_multireader`, `bench_wave`, `test_wave_channel`: 0 returns completions without the GPU write flush, for timing the flush by its absence only: data may not have landed when a tenant sees its completion; the server says so on stderr at start and in its output (1). Calls and total time of the flush are printed either way. |
| `ARB_SPIN_US` | `arb_server`, `bench_serve`: microseconds the serving thread spins without work, with nothing queued or in flight, before it sleeps until a tenant pushes (0: never sleeps). A tenant that pushes without `wake()` (e.g. a GPU-fed ring) waits up to `ARB_LIVENESS_MS` after such a sleep. |
| `ARB_RATIO_MS` | `arb_server`: every that many ms of the window a line `ratio,t_ms,inflight,inflight_cost_us,interference_us,ratio_class0[,...]` (calibration's observed / predicted per class, config order) (0: none). |
| `ARB_RATE_GBPS` | `arb_tenant`: paces the tenant to at most that many GB/s (request k not sent before start + k x BYTES / rate; N still bounds what is outstanding) (0: unpaced). `bench_multireader --method zerosm`: the total over its readers, split evenly; reader r's wave k not enqueued before start + k x K x batch x bytes / rate, one comparison and one count per wave inside the timed loop. Paced or not is chosen once per run between two instantiations of the loop (a generic lambda); the unpaced one holds no pacing code (unset or 0). The timed loop's source did change: it moved into that lambda and the wave count moved under the pacing branch. Requests arrive in bursts of one wave (batch requests). A wave's latency (`light_p50_us`, `light_p99_us`) ends when the loop first sees it complete, not when its slot is reused. GB/s here is 1e9 B/s: at 4096 B, IOPS = rate x 1e9 / 4096 (4 M IOPS = 16.384, 6 M = 24.576). |
| `ARB_IDLE_US`, `ARB_IDLE_SPIN_US` | `bench_multireader`: after `ARB_IDLE_SPIN_US` (default `ARB_IDLE_US`) microseconds of polls without work, each arbiter thread and the wave-issuing thread sleep at most `ARB_IDLE_US` per poll, the wave thread never past its next paced wave; any work restarts the spin. A request or completion can wait up to one sleep plus the wake-up. The JSON adds each thread's CPU seconds in the window (`arb_cpu_s` per arbiter thread, `wave_cpu_s`) (0: never sleeps). |
| `XMEM_DEV` | `arb_tenant`: a claim's node (`/dev/xmem-<uid>`) to pin the extent through, charged to the claim (unset: `/dev/xmem`); `arb_server` logs the claim it adopts each pin from. |
| `ARB_VERIFY` | `arb_tenant`: K > 0 checks the data path without writing: after the window, K reads (OP r only), each into its own place of the extent, are compared with `pread(O_DIRECT)` of the same bytes of `ARB_PART` (needs read access to it, so root or a read ACL; the same `ARB_PART` as the server's, and no tenant writing to the range); prints `verify,ID,K,bad` and fails if bad > 0 (0). |
| `XMEM_LAT_SAMPLES`, `XMEM_LAT_DUMP` | `arb_tenant` (qd): room for the latency samples, sized before the window (2^24), and a file for them raw, `XMEM_LAT_DUMP.ID` per tenant (`bench/latency.h`), with each sample's completion time in ms since the window start in `XMEM_LAT_DUMP.ID.t`; `arb_tenant` prints the window start on the wall clock (`window,ID,epoch_ns`). |

## Configuration

One `key value` per line, `#` starts a comment.

| Key | Behaviour |
|---|---|
| `depth N` | Most commands in flight on the drive; set it at the drive's channel-saturation point, not its queue limit. |
| `inflight_budget_us X` | Cap on the summed cost of commands in flight; a command that does not fit waits, and smaller commands do not pass it. 0: off. |
| `reserve 0\|1` | With a budget, each tenant owns a slice of it proportional to its weight; unused slices are lent. |
| `reserve_inflight 0\|1` | Variant of `reserve`: a tenant with commands in flight also keeps its slice. |
| `calibrate 0\|1` | Scale each class's cost by an EWMA of observed over predicted time. |
| `ewma_alpha X` | Weight of one completion in that average, in (0, 1]. |
| `charge_to_cause 0\|1` | With `calibrate`: charge the extra time of a read behind writes to the writers, not the reader. |
| `device_rate X` | Device time the drive serves per ns of wall time. |
| `lending 0\|1` | 0: cap each tenant at its weight's share of every `window_ns`, even when others are idle. |
| `window_ns X` | The window of that cap. |
| `static_partition 0\|1` | Tenant t gets only its weight's share of the depth and of the budget. |
| `bytes_only 0\|1` | Account bytes instead of device time. |
| `fifo 0\|1` | Baseline: arrival order, no fairness. |
| `class read\|write MAX_BYTES C0_NS NS_PER_BYTE` | Cost of a command of that op up to MAX_BYTES: `C0_NS + NS_PER_BYTE x bytes`; the first matching class wins. |

## Pins and addresses

Requests name (extent, offset); the issuer builds every PRP from addresses the kernel gave it. In-process, the issuer
pins the extents. Cross-process, the tenant pins (only the allocating process can pin imported VMM memory) and the
server adopts the pin (`XMEM_ADOPT`), so a tenant can only aim the drive at memory it pinned itself.

## Limits

Not implemented: the `Resident` and `Stream` issuers (`issuer.h` declares the kinds).
