# arbiter

A node-level P2P issue point beside xmem. Tenants' NVMe commands for a shared drive go through one issue point per
node; data still moves SSD <-> VRAM by P2P (a command carries VRAM bus addresses, the arbiter never touches the data).
`include/xmem` is tenant-agnostic; this directory depends on it, not the reverse. Doorbell batching, the GPU write flush
and the zero-SM channel's streams: [docs/zerosm-tuning.md](../docs/zerosm-tuning.md).

## Files

Each folder includes its own and lower layers only: core < sched < issue, check < serve, zerosm (`tools/rules.sh`).

### core/

Shared by every folder; includes no other.

| File | What it is |
|---|---|
| `clock.h` | The programs' clocks (`cli::now_ns`, `mono_ns`, `thread_cpu_s`) and pacing by them. |
| `threads.h` | The polling threads' idle wait (`IdleWait`) and CPU pinning (`ARB_CORE`, `ARB_CORES`). |
| `cuda_raii.h` | CUDA RAII guards and bounded stream-drain helpers. |
| `arch.h` | Architecture bitwise primitives (`ctz64`, `clz32`, `blsr64`), relaxed spin hints, and startup-cost-gated hardware monotonic clock (`FastClock`). |

### sched/

Commands and their checks.

| File | What it is |
|---|---|
| `wfq.h` | Per-drive weighted fair queuing in device time, with an in-flight cap, an in-flight budget, optional online calibration, a FIFO baseline and ablation switches. |
| `config.h` | Parser of the configuration file (settings and cost classes). |
| `issuer.h` | The issuer interface (`submit`, `kick`, `reap`), the null issuer, the issuer kinds, `CommitRing<N>`, and `serve()` / `serve_ordered()`: tenant rings -> arbiter -> issuer -> completion rings. |
| `sim.h` | A trace-driven simulated drive (channels, a FIFO behind them) for the tests. |
| `ring.h` | Per-tenant request and completion rings in shared memory, and the server's need-wakeup flag; a request names an extent and an offset, never a bus address. |
| `extent.h` | Registered VRAM (or, `Memory::host`, pinned host RAM) and drive extents; checks every request (owner, range, alignment, LBA range, size) and builds PRP pieces. |
| `drive_queues.h` | One fair queue per drive behind an arbiter thread that serves several drives (`DriveQueues`, Wfq's interface): a command waits for room on its own drive only. |
| `test_wfq.cpp` | Fair-queue tests against the simulated drive. |

### issue/

Issuers behind `sched/issuer.h`.

| File | What it is |
|---|---|
| `cpu_issuer.h` | CPU-issued P2P issuer on xmem's reserved queues: pins extents under its own `/dev/xmem` file, one doorbell write per queue per batch, the GPU write flush before completions return. |
| `nvme_p2p_issuer.h` | Multi-drive CPU-issued P2P issuer (`MultiDriveCpuP2P`, one flush for all its drives) and the drives' exclusive hold (`HeldParts`); `OneDrive`, the held drive and queues of a one-drive `CpuP2P` from the environment (`arb_server`, `bench_arbiter`). |
| `emu_issuer.h` | Emulated P2P SSD issuer with a set channel count. |
| `posix_io_baseline.h` | Linux CPU I/O baseline: `O_DIRECT pread`, host bounce buffer, `cudaMemcpyHtoDAsync`. |
| `test_mem.h` | Tests only: an issuer over host vectors in place of the drive and GPU memory (completions in submit, reverse or shuffled order). |

### check/

Data checks.

| File | What it is |
|---|---|
| `content_check.h` | After a run, each destination slot against the kernel's read of the same bytes: page verdicts and the run's PASS / FAIL / INCONCLUSIVE. |
| `test_content_check.cpp` | `content_check.h` and `drive_lba` on temporary files: mixed LBA sizes, reads past 4 GiB, zero and duplicated drives, unreadable references. |
| `pattern.h` | Drive content for full-run read checks: the 8-byte word at partition offset a is a function of a alone and never zero. |
| `seed.h` | The stamp `bench_multireader --check` expects in each 4 KiB block (`lba_magic`) and the raw-partition seeder that writes it. |
| `pattern_fill.cpp` | Writes or checks that pattern on a range of a block device or file through Linux (`O_DIRECT`), independent of the arbiter; `--selftest`. |
| `verify_now.cuh` | Visibility at completion time: a one-block kernel checks each completed read's slot against `pattern.h` (late: a zero word; bad: a wrong one). |
| `test_verify_now.cu` | `verify_now` against a fake drive: data before the completion, data 50 us after it, data of the wrong LBA. |

### serve/

The server and its tenants.

| File | What it is |
|---|---|
| `tenant.h` | A tenant's side of the hand-over: its VRAM extent pinned through its node, the hello with both fds, the ring mapped (`arb_tenant`, `apps/vsearch`). |
| `xproc.h` | Cross-process protocol between `arb_server` and `arb_tenant`, and the server's loop `serve_live()` (liveness, busy time, spin-then-sleep idle path: `doze()`, `wake()`). |
| `bench_arbiter.cu` | One process: issuer, arbiter and tenants as threads. |
| `arb_server.cu`, `arb_tenant.cu` | Cross-process: the server owns the issuer and arbiter; each tenant is a process. |
| `bench_serve.cpp` | The server's loop with the null issuer, no drive or GPU: requests/s, busy and CPU ns per request, latency p50 / p99 / p99.9 for 1, 4, 16 tenants; idle CPU; wake-up latency. |
| `client.h` | Host client adapters: blocking `read` / `write`, non-blocking `submit_batch` / `poll` / `io_batch`, and `ArbPath` (`xmem::path` + `xmem::writable`). |
| `stream_client.h` | Zero-SM CUDA stream-ordered drop-in adapter (`ArbStreamClient`) preserving application `CUstream`s and kernels via `cuStreamBatchMemOp` (`WaitValue64`/`WriteValue64`). |
| `test_extent.cpp` | Ring, extent-check, arbiter-issuer loop and serving-loop tests with the null issuer; queue-pair doorbell tests with fake doorbells. |
| `test_client.cpp` | Drop-in `ArbClient`, `ArbPath` 8-rule conformance, 4-drive striping, and overhead tests against `MemIssuer`/`NullIssuer`. |
| `test_serve.cpp` | Multi-reader host concurrency, weighted-fairness, ordered-commit and lost-wakeup tests of `Ring`, `Extents`, `serve()`, `serve_ordered()` and the idle path. |
| `test_stream_client.cu` | `ArbStreamClient` ordering: requests published after the application's prior work, kernels released by the completion count, ring space handed back by the GPU. |
| `test_stress.cpp` | Fuzzing, fault-isolation and wraparound tests of the fair queue, rings, `serve*`, `ArbClient` and `ArbPath` against a reference fair queue. |

### zerosm/

Waves the GPU sizes, issued with zero SMs.

| File | What it is |
|---|---|
| `wave_done.h` | Per-wave done word, host side: wave slots' header, `done` / `err` / `used` words, completions keyed by (queue, command id), in-order publication. |
| `wave_issuer.h` | The issuer's loop for waves the GPU sizes (`WaveIssuer<Dev>`, one thread): opens waves in order, checks each request, counts completions behind the flush. |
| `zerosm_channel.h` | Multi-reader CUDA stream channel with zero SM kernels (`WriteValue64` / `WaitValue64`), and `WaveChannel`, the GPU half of `wave_done.h`. |
| `bench_multireader.cu` | Multi-reader read benchmark over several methods and issuers: options, setup and report. |
| `multireader/` | Its parts: `context.cuh` (shared limits, kernels, rings, options), `gemm.cuh` (co-scheduled GEMM), one per method (`zerosm.cuh`, `stream_submit.cuh`, `cpu_sync.cuh`, `persistent_2sm.cuh`). |
| `bench_wave.cu`, `wave_check.cuh` | The waves path on one drive, every payload word checked against a reference read through Linux; `WAVE_RELAY=1`: the relay arm (`wave_relay.h`). |
| `test_wave_done.cpp` | Threaded software model of `wave_done.h`: completions in any order, flushes, timeouts, queue resets, 1-8 reapers; `tools/wave_mutants.sh` breaks each rule. |
| `test_wave_issuer.cpp` | `WaveIssuer` on a scripted device: full queues mid-wave, refused requests and headers, deadlines, completions out of wave order. |
| `test_wave_channel.cu`, `test_wave_host.h` | `WaveChannel`, `WaveIssuer` and `WaveDone` on the GPU against a fake drive thread: every payload word, back-pressure, a failed launch, negative controls. |

## Build and run

```sh
make check-host                       # test_wfq, test_extent, test_serve, test_wave_done, test_wave_issuer + mutants; no CUDA, no device
build/arbiter/serve/bench_serve 1 32  # SECONDS OUTSTANDING; built by make check-host, not run
make arbiter                          # test_serve, the benches, arb_server and arb_tenant
make build/arbiter/serve/bench_arbiter  # likewise any arbiter program by its path (needs nvcc)
CUDA_DEVICE_MAX_CONNECTIONS=32 CUDA_MODULE_LOADING=EAGER build/arbiter/zerosm/bench_multireader \
  --mode readers --method zerosm --consumer kernel --readers 8 --batch 64 --depth 4
```

Set `CUDA_DEVICE_MAX_CONNECTIONS=32` when total concurrent streams exceed 8, and always for an MPS client (default 2): once
as many stream waits are parked as there are connections, no other stream of the process runs. A command that never completes
holds its wave slot and its consumer (queue resets are not wired into the wave issuer). `bench_arbiter` and `arb_server` run as
root, on a drive bound to `xmem_nvme`; their arguments are in the header comments.

Each program's arguments, variables and output are in its header comment; `bench_multireader`'s in
[docs/bench-multireader.md](../docs/bench-multireader.md).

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
