# VSearch live monitoring and demo

An offline browser dashboard for an existing VSearch executable. System-wide hardware collection starts with the monitor, even when no experiment session exists. Run the read-only workload from a separate terminal. The runner publishes per-run JSON snapshots atomically, the HTTP server reuses its hardware samples while the runner is active, and the browser refreshes every second. The server binds only to 127.0.0.1, serves two read-only routes and accepts a token-authenticated monitor-only shutdown.

## Quick local preview

From the repository root on Windows:

```powershell
python apps/vsearch/demo/monitor.py --mock
```

Open http://127.0.0.1:8765. The simulated baseline runs for 18 seconds, followed by simulated xmem; the final comparison persists. SIMULATED DATA remains visible. Ctrl+C stops the foreground monitor. To replay real results, use `monitor.py --output PATH --session SESSION_NAME`.

| File | Responsibility |
|---|---|
| hardware.py | Linux /proc CPU, RAM, PID, diskstats and optional NVML sampling |
| metrics.py | Reuse experiment TSV schemas, incremental parsing, logical accounting |
| runner.py | Dataset validation, workload configuration, raw preflight, existing lock and supervisor |
| monitor.py, index.html | Continuous hardware sampling, runner sample handoff, read-only HTTP/JSON, self-contained dashboard and mock |
| start_monitor.sh, run_demo.sh, stop_monitor.sh | Linux foreground entry points and monitor shutdown (invoke with bash) |
| deep30m.example.json | Editable workload configuration from repository documentation |
| test_demo.py | Local parser, delta, configuration, lock, session, API and mock tests |

Python 3.10+ standard library is sufficient for the server, parser and mock. Real GPU sampling uses optional `nvidia-ml-py` (import pynvml), or a bounded nvidia-smi query at most once per five seconds if NVML is unavailable. The NVIDIA driver and nvidia-smi, CUDA, FAISS, liburing and built VSearch are required for remote workloads. Procfs and lsblk/findmnt are Linux-specific. No internet or CDN is used by the dashboard.

## M12: continuous hardware monitoring

On the Linux machine, activate the monitor environment and run as your normal user:

```bash
python monitor.py --output "$HOME/vsearch-demo-results" --port 8765 --interval 1
```

Use the same output directory as the runner. Optionally add `--disk nvme1n1` with the actual device name from /proc/diskstats (no /dev/ prefix). Without this flag, the dashboard lists each NVMe namespace separately, excluding partition counters from the default display. No raw device is opened by the monitor. `--gpu 0` is the default idle physical GPU index; while a runner is active, its configured GPU is shown with the source and GPU identity. The configured idle interval ranges from 0.5 to 10 seconds. A running experiment uses the runner's actual interval.

| Dashboard state | Live hardware | Experiment data |
|---|---|---|
| IDLE | Monitor samples GPU, CPU, RAM and diskstats immediately, with continuous timelines | QPS, latency and process-specific values N/A, no fake session |
| RUNNING | Reuse fresh runner hardware snapshots, retain timestamp and device identity | Current mode, application counters, QPS, latency, process metrics |
| COMPLETED | Resume monitor sampling and update live cards and timelines | Completed comparison and recorded run hardware/app timelines retained |
| FAILED / STALE | Monitor resumes independent sampling if no fresh runner samples are available | Failure reason and recorded data retained |

The API retains `runs` for historical replay and adds top-level `hardware`, `hardware_history`, `monitoring`, and `status`. Each live hardware point retains its real timestamp and source. Repeated reads of the same runner snapshot do not add duplicate samples. The monitor polls session status at least once per second and follows shorter runner intervals while active. The first usable runner counter interval takes over from the idle collector. At completion the monitor uses recent same-boot monotonic counter baselines from the runner, then samples independently. On an initial sample, reset, missing device, changed boot, or absent recent counter pair, rate values are N/A until two valid readings exist. Older runner snapshots may lack the transferable baseline. GPU fallback has its own last-updated timestamp, since its refresh period is longer than the CPU/SSD sampling interval.

The monitor does not acquire the benchmark lock or require sudo. The collector thread stops on Ctrl+C or `stop_monitor.sh`. Each run continues to export its own process/system observations, batch CSV and full JSONL. Old recorded sessions remain readable via `--session SESSION_NAME`; the live hardware panel keeps updating independently. For live reuse and a seamless counter handoff, update both the server and runner code before the experiment.

## Modes and settings

Primary comparison: same current xmem-opt binary, same confirmed raw range on xmem-sn850x, uring Records V2 vs xcache V2. Cache Pages, pipeline depth, batch size and query count are visible in configuration. xcache is GPU cursor lookup, 4 GiB L1 and no L2 by default; `--cache-pages 65536 --l2-pages 1048576` selects a 256 MiB L1 in VRAM with a 4 GiB L2 in pinned host RAM (4 KiB pages, see [M14_L2_CACHE.md](M14_L2_CACHE.md)). The default host chain retries evictions during longer recordings; `--chain gpu` selects the current code default. Both use 2 OMP threads, depth 256, one ring, chunk 1024, nprobe 128, R=60, closed loop and 5 warm batches. 4800 measured batches at B=100 is an initial estimate of 30–45 seconds based on documented ~12–14K QPS; perform a short rehearsal, then select the same fixed count for both. VSearch cycles queries naturally. Batch 512 uses a session-owned 9728-query/truth prefix.

`--copy pages` selects page staging, `--pipeline 1` sequential, `--xmem-arm gpu` uncached GPU direct path (CPU planning). `--mode baseline` can use a regular-file packed dataset with explicit `--disk`. File-backed and raw-backed runs use distinct session configurations. For comparison, both arms share the same raw range. The single safe SSD configuration is deliberate given the documented system-controller hang. Latest v21/v22 also support multiple drives and fetch overlap; these require a distinct separately verified experiment configuration.

## Metric definitions

| Category | Meaning |
|---|---|
| GPU | NVML device utilization, memory controller utilization, VRAM bytes, power W, temperature °C, process VRAM when provided. PCIe GPU RX/TX KB/s describes device receive/transmit as reported by NVML, interval and availability depend on driver. |
| CPU | /proc/stat deltas by core and whole system, busy excluding idle/iowait, iowait separately. Process CPU = process user+system seconds delta / wall seconds × 100 (100% = one CPU). CPU time/10k is extrapolated from interior measured-window sample deltas, excludes out-of-process I/O work, N/A if insufficient samples. |
| RAM | MemTotal−MemAvailable, PID VmRSS/VmHWM, VmLck/VmPin as Linux reports them; CUDA registrations may be incompletely reflected. Device and process peaks are observed samples. DRAM bandwidth unsupported. |
| SSD | Namespace kernel block counters, 512-byte sector accounting, decimal MB/s, IOPS, time doing I/O/elapsed, average read completion ms, in-flight depth, cumulative sectors×512 since boot. GPU queue reads can bypass this interface. No extra device command or raw read is issued by collector. |
| Live search | Measured batch TSV, rolling completed queries over trailing ~1 s of batch completion timestamps, cumulative QPS, latest latency and per-stage timing. Summary final replaces provisional QPS and reports batch P50/P99, recall, final sampled byte-check. |
| Logical movement | drive_bytes and pages describe completed application reads. uring host landing=drive_bytes, H2D page payload=drive_bytes (Pages) or (host_bytes−drive_bytes)/3 (Records). host_bytes includes page landing, gather and copy reads/writes. Direct mode SSD payload=drive_bytes, vector host staging/H2D=0; with an L2, H2D and host_bytes are N/A, since pages also move between VRAM and host RAM and copies into L2 have no counter. GPU setup/scoring/metadata transfers outside vector payload accounting still occur. |
| xcache | L1 hits, L2 hits, SSD reads/writes and retries from final stderr, include warmup. With an L2: L1 page fills=L2 hits+SSD reads, L2 misses=SSD reads, L2 share of L1 fills=L2 hits/fills, L2→GPU payload=L2 hits×4096 (all derived). Per-batch pages count SSD reads, excluding cached hits. Global unique pages and total requested page lookups are unavailable. L1 hit rate N/A because read and hit counter granularity differs. No exposed eviction, L1→L2 migration, or queue statistics. |

xcache read stage can include search wait, flush and rerank; rerank_ms may be zero because it is included in read. Stage times cannot be interpreted as independent hardware service times. GPU direct and H2D logical payload counters are software accounting; physical PCIe/DRAM/DMA bytes remain unverified.

## Results

Every new session gets a fresh directory under `--output`; use the same explicit `--session` for separate modes with identical config. Existing runs cannot be overwritten. A new session clears the dashboard comparison by selecting the new session; previous logs remain accessible. Each arm retains stdout.txt, stderr.txt, command.sh, samples.jsonl, batch_metrics.csv and state.json (final summary and sampled timeline). Session config.json contains input metadata and common configuration; comparison.csv is created after both successful runs. Results are marked failed on timeout, nonzero exit, malformed or missing summary, incorrect count, skipped/failed byte check or xcache write counter error. Exact cross-arm result comparison requires a separate correctness run using VSEARCH_RESULT_DUMP and compare_results.py; the demo checks recall and the existing sampled byte check.

See [REMOTE_USAGE.md](REMOTE_USAGE.md), [DEMO_SCRIPT.md](DEMO_SCRIPT.md), [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) and [STATUS.md](STATUS.md).
