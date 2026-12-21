# VSearch demo repository audit and implementation plan

Audit at `xmem-opt`, `0792c54a2d5614a6c184b44448d2da8780964b79`. Initial working tree contained team handoff `lch-handoff.md` (untracked). Preserve it.

| Finding | Evidence and status |
|---|---|
| Both arms in same binary | Confirmed by Source Code: `vsearch.cu` dispatches vram, uring, cpuq, gpu, xcache, arb, arbz, skip; Makefile vsearch target links FAISS and liburing. Older final baseline binary has different supported arms. |
| Mode selection | Confirmed by Source Code: CLI ARM FIRST LEN, VSEARCH_PIPELINE=1/2, VSEARCH_COPY=pages/records for uring, VSEARCH_FILE for regular-file uring. PIPELINE=2 overlaps two batches; gpu and xcache supported, xcache closed loop. |
| Page/record staging | Confirmed by Source Code: pages.h, read_uring.h, host_staging.h, pipeline_cuda.cuh. CPU deduplicates pages and records; pinned page landing and optional record gather then H2D. Logical host bytes = 2×page bytes or page bytes + 3×record bytes. |
| Direct GPU arm | Confirmed by Source Code: read_gpu.cuh, opt/pipeline_gpu.cuh, include/xmem/nvme.cuh. CPU page plan followed by GPU-submitted NVMe reads into GPU memory. Linux block stats do not account for these queues. |
| xcache | Confirmed by Source Code: opt/xcache.cuh constructs device(n1, 0, ...), GPU cursor page lookup, warp coalescing, persistent L1, zero L2 slots, no CPU page plan, FAISS/fetch overlap. CPU setup and scoring remain. Default 4 GiB L1, 2048 fetch threads, 128 block, chain=gpu; chain=host retries evictions. Newer fetch overlap 2/3 and replicated multi-drive support exist. |
| Stats | Confirmed by Source Code: include/xmem/cache.cuh has L1_HITS, L2_HITS, SSD_READS, SSD_WRITES. xcache reports final L1 hits, SSD reads/writes, retries including warmup; per-batch SSD reads already reported. Cache rate has no reliable denominator (hit semantics include cache accesses, misses count physical reads). No exposed eviction/migration/queue occupancy counters. |
| Output | Confirmed by Source Code: run_measurements prints TSV per measured batch, summary percentiles, recall and sampled final byte-check bad; window_start_epoch on stderr. stdbuf -oL enables live reading. xcache read time includes fetch/flush/rerank and may include wait; pages_ms=0 reflects no host plan. |
| Dataset | Confirmed by Documentation: docs/DATASET.md, experiments/deep_scalability.example.json: DEEP30M 30,000,000 × 96 FP32, 10/page, 12,288,000,000 packed bytes, shared packed/data, index-30000000/data, queries/data, truth-30000000/data. Actual manifest/index and files require remote verification. |
| Backing | Confirmed by Documentation: handoff documents SN850X 100M copy at 8 GiB. Current opt/twossd.sh and xmem-opt-notes.md v21/v22 explicitly use 30M prefix of the 100M copy. Requires Remote Verification: safe label, byte range, exact content, ownership, permissions, controller health. Never use system SSD xmem partition. |
| Historical results | Confirmed by Documentation: handoff v7 E16 10M/100M xcache V2 vs uring V2 Records +39.8%/+5.4%, distinct from Jessie file-backed E13. Current v21 documents 30M single/dual SSD comparisons and v22 CPU contention. Actual remote logs unavailable. |
| Reusable tools | Confirmed by Source Code: experiments/common.py box_lock, Deadline, run_command and group cleanup, collect_results.py TSV schemas/parser, workloads.py dataset validation, prepare_queries.py prefix extraction; sample_memory.py per-sample subprocesses; opt/cpusample.py schedstat; opt/METRICS.md semantics. Suite owns its lock and validates baseline-specific modes. |
| Hardware counters | Requires Remote Verification: NVML, /proc CPU/RAM/process/diskstats visibility, sampling overhead. Missing / Unsupported: reliable DRAM bandwidth, physical direct DMA bytes, true device-wide NVMe traffic for GPU queues, cache eviction/migration/lookup counts. |

## Plan

All implementation files under demo/; no search/core changes. Each row includes objective/approach, files, dependencies, acceptance and risk. See STATUS.md for current state.

| ID | Objective / approach | Files | Dependencies | Acceptance | Risk |
|---|---|---|---|---|---|
| M01 | Source and documentation audit | IMPLEMENTATION_PLAN.md | repository | findings traceable | older handoff |
| M02 | Linux procfs + optional persistent NVML | hardware.py | M01 | deltas, null on missing, process vs system | permissions, missed peaks |
| M03 | Parse incremental TSV, reuse schemas | metrics.py | M01 | live/final progress, malformed output rejected | buffering |
| M04 | Existing logical counters and final cache stats | metrics.py | M03 | no invented cache/hardware numbers | stage semantics |
| M05 | Loopback stdlib HTTP + offline dashboard | monitor.py, index.html | M02–04 | live and replay, comparison, retained results | browser rendering |
| M06 | Configurable fixed-batch supervisor | runner.py, run_demo.sh | M01–04 | matched config, stdout/stderr, dry-run | duration varies |
| M07 | Compare same-session results and export | runner.py, dashboard | M06 | final QPS, latency, resource/data counters | sampled CPU/VRAM |
| M08 | Reuse lock and cleanup, fail closed on raw config | runner.py | M06 | no nested lock, no raw writes, owner confirmation | device identity changes |
| M09 | Unit/API/mock and regression checks | test_demo.py | M02–08 | Windows tests and shell syntax | Linux-only behavior |
| M10 | Deployment/preflight/cleanup instructions | REMOTE_USAGE.md, README.md | M06–09 | copyable commands | remote paths unknown |
| M11 | Five-minute recording and evidence | DEMO_SCRIPT.md | M05–10 | timing and claim limitations | actual results pending |
| M12 | Continuous system-wide monitoring, independent of session lifecycle; reuse running samples and hand off monotonic counter baselines | hardware.py, monitor.py, runner.py, index.html, test_demo.py, README.md, IMPLEMENTATION_PLAN.md, STATUS.md, REMOTE_USAGE.md | M02–09 | IDLE metrics without session, fresh live telemetry after completion, preserved exports/replay, bounded fallback, lifecycle and cleanup tests | NVML/procfs visibility, device resets, real Linux shutdown and monitoring overhead require remote validation |

### M12 implementation design

The existing runner already samples hardware once per configured interval and atomically publishes state.json and samples.jsonl. Its per-run sampling and export remain the owner of measurements during a fresh active run. The monitor has a single background thread that samples locally before/after runs and reads the current runner's published hardware snapshot while running; no accelerator or benchmark lock is used by the server. Hardware sampling uses procfs and persistent NVML, with bounded low-frequency nvidia-smi fallback. Exact /proc/diskstats device counters are retained individually so a monitor can select a different device from the runner without another hardware query. Only NVMe namespaces are displayed by default.

The counter baseline includes the same-boot identifier and monotonic sampling timestamp. A recent runner baseline can seed the idle collector when the run finishes. First samples, counter resets, old snapshots, and different boots require fresh valid counter pairs. The top-level live telemetry and the experiment's recorded samples retain their separate source and clocks; stale runner state falls back to idle collection. The existing TSV/summary parser requires no changes. Historical state.json retains its schema, with new hardware metadata added, and older sessions remain readable.
