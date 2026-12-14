# Conventional vector-search experiments

Run these scripts manually on the Linux GPU machine from the deployed repository. They use the existing scored `vsearch` executable and regular-file datasets. The five modes are VRAM, V0 Pages, V0 Records, V1 Pages and V1 Records. V0 and V1 set `VSEARCH_PIPELINE=1` and `2`. VRAM uses depth 1 and reports `packed` placement.

## Commands and execution order

Use Bash, Python 3.11+, Git, `nvidia-smi`, and an existing Linux build with CUDA, GPU FAISS and liburing. Correctness fixture generation also needs NumPy and CPU FAISS in the selected Python environment. The packed file filesystem must support direct I/O. The harness preserves settings such as `LD_LIBRARY_PATH` and `CUDA_VISIBLE_DEVICES`. [Build and deployment](../DEPLOYMENT.md) · [Dataset formats](../DATASET_PREPARATION.md)

```bash
export EXPERIMENT_PYTHON="$HOME/vsearch-baseline/.venv/bin/python"
x=apps/vsearch/experiments

# Preview the plan without a lock, subprocess searches, or output files.
bash "$x/run_all.sh" --dry-run --profile quick --all

# Run correctness and check DEEP10M with a short benchmark first.
bash "$x/run_all.sh" --profile quick --max-runtime 1800 correctness benchmark

# Run formal timings, then the sweeps and sampling.
bash "$x/run_all.sh" --profile full benchmark batch-sweep io-sweep
bash "$x/run_all.sh" --profile full --max-runtime 28800 qps-sweep memory
```

Use formal baseline throughput to choose the offered rates before E07. Run E11–E13 when the larger input sets are confirmed, then coordinate E14–E16 with teammates. The full profile is the default. `run_all.sh` requires group names or explicit `--all`. Every group also has a standalone script. For example:

```bash
bash "$x/run_benchmark.sh" --profile full --repetitions 7 --nprobe 96 --run-timeout 600
bash "$x/run_qps_sweep.sh" --profile full --rates 4000,9000,12000,18000,36000
```

Use `--help` for all parameters. Fail-fast is the default. `--continue-on-error` runs independent work and returns nonzero if a required step failed. Comparisons with failed prerequisites are recorded as skipped. `--max-runtime` covers the invocation's scheduling and active commands, and `--run-timeout` limits each workload command, both in seconds. Process termination and result collection can extend wall time beyond the deadline.

Resume with the printed session directory's basename and the original options:

```bash
bash "$x/run_all.sh" --profile full --resume vsearch-XXXXXXXX --max-runtime 21600 \
  benchmark batch-sweep io-sweep
```

Resume reuses successful matching attempts, including expected full-vector OOM and expected argument rejection. Matching uses source and executable identity, dataset file identity, configuration and the recorded runtime environment. Failed, interrupted, skipped and changed attempts get new directories. Dry-run previews the requested plan and can use declared sizes when inputs are unavailable on the local host.

## Experiment IDs and workload

| ID | Entry point | Quick | Full |
| --- | --- | --- | --- |
| V12 | `run_correctness.sh` | Fixture generation and validation, 5 searches and 6 exact comparisons | Same |
| V13 | `run_correctness.sh` | 25 stress searches, 2 sampled searches, 1 default-depth search, 3 expected rejections and 33 exact comparisons | Same |
| E01/E02 | `run_benchmark.sh` | 5 searches, 10 measured batches each | 25 searches, 100 measured batches each |
| E03 | `run_batch_sweep.sh` | Up to 35 searches, one pass through up to 1,000 query rows each | Up to 175 searches, one pass through up to 10,000 rows each |
| E04/E05/E06 | `run_io_sweep.sh` | 36 searches, 10 measured batches each | 180 searches, 100 measured batches each |
| E07 | `run_qps_sweep.sh` | 25 searches, 3,601 measured batches each | 125 searches, 10,801 measured batches each |
| E08/E09/E10 | `run_memory.sh` | 5 sampled searches, at least 100 measured batches each | 5 sampled searches, at least 500 measured batches each |
| E11/E12/E13 | `run_scalability.sh` | Per dataset, 1 capacity probe, 4–5 correctness searches and 4–5 timing searches | Same probe and correctness searches, 20–25 timing searches |
| E14/E15 | Team profiling | Coordinate stage and overlap traces | Team-dependent |
| E16 | Team comparison | Coordinate conventional and xmem workloads | Team-dependent |

E07 quick has roughly 16 minutes of scheduled arrivals at the default rates. Full has roughly four hours before overload drain, warm-up, initialization and other groups. Allow the machine reservation and timeout to cover them.

- **V12/V13.** The fixture uses batch size 1, 60 candidates and nprobe 1. Exhaustive byte verification and the exact comparator check IDs, FP32 distance bits, missing positions and recalls. The comparator walks both warm-up and measured batches and checks query cycling. The harness checks the dump header, measured sequence, summary counts, open-loop arrivals and byte-check diagnostics. V13 covers 1, 2, 3, 7 and 8 measured batches, up to 3 warm-up batches, both arrival modes and 1–2 rings. It checks sampled verification with fixed registration off and chunk size 1, default pipeline depth and unsupported configurations. The controlled short-read exercise and scheduler fault injection remain in the Linux deployment workflow. [Deployment gates](../DEPLOYMENT.md) · [Comparator format](../P0_VALIDATION.md)
- **E01/E02.** Full defaults use batch 100, 60 candidates, nprobe 128, warm-up 5, measured 100, five repetitions, closed loop, fixed buffers off, one ring, 256 entries per ring, chunk 1024 and polling off. Quick uses warm-up 2 and one repetition. A seeded shuffle rotates mode positions and reverses on alternate passes. CLI flags override the corresponding common `VSEARCH_*` numeric settings. The harness clears inherited `VSEARCH_*`, `XMEM_*` and `ARB_*` before populating controlled values. Empty `VSEARCH_VERIFY`, `VSEARCH_RESULT_DUMP` and `XMEM_LAT_DUMP` disable explicit verification and dumps. The legacy final-batch check still runs after the executable captures measured elapsed time. Standard scored recall and benchmark TSV output remain enabled.
- **E03.** Batch sizes are 32, 64, 100, 128, 256, 512 and 1,000. Each size uses the longest prefix within `--sweep-queries` divisible by that batch size. A measured query cycle touches every row in the prefix once. Larger batches can have fewer latency observations or a shorter prefix, and warm-up can rotate the starting block by more rows. Set `--sweep-cycles` for extra full passes. The suite writes matched query and truth prefixes and reads the original base and index.
- **E04–E06.** The four io_uring modes share one baseline, then vary one knob at a time. `--depths` sets `VSEARCH_DEPTH` in entries per ring. `--ring-counts` sets `VSEARCH_RINGS`, and `--chunks` sets `VSEARCH_CHUNK` in pages per staged copy. Pipeline depth follows the mode. Registration fallback is captured when the executable reports it.
- **E07.** The default 4,000, 9,000, 12,000, 18,000 and 36,000 offered queries per second span plausible below, near and above saturation based on preliminary figures. Recenter them after E01/E02. Every rate uses the same batch count, sized using the minimum tail sample count and the requested offered duration at the highest rate. P999 uses batch observations, and quick tail estimates are coarse. Latency includes scheduled arrival delay. Achieved QPS includes draining the offered workload. The application emits completion counts and arrival/start timestamps. Internal queue occupancy, drop and backpressure counters are unavailable, so the CSV reports observed delays and delayed batch counts as queueing indicators.
- **E08–E10.** Pre-launch `nvidia-smi` gives device-wide baseline memory. GPU device/process memory and Linux `VmRSS`/`VmHWM` are sampled while the process runs. `--gpu` selects the physical GPU index or UUID and must match logical CUDA device 0 used by vsearch. `--sample-ms` sets the requested interval. Probes take time, samples can miss spikes, and unavailable readings stay blank. Search-phase samples use the measurement epoch and rounded application elapsed time. The launch-to-window timing includes initialization and warm-up. The application exposes no standalone initialization timer. Telemetry can affect these measurements.
- **E14/E15.** Use the measurement marker, batch TSVs and run manifests. Coordinate traces of FAISS, candidate transfer, planning, io_uring, H2D and rerank. Record profiler/version, options, timestamp mapping, batch or stream IDs, software/hardware configuration, data provenance, storage/cache state and profiling overhead. V1 stage durations can overlap. Establish overlap from measured traces. [Pipeline clocks](../PIPELINE.md)
- **E16.** The xmem teammate supplies commit/build configuration, exact argv and environment, dataset/index/query/truth identities, placement and concurrency, measured workload and warm-up, arrival rates, raw logs and metric definitions. Match those settings in the conventional runs and document metric differences. This suite executes only conventional vsearch.

## Dataset configuration and scalability

The [DEEP scalability preparation guide](../DEEP_SCALABILITY.md) produces a validated `scalability.json` with six nested prefixes. Its [example configuration](deep_scalability.example.json) gives the schema, logical ranges and initial VRAM predictions.

The single-dataset groups default to the supplied DEEP10M files under `$HOME/deps/data`. Override with `--dataset path.json`. To test capacity, pass one or more `--scale-datasets path.json` options. Each scalability file can contain one object or an array of objects. Example fitting input:

```json
{
  "name": "DEEP10M",
  "rows": 10000000,
  "dimension": 96,
  "packed": "$HOME/deps/data/deep10M.packed",
  "index": "$HOME/deps/data/deep10M.ivf65536_pq32.faissindex",
  "queries": "$HOME/deps/data/query.public.10K.fbin",
  "truth": "$HOME/deps/data/gt10M-top100.bin",
  "first": 0,
  "length": 4096000000,
  "query_count": 10000,
  "vram": "fit"
}
```

Paths can be absolute, home-relative or relative to the configuration file. The optional `query_count` supports offline planning and is checked against real headers. Validation covers regular files, minimum size and 4 KiB range alignment, query/truth format sizes and dimension/count agreement, and ground truth k of at least 10. Supply the corresponding FAISS index and truth for the exact logical vector range. The harness records file metadata and trusts the declared FAISS index cardinality and provenance. It does not hash multi-gigabyte artifacts or inspect serialized FAISS internals.

Add verified larger entries and set `"vram": "oom"` if full-vector allocation is expected to fail. `"auto"` accepts success or a confirmed full-vector CUDA OOM.

```bash
bash "$x/run_scalability.sh" --dry-run --profile full --scale-datasets ./capacity.json
bash "$x/run_scalability.sh" --profile full --scale-datasets ./capacity.json
```

E11 records the largest observed fitting and smallest observed non-fitting byte range among supplied inputs. The FAISS footprint and available memory affect this boundary. OOM acceptance requires the `vram_reader::all_ full-vector database allocation` stage and the CUDA allocation error on the same line. CPU FAISS loading, GPU FAISS cloning, FAISS search/workspace, invalid inputs and other failures have separate classifications. E12 compares exact dumps and uses sampled byte checks. On fitting sets it uses VRAM as the reference. Above capacity it uses V0 Pages for the staged comparisons and the dataset truth for recall. E13 produces timings with explicit correctness diagnostics disabled. DEEP40M and DEEP100M files are unconfirmed. Missing scalability inputs are recorded and skipped. The suite never downloads, generates or copies a large base dataset.

## Safety and outputs

`common.sh` provides the shared Bash entry point. `common.py` supplies dataset and executable checks, lock ownership, environment isolation, process supervision, timeouts and logging. A real invocation atomically creates `/tmp/sky-box-lock` before launching GPU or SSD experiments. An existing lock stops the invocation and is preserved. The supervisor releases only its own lock after active child cleanup on normal exit and handled INT, TERM and HUP. An uncatchable kill can leave the directory behind. Coordinate with the lock owner in that case.

The suite uses regular files and performs no raw-device I/O, SSH, sudo, package installation or global tuning. Keep data immutable while the suite runs. Agree on storage/cache conditions and machine reservation. VRAM loads vectors during setup and io_uring uses direct reads during search. GPU clocks, thermals, other users and FAISS nondeterminism can affect comparisons. Preserve the software and dataset provenance with the logs.

Every session is below `$HOME/vsearch-baseline/experiments/`. The existing correctness directories are untouched. Each attempt under `runs/` preserves effective settings, dataset metadata, argv, `command.sh`, raw stdout/stderr, timestamps, exit code, status and requested dumps or samples. Each invocation preserves Git commit, dirty status, tracked diff, executable identity, system observations and events. Use `collect_results.py SESSION` with the suite's Python to reparse into a new output directory.

| File | Contents |
| --- | --- |
| `runs.csv` | Per-attempt configuration, status, counts, elapsed, QPS, latency, stages, recall, byte movement, telemetry and allocation attributes where reported |
| `batch_metrics.csv` | Measured batch rows, including timing, bytes and recall |
| `summary.csv` | Median, sample standard deviation, minimum and maximum across comparable successful runs. Variability is blank for a single run |
| `correctness.csv` | Explicit byte-check counters and exact comparison outcomes |
| `speedup.csv` | Ratios of median achieved QPS over VRAM and of V1 over the matching V0 copy mode |
| `failed_runs.csv` | Failed or incomplete attempts |
| `capacity.json` | Scalability probe outcomes and observed bounds |

Unavailable measurements remain blank. The logs retain registration fallback, probe warnings and individual raw samples. A search missing the expected measured rows, window marker or required dump cannot count as successful. [Application timing definitions](../PIPELINE.md)

## Local validation

```bash
for script in apps/vsearch/experiments/*.sh; do bash -n "$script" || exit; done
python -B -m unittest discover -s apps/vsearch/experiments -p 'test_*.py' -v
python -B -m unittest discover -s apps/vsearch -p 'test_*.py' -v
bash apps/vsearch/experiments/run_all.sh --dry-run --profile quick --all
```

The local tests use synthetic logs and tiny regular files. The Linux process-group test is skipped on Windows. Linux signals, lock integration on the shared machine, real CUDA/FAISS/io_uring searches, device sampling and physical OOM attribution still need target validation. No GPU experiments were executed during development.

## Deploy through Git Bundle

On Windows, after the experiment commit is on `baseline`, use a unique bundle path and create an incremental bundle from the validated commit:

```powershell
$base = 'a43a14e2b500434d5f368535ec942c11df2d71b2'
git bundle create ..\xmem-experiments.bundle "$base..baseline"
git bundle verify ..\xmem-experiments.bundle
```

Transfer the bundle yourself using the approved method. On Linux, verify the local checkout and bundle before fast-forwarding:

```bash
cd "$HOME/vsearch-baseline/final"
git status --short
git bundle verify /path/to/xmem-experiments.bundle
git fetch /path/to/xmem-experiments.bundle refs/heads/baseline
git log --oneline HEAD..FETCH_HEAD
git merge --ff-only FETCH_HEAD
```

Use `git bundle create xmem-full.bundle baseline` if the target lacks the validated prerequisite. The existing executable from the validated base can run this suite because the search implementation is unchanged. If rebuilding, reuse the installed dependency paths. [Manual build commands](../DEPLOYMENT.md)
