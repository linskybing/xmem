# xmem vector search implementation report

The local `baseline` branch contains independent P0 through P4 checkpoints based on audited revision `bb1880141775e4cce390abf9bc87fed4471a0cde`. V0 remains the default. The opt-in V1 scheduler supports scored `uring/pages` and `uring/records` with two batch slots. The Windows tests exercised dataset tooling, binary formats, scheduling and host worker ownership. Building and validating the actual GPU application remain deployment gates.

## Checkpoints

| Phase | Commit | Scope |
| --- | --- | --- |
| P0 | `b6986e6` | Opt-in result dumps, verification and allocation diagnostics |
| P1 | `e717442` | Dataset preparation, validation and unit tests |
| P2 | `530f18f` | Opt-in V1 pipeline and synchronization |
| P3 | `d0584fd` | Production scheduler and worker tests |
| P4 | Commit containing this report | Integration fixes and manual deployment |

Use `git rev-parse HEAD` and `git log --oneline bb1880141775e4cce390abf9bc87fed4471a0cde..HEAD` on the final checkout to resolve P4 and inspect the series.

## P0 review and result diagnostics

The comparator requires a valid version and shape, the complete expected sequence of batch and query keys, and one completion marker with no trailing data. It detects missing or duplicate query records and compares ordered candidates, Top-K IDs, missing positions, FP32 words and both recall values. Diagnostic dissimilarity tolerance is opt-in and applies only to finite distances. The C++ writer preserves signed zero, infinities and NaN payloads by copying bits.

Reference byte addresses derive from original vector IDs and the packed layout. Device reads use the actual rerank offsets and explicit destination, with ID, alignment and size checks before the copy. Packed V0 reads reference bytes from the first source. Staged verification follows the existing page-to-drive mapping and compares repeated valid occurrences independently in exhaustive mode. Verification status and allocation failures go to stderr. Explicit no-comparison, skipped and failed verification return nonzero. The application identifies full-vector VRAM, index loading and cloning, workspaces, staging and slot allocations as distinct stages; GPU memory figures are conditional on a successful diagnostic query.

P0 kept the V0 search order and synchronization. P4 tightened both legacy and opt-in verification bounds and made completed result dumps atomic. Dump paths must be new and on a filesystem supporting hard links. Failed verification, write, flush or close leaves no published TSV. A process interruption can leave a sibling `.partial` directory. A successful write retains the `vsearch-results-v1` format. [P0 interface and comparison examples](P0_VALIDATION.md)

## P1 dataset tooling

`prepare_dataset.py` accepts FP32 raw streams, fbin input, or independently seeded generated base and queries. It packs selected prefixes into the existing headerless 4096-byte layout, writes fbin queries and exact squared L2 truth, and optionally trains or loads compatible empty CPU IVF-PQ and writes sequential ID checkpoints. `--share-packed` shares a larger packed file where the smaller prefixes end on a full page. `--shared-training` trains on the largest prefix and builds its checkpoints with a single incremental add pass. Each prefix still has its own index and exact truth.

The manifest records provenance, generation seeds, row ranges, layout, training settings, artifacts, sizes and SHA-256 checksums. It is published last. Validation checks layout, data widths, padding, query and truth sizes, truth ID range and order, prefix associations and optional FAISS metadata. Index and truth consume the same packed snapshot. The packer matched the existing C++ repack layout byte for byte. P4 fixed the C++ repacker's treatment of a read error at an apparent EOF and left its output layout intact.

```sh
python3 apps/vsearch/prepare_dataset.py fixture ./fixture --without-index
python3 apps/vsearch/prepare_dataset.py validate ./fixture
```

For a scored fixture, omit `--without-index` and validate with `--require-index`. Production preparation requires an explicit L2 IVF-PQ configuration. The original dataset, preprocessing, query source, training procedure and IVF-PQ settings remain unknown. Large exact truth generation is CPU-intensive, and a populated CPU FAISS index retains its codes and IDs. [Production commands and disk and memory estimates](DATASET_PREPARATION.md)

## P2 architecture and ownership

```text
main thread    admit -> FAISS -> candidate D2H -> CPU plan -> metadata H2D
IO coordinator                                      -> CQEs -> staging H2D
slot stream                                                       -> rerank -> result D2H
main thread                                                                       -> verify/score/retire
```

The main thread owns FAISS and scheduling. One I/O coordinator owns the read call and the shared staging operation. The existing rings can service parts of the same batch concurrently. Their worker threads and the coordinator bind the retained primary CUDA context. Each slot owns a plan, candidate and result storage, offsets, a stream, completion event and distinct device destination. The other batch may prepare candidates during the active read. A ready rerank is submitted before dispatching the next ready read. Admission observes intended arrivals and free slots. Warm-up drains before the measured origin. Per-read CQE and H2D completion gates host staging reuse. Slot generation and ordered retirement protect device memory, metadata, and ordered scoring and dumps. The last logical batch stays available for the final sampled or legacy check.

FAISS and query initialization complete before scheduling. The main thread retains the audited post-search device-wide completion barrier because the deployed FAISS device-stream contract was unavailable locally. The barrier may also wait for unrelated work and can surface asynchronous errors from other streams. All slot transfers and rerank use explicitly ordered operations on one nonblocking stream per slot. Each candidate, metadata and result readiness event is queried only after recording it on the stream that enqueued the work. The coordinator releases its ownership only after the reader's staging-stream synchronization. This supports the intended dependencies without assuming default-stream behavior. Real physical overlap requires measurement.

The reader drains known CQEs after a page or transfer failure, waits for ring worker consumers and staged copies, then closes unusable rings. A fatal submit or wait error can leave some CQEs unobservable. That path retains the host landing address until process teardown to keep it out of reuse. On propagated failure the scheduler stops, joins the coordinator, and attempts to drain the CUDA context before releasing allocations. Real teardown after kernel and CUDA faults remains an integration risk.

V1 uses the existing TSV and latency-dump schema. Open-loop latency includes admission backpressure and ends when the host observes result D2H complete. Throughput includes measured startup and drain and uses the number of retired queries. Stage intervals can overlap. The phase-aware logical batch identifiers remain in result dumps. [Pipeline and metric definitions](PIPELINE.md)

## Allocation review

Use `dim=96`, `BATCH=1000`, `R=60`, `K=10`, 4096-byte pages, default chunk size 1024, and two slots in V1. The max plan has 60,000 candidate positions. The figures below are MiB of requested application payload. They exclude allocator rounding, CUDA and FAISS internal allocations, event and stream resources, worker stacks, liburing mappings and kernel accounting.

| Payload | V0 pages | V0 records | V1 pages | V1 records |
| --- | ---: | ---: | ---: | ---: |
| Shared page-aligned host landing, CUDA registered | 234.375 | 234.375 | 234.375 | 234.375 |
| Shared pinned record gather | 0 | 21.973 | 0 | 21.973 |
| Slot pinned candidates, offsets and results, all slots | 0 | 0 | 2.060 | 2.060 |
| Slot pageable plan and batch arrays, all slots | 3.509 | 3.509 | 4.578 | 4.578 |
| Device vector destinations, all slots | 234.375 | 21.973 | 468.750 | 43.945 |
| Device metadata, distances and results, all slots | 1.717 | 1.717 | 2.518 | 2.518 |
| Device total excluding shared query and FAISS | 236.092 | 23.689 | 471.268 | 46.463 |

- Each destination is `60000 * 4096` bytes in pages mode or `60000 * 384` in records mode. Records mode adds the same per-destination size as one shared pinned gather area.
- V1 pinned host arrays per slot total 1,080,000 bytes, from `60000 * (8+8) + 10000 * (8+4)`. V0 keeps those arrays pageable. A V1 plan reserves 2,400,000 bytes per slot given the usual 16-byte `pair<int64_t,uint32_t>` on 64-bit Linux. V0 plan capacities grow on demand. The table uses 65,536 entries for growth-based page, ID, slot and sort vectors, and 60,000 rank entries, for an illustrative fully populated libstdc++ V0 capacity.
- V0 allocates `60000 * (8+4+8+8) + 10000 * (8+4) = 1,800,000` device metadata bytes. V1 uses 1,320,000 per slot because the conventional reader consumes the plan on the host and requires no device page list.
- Shared CUDA query memory is `4*nq*dim` bytes for either version. Shared pageable query and truth data are `4*nq*dim + 8*nq*truth_k`, plus the same benchmark sample arrays. The shared landing uses the same registered range per ring. Default maximum chunks require 59 atomic counters and records mode also requires 60 offsets in the chunk-to-record table. FAISS allocations, io_uring registration and kernel pressure depend on the target.
- Compared with the audit's estimates, the implemented additions are about 235.18 MiB device in pages mode and 22.77 MiB in records mode, versus 235.41 and 23.00 MiB. Device arrays are based on the actual five V1 arrays per slot and absence of V0's device page list in V1. Pinned slot payload grows by 2.06 MiB versus the audit's 2.98 MiB. Pageable payload grows by about 1.07 MiB with the stated V0 capacities, and the combined additional host payload is about 3.13 MiB versus the audit's 4.23 MiB. V0 vector growth changes the exact host delta. None of the figures are measured high-water marks.

## P3 and P4 validation

| Status | Evidence |
| --- | --- |
| Locally tested | Final Python suite ran 23 cases, with 22 passes and the real FAISS test skipped. This includes 11 comparator cases, exact tiled truth against the scalar oracle, artifact validation and failure cleanup |
| Locally compiled and tested | Windows MSVC scheduler suite passed 108 schedule cases, 42 injected stage and drain failures, a warm-up boundary fault, stale generation and ownership tests, and real host worker publication and shutdown tests |
| Locally compiled and tested | Windows MSVC binary format suite passed source-reader overflow rejection, valid query/truth compatibility, exact FP32 encoding, aborted-dump cleanup and refusal to clobber other output |
| Locally compiled and tested | MinGW smoke programs passed serializer output, byte-for-byte repack including a partial last page, and the three-batch scheduler smoke. The final dataset packer again matched the updated C++ repacker |
| Mock-tested | FAISS config and incremental adds, logical GPU and storage stage completion ordering, backpressure, failure scenarios and final slot ownership |
| Source-reviewed | P0 through P4 aggregate diff; staged reader, CUDA stream and context, FAISS ownership, range and size checks, error handling and resource destruction |
| Attempted, blocked | Existing Host Self-test build stopped at Linux `dirent.h` on Windows. Two initial MSVC environment invocations failed due to shell quoting and were retried with temporary command files |
| Requires the deployment environment | GPU application and Scatter Test compilation, real FAISS training and GPU cloning/search, CQEs and registration under actual io_uring, CUDA event ordering and cleanup, scored V0/V1 equivalence and real OOM |
| Requires target measurements | Throughput and latency, stage overlap, actual memory high-water marks and capacity limits |

P4 also hardened manifest prefix associations and explicit metric configuration, added a FAISS-gated real training regression, tested atomic dump publication, and preserved integer-safe runtime range and header bounds. See the full command log, device deployment and stages for profiling coordination. [Commands and results](LOCAL_VALIDATION.md) [Manual deployment](DEPLOYMENT.md)

## Aggregate file inventory

All paths below are relative to `apps/vsearch/`.

Modified existing files:

- `data.h`
- `host_staging.h`
- `pages.h`
- `read_uring.h`
- `read_vram.h`
- `vsearch.cu`

Added files:

- `DATASET_PREPARATION.md`
- `DEPLOYMENT.md`
- `IMPLEMENTATION_REPORT.md`
- `LOCAL_VALIDATION.md`
- `P0_VALIDATION.md`
- `PIPELINE.md`
- `allocation_diagnostics.h`
- `compare_results.py`
- `diagnostics.h`
- `pipeline_cuda.cuh`
- `pipeline_schedule.h`
- `pipeline_worker.h`
- `prepare_dataset.py`
- `test_compare_results.py`
- `test_formats.cpp`
- `test_pipeline.cpp`
- `test_prepare_dataset.py`
- `uring_coordinator.h`

## Priority order on the deployment machine

1. Build the audited baseline and final executable, check dependency resolution, then run Host Self-test, Scatter Test and the applicable new tests.
2. Train and validate the scored fixture. Compare V0 VRAM, staged pages and staged records exactly. Preserve exhaustive verification output.
3. Compare both V1 placements with V0 and test startup, drain, failure handling, context binding, ring registration, open-loop scheduling and warm-up.
4. Verify ownership and provenance of the 10M and 40M workloads. Validate each exact prefix.
5. Demonstrate fitting VRAM, the OOM specifically at full-vector allocation, and successful V0 and V1 reads of the same larger workload.
6. Run equivalent V0/V1 measurements and agree with the profiling teammate on treatment of overlapping stage durations, host observation delay and external trace identifiers.

The implementation and tests stayed in the Windows workspace and temporary directories. Remote execution, dataset downloads, dependency installation, raw-device operations and pushes were outside this run.
