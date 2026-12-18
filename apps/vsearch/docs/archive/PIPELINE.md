# Two-slot uring pipeline

`VSEARCH_PIPELINE=1` selects V0 and is the default when unset. `VSEARCH_PIPELINE=2` selects V1 for scored `uring`. Both pages and records placement support regular files. Unsupported depths, backends and synthetic V1 runs fail before CUDA initialization.

```text
admit -> FAISS search -> candidate D2H event -> CPU plan -> offset H2D event
      -> one read coordinator -> ring CQEs -> staging H2D stream sync
      -> slot rerank -> slot result D2H event -> ordered verification/scoring/retirement
```

The main thread owns FAISS, CPU planning and scheduling. It keeps the V0 device-wide post-search barrier so candidate output is complete regardless of which streams the deployed FAISS build uses. This barrier can also wait for unrelated in-flight GPU work. The FAISS build and API were unavailable locally. No FAISS stream accessor is assumed. Slot transfers and rerank use each slot's nonblocking stream. Event queries occur only on events recorded after work on that same stream. The coordinator and any ring workers bind the same retained primary context explicitly.

A single reader owns the original ring set and shared host landing and optional gather buffers. The coordinator dispatches one stable plan and explicit device destination at a time. It publishes per-read byte counts once all CQEs have been consumed and staging H2D is complete. The scheduler launches rerank for that slot before dispatching the next ready read. It admits and prepares the next candidate batch once the previous batch has reached the reader and a slot is free. These dependencies permit overlap. Whether GPU work, transfers and storage operations overlap physically must be measured on the target machine.

The host scheduler keeps generations across warm-up and measured phases. It drains warm-up before setting the measured origin. Results can become ready independently and are retired in logical order. Each slot remains owned through result D2H, verification, recall and dump writes. After final drain the last slot stays available for sampled verification or the original final check.

On read or landed-copy failure, the ring slice stops issuing new requests and drains known CQEs. The reader waits for other slices and staged copies, and closes the ring set before releasing staging. A fatal submit/wait error can leave CQE state indeterminate. In that case the landing allocation and CUDA registration are retained until the process exits. The scheduler stops on an observed failure, joins the coordinator, and attempts to drain CUDA work before releasing slot allocations. GPU and kernel failure paths need integration tests.

## Measurement interface

V0 retains its stage definitions and TSV layout. V1 emits the same header and summary fields and writes `vsearch: pipeline_depth=2` to stderr. The workload and latency dump keep the existing units.

| Field | V1 definition |
| --- | --- |
| `arrival_ms` | Intended open-loop arrival relative to the measured window, or slot admission in closed loop |
| `start_ms` | Host FAISS search start relative to the measured window |
| `search_ms` | FAISS call and conservative device-wide completion barrier |
| `pages_ms` | Search completion to observed metadata readiness, including candidate D2H, planning, offset H2D, and scheduler polling |
| `read_ms` | Coordinator's elapsed reader call, including CQEs, gathering where applicable, and H2D synchronization |
| `rerank_ms` | Rerank submission through observed result D2H completion, including stream and scheduler wait |
| `total_ms`, `latency_ms` | Search start and intended arrival, respectively, through observed result D2H completion |
| `pages`, `drive_bytes`, `host_bytes` | Per-batch page-plan and original reader accounting |
| Summary seconds and QPS | Measured window start after warm-up drain through final measured retirement |

V1 stage clocks can overlap and cannot be summed to recover wall time. Diagnostics add retire-side work to the measured window. Final sampled or legacy verification is outside the measured window. Throughput includes the pipeline startup and drain and uses retired measured query count. Run performance comparisons without result dumps or explicit byte verification.

## Allocation estimate at the default workload

At dimension 96 with 1000 queries and 60 candidates, V1 keeps two separate destinations and two sets of slot metadata, with one FAISS index, one query buffer and one reader. The additional device payload is approximately 235.18 MiB in pages mode and 22.77 MiB in records mode. Two sets of pinned candidates, offsets and results add 2.06 MiB of pinned host payload. Pageable plans reserve up to 2.29 MiB per slot on a typical 64-bit Linux C++ ABI. These estimates exclude runtime allocations and allocator rounding. The deployment review gives the full calculation.

## Validation status

The scheduler header compiled on Windows with MinGW GCC 6.3 in C++14 mode and completed a three-batch smoke test driven by mock callbacks, including preparation during an earlier read. CUDA, liburing and GPU FAISS compilation and execution require the deployment environment.
