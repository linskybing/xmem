# Five-minute demo recording

Before recording, complete the locked preflight and short rehearsal in REMOTE_USAGE.md. Set the same fixed batch count for both arms so measured runs last approximately 30–45 seconds each. Open the dashboard and both terminal commands, use a new session name, and display only actual remote results in the recording.

| Time | Screen / operation | Narration |
|---|---|---|
| 00:00–00:30 | Dataset manifest, available VRAM | DEEP30M contains 30 million 96-dimensional FP32 vectors. Raw vectors total 11.52 GB, packed pages total 12.288 GB (11.444 GiB). Index and runtime memory also occupy VRAM. Show actual preflight/manifest or historical E11 capacity evidence. |
| 00:30–01:00 | Dashboard, hardware cards and data paths | GPU device versus process metrics, CPU machine versus process, Linux-visible SSD throughput versus logical application bytes. The benchmark has identical query, index, truth, batch, warmup and SSD range for both arms. |
| 01:00–02:00 | Terminal B baseline command, then dashboard | Run uring V2 Records. Observe live QPS, latency, page landing into pinned host RAM and record H2D. Pipeline overlaps stages. The final recall and sampled byte check indicate search validity. |
| 02:00–03:00 | Terminal B xmem command, then dashboard | Run xcache V2. GPU submits NVMe reads and caches pages in GPU VRAM. CPU setup and scoring remain. State the configured tiers: with `--l2-pages`, clean pages evicted from L1 may be kept in pinned host RAM (L2) and copied back by GPU threads; without it there is no host tier. Linux block throughput may remain low, while logical SSD requests continue increasing. |
| 03:00–04:30 | Final comparison and detail panel | Compare actual QPS, P50/P99, CPU seconds/10k (estimated), peak VRAM/RSS, SSD and host staging bytes/query, H2D and direct payload, recall. Show L1 hits/SSD reads including warmup; L1 hit rate unavailable; with an L2, show L2 hits and the L2 share of L1 fills. Say that the 10,000 queries repeat every 100 batches, which favours any cache. State cache size and pipeline. |
| 04:30–05:00 | Final result and role of optimizations | Conclude from the measured outcome, link it to data paths and source. Mention limitations: logical counters, observed peaks, possible sampling overhead and lack of separate physical DRAM/PCIe measurement. |

Commands (after setup from REMOTE_USAGE.md):

```bash
SESSION="demo-$(date +%Y%m%d-%H%M%S)"
sudo env LD_LIBRARY_PATH="$LD_LIBRARY_PATH" "$PY" runner.py --mode baseline "${COMMON[@]}" --confirm-raw --session "$SESSION"
sudo env LD_LIBRARY_PATH="$LD_LIBRARY_PATH" "$PY" runner.py --mode xmem "${COMMON[@]}" --confirm-raw --session "$SESSION"
```

## Evidence matrix

| Design claim | Supporting evidence | Limitation and interpretation |
|---|---|---|
| SSD-backed search works when full database cannot fit with index/runtime | Actual manifest, GPU capacity/available VRAM, both successful summaries, recall and check_bad=0. Historical E11 documents DEEP30M full-VRAM OOM under its earlier setup. | 12 GiB nominal VRAM alone is insufficient proof of OOM; use current available VRAM and manifest or prior experiment provenance. |
| Baseline uses host staging | host_staging_bytes, H2D payload, host_bytes/query, host_staging.h and read_uring.h | Logical vector payload accounting; includes different record gathering work, excludes other metadata, no physical memory-controller measurement. |
| xmem can bypass traditional host staging on SSD misses | GPU nvme_io source, xcache cursor, SSD reads and writes, logical direct payload, host staging zero for full-vector data | SSD misses only: with an L2, evicted pages and L2 hits do cross host RAM. CPU setup/scoring, metadata and final validation remain. Actual hardware DMA bytes unavailable. |
| Reduced host CPU overhead | Sampled process user/system time, CPU time/10k estimate, context switches if available, matched conditions | Process time excludes CPU interrupts and other kernel threads. Samples miss boundary work; compare only if measured data supports claim. |
| End-to-end performance improves | QPS, measured batch latency percentiles, stage times, recall/byte checks | Performance may improve or regress. xcache combines direct I/O, L1 caching, GPU planning and pipeline. Direct-only gpu arm can help isolate causes. Read/rerank stage boundaries differ. |

Fill after remote rehearsal: Baseline QPS [ ], xmem QPS [ ], baseline P99 [ ] ms, xmem P99 [ ] ms, baseline/xmem recall [ ]/[ ], CPU time per 10k [ ]/[ ], SSD payload/query [ ]/[ ], check_bad [ ]/[ ]. These placeholders are intentionally blank until actual matched runs complete.
