# ZeroSmChannel and Arbiter Hot-Path Tuning

## Bottlenecks Addressed

Profiling the zero-SM CUDA stream I/O path paired with the NVMe P2P arbiter and co-scheduled FP16 GEMM kernels identified four coupled hot-path bottlenecks:

1. **Per-CQE GPUDirect RDMA Flush Thrash**: `MultiDriveCpuP2P::reap()` called `cuFlushGPUDirectRDMAWrites()` on every reap iteration that harvested completions (often a single CQE at a time). On a busy host arbiter polling NVMe CQs, hundreds of thousands of `cuFlushGPUDirectRDMAWrites` driver calls stall submission/reaping and contend on internal CUDA driver locks.
2. **Per-Command MMIO Doorbell Writes and Hot-Path Integer Division**: `CpuP2P::submit()` wrote an uncached BAR0 submission-queue doorbell register (`*q->sq_db`) plus a full release fence for every individual 4 KiB command, and used hardware division (`%`, `/`) on hot submission and completion paths in `CpuP2P::submit()` and `MultiDriveCpuP2P::reap()`.
3. **Co-Scheduled GEMM `cuStreamQuery` Spin Contention**: Spinning on `cuStreamQuery` in `GemmState::sync()` floods the CUDA driver mutex from the GEMM timing thread, starving the arbiter's `cuStreamWriteValue64` and GPUDirect flush calls even when downstream GPU verification is disabled.
4. **Equal-Priority Stream Tail-Wave Lockstep and Kernel Arithmetic/Atomic Overhead**: Creating `ZeroSmChannel` CUDA streams at default priority (`0`) lets a full-SM `cublasGemmEx` workload starve small downstream verification kernels until GEMM reaches its final tail wave. Inside `consumer_verify_kernel`, 64-bit integer division/modulo for LBA advancement, 40-byte `Req` writebacks, and per-thread global `atomicAdd` add unnecessary SASS instructions, global memory traffic, and atomic serialization.

## Design Changes

- **Split Batching and Ordering Hooks on `Issuer` (`arbiter/issuer.h`, `arbiter/cpu_issuer.h`, `arbiter/nvme_p2p_issuer.h`)**:
  - `Issuer::flush_submit()` coalesces per-queue release fences and BAR0 SQ doorbell writes across all commands picked in one arbiter `step()`. `CpuP2P::reap()` also calls `flush_submit()` defensively at entry so direct callers outside `step()` remain safe.
  - `Issuer::flush_completions()` decouples GPUDirect RDMA visibility flushing from individual NVMe CQE reaps. `MultiDriveCpuP2P::reap()` marks `dirty_p2p_writes_`, and `serve()` / `serve_ordered()` invoke `flush_completions()` once strictly before advancing `cpl.tail` (`std::memory_order_release`).
  - `CommitRing<N>` separates `stage(seq, c)` from `should_publish()` and `publish(cpl)`. Ordered mode stages completions until a contiguous batch of `publish_batch` entries is ready, a partial wave drains (`head == next_seq`), or uncommitted ring occupancy crosses half capacity (`(next_seq - published) * 2 >= N`), flushing P2P writes once per published wave.
  - Hot-path modulo and sector-count divisions are replaced with conditional wraparounds and bit shifts when `lba_bytes` is a power of two.
- **High-Priority Channel Streams (`arbiter/zerosm_channel.h`)**:
  - `ZeroSmChannel` queries `cuCtxGetStreamPriorityRange()` and allocates `sub_stream_`, `wait_stream_`, and `comp_stream_` at the context's highest priority (`greatest_prio`) so lightweight DMA triggers and verification kernels preempt default-priority compute waves at wave boundaries.
- **Double-Buffered Blocking GEMM Event Sync and Coalesced Consumer Kernel (`arbiter/bench_multireader.cu`)**:
  - `GemmState` replaces busy `cuStreamQuery` polling with two alternating `CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING` events (`record(slot)` / `wait(slot)`), keeping one `batch = 4` GEMM group queued ahead of the event synchronization point so driver-lock contention vanishes without introducing an inter-batch idle bubble.
  - `consumer_verify_kernel` receives precomputed `sectors_per_4k_shift` and wrapped `lba_stride`, updates only `reqs[b].tag` and `reqs[b].lba`, and performs one `atomicAdd` per thread block for `verified_cnt`.
  - `bench_multireader` adds `--pattern seq|rand` (default `seq`) using a coprime per-reader LBA stride/offset schedule to evaluate uncollided random-4K SSD reads without power-of-two multi-reader NAND channel bank collisions.

## Prior-Art Comparison

| Technique | Established Systems Practice | Adoption Here | Why Not Direct Reuse |
|---|---|---|---|
| Batched SQ doorbells | SPDK queued SQ submission (`spdk_nvme_qpair_submit_request` doorbell batching); Linux `blk-mq` `bd->last` doorbell deferral (`block/blk-mq.c`); `io_uring_submit` batched SQE ring | Defer `*q->sq_db` and release fence into `CpuP2P::flush_submit()` once per arbiter `step()` | In-tree `CpuP2P` drives reserved BAR0 queues directly without SPDK or kernel `blk-mq` |
| Batched CQ / P2P visibility flush | NVIDIA GPUDirect RDMA `cuFlushGPUDirectRDMAWrites` / `cuFile` batched visibility barrier before notifying GPU consumers | Move `cuFlushGPUDirectRDMAWrites` to `flush_completions()` guarded by `dirty_p2p_writes_` | Must respect `CommitRing<N>` in-order `head == next_seq` drain and half-ring backpressure |
| High-priority GPU communication/I-O streams | NCCL proxy/communication streams allocated via `cuCtxGetStreamPriorityRange` to preempt dense compute kernels | Allocate `ZeroSmChannel` streams at `greatest_prio` | Keeps `ZeroSmChannel` portable within a single CUDA context before resorting to SM partitioning |
| Blocking CUDA event sync | CUDA `CU_EVENT_BLOCKING_SYNC` interrupt wait to avoid spin-polling CUDA driver APIs | Replace `cuStreamQuery` spin in `GemmState` with alternating `ev[2]` `CU_EVENT_BLOCKING_SYNC` events | `cuStreamQuery` spin stalled concurrent `ZeroSmChannel` driver calls via internal driver mutex contention |
| Warp/block-reduced GPU counters & strength reduction | Standard CUDA block aggregation and shift/add modular indexing | One `atomicAdd` per block + precomputed shift/add wrap in `consumer_verify_kernel` | General division/atomics were inherited from initial bring-up code |
