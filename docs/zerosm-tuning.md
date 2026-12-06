# Arbiter hot path and the zero-SM channel

## Doorbells

`submit()` only writes SQ entries. `step()` calls `Issuer::kick()` once after a poll's batch, and only if the batch sent
anything; `QueuePair::kick()` (`arbiter/queue_pair.h`) writes each queue's tail once, after a release fence. The
emulated issuer starts its staged copies there. The same deferral as SPDK's queued submission and blk-mq's `bd->last`.

## GPU write flush

On a GPU without GPUDirect RDMA write ordering, a completion can reach the host before its data reach VRAM.
`CpuP2P::reap` calls `cuFlushGPUDirectRDMAWrites` before it returns any completion, so every consumer sees a completion
only after its data: `serve()`, `serve_ordered()`, `serve_live()` and the zero-SM channel behind them.
`MultiDriveCpuP2P::reap` takes the completions of all its drives first (`take_unflushed`) and flushes once
(`flushed`): one flush covers every drive writing into the current context's GPU. `tools/rules.sh` checks this
structure; `ARB_FLUSH=0` (`arb_server` only) skips the flush to time it by its absence.

## Zero-SM channel and the co-scheduled GEMM

- `ZeroSmChannel` creates its streams at the context's greatest priority, so its copies and verification kernels are
  scheduled ahead of default-priority compute (the co-GEMM) at block boundaries.
- `GemmState` waits on two alternating blocking-sync events, one batch queued ahead, instead of spinning on
  `cuStreamQuery`, whose driver lock the arbiter's calls also need.
- `consumer_verify_kernel` takes the next LBA from a precomputed stride and a shift instead of divisions, and adds to
  the verified count once per block.
- `--pattern rand`: each reader steps through its blocks with a stride coprime with their count from its own offset,
  so every block is read once per pass, in scattered order.
