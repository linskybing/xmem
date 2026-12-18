# Arbiter hot path and the zero-SM channel

## Doorbells

`submit()` only writes SQ entries. `step()` calls `Issuer::kick()` once after a poll's batch, and only if the batch sent
anything; `queue_pair::kick()` (`include/xmem/nvme/queue_pair.h`) writes each queue's tail once, after a release fence. The
emulated issuer starts its staged copies there. The same deferral as SPDK's queued submission and blk-mq's `bd->last`.

## GPU write flush

A completion can reach the host before its data reach VRAM. The GPU's write-ordering attribute orders peer writes into
the GPU, not a data write against its completion, which goes to host memory, so the issuer flushes wherever the GPU
offers the host flush (`CU_FLUSH_GPU_DIRECT_RDMA_WRITES_OPTION_HOST`), whatever the ordering attribute says; a GPU
without the flush must report owner ordering, or the issuer refuses to start (it then runs without a flush: check
`flushes` in the program's output). Host-memory extents never flush (no peer write to the GPU). With the flush on,
`CpuP2P::reap` may hold a completion up to one flush time to share a flush (`FlushHold`): arb_server's path changes too,
so compare `arb_server` numbers across this change only through a same-session `ARB_FLUSH=1` / `0` pair.
`CpuP2P::reap` calls `cuFlushGPUDirectRDMAWrites` before it returns any completion, so every consumer sees a completion
only after its data: `serve()`, `serve_ordered()`, `serve_live()` and the zero-SM channel behind them.
`MultiDriveCpuP2P::reap` takes the completions of all its drives first (`take_unflushed`) and flushes once
(`flushed`): one flush covers every drive writing into the current context's GPU. `WaveIssuer` takes them with
`take_each` (keyed by queue and command id) and counts them inside `WaveDone::count`, whose flush runs before any
`done[w]` is written. `tools/rules.sh` checks this structure; `ARB_FLUSH=0` (`arb_server`, `bench_multireader`,
`bench_wave`) skips the flush to time it by its absence or to test that the content check would see stale data.

The relay arm (`wave_relay.h`, `bench_wave` with `WAVE_RELAY=1`) runs no host flush: its CQs are in VRAM, so a command's
payload and its CQ entry are posted writes of one PCIe function to the GPU's BAR1, and the payload arrives first. Two
conditions: the drive does not write CQ entries with Relaxed Ordering (`RlxdOrd-` in the `DevCtl` line of `lspci -vv`
rules it out), and the GPU orders peer writes itself or flushes them behind a stream wait (`CpuP2P` refuses one that does
neither). The content check of `bench_wave` is the test of both.

## Zero-SM channel and the co-scheduled GEMM

- `ZeroSmChannel` creates its streams at the context's greatest priority, so its copies and verification kernels are
  scheduled ahead of default-priority compute (the co-GEMM) at block boundaries.
- `GemmState` waits on two alternating blocking-sync events, one batch queued ahead, instead of spinning on
  `cuStreamQuery`, whose driver lock the arbiter's calls also need.
- `consumer_verify_kernel` takes the next LBA from a precomputed stride and a shift instead of divisions, and adds to
  the verified count once per block.
- `--pattern rand`: each reader steps through its blocks with a stride coprime with their count from its own offset,
  so every block is read once per pass, in scattered order.

## Arbiter threads

`bench_multireader` runs `ARB_WORKERS` arbiter threads (default one per drive). Thread w serves readers w, w + W, ...
with its own `Wfq` and its own `MultiDriveCpuP2P` on queues `w x ARB_QUEUES` past the first isolated id of every drive,
as SPDK gives each thread its own queue pair: no lock and no shared queue between threads; each reader's ring and commit
ring belong to one thread. Fairness holds among one thread's readers, per drive. With several drives a thread keeps one
fair queue per drive (`DriveQueues`), each capped at its queues on that drive (`ARB_QUEUES x ARB_QDEPTH`): a command
waits for room on its own drive only, so a slow drive, or a wave whose blocks crowd one drive, does not hold the slots
of the others. `ARB_WORKERS x ARB_QUEUES x ARB_QDEPTH` is the depth per drive.
