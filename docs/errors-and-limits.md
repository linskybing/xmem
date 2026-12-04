# Errors and limits

## Errors

- The first failed command's status stays in the cache; check `xmem::error` or `store::error()` after your kernels.
- A read that fails after two retries leaves its page bad: served until it leaves L1, then dropped.
- A write that fails leaves its page dirty, and `xmem::flush` tries it again; except a write from VRAM (no host tier,
  or no L2 slot free to take the page): that page is dropped, and `xmem::error` reports the failure.
- A command with no completion within `XMEM_TIMEOUT_NS`, or a completion for an unknown command, marks its queue dead:
  new commands on it fail at once, slots the SSD may still access are never reused, and the controller needs a reset.
  Commands already sent still wait for their completions, each up to `XMEM_TIMEOUT_NS`; after a completion for an
  unknown command the reaper stops at that entry, so those behind it return `TIMEOUT` only after that wait.
- After an error, eviction may drop dirty pages unwritten, and a warp that finds no free slot for `XMEM_TIMEOUT_NS`
  gives up: its access changes nothing and `cursor::page` returns `nullptr`.
- An index past the array changes nothing and reports `OUT_OF_RANGE`.

## Limits

- Pinned VRAM is bounded by BAR1: 256 MiB without Resizable BAR.
- At most 8 SSDs and 16 queues over all of them; each SSD holds an equal share of the array, on logical blocks of
  one size, and VRAM and host RAM are pinned once per SSD.
- Bus addresses go through the DMA API, but only systems without an IOMMU have been tested.
- A controller reset deletes the GPU's queues.
- On an H100 host with three SSDs, threads waiting in `nvme_take` for completions not yet posted once hit the command
  timeout when many waited at once (8 blocks of 63 threads per SSD); the stream-ordered path (`nvme_wait`, then take)
  never did. Cause not found; not re-tested since every waiting thread takes completions.
- With fewer L1 slots than warps using the cache, warps wait for slots.
- Open: cursor reads by groups of one warp (tests/cache_soft.cu `walks`, 1024 x 128 threads, L1 a quarter of the
  pages) hung on a V100 in 3 of 3 runs once a plain-write branch was compiled into the same kernel, with main's cache
  as well; the cause is not found yet. Until it is, keep cursor reads and plain accesses of parted groups in separate
  kernels.
- A read sent ahead keeps its slot, and any warp that needs its page waits, until the sender's `finish()`; a sender
  that uses the cache before then (other than pages its cursor holds) can wait on itself forever. Its command id is
  free once a thread takes its completion: any thread waiting on that queue, or the sender in `finish()`.
- The page table takes 9 bytes of VRAM per page.
- The GPU program builds NVMe commands itself, so it must be trusted.
