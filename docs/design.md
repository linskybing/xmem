# Design

```mermaid
flowchart LR
    T["GPU threads"] -->|hit| L1["L1: VRAM"]
    L1 -->|miss| L2["L2: pinned host RAM"]
    L2 -->|"64 accesses: promote"| L1
    L1 -->|evict| L2
    L2 -->|"miss: NVMe read on a GPU-owned queue"| SSD[("NVMe SSD")]
    SSD -->|"DMA into VRAM"| L1
    L2 -->|"dirty: NVMe write"| SSD
```

- L2 pages are read and written in place over PCIe; after 64 accesses a page moves to L1 and keeps its L2 slot as a
  shadow, so evicting it again costs nothing unless it was written.
- On a miss, a GPU thread writes an NVMe read into its own submission queue and rings the doorbell; the SSD writes the
  page and the completion straight into VRAM, where the GPU polls for it.
- L2 evicts by clock with a second chance and frequency admission; dirty pages are written to the SSD from host RAM,
  or from VRAM when there is no L2.
- Which page the clocks pass, which page enters L2 and when an L2 page moves to L1 are a policy type
  (`xmem/policy.cuh`, default `clock_policy`); how pages move between a device and the slots is a backend type
  (`xmem/core/backend.h`: submit, wait, flush, and wait_ahead for read-ahead; `nvme_backend.cuh` for the GPU's NVMe queues, which real SSDs,
  the emulator and the tests' controller all serve). Both are parameters of the cache's type,
  `basic_cache<Policy, Backend>` (`xmem::cache` is the clock over NVMe); the calls are resolved at compile time. Another
  policy derives from `clock_policy` and overrides the decisions that differ (`tests/cache/cache_plain.cu`); one cache has one
  policy, several caches in a process may differ.
- Submission queues are in host RAM and completion queues in VRAM, because root complexes route peer writes into GPU
  memory more widely than peer reads of it.
- `xmem::ahead` splits a miss in two: a warp sends the read of a page it will need, computes, and waits for it later;
  the page is then in L1 for the usual access. Such a read holds no command id past its completion: whoever takes the
  completion frees the id, and every thread waiting for a command id takes completions, so no thread waits for
  something that only a thread waiting for it would free, and any number of reads may be sent ahead. Between kernels,
  a stream waits for completions on no SM (`nvme_wait`).
- Several SSDs hold the array striped by page: page p is page p / N of SSD p % N. Each SSD has its own queues and
  its own bus addresses of the cache's memory, and gets its own Flush.
- The CPU sets up memory and queues, then stays off the request path.

Kernel side:

- `kernel/0001-nvme-pci-reserve-io-queues.patch` (Linux 7.3 `nvme`): `reserved_queues=N` asks the controller for I/O queues Linux never uses; `nvme_pci_peer_queue()` creates a polled queue pair on one of them; `nvme_pci_linux_queues()` says how many queue ids Linux may use.
- `kernel/0002-nvidia-p2p-get-pages-fd.patch` (made against open-gpu-kernel-modules 595.112.07, tested with 615.71.09): `nvidia_p2p_get_pages_fd()` pins VRAM exported as an fd, which works on GeForce where `nvidia_p2p_get_pages_persistent()` returns `-EINVAL`.
- `kernel/xmem.c`: `/dev/xmem` pins VRAM and host pages for the SSD, creates queues only in memory the same file pinned and only on ids whose doorbells keep clear of Linux's (see NVMe queues), and deletes them when the file closes. A queue that cannot be deleted marks its drive stuck: pins for that drive (and pins of physical addresses) stay until reboot, and so does the module.

Claims give a container one drive's queues and pins without `/dev/xmem` (limits in `kernel/claim.h`). Root makes them
on `/dev/xmem`; each holds a module reference, so `rmmod` is refused while one exists.

| ioctl | on | does | errors |
|---|---|---|---|
| `XMEM_CLAIM_CREATE` `{uid, pci, qid0, nq, vram, host}` | `/dev/xmem` | makes node `/dev/xmem-<uid>` (mode 0600) | `EINVAL` uid not 1-63 of `[0-9A-Za-z-]`, ids outside 1..65535; `ENODEV` pci not an NVMe controller (with `nq` > 0: not one the patched `nvme` drives); `ERANGE` ids below the first clear of Linux's doorbells; `EEXIST` uid taken; `EBUSY` ids overlap another claim on the drive; `EIO` drive stuck |
| `XMEM_CLAIM_DESTROY` uid | `/dev/xmem` | removes the node | `ENOENT`; `EBUSY` while a file of the node is open or a pin it pays for remains, adopted or frozen by a stuck drive |
| `XMEM_CLAIM_LIST` `{n, out}` | both | up to n claims (a node: its own) with doorbell stride, stuck and bytes used; n returns the count | `EFAULT`; `ENOMEM` |
| `XMEM_PIN`, `XMEM_HOST` | node | as on `/dev/xmem`, charged to the claim's `vram` / `host` bytes | `EACCES` pci not the claim's drive; `EDQUOT` over budget |
| `XMEM_QUEUE` | node | as on `/dev/xmem` | `EACCES` pci not the claim's drive, qid outside `[qid0, qid0 + nq)` (`nq` 0: none); `ERANGE` (also on `/dev/xmem`) qid below the first clear of Linux's doorbells |
| `mmap` | node | the BAR0 pages holding the claim's doorbells, at BAR0 offsets (as sysfs `resource0`); with a stride below 2 KiB such a page also holds other queues' doorbells, the admin queue's included, so a claim with queues is trusted with its drive | `EACCES` other pages or `nq` 0; `EINVAL` not `MAP_SHARED`, past BAR0; `ENODEV` on `/dev/xmem` |
| `XMEM_ADOPT` | `/dev/xmem` | also returns the uid of the source file's claim (`""`: none); the pins stay charged to it | `ENOTTY` on a node, as `XMEM_RW` and the claim calls |

A doorbell mapping is not revoked when the NVMe controller is unbound or removed; it lasts until it is unmapped.
A path to a claim's node kept past its destroy can open a later claim that reuses the minor: stop the containers first.
On a stock-configured NVIDIA driver, registering the doorbell mapping with CUDA needs CAP_SYS_ADMIN, so a claim with
queues serves a privileged process only; unprivileged tenants take the mediated path.

## Backend

- Slots: L1 slot i is slot i, L2 slot j is slot n1 + j.
- `notify` is for a read nobody waits for (read-ahead): a zeroed word the backend sets to status + 1 on completion, so the move holds nothing of the backend's until it is waited for.
- `wait` returns `NOT_SENT` if the device was gone before the move started, and `TIMEOUT` after `TIMEOUT_NS`; after a timeout the backend never again uses what the device may still touch.
- A backend without `submit_write` and `flush` is read-only: the cache starts no write on it, and a dirty page that must reach the device is dropped as `NOT_SENT` (see `xmem::error`). Both must be plain static functions, not overloaded and not templates; a writing backend asserts `can_write<B>` after its definition.
- `submit` and `wait` never wait on anything a waiter may hold; while they wait they complete moves for other lanes.

## Ring (Level A)

- `ring_backend` (`ring.cuh`) serves a cache from any path plugin: active lanes in a warp take consecutive tickets
  (one VRAM atomic per warp, requiring `entries >= WARP`), wait for each entry in a ring of pinned host memory to
  be free, write (op, page, slot) and publish it, then poll the entry's done word and free the entry. The pump
  (`ring_pump.h`, one host thread) drains the published prefix of up to the path's batch as one round, copies pages
  between the path's slots and the cache's via async Copy Engine transfers (zero SMs), and writes the done words;
  when the path provides at least two batches of slots, the pump starts the next read round into the alternate slot
  half before copying and waking lanes for the current round. Read-only paths (`w == nullptr`) drop writes as
  `NOT_SENT` without crashing the pump.
- Timeouts as on an NVMe queue: a lane that gives up marks the ring dead, and nothing more is sent (NOT_SENT); a lane
  that gave up before publishing would stop the pump at its ticket. The cache reports TIMEOUT (errc::timeout).
  Protocol model: `tests/tla/ring.tla` (no deadlock, entries exclusive, a done word kept until read, pages used only
  after their round; with and without timeouts).

## NVMe queues

- A slot's PRP1 is the first piece of its memory; PRP2 is 0 up to 4 KiB pages, the second 4 KiB piece for 8 KiB pages, otherwise a PRP list (128 B of host RAM per slot, pages up to 64 KiB). The slot table is read only on the GPU.
- A warp's queue is chosen from its SM and warp slot together: the block scheduler places small grids on every other SM first, so an SM-only index would leave queues idle.
- A command gets its ring position once its id is free. A thread waiting for an id takes completions: a command nobody takes (read-ahead) is freed by whoever reaps it, and its sender may be computing or waiting for this thread. This follows AGILE's rule that an issuer holds no queue resource across its I/O.
- Claiming the position is a step of its own so the wait holds fewer registers; the cache's kernels sit near a register limit.
- After a timeout the queue is dead: the command may still touch its buffer, its id and ring slot are never freed, and nothing else is sent on it. Only a controller reset would revive it.
- Each command's entry is followed by a system fence: another lane may publish it, and that lane's own fence does not cover it (a drive fetched unwritten entries and stopped answering). Doorbells are written with `st.mmio`, so no store is merged or reordered.
- The lanes of one warp write the doorbells of one queue per SSD (`queue()` picks per warp; `warp_queue()` gives each queue whole warps, for `bench/ssd io` and `apps/vsearch`; `tools/rules.sh` lists where a GPU picks a queue). When lanes of one warp wrote the doorbells of two neighbouring queues at once, the drive ran stale commands of the Linux queue whose doorbells sat in the same 32-byte block.
- Queue ids whose doorbells a GPU or a process writes start at the first one sharing no 128-byte block with the doorbells of Linux's queues (`xmem/nvme/doorbell.h`: ids in groups of 16; Linux with 16 I/O queues: from id 32). The block is margin on top of the warp rule, assuming a store reaches at most its GPU L2 line (not measured). xmem.ko refuses lower ids with `ERANGE`, so `reserved_queues` must cover the gap. It guards against widened writes, not a hostile tenant (a claim with queues can map those doorbells, see `mmap`).
- Our own queues stay adjacent, which relies on the warp rule: many warps on queues side by side, each warp on one, never disturbed the Linux queue in the same 32-byte block: stores of different warps showed no such merging.

## Eviction

- With an L2, dirty pages are written from host RAM, because an SSD reading VRAM is a peer read that some root complexes do not route; without one, from VRAM.
- The L2 hand asks the policy which pages it passes (`l2_spare`), how it ages the frequency of each (`aged`) and whether a clean page enters at all (`admit`), given the first page the hand meets; if not, no slot is taken.
- A dirty L2 page whose write fails stays dirty and the hand moves on. Once the cache has an error, dirty pages are passed over for two turns of the warp's hand and then dropped unwritten, a loss `error` already reports.
- A page whose write timed out is dropped at once and its slot is never used again: kept in place with a reference it could never be locked, and a reader promoting it would wait forever.
- When no slot is left the result is `CLAIMED` (the warp may give up); when two turns find none to take without an error (every slot a shadow, being promoted or read in place), `NO_ROOM`.
- Out of L1, a shadow (the L2 slot the page came from; nobody else can take it while the page is not there) is reused and written back only if the page is dirty. With no L2 slot to take, a dirty page is written from VRAM.
- A page whose read failed is dropped. So is a dirty page written from VRAM whose write fails, unless the write timed out: the SSD may still read the slot, so the page stays there, dirty, with a reference never given back, as a read that timed out keeps its slot.

## Access

- All lanes look up their pages at once and release hits; the warp then moves missing pages one at a time (L2 pages are used and released at once) and keeps several SSD reads in flight.
- With `KEEP` the head of a group takes the group's references in one atomic and each lane gives its own back, so lanes may diverge later. If the warp must wait for a slot the references are dropped, so warps that each hold some pages cannot block one another.
- A warp that gives up waiting for a slot does nothing for the lanes still missing, as for a page past the array, and gives them slot `BUSY`.
- A lane's use of the page is `ELEMENT` (an L2 page is read in place until it earns promotion), `WHOLE` (an L2 page is promoted at once) or `OVERWRITE` (as `WHOLE`, and a page in neither tier gets a slot without an SSD read).

## Cursor

- A cursor reuses the reference a lane holds on the page it last read, so reading it again needs no lookup and no atomics. Lanes that move together take and give back references in one atomic per page.
- A page in L2 is held and read there; promoting it first would make every warp on it wait for the copy. Reads of a page held in place stay in place even past the promotion threshold, because the page cannot move while held.
- `page()` and `fill()` wait until every holder of an in-place page lets go. Never call them while such a holder waits for the caller (a warp or block barrier).
- L1 and L2 need more slots than the distinct pages that warps holding cursors keep.

## Read-ahead

- Between `start()` and `finish()` the pages' slots stay claimed, and a warp that needs one of them waits for the owner, so the warp must not use the cache except pages its cursor holds.
- `start()` may wait: making room can move a page to L2 or write a dirty one back first.

## Store

- `allocate` lays buffers out page by page before `open()`; a buffer owns its pages, and freeing it returns them to
  never written (`forget`: slots freed without a write).
- `copy` into a buffer: whole pages the host can take in the page table (`take_for_host_write`: a page in L2, or any
  page when L2 holds every page) are written straight into their L2 slots, runs of consecutive slots in one memcpy;
  pages in L1 or held, and partial pages, go through two pinned stages and a kernel. Each chunk's take is sent with
  the previous chunk's work, so the host copies while the previous kernel runs.
- `copy` out of a buffer: whole pages in L2 are copied straight from their slots (held meanwhile), never-written pages
  are zeroed; the rest come through a kernel and the stage.
- A never-written page (`ZERO`) gets a slot filled from one page of zeros on its first use, marked `ZEROS` in
  `l1_dirty` until written: evicted unwritten, it is `ZERO` again, so reading never-written data moves nothing. The
  checks sit on the miss and eviction paths, so a policy opts in (`with_zero_pages`, the store's cache); without it the
  code is compiled out.
- `allocate_stream<T>(groups, units, unit_elems, homes)` (`xmem/stream.h`) reserves contiguous group-major VRAM,
  pinned mapped host RAM, and post-cache SSD extents before `open()`; `open()` allocates all stream homes and SSD
  transfer page sets first, then sizes L2 and L1 from remaining free memory. On a real SSD, `XMEM_STREAM_QUEUES`
  reserves host-polled stream queues on the shared `xmem::device` above its GPU queues. `copy_reader`, `path_reader`,
  and `ssd_reader` expose streamed homes to `xmem::split::reader_runner`.

## Checked build

- A policy wrapped in `with_checks` turns on warp-protocol checks: lanes of a mask meeting at different barriers
  (`barrier(mask, site)`) trap, so a core dump shows the warp. (A ballot may name lanes of another group running the
  same call under independent thread scheduling; the core masks those, so they are not checked.) `cache_plain` runs
  the cache tests this way; without the wrapper the checks are compiled out.

## Split

- A step's units go to readers in order (reader 0 the first units). `split::runner` drives a GPU stream and the
  calling thread (lambdas, one event per sync point); `split::reader_runner` any list of `split::reader`
  (start / finished / took). Every step reports its time and which of readers 0 and 1 finished first; a policy whose
  `timed()` is true also gets each reader's time at the step's second sync point (`step.done`), measured with events
  around the reader's work (GPU) or the host clock.
- `split/model.h`: each (reader, GPU) pair has the resources a unit uses (`link_uses`, `cpu_uses`, a path's
  `caps::uses` x bytes per unit) and an alone rate; resources have capacities (`resources:dimm:0=34.3e9,...` and
  `resources:id=<reader>,rate=...` in XMEM_PATHS; a switch's inner hop `pcie/down:<port>` is a resource too) and the
  neighbours' load (`model::load`, e.g. the cache's traffic). `make_plan` minimises T with x_i / rate_i <= T and
  sum_i use_ir x_i <= (capacity_r - load_r) T, x_i in [lo_i, hi_i], sum x_i = demand: a linear program (`split/lp.h`,
  a dense simplex); among equally good splits the mean of each pair's extremes; whole grains inside the bounds the
  other pairs leave. A resource at or above capacity is planned with `MIN_LEFT` of it.
- `plan_policy` plans each step and learns each pair's rate from `step.done`; `fastest_of` picks among candidate
  policies by measured step time. `cache_load_tracker` (`split/cache_load.h`) converts host-sampled `xmem::counters()`
  deltas into per-resource neighbour load (`model::load` via `plan_policy::set_load`). A learned rate includes
  contention the resource rows charge again (plans err toward the slower split).
