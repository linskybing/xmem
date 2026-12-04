# Usage

The complete example is in the quick start of the [README](../README.md).

Device API (`cache.cuh`):

```cpp
xmem::read<T>(c, i);  xmem::write<T>(c, i, v);  // one element
xmem::access<T>(c, i, v, store);   // lanes that read and lanes that write, in one call; separate calls copy pages with fewer lanes
xmem::cursor cur(c);   // keeps each lane's page across accesses; page(i) returns the whole page for the caller's own loads,
                       // try_page(i) only if it is in L1
xmem::ahead next(c);   // read-ahead: next.start<T>(i) sends the SSD read of i's page and returns; next.finish() waits
                       // for it; in between the warp computes, using only pages its cursor holds
xmem::flush(c, stream);  // writes every dirty page, then sends an NVMe Flush
xmem::error(c);          // the first failed command's status, 0 if none
```

`xmem::store` puts data made before the cache in L2 (`put`, `commit`) and writes it to the SSD only if L2 is too
small; `tests/store.cu` shows the whole sequence. With neither `XMEM_PART` nor `XMEM_EMU` there is no SSD, and every
page must be put before `open()`.

For code written against earlier headers: the policy is a type (`basic_cache<Policy, Backend>`, `C::policy::PROMOTE`)
instead of `XMEM_POLICY`; `cursor` and `ahead` are templates on the cache type (`xmem::cursor cur(c)` deduces it); the
NVMe fields of the cache are in `c.io`; `xmem::io` takes `xmem::move::read` or `move::write`; `page_shift_of` and the
environment readers are in `options.h`; a `cursor` cannot be copied (nor can an `ahead`); `nvme_submit` takes the ring
position `nvme_claim` returns.

Driving a queue directly (`nvme_claim`, `nvme_submit`, then `nvme_take` in a later kernel, as `tests/nvme_soft.cu`):
- A command submitted without `result` holds its id until it is taken, across kernel boundaries. Keep fewer than `IDS`
  such commands on one queue, and send nothing else on that queue meanwhile: a claim that needs one of those ids
  waits for a take that cannot run yet, and if it holds the SMs the take kernel needs, it times out and kills the queue.
- `nvme_wait(s, cq, done, n)` waits for the completion at position `done + n - 1` by its phase bit; nobody else may
  use the queue between the submits and the wait, or the ring can pass that position and the stream waits for good
  (it has no timeout).
