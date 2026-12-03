# Usage

The complete example is in the quick start of the [README](../README.md).

Device API (`cache.cuh`):

```cpp
xmem::read<T>(c, i);  xmem::write<T>(c, i, v);  // one element
xmem::access<T>(c, i, v, store);   // lanes that read and lanes that write, in one call; separate calls copy pages with fewer lanes
xmem::cursor cur;      // keeps each lane's page across accesses; page(i) returns the whole page for the caller's own loads,
                       // try_page(i) only if it is in L1
xmem::ahead next(c);   // read-ahead: next.start<T>(i) sends the SSD read of i's page and returns; next.finish() waits
                       // for it; in between the warp computes, using only pages its cursor holds
xmem::flush(c, stream);  // writes every dirty page, then sends an NVMe Flush
xmem::error(c);          // the first failed command's status, 0 if none
```

`xmem::store` puts data made before the cache in L2 (`put`, `commit`) and writes it to the SSD only if L2 is too
small; `tests/store.cu` shows the whole sequence. With neither `XMEM_PART` nor `XMEM_EMU` there is no SSD, and every
page must be put before `open()`.

For code written against earlier headers: `xmem::PROMOTE` and `xmem::FREQ_MAX` are members of `xmem::policy`; a
`cursor` cannot be copied (nor can an `ahead`); `nvme_submit` takes the ring position `nvme_claim` returns.
