# Usage

## Arrays

`xmem::store` holds the tiered pages; `allocate<T>(n)` before `open()` gives an owning `xmem::buffer<T>`, and kernels
take `buffer::view()`, an `xmem::array<T>` (a `cuda::std::mdspan`; README quick start, `tests/store.cu`).

```cpp
xmem::store st;                     // options from the environment (configuration.md); or st(xmem::options{...})
auto b = st.allocate<uint32_t>(n);  // before open(); move-only, frees its pages (they read as zeros again)
st.open();                          // sizes the tiers from the allocations, attaches the SSD, makes st.stream()
xmem::copy(host, b, st.stream());   // host span -> buffer (optional element offset); copy(b, host, s) the reverse;
                                    // ordered on the stream, returns once complete (one copy per store at a time);
                                    // no kernel may use b meanwhile
k<<<g, t, 0, st.stream().get()>>>(b.view());  // xmem::array<uint32_t>, converts to xmem::array<const uint32_t>
st.stream().sync();
std::error_code e = st.status();    // the first I/O error, else a checked access outside its array
```

In a kernel:

```cpp
a[i]                       // element i: T for array<const T>, else a reference that reads once or writes once
a[i] = v;                  // unchecked, as mdspan (out of range is undefined)
xmem::access(a, i, v, store)  // per lane: store ? write v : read into v; lanes that read and lanes that write share one call
auto w = xmem::pin(a, i);  // w[j]: each lane keeps the page it last read (contiguous reads need no lookup);
                           // w.span(): element i (or the last read) to the end of its page, in L1
xmem::checked_array<T>     // b.checked_view(): every access checked; outside the array T{} / no write, a misuse counted
```

- Elements are scalars of 1, 2, 4 or 8 bytes (others do not compile).
- `array` and `pin` cost what the cache's own calls cost (their SASS is the same, `tests/array.cu`); checks are a
  separate type, as std::vector::operator[] and at(). A checked access outside its array reads `T{}`, writes nothing
  and counts a misuse; `st.status()` reports it, the run goes on and no data is lost.
- Data never written reads as zeros: its first use fills a slot from a page of zeros instead of reading the SSD, and
  until it is written, evicting it copies and writes nothing.
- Kernels that use a store run on `st.stream()` (or a stream ordered after it): with `XMEM_EMU=1` the emulator's
  kernel never ends, so `cudaDeviceSynchronize` would not return.
- A pin refers to its array (a kernel parameter); while a lane holds a page through it, no barrier may wait for a
  group of the same warp that needs a slot: let it go before writing another array.
- `xmem::make_array<T>(cache, first, n)` makes an array over a cache the caller set up itself, typed
  `xmem::array<T, xmem::cache>` (`bench/bfs.cu`). Arrays default to the store's cache type, `xmem::store_cache`, whose
  policy tracks never-written pages (`with_zero_pages<Policy>`); a plain `xmem::cache` does not, at no cost.
- A store outlives its buffers. Host calls throw `std::system_error` (category "xmem"). `make check-compile` checks
  that 3- and 16-byte elements do not compile.

## The cache's own calls (`cache.cuh`)

```cpp
xmem::read<T>(c, i);  xmem::write<T>(c, i, v);  // one element
xmem::access<T>(c, i, v, store);   // lanes that read and lanes that write, in one call; separate calls copy pages with fewer lanes
xmem::cursor cur(c);   // keeps each lane's page across accesses; page(i) returns the whole page for the caller's own loads,
                       // try_page(i) only if it is in L1, hold(i) where it is (an L2 page read in place, for one pass),
                       // fill(i) for the caller to overwrite whole
xmem::ahead next(c);   // read-ahead: next.start<T>(i) sends the SSD read of i's page and returns; next.finish() waits
                       // for it; in between the warp computes, using only pages its cursor holds
xmem::flush(c, stream);  // writes every dirty page, then makes the device keep it
xmem::error(c);          // the first failed I/O's status, 0 if none; xmem::misuse(c): indices refused by arrays
```

For code written against earlier headers: the policy is a type (`basic_cache<Policy, Backend>`, `C::policy::PROMOTE`)
instead of `XMEM_POLICY`; `cursor` and `ahead` are templates on the cache type (`xmem::cursor cur(c)` deduces it); the
NVMe fields of the cache are in `c.io`; `xmem::io` takes `xmem::move::read` or `move::write`; `page_shift_of` and the
environment readers are in `options.h`; `xmem::store` takes allocations instead of a page count (no put / commit,
start / stop: open() starts the SSD); a `cursor` cannot be copied (nor can an `ahead`); `nvme_submit` takes the ring
position `nvme_claim` returns.

Driving a queue directly (`nvme_claim`, `nvme_submit`, then `nvme_take` in a later kernel, as `tests/nvme_soft.cu`):
- A command submitted without `result` holds its id until it is taken, across kernel boundaries. Keep fewer than `IDS`
  such commands on one queue, and send nothing else on that queue meanwhile: a claim that needs one of those ids
  waits for a take that cannot run yet, and if it holds the SMs the take kernel needs, it times out and kills the queue.
- `nvme_wait(s, cq, done, n)` waits for the completion at position `done + n - 1` by its phase bit; nobody else may
  use the queue between the submits and the wait, or the ring can pass that position and the stream waits for good
  (it has no timeout).
