// xmem::array (an mdspan) and xmem::pin through xmem::store on the SSD the environment names (none, XMEM_EMU=1 or
// XMEM_PART), with L1 of 64 pages and (with an SSD) L2 of 256, so pages move through every tier: arrays of 1, 2, 4 and
// 8-byte elements written and read back, unchecked and checked; a warp partly past the end through a checked view;
// pins across page ends (and past the end when checked); a buffer never written reading zeros without SSD reads (also
// copied back, pinned and held); checked accesses outside an array counted as misuse; copies from an unaligned element
// over several staging chunks; copies straight between the host and L2 beside pages dirty in L1; the store's order
// and options; lazy module loading refused with the emulator (a child process); an exception while a kernel moves
// pages ending without a hang; VRAM back after the stores; two stores with two policies in one process. Built with
// -DELEMENT_BYTES=3 or 16 it must not compile (make check-compile).
// Usage: array [ELEMENTS=100000 [CHUNKED=20000000]]   (page size: XMEM_PAGE);   array lazy: the child
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <functional>
#include <map>
#include <string>
#include <type_traits>
#include <vector>

#include "../check.h"
#include "xmem/main.h"
#include "xmem/store.h"

#ifdef ELEMENT_BYTES  // a compile-fail case: element access needs 1, 2, 4 or 8 bytes
__global__ void bad(xmem::array<std::array<uint8_t, ELEMENT_BYTES>> a) { (void) a[0]; }
#endif

template <class T> __host__ __device__ inline T pattern(uint64_t i, unsigned salt) { return static_cast<T>(i * 0x9E3779B97F4A7C15ull + salt); }

template <class T, bool CHECKED> using span_of = std::conditional_t<CHECKED, xmem::checked_array<T>, xmem::array<T>>;

// The mdspan AccessorPolicy requirements ([mdspan.accessor.reqmts]) for the accessors, read-only and writable.
template <class A> constexpr bool accessor_policy =
    std::is_copy_constructible<A>::value && std::is_nothrow_move_constructible<A>::value &&
    std::is_nothrow_move_assignable<A>::value && std::is_same<typename A::offset_policy::element_type, typename A::element_type>::value &&
    std::is_constructible<typename A::offset_policy, A>::value &&
    std::is_same<decltype(std::declval<const A&>().offset(uint64_t{}, size_t{})), typename A::offset_policy::data_handle_type>::value &&
    std::is_convertible<typename A::reference, std::remove_const_t<typename A::element_type>>::value;
static_assert(accessor_policy<xmem::accessor<uint64_t>> && accessor_policy<xmem::accessor<const uint64_t>> &&
                  accessor_policy<xmem::checked_accessor<uint8_t>> && accessor_policy<xmem::checked_accessor<const uint16_t>>,
              "xmem's accessors meet the AccessorPolicy requirements");

// A checked pin past the end of its array: an empty span, one misuse counted.
template <class A> __global__ void pin_past(A a, unsigned long long* wrong)
{
    auto w = xmem::pin(a, a.size() + 7);
    if (w.span().size())
        atomicAdd(wrong, 1ull);
}
template <bool CHECKED, class B> auto view_of(const B& b)
{
    if constexpr (CHECKED)
        return b.checked_view();
    else
        return b.view();
}

template <bool CHECKED> struct arrays {
    span_of<uint8_t, CHECKED> a8;
    span_of<uint16_t, CHECKED> a16;
    span_of<uint32_t, CHECKED> a32;
    span_of<uint64_t, CHECKED> a64;
};

template <bool CHECKED> __global__ void write_all(arrays<CHECKED> a)
{
    const uint64_t step = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x; i < a.a8.size(); i += step) {
        a.a8[i] = pattern<uint8_t>(i, 1);
        if (i < a.a16.size())
            a.a16[i] = pattern<uint16_t>(i, 2);
        if (i < a.a32.size())
            a.a32[i] = pattern<uint32_t>(i, 3);
        if (i < a.a64.size())
            a.a64[i] = pattern<uint64_t>(i, 4);
    }
}

template <bool CHECKED> __global__ void read_all(arrays<CHECKED> a, unsigned long long* wrong)
{
    const uint64_t step = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x; i < a.a8.size(); i += step) {
        unsigned bad = a.a8[i] != pattern<uint8_t>(i, 1);
        bad += i < a.a16.size() && a.a16[i] != pattern<uint16_t>(i, 2);
        bad += i < a.a32.size() && a.a32[i] != pattern<uint32_t>(i, 3);
        bad += i < a.a64.size() && a.a64[i] != pattern<uint64_t>(i, 4);
        if (bad)
            atomicAdd(wrong, bad);
    }
}

// One warp at the end of a checked array: lanes 0-15 in range, 16-31 past it; all read (past: T{}), then all write
// (past: dropped).
__global__ void partly(xmem::checked_array<uint32_t> a, unsigned long long* wrong)
{
    const uint64_t i = a.size() - 16 + threadIdx.x;
    const uint32_t v = a[i];
    if (v != (i < a.size() ? pattern<uint32_t>(i, 3) : 0u))
        atomicAdd(wrong, 1ull);
    a[i] = v;
}

// Each warp walks a run of words through a pin, across page ends; with a checked array the last runs go past the end
// (zeros there).
template <class A> __global__ void pins(A a, uint64_t run, unsigned long long* wrong)
{
    constexpr bool CHECKED = A::accessor_type::checked;
    const uint64_t w = (blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x) / 32, first = w * run;
    auto v = xmem::pin(a, first);
    for (uint64_t k = first + xmem::lane_id(); k < first + run && (CHECKED || k < a.size()); k += 32)
        if (v[k] != (k < a.size() ? pattern<uint64_t>(k, 4) : 0u))
            atomicAdd(wrong, 1ull);
}

// The zero-overhead pairs (tools/sass.py --fn): one element through an array or a pin and through the cache's own call;
// their SASS is the same.
__global__ void one_raw(xmem::store_cache c, uint64_t first, uint64_t i, unsigned long long* out) { *out = xmem::read<uint64_t>(c, first + i); }
__global__ void one_array(xmem::array<const uint64_t> a, uint64_t i, unsigned long long* out) { *out = a[i]; }
__global__ void set_raw(xmem::store_cache c, uint64_t first, uint64_t i, uint64_t v) { xmem::write<uint64_t>(c, first + i, v); }
__global__ void set_array(xmem::array<uint64_t> a, uint64_t i, uint64_t v) { a[i] = v; }
__global__ void pin_raw(xmem::store_cache c, uint64_t first, uint64_t i, unsigned long long* out)
{
    xmem::cursor cur(c);
    *out = cur.read<uint64_t>(first + i);
}
__global__ void pin_array(xmem::array<const uint64_t> a, uint64_t i, unsigned long long* out)
{
    auto w = xmem::pin(a, i);
    *out = w[i];
}

template <class A> __global__ void zeros(A z, unsigned long long* wrong)
{
    for (uint64_t i = blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x; i < z.size(); i += static_cast<uint64_t>(gridDim.x) * blockDim.x)
        if (z[i])
            atomicAdd(wrong, 1ull);
    {
        auto v = xmem::pin(z, 0);  // and through a pin, let go before the pages below are held (one holder per lane)
        for (uint64_t i = blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x; i < z.size(); i += static_cast<uint64_t>(gridDim.x) * blockDim.x)
            if (v[i])
                atomicAdd(wrong, 1ull);
    }
    xmem::cursor cur(z.accessor().cache());  // and whole pages held where they are (the page of zeros), a warp a page
    const uint64_t per = xmem::page_bytes(z.accessor().cache()) / sizeof(uint64_t), warps = static_cast<uint64_t>(gridDim.x) * blockDim.x / 32;
    for (uint64_t w = (blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x) / 32; w * per < z.size(); w += warps) {
        const uint64_t* d = cur.template hold<uint64_t>(z.data_handle() + w * per);
        for (uint64_t k = xmem::lane_id(); d && k < per && w * per + k < z.size(); k += 32)
            if (d[k])
                atomicAdd(wrong, 1ull);
    }
}

template <class C> __global__ void flip(xmem::array<uint32_t, C> a)
{
    for (uint64_t i = blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x; i < a.size(); i += static_cast<uint64_t>(gridDim.x) * blockDim.x)
        a[i] = ~a[i];
}

template <class E, class F> static bool throws(F&& f, const char* text)
{
    try {
        f();
    } catch (const E& e) {
        return std::string(e.what()).find(text) != std::string::npos;
    }
    return false;
}

// The store's options with small tiers: L1 64 pages, and with an SSD L2 256 (without one L2 must hold everything).
static xmem::options small_tiers()
{
    xmem::options o = xmem::options::from_env();
    const uint64_t page = uint64_t{1} << xmem::page_shift_of(o.drives.page);
    o.l1_bytes = 64 * page;
    if (o.emu || !o.drives.parts.empty())
        o.l2_bytes = 256 * page;
    return o;
}

// wrong[4] and one[4]: pinned before any store, as freeing device memory waits for every kernel, the emulator's too
template <bool CHECKED> static bool typed(uint64_t n, unsigned long long* wrong, unsigned long long* one)
{
    xmem::store st(small_tiers());
    auto h8 = st.allocate<uint8_t>(n + 3);
    auto h16 = st.allocate<uint16_t>(n + 1);
    auto h32 = st.allocate<uint32_t>(n);
    auto h64 = st.allocate<uint64_t>(n / 2 + 5), hz = st.allocate<uint64_t>(n);
    CK(throws<std::system_error>([&] { (void) h8.view(); }, "before open()"));
    CK(throws<std::system_error>([&] { xmem::copy(std::vector<uint8_t>(1), h8); }, "before open()"));
    st.open();
    const auto s = st.stream();
    CK(throws<std::system_error>([&] { (void) st.allocate<uint32_t>(1); }, "after open()"));
    CK(throws<std::system_error>([&] { xmem::copy(std::vector<uint32_t>(n + 1), h32, s); }, "of a buffer of"));
    const arrays<CHECKED> a{view_of<CHECKED>(h8), view_of<CHECKED>(h16), view_of<CHECKED>(h32), view_of<CHECKED>(h64)};
    wrong[0] = wrong[1] = wrong[2] = wrong[3] = 0;
    unsigned long long c0[4], c1[4];
    st.counters(c0);
    zeros<<<64, 256, 0, s.get()>>>(span_of<const uint64_t, CHECKED>(view_of<CHECKED>(hz)), wrong + 3);  // never written: zeros, no SSD read
    s.sync();
    st.counters(c1);
    const bool no_io = c1[2] == c0[2];
    write_all<<<64, 256, 0, s.get()>>>(a);
    read_all<<<64, 256, 0, s.get()>>>(a, wrong);
    partly<<<1, 32, 0, s.get()>>>(h32.checked_view(), wrong + 1);
    const uint64_t pin_run = (a.a64.size() + 63 + 40) / 64;  // elements per warp's pin: 64 warps, the last past the end
    pins<<<16, 128, 0, s.get()>>>(span_of<const uint64_t, CHECKED>(a.a64), pin_run, wrong + 2);
    if constexpr (CHECKED)
        pin_past<<<1, 1, 0, s.get()>>>(span_of<const uint64_t, CHECKED>(a.a64), wrong + 2);
    write_all<<<64, 256, 0, s.get()>>>(a);  // dirty again, evicted by the reads after
    read_all<<<64, 256, 0, s.get()>>>(a, wrong);
    const uint64_t k = n / 4;  // the pairs read one word written above, and write it back
    one_raw<<<1, 32, 0, s.get()>>>(st.cache(), h64.first(), k, one);
    one_array<<<1, 32, 0, s.get()>>>(h64.view(), k, one + 1);
    pin_raw<<<1, 32, 0, s.get()>>>(st.cache(), h64.first(), k, one + 2);
    pin_array<<<1, 32, 0, s.get()>>>(h64.view(), k, one + 3);
    set_raw<<<1, 1, 0, s.get()>>>(st.cache(), h64.first(), k, pattern<uint64_t>(k, 4));
    set_array<<<1, 1, 0, s.get()>>>(h64.view(), k, pattern<uint64_t>(k, 4));
    s.sync();
    for (int j = 0; j < 4; j++)
        wrong[0] += one[j] != pattern<uint64_t>(k, 4);
    std::vector<uint64_t> back(n / 2 + 5), zero_back(n, 1);
    xmem::copy(h64, back, s);
    xmem::copy(hz, zero_back, s);  // never written: zeros
    uint64_t fetched_wrong = 0;
    for (uint64_t i = 0; i < back.size(); i++)
        fetched_wrong += back[i] != pattern<uint64_t>(i, 4);
    for (uint64_t v : zero_back)
        fetched_wrong += v != 0;
    const unsigned e = xmem::error(st.cache()), m = xmem::misuse(st.cache());
    unsigned long long c[4];
    st.counters(c);
    const unsigned long long past_pin = CHECKED ? 64 * pin_run - a.a64.size() + 1 : 0;  // + 1: pin_past
    printf("typed arrays, %s (%llu elements, %llu pages, L1 %llu, L2 %llu): wrong %llu, partly past the end %llu, pins %llu, "
           "zeros %llu (SSD reads for them %llu), fetched %llu; I/O error 0x%x, misuse %u (expected %llu); L1 hits %llu, "
           "L2 hits %llu, SSD reads %llu, SSD writes %llu\n", CHECKED ? "checked" : "unchecked", (unsigned long long) n, (unsigned long long) st.pages(),
           (unsigned long long) st.l1(), (unsigned long long) st.l2(), wrong[0], wrong[1], wrong[2], wrong[3],
           c1[2] - c0[2], (unsigned long long) fetched_wrong, e, m, 32 + past_pin, c[0], c[1], c[2], c[3]);
    const bool through_tiers = c[1] && (st.l2() >= st.pages() || (c[2] && c[3]));
    CK(st.status() == xmem::errc::misuse);
    return !wrong[0] && !wrong[1] && !wrong[2] && !wrong[3] && no_io && !fetched_wrong && !e && m == 32 + past_pin && through_tiers;
}

// options::parse over a table of variables.
static xmem::options parsed(const std::map<std::string, std::string>& vars)
{
    return xmem::options::parse([&](const char* name) {
        const auto it = vars.find(name);
        return it == vars.end() ? std::nullopt : std::optional<std::string>(it->second);
    });
}

// The store's order and options: allocate(0), open() without allocations, both or a bad SSD option refused by name; an
// exception thrown while a kernel moves pages unwinds through the destructors (buffers, then the store, which lets the
// kernels finish, stops the SSD and frees) without waiting forever.
static bool order_and_unwinding()
{
    CK(throws<std::system_error>([] { (void) xmem::store().allocate<uint64_t>(0); }, "0 elements"));
    CK(throws<std::system_error>([] { xmem::store().open(); }, "before any allocate"));
    CK(throws<std::runtime_error>([] { parsed({{"XMEM_PART", "nvme0n1p1"}, {"XMEM_EMU", "1"}}); }, "not both"));
    CK(throws<std::runtime_error>([] { parsed({{"XMEM_L1_BYTES", "lots"}}); }, "XMEM_L1_BYTES"));
    try {
        xmem::store st(small_tiers());
        const auto h = st.allocate<uint32_t>((uint64_t{512} << xmem::page_shift()) / 4);  // 512 pages: more than L1 and L2 hold
        st.open();
        flip<<<64, 256, 0, st.stream().get()>>>(h.view());  // every page through the tiers, dirty
        throw std::runtime_error("between open() and the destructor");
    } catch (const std::runtime_error& e) {
        return std::string(e.what()) == "between open() and the destructor";
    }
    return false;
}

// Loads and fetches that start at an element no 16 bytes apart from a page (the stage is copied element by element)
// and span several staging chunks, with the elements before them never written (zeros).
static bool partial_moves(uint64_t n)
{
    xmem::store st(small_tiers());
    auto h = st.allocate<uint32_t>(n);
    st.open();
    const auto s = st.stream();
    std::vector<uint32_t> in(n - 10), out(n - 7);
    for (uint64_t i = 0; i < in.size(); i++)
        in[i] = pattern<uint32_t>(i + 3, 3);
    xmem::copy(in, h, s, 3);
    xmem::copy(h, out, s, 0);
    uint64_t wrong = 0, first_wrong = 0;  // the first wrong element of the allocation and what was fetched for it
    uint32_t first_value = 0;
    for (uint64_t i = 0; i < out.size(); i++)
        if (out[i] != (i < 3 ? 0u : pattern<uint32_t>(i, 3)) && !wrong++)
            first_wrong = i, first_value = out[i];
    std::vector<uint32_t> out5(n - 12);  // and from element 5: whole pages copied to an unaligned stage
    xmem::copy(h, out5, s, 5);
    for (uint64_t i = 0; i < out5.size(); i++)
        if (out5[i] != pattern<uint32_t>(i + 5, 3) && !wrong++)
            first_wrong = i + 5, first_value = out5[i];
    for (uint64_t i = 0; i < in.size(); i++)  // loaded again over pages now in L1, L2 or on the SSD (straight into L2 for
        in[i] = pattern<uint32_t>(i + 3, 4);     // those already there when L2 does not hold them all)
    xmem::copy(in, h, s, 3);
    xmem::copy(h, out, s, 0);
    for (uint64_t i = 0; i < out.size(); i++)
        if (out[i] != (i < 3 ? 0u : pattern<uint32_t>(i, 4)) && !wrong++)
            first_wrong = i, first_value = out[i];
    printf("loads and fetches from element 3 (a fetch from 5, a second load), %llu elements: wrong %llu (first at %llu: %x)\n",
           (unsigned long long) in.size(), (unsigned long long) wrong, (unsigned long long) first_wrong, first_value);
    return !wrong;
}

// A warp per page brings pages 0 .. pages - 1 into L1 (cursor::page) and rewrites every word there with ~pattern(salt):
// their L2 copies are stale now.
__global__ void dirty_in_l1(xmem::array<uint32_t> a, uint64_t pages, unsigned salt)
{
    const uint64_t per = xmem::page_bytes(a.accessor().cache()) / sizeof(uint32_t), warps = static_cast<uint64_t>(gridDim.x) * blockDim.x / 32;
    xmem::cursor cur(a.accessor().cache());
    for (uint64_t p = (blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x) / 32; p < pages; p += warps) {
        if (!cur.page<uint32_t>(a.data_handle() + p * per))
            continue;
        for (uint64_t k = xmem::lane_id(); k < per; k += 32)
            a[p * per + k] = ~pattern<uint32_t>(p * per + k, salt);
    }
}
// One thread per page from page `from`: its first word read (an L1 or L2 hit).
__global__ void first_words(xmem::array<const uint32_t> a, uint64_t from, uint64_t pages, unsigned long long* sum)
{
    const uint64_t per = xmem::page_bytes(a.accessor().cache()) / sizeof(uint32_t), t = blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x;
    if (t < pages && a[(from + t) * per] == 1)  // keeps the read
        atomicAdd(sum, 1ull);
}

// L2 holds every page (256: small_tiers' L2 with an SSD), so load writes whole pages straight into L2 slots and fetch
// reads them there; a page in L1 (its L2 copy stale) must be read from L1 and overwritten there.
static bool direct_moves(unsigned long long* sum)
{
    xmem::store st(small_tiers());
    const uint64_t per = (uint64_t{1} << xmem::page_shift()) / sizeof(uint32_t), pages = 256, hot = 32, n = pages * per;
    auto h = st.allocate<uint32_t>(n);
    st.open();
    const auto s = st.stream();
    std::vector<uint32_t> v(n), back(n);
    for (uint64_t i = 0; i < n; i++)
        v[i] = pattern<uint32_t>(i, 7);
    xmem::copy(v, h, s);
    unsigned long long c0[4], c1[4];
    st.counters(c0);
    first_words<<<1, 64, 0, s.get()>>>(h.view(), pages - hot, hot, sum);  // in L2, not L1: placed directly
    s.sync();
    st.counters(c1);
    const bool placed = c1[0] == c0[0] && c1[1] - c0[1] == hot;
    dirty_in_l1<<<hot / 4, 128, 0, s.get()>>>(h.view(), hot, 7);
    s.sync();
    xmem::copy(h, back, s);
    uint64_t stale = 0, wrong = 0;
    for (uint64_t i = 0; i < n; i++)
        stale += back[i] != (i < hot * per ? ~pattern<uint32_t>(i, 7) : pattern<uint32_t>(i, 7));
    for (uint64_t i = 0; i < n; i++)
        v[i] = pattern<uint32_t>(i, 8);
    xmem::copy(v, h, s);
    xmem::copy(h, back, s);
    for (uint64_t i = 0; i < n; i++)
        wrong += back[i] != pattern<uint32_t>(i, 8);
    CK(!st.status());
    printf("direct moves: placed in L2 %s (L1 hits %llu, L2 hits %llu of %llu), fetched with %llu pages dirty in L1: wrong %llu; "
           "loaded over them: wrong %llu\n", placed ? "yes" : "NO", c1[0] - c0[0], c1[1] - c0[1], (unsigned long long) hot,
           (unsigned long long) hot, (unsigned long long) stale, (unsigned long long) wrong);
    return placed && !stale && !wrong;
}

// The child: the emulator under lazy module loading must be refused by name.
static int lazy_child()
{
    try {
        xmem::store st;
        (void) st.allocate<uint32_t>(1024);
        st.open();
    } catch (const std::runtime_error& e) {
        return std::string(e.what()).find("CUDA_MODULE_LOADING") == std::string::npos;
    }
    return 1;
}

static bool lazy_refused(const char* self)
{
    std::vector<std::string> env = {"CUDA_MODULE_LOADING=LAZY", "XMEM_EMU=1"};
    if (const std::string v = xmem::env_str("CUDA_VISIBLE_DEVICES"); !v.empty())
        env.push_back("CUDA_VISIBLE_DEVICES=" + v);
    std::vector<char*> envp, argv = {const_cast<char*>(self), const_cast<char*>("lazy"), nullptr};
    for (std::string& s : env)
        envp.push_back(s.data());
    envp.push_back(nullptr);
    pid_t pid;
    int status = 0;
    CK(posix_spawn(&pid, self, nullptr, nullptr, argv.data(), envp.data()) == 0 && waitpid(pid, &status, 0) == pid);
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

// clock_policy admitting every page to L2: a second policy.
struct plain_clock : xmem::clock_policy {
    __device__ static bool admit(uint8_t, uint8_t) { return true; }
};

// Two stores in one process, each with its own policy (no SSD: two stores on one partition would be refused).
static bool two_policies(unsigned long long* wrong)
{
    xmem::options o = small_tiers();
    o.drives.parts.clear(), o.emu = false, o.l2_bytes.reset();
    xmem::store a(o);
    xmem::basic_store<xmem::basic_cache<xmem::with_zero_pages<plain_clock>, xmem::nvme_backend>> b(o);
    const uint64_t n = (uint64_t{512} << xmem::page_shift()) / 4;  // 512 pages: past L1, through L2
    auto ha = a.allocate<uint32_t>(n);
    auto hb = b.allocate<uint32_t>(n);
    a.open();
    b.open();
    std::vector<uint32_t> va(n), vb(n), ra, rb;
    for (size_t i = 0; i < va.size(); i++)
        va[i] = pattern<uint32_t>(i, 3), vb[i] = ~va[i];
    xmem::copy(va, ha);
    xmem::copy(vb, hb);
    flip<<<64, 256, 0, a.stream().get()>>>(ha.view());
    flip<<<64, 256, 0, b.stream().get()>>>(hb.view());
    a.stream().sync();
    b.stream().sync();
    for (size_t i = 0; i < va.size(); i++)
        va[i] = ~va[i], vb[i] = ~vb[i];
    ra.resize(va.size());
    rb.resize(vb.size());
    xmem::copy(ha, ra);
    xmem::copy(hb, rb);
    *wrong = (ra != va) + (rb != vb);
    printf("two stores, two policies: wrong %llu\n", *wrong);
    return !*wrong;
}

constexpr unsigned HANG_SECONDS = 600;  // a store that waits forever on destruction fails the run

static int run(int argc, char** argv)
{
    if (argc > 1 && std::string(argv[1]) == "lazy")
        return lazy_child();
    // n: enough for the typed part's arrays (about 19 bytes an element) to span 4x its tiers (L1 64 pages, L2 256 with an
    // SSD) at any page size, so pages reach the SSD and come back
    const uint64_t n = xmem::arg_u64(argc, argv, 1, std::max<uint64_t>(100000, (uint64_t{1024} << xmem::page_shift()) / 16), 64),
                   chunked = xmem::arg_u64(argc, argv, 2, 20000000, 64);
    signal(SIGALRM, [](int) { (void) !write(2, "array: HUNG\n", 12); _exit(2); });
    alarm(HANG_SECONDS);
    CK(cudaSetDevice(0) == cudaSuccess && cudaFree(0) == cudaSuccess);
    size_t free0, free1, total;
    unsigned long long *wrong, *one;
    CK(cudaMallocHost(&wrong, 4 * sizeof *wrong) == cudaSuccess && cudaMallocHost(&one, 4 * sizeof *one) == cudaSuccess);
    const auto timed = [&](const char* what, auto f) {  // each part's VRAM and time, for a run that fails or stalls
        size_t before, after, t;
        CK(cudaMemGetInfo(&before, &t) == cudaSuccess);
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = f();
        CK(cudaMemGetInfo(&after, &t) == cudaSuccess);
        printf("%s: %s, %.1f s, VRAM %+lld MiB\n", what, ok ? "ok" : "FAILED",
               std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
               ((long long) before - (long long) after) >> 20);
        fflush(stdout);
        return ok;
    };
    CK(cudaMemGetInfo(&free0, &total) == cudaSuccess);
    const bool ok_typed = timed("typed arrays", [&] { return typed<false>(n, wrong, one); }),
               ok_checked = timed("typed arrays, checked", [&] { return typed<true>(n, wrong, one); }),
               ok_moves = timed("partial moves", [&] { return partial_moves(chunked); }),
               ok_direct = timed("direct moves", [&] { return direct_moves(wrong); }),
               ok_order = timed("order and unwinding", [&] { return order_and_unwinding(); }),
               ok_lazy = timed("lazy loading", [&] { return lazy_refused(argv[0]); }),
               ok_two = timed("two policies", [&] { return two_policies(wrong); });
    cudaFreeHost(wrong), cudaFreeHost(one);
    CK(cudaMemGetInfo(&free1, &total) == cudaSuccess);
    constexpr size_t VRAM_SLACK = 16 << 20;  // the driver's own allocations may move by a few MiB
    const bool freed = free1 + VRAM_SLACK >= free0;
    printf("order and unwinding %s, lazy loading refused %s, VRAM after the stores %lld MiB below the start\n",
           ok_order ? "ok" : "FAILED", ok_lazy ? "ok" : "FAILED", ((long long) free0 - (long long) free1) >> 20);
    const bool ok = ok_typed && ok_checked && ok_moves && ok_direct && ok_order && ok_lazy && ok_two && freed;
    printf("%s\n", ok ? "ARRAY OK" : "ARRAY FAILED");
    return !ok;
}

int main(int argc, char** argv) { return xmem::guarded("array", run, argc, argv); }
