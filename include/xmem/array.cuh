// Typed arrays in a cache, for kernels: xmem::array<T> is a cuda::std::mdspan whose accessor reads and writes elements
// through the cache. Unchecked, as mdspan; checked_array<T> checks every access (docs/usage.md).
#pragma once
#include <cuda/std/mdspan>
#include <cuda/std/span>

#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "xmem/cache.cuh"
#include "xmem/default_cache.cuh"

namespace xmem {

// Scalars only: the core copies an element through a volatile reference, which a class type does not take.
template <class T>
constexpr bool element_ok = std::is_scalar<T>::value && (sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 || sizeof(T) == 8);

namespace detail {
struct none {};
struct refused {  // a checked element_ref: its index was outside the array
    bool refused_ = false;
};
struct bounds {  // a checked accessor: its array's elements [lo, hi) of the page space
    uint64_t lo_ = 0, hi_ = 0;
};
}  // namespace detail

// A writable element: one read when converted to T, one write when assigned; no compound operators (they would look
// atomic). CHECKED and refused: reads T{}, writes nothing.
template <class T, class Cache, bool CHECKED = false> class element_ref : std::conditional_t<CHECKED, detail::refused, detail::none> {
public:
    __host__ __device__ element_ref(const Cache& c, uint64_t i, bool ok = true) : c_(&c), i_(i)
    {
        if constexpr (CHECKED)
            this->refused_ = !ok;
    }
    __device__ operator T() const
    {
        if constexpr (CHECKED)
            if (this->refused_)
                return T{};
        return read<T>(*c_, i_);
    }
    __device__ const element_ref& operator=(T v) const
    {
        if constexpr (CHECKED)
            if (this->refused_)
                return *this;
        write<T>(*c_, i_, v);
        return *this;
    }
    // NOLINTNEXTLINE(bugprone-unhandled-self-assignment,cert-oop54-cpp): reading then writing one element is right for it
    __device__ const element_ref& operator=(const element_ref& o) const { return *this = static_cast<T>(o); }

private:
    const Cache* c_;
    uint64_t i_;
};

// The mdspan AccessorPolicy: the data handle is an element index in the cache's page space. CHECKED (as
// std::vector::at): an index outside the array reads T{}, writes nothing and counts a misuse (xmem::misuse).
template <class T, class Cache, bool CHECKED> class basic_accessor : std::conditional_t<CHECKED, detail::bounds, detail::none> {
public:
    static_assert(element_ok<std::remove_const_t<T>>, "scalar elements of 1, 2, 4 or 8 bytes");
    using offset_policy = basic_accessor;
    using element_type = T;
    using reference = std::conditional_t<std::is_const<T>::value, std::remove_const_t<T>, element_ref<T, Cache, CHECKED>>;
    using data_handle_type = uint64_t;
    static constexpr bool checked = CHECKED;

    basic_accessor() = default;
    template <bool C = CHECKED, std::enable_if_t<!C, int> = 0> __host__ __device__ explicit basic_accessor(const Cache& c) : c_(c) {}
    template <bool C = CHECKED, std::enable_if_t<C, int> = 0>
    __host__ __device__ basic_accessor(const Cache& c, uint64_t lo, uint64_t hi) : c_(c)
    {
        this->lo_ = lo, this->hi_ = hi;
    }
    template <class U, std::enable_if_t<std::is_same<const U, T>::value, int> = 0>
    __host__ __device__ basic_accessor(const basic_accessor<U, Cache, CHECKED>& a) : c_(a.cache())
    {
        if constexpr (CHECKED)
            this->lo_ = a.lo(), this->hi_ = a.hi();
    }

    // mdspan's operator[] is __host__ __device__; elements live in the cache, so only device code may reach them.
    __host__ __device__ reference access(data_handle_type p, size_t i) const
    {
#ifdef __CUDA_ARCH__
        const bool ok = accept(p + i);
        if constexpr (std::is_const<T>::value)
            return ok ? read<std::remove_const_t<T>>(c_, p + i) : std::remove_const_t<T>{};
        else
            return reference(c_, p + i, ok);
#else
        throw std::logic_error("xmem::array: elements are read and written in kernels, not on the host");
#endif
    }
    __host__ __device__ data_handle_type offset(data_handle_type p, size_t i) const { return p + i; }
    __host__ __device__ const Cache& cache() const { return c_; }
    template <bool C = CHECKED, std::enable_if_t<C, int> = 0> __host__ __device__ uint64_t lo() const { return this->lo_; }
    template <bool C = CHECKED, std::enable_if_t<C, int> = 0> __host__ __device__ uint64_t hi() const { return this->hi_; }

    // True for an element of the array (always, unchecked); any other is counted as a misuse.
    __device__ bool accept(uint64_t e) const
    {
        if constexpr (CHECKED) {
            if (e - this->lo_ < this->hi_ - this->lo_)
                return true;
            misused(c_.error);
            return false;
        }
        return true;
    }

private:
    Cache c_;
};

template <class T, class Cache = store_cache> using accessor = basic_accessor<T, Cache, false>;
template <class T, class Cache = store_cache> using checked_accessor = basic_accessor<T, Cache, true>;

template <class T, class Cache = store_cache>
using array = cuda::std::mdspan<T, cuda::std::dextents<uint64_t, 1>, cuda::std::layout_right, accessor<T, Cache>>;
template <class T, class Cache = store_cache>
using checked_array = cuda::std::mdspan<T, cuda::std::dextents<uint64_t, 1>, cuda::std::layout_right, checked_accessor<T, Cache>>;

// n elements of T from element first of a cache the caller set up (a store's buffers give theirs: buffer::view).
template <class T, class Cache> __host__ __device__ array<T, Cache> make_array(const Cache& c, uint64_t first, uint64_t n)
{
    return array<T, Cache>(first, typename array<T, Cache>::mapping_type(cuda::std::dextents<uint64_t, 1>(n)), accessor<T, Cache>(c));
}
template <class T, class Cache> __host__ __device__ checked_array<T, Cache> make_checked_array(const Cache& c, uint64_t first, uint64_t n)
{
    return checked_array<T, Cache>(first, typename checked_array<T, Cache>::mapping_type(cuda::std::dextents<uint64_t, 1>(n)),
                                   checked_accessor<T, Cache>(c, first, first + n));
}

// Element i of a writable array read into v, or v written to it, per lane in one call: lanes that read and lanes that
// write should share it (separate calls copy pages with fewer lanes).
template <class T, class Cache, std::enable_if_t<!std::is_const<T>::value, int> = 0>
__device__ void access(const array<T, Cache>& a, uint64_t i, T& v, bool store)
{
    xmem::access(a.accessor().cache(), a.data_handle() + i, v, store);
}

// The guard pin() returns: each lane holds the page of the element it last read, so reads within it need no lookup.
// It refers to its array (a kernel parameter outlives it). While a lane holds a page, no barrier may wait for a group
// of the warp that needs a slot; let it go before writing another array.
template <class Span> class pinned {
public:
    using value_type = typename Span::value_type;
    using cache_type = std::remove_cv_t<std::remove_reference_t<decltype(std::declval<const typename Span::accessor_type&>().cache())>>;

    __device__ pinned(const Span& a, uint64_t i) : a_(a), i_(i), cur_(a.accessor().cache())
    {
        if constexpr (Span::accessor_type::checked)
            if (!a.accessor().accept(a.data_handle() + i))
                i_ = a.extent(0);  // span() is then empty
    }
    pinned(const pinned&) = delete;  // a copy would give the page's references back twice
    pinned& operator=(const pinned&) = delete;

    __device__ value_type operator[](uint64_t i)
    {
        if constexpr (Span::accessor_type::checked)
            if (!a_.accessor().accept(a_.data_handle() + i))
                return value_type{};
        i_ = i;
        return cur_.template read<value_type>(a_.data_handle() + i);
    }

    // Elements from the one last read (at first: pin's i) to the end of its page, held in L1: span()[k] is element
    // i + k; empty past the array's end or if the warp gave up waiting for a slot.
    __device__ cuda::std::span<const value_type> span()
    {
        if (i_ >= a_.extent(0))
            return {};
        const uint64_t per = page_bytes(a_.accessor().cache()) / sizeof(value_type), e = a_.data_handle() + i_, at = e % per,
                       n = a_.extent(0) - i_;
        const value_type* d = cur_.template page<value_type>(e);
        if (!d)
            return {};
        return {d + at, static_cast<size_t>(per - at < n ? per - at : n)};
    }

private:
    const Span& a_;
    uint64_t i_;
    cursor<cache_type> cur_;
};

// Element i's page of array a, held from the first read through the guard: auto w = xmem::pin(a, i); w[j], w.span().
template <class T, class A>
__device__ pinned<cuda::std::mdspan<T, cuda::std::dextents<uint64_t, 1>, cuda::std::layout_right, A>>
pin(const cuda::std::mdspan<T, cuda::std::dextents<uint64_t, 1>, cuda::std::layout_right, A>& a, uint64_t i)
{
    return {a, i};
}
template <class T, class A>  // it would refer to a temporary
void pin(const cuda::std::mdspan<T, cuda::std::dextents<uint64_t, 1>, cuda::std::layout_right, A>&& a, uint64_t i) = delete;

}  // namespace xmem
