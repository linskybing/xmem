// The low-level device helpers: inline PTX, NVIDIA only (docs/porting.md: the ROCm counterparts), and a volatile load.
#pragma once
#include <cstdint>

namespace xmem {

// x as memory holds it now: never a value kept in a register or in this SM's L1 from before.
template <class T> __device__ inline T vload(const T& x) { return *static_cast<const volatile T*>(&x); }

__device__ inline unsigned lane_id()
{
    unsigned l;
    asm("mov.u32 %0, %%laneid;" : "=r"(l));
    return l;
}

__device__ inline unsigned sm_id()
{
    unsigned s;
    asm("mov.u32 %0, %%smid;" : "=r"(s));
    return s;
}

// The warp's slot on its SM; a later warp may get the same one.
__device__ inline unsigned warp_slot()
{
    unsigned w;
    asm("mov.u32 %0, %%warpid;" : "=r"(w));
    return w;
}

// Nanoseconds of the GPU's global timer.
__device__ inline uint64_t now()
{
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// atomicCAS that acquires at GPU scope (taking a lock: what the previous holder wrote before releasing it is seen).
__device__ inline int cas_acquire(int* p, int cmp, int val)
{
    int w;
    asm volatile("atom.acquire.gpu.global.cas.b32 %0, [%1], %2, %3;" : "=r"(w) : "l"(p), "r"(cmp), "r"(val) : "memory");
    return w;
}

// atomicAdd that acquires at GPU scope: later loads, plain ones too, see what was written before the matching release.
__device__ inline unsigned long long add_acquire(unsigned long long* p, unsigned long long v)
{
    unsigned long long w;
    asm volatile("atom.acquire.gpu.global.add.u64 %0, [%1], %2;" : "=l"(w) : "l"(p), "l"(v) : "memory");
    return w;
}

// A store to a device register (an NVMe doorbell): always performed, never merged with or reordered against another.
__device__ inline void mmio_store(volatile uint32_t* p, uint32_t v)
{
    asm volatile("st.mmio.relaxed.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

}  // namespace xmem
