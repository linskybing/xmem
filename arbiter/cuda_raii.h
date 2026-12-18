// Shared CUDA driver/runtime RAII wrappers, stream drain helpers, and error reporting for the arbiter tools.
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace xmem::arbiter {

inline void check_cu(CUresult r, const char* what)
{
    if (r == CUDA_SUCCESS) return;
    const char* name = nullptr;
    const char* str = nullptr;
    cuGetErrorName(r, &name);
    cuGetErrorString(r, &str);
    throw std::runtime_error(std::string(what) + ": " + (name ? name : "?") + " (" + (str ? str : "?") + ")");
}

inline void check_rt(cudaError_t e, const char* what)
{
    if (e == cudaSuccess) return;
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorName(e) + " (" + cudaGetErrorString(e) + ")");
}

inline void log_cu_err(CUresult r, const char* what) noexcept
{
    if (r != CUDA_SUCCESS && r != CUDA_ERROR_DEINITIALIZED)
        std::fprintf(stderr, "xmem::arbiter: %s failed: CUresult %d\n", what, static_cast<int>(r));
}

inline void log_rt_err(cudaError_t e, const char* what) noexcept
{
    if (e != cudaSuccess && e != cudaErrorCudartUnloading)
        std::fprintf(stderr, "xmem::arbiter: %s failed: %s\n", what, cudaGetErrorName(e));
}

inline void drain_stream_nonblocking(CUstream s, uint64_t timeout_ms = 10000)
{
    if (!s) return;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    for (;;) {
        const CUresult r = cuStreamQuery(s);
        if (r == CUDA_SUCCESS) return;
        if (r != CUDA_ERROR_NOT_READY) check_cu(r, "drain cuStreamQuery");
        if (std::chrono::steady_clock::now() >= deadline)
            throw std::runtime_error("drain_stream_nonblocking timed out");
        std::this_thread::yield();
    }
}

inline bool drain_stream_nothrow(CUstream s, uint64_t timeout_ms = 2000) noexcept
{
    if (!s) return true;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    for (;;) {
        const CUresult r = cuStreamQuery(s);
        if (r == CUDA_SUCCESS || r == CUDA_ERROR_DEINITIALIZED) return true;
        if (r != CUDA_ERROR_NOT_READY) {
            log_cu_err(r, "drain_stream_nothrow");
            return false;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            std::fprintf(stderr, "xmem::arbiter: stream drain timed out after %llu ms\n",
                         static_cast<unsigned long long>(timeout_ms));
            return false;
        }
        std::this_thread::yield();
    }
}

// Whether the current device has an optional feature (CU_DEVICE_ATTRIBUTE_CAN_*).
inline bool device_can(CUdevice_attribute a)
{
    CUdevice d = 0;
    int can = 0;
    check_cu(cuCtxGetDevice(&d), "current device");
    check_cu(cuDeviceGetAttribute(&can, a, d), "device attribute");
    return can != 0;
}

// The current context's most urgent stream priority.
inline int greatest_stream_priority()
{
    int least = 0, greatest = 0;
    check_cu(cuCtxGetStreamPriorityRange(&least, &greatest), "cuCtxGetStreamPriorityRange");
    return greatest;
}

struct StreamGuard {
    CUstream s = nullptr;
    StreamGuard() = default;
    explicit StreamGuard(unsigned int flags) { check_cu(cuStreamCreate(&s, flags), "cuStreamCreate"); }
    StreamGuard(unsigned int flags, int priority)
    {
        check_cu(cuStreamCreateWithPriority(&s, flags, priority), "cuStreamCreateWithPriority");
    }
    ~StreamGuard() { if (s) log_cu_err(cuStreamDestroy(s), "cuStreamDestroy"); }
    StreamGuard(const StreamGuard&) = delete;
    StreamGuard& operator=(const StreamGuard&) = delete;
    StreamGuard(StreamGuard&& o) noexcept : s(std::exchange(o.s, nullptr)) {}
    StreamGuard& operator=(StreamGuard&& o) noexcept
    {
        if (this != &o) {
            if (s) log_cu_err(cuStreamDestroy(s), "cuStreamDestroy");
            s = std::exchange(o.s, nullptr);
        }
        return *this;
    }
};

struct EventGuard {
    CUevent e = nullptr;
    EventGuard() = default;
    explicit EventGuard(unsigned int flags) { check_cu(cuEventCreate(&e, flags), "cuEventCreate"); }
    ~EventGuard() { if (e) log_cu_err(cuEventDestroy(e), "cuEventDestroy"); }
    EventGuard(const EventGuard&) = delete;
    EventGuard& operator=(const EventGuard&) = delete;
    EventGuard(EventGuard&& o) noexcept : e(std::exchange(o.e, nullptr)) {}
    EventGuard& operator=(EventGuard&& o) noexcept
    {
        if (this != &o) {
            if (e) log_cu_err(cuEventDestroy(e), "cuEventDestroy");
            e = std::exchange(o.e, nullptr);
        }
        return *this;
    }
};

struct CuDevicePtrGuard {
    CUdeviceptr ptr = 0;
    CuDevicePtrGuard() = default;
    explicit CuDevicePtrGuard(size_t bytes) { check_cu(cuMemAlloc(&ptr, bytes), "cuMemAlloc"); }
    ~CuDevicePtrGuard() { if (ptr) log_cu_err(cuMemFree(ptr), "cuMemFree"); }
    CuDevicePtrGuard(const CuDevicePtrGuard&) = delete;
    CuDevicePtrGuard& operator=(const CuDevicePtrGuard&) = delete;
    CuDevicePtrGuard(CuDevicePtrGuard&& o) noexcept : ptr(std::exchange(o.ptr, 0)) {}
    CuDevicePtrGuard& operator=(CuDevicePtrGuard&& o) noexcept
    {
        if (this != &o) {
            if (ptr) log_cu_err(cuMemFree(ptr), "cuMemFree");
            ptr = std::exchange(o.ptr, 0);
        }
        return *this;
    }
};

struct HostRegGuard {
    void* ptr = nullptr;
    HostRegGuard() = default;
    HostRegGuard(void* p, size_t bytes, unsigned int flags) : ptr(p)
    {
        if (ptr) check_cu(cuMemHostRegister(ptr, bytes, flags), "cuMemHostRegister");
    }
    ~HostRegGuard() { if (ptr) log_cu_err(cuMemHostUnregister(ptr), "cuMemHostUnregister"); }
    HostRegGuard(const HostRegGuard&) = delete;
    HostRegGuard& operator=(const HostRegGuard&) = delete;
    HostRegGuard(HostRegGuard&& o) noexcept : ptr(std::exchange(o.ptr, nullptr)) {}
    HostRegGuard& operator=(HostRegGuard&& o) noexcept
    {
        if (this != &o) {
            if (ptr) log_cu_err(cuMemHostUnregister(ptr), "cuMemHostUnregister");
            ptr = std::exchange(o.ptr, nullptr);
        }
        return *this;
    }
};

template <class T> struct PinnedHostGuard {
    T* ptr = nullptr;
    PinnedHostGuard() = default;
    explicit PinnedHostGuard(size_t count, unsigned int flags = cudaHostAllocDefault)
    {
        check_rt(cudaHostAlloc(&ptr, count * sizeof(T), flags), "cudaHostAlloc");
    }
    ~PinnedHostGuard() { if (ptr) log_rt_err(cudaFreeHost(ptr), "cudaFreeHost"); }
    PinnedHostGuard(const PinnedHostGuard&) = delete;
    PinnedHostGuard& operator=(const PinnedHostGuard&) = delete;
    PinnedHostGuard(PinnedHostGuard&& o) noexcept : ptr(std::exchange(o.ptr, nullptr)) {}
    PinnedHostGuard& operator=(PinnedHostGuard&& o) noexcept
    {
        if (this != &o) {
            if (ptr) log_rt_err(cudaFreeHost(ptr), "cudaFreeHost");
            ptr = std::exchange(o.ptr, nullptr);
        }
        return *this;
    }
};

template <class T> struct RtDeviceMem {
    T* ptr = nullptr;
    RtDeviceMem() = default;
    explicit RtDeviceMem(size_t count) { check_rt(cudaMalloc(&ptr, count * sizeof(T)), "cudaMalloc"); }
    ~RtDeviceMem() { if (ptr) log_rt_err(cudaFree(ptr), "cudaFree"); }
    RtDeviceMem(const RtDeviceMem&) = delete;
    RtDeviceMem& operator=(const RtDeviceMem&) = delete;
    RtDeviceMem(RtDeviceMem&& o) noexcept : ptr(std::exchange(o.ptr, nullptr)) {}
    RtDeviceMem& operator=(RtDeviceMem&& o) noexcept
    {
        if (this != &o) {
            if (ptr) log_rt_err(cudaFree(ptr), "cudaFree");
            ptr = std::exchange(o.ptr, nullptr);
        }
        return *this;
    }
};

// Host-pinned, device-mapped 64-bit atomic sequence counter (64-byte cache-line isolated).
struct MappedAtomicU64 {
    static_assert(std::atomic<uint64_t>::is_always_lock_free &&
                      sizeof(std::atomic<uint64_t>) == sizeof(uint64_t) &&
                      alignof(std::atomic<uint64_t>) <= 64,
                  "MappedAtomicU64 requires lock-free 64-bit atomic");
    PinnedHostGuard<uint8_t> buf;
    std::atomic<uint64_t>* h_ptr = nullptr;
    CUdeviceptr d_ptr = 0;

    MappedAtomicU64() = default;
    explicit MappedAtomicU64(uint64_t init) : buf(64, cudaHostAllocMapped)
    {
        if (reinterpret_cast<uintptr_t>(buf.ptr) % 64 != 0)
            throw std::runtime_error("MappedAtomicU64: unaligned cudaHostAllocMapped");
        h_ptr = new (buf.ptr) std::atomic<uint64_t>(init);
        check_cu(cuMemHostGetDevicePointer(&d_ptr, buf.ptr, 0), "MappedAtomicU64 cuMemHostGetDevicePointer");
    }
    ~MappedAtomicU64()
    {
        if (h_ptr) {
            using AtomicU64 = std::atomic<uint64_t>;
            h_ptr->~AtomicU64();
            h_ptr = nullptr;
            d_ptr = 0;
        }
    }
    MappedAtomicU64(const MappedAtomicU64&) = delete;
    MappedAtomicU64& operator=(const MappedAtomicU64&) = delete;
    MappedAtomicU64(MappedAtomicU64&& o) noexcept
        : buf(std::move(o.buf)), h_ptr(std::exchange(o.h_ptr, nullptr)), d_ptr(std::exchange(o.d_ptr, 0)) {}
    MappedAtomicU64& operator=(MappedAtomicU64&& o) noexcept
    {
        if (this != &o) {
            if (h_ptr) {
                using AtomicU64 = std::atomic<uint64_t>;
                h_ptr->~AtomicU64();
            }
            buf = std::move(o.buf);
            h_ptr = std::exchange(o.h_ptr, nullptr);
            d_ptr = std::exchange(o.d_ptr, 0);
        }
        return *this;
    }

    std::atomic<uint64_t>* host() const { return h_ptr; }
    CUdeviceptr dev() const { return d_ptr; }
};

struct FdGuard {
    int fd = -1;
    FdGuard() = default;
    explicit FdGuard(int f) : fd(f) {}
    ~FdGuard() { reset(-1); }
    FdGuard(const FdGuard&) = delete;
    FdGuard& operator=(const FdGuard&) = delete;
    FdGuard(FdGuard&& o) noexcept : fd(std::exchange(o.fd, -1)) {}
    FdGuard& operator=(FdGuard&& o) noexcept
    {
        if (this != &o) reset(std::exchange(o.fd, -1));
        return *this;
    }
    void reset(int next = -1) noexcept
    {
        if (fd >= 0 && fd != next && close(fd) != 0)
            std::fprintf(stderr, "xmem::arbiter: close(%d) failed: %s\n", fd, std::strerror(errno));
        fd = next;
    }
    int get() const { return fd; }
};

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint64_t lba_magic(uint64_t blk_idx)
{
    return 0xd6e8feb86659fd93ULL ^ (blk_idx * 0x9e3779b97f4a7c15ULL) ^ ((blk_idx >> 16) * 0xbf58476d1ce4e5b9ULL);
}

}  // namespace xmem::arbiter
