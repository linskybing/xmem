// xmem's error codes (std::error_code / std::system_error): the device's first failure and host-side failures.
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>

#include <string>
#include <system_error>

#include "xmem/core/backend.h"

namespace xmem {

enum class errc : int {
    timeout = 1,   // a move did not complete in time; data read or written since may be wrong
    not_sent,      // the device was gone before the move started
    out_of_range,  // a page past the cache's pages was asked for
    misuse,        // a checked access outside its array (read as zero, write dropped)
    usage,         // the API used out of order or with another store's object
    cuda,          // a CUDA call failed
};
constexpr int DEVICE_STATUS = 0x10000;  // DEVICE_STATUS | s: the device answered status s (NVMe: SCT/SC)
constexpr unsigned STATUS_BITS = 0xffff;  // the device status kept in such a code

class error_category_impl : public std::error_category {
public:
    const char* name() const noexcept override { return "xmem"; }
    std::string message(int v) const override
    {
        switch (static_cast<errc>(v)) {
        case errc::timeout: return "a move did not complete in time";
        case errc::not_sent: return "the device was gone before the move started";
        case errc::out_of_range: return "a page past the cache's pages";
        case errc::misuse: return "a checked access outside its array";
        case errc::usage: return "used out of order";
        case errc::cuda: return "a CUDA call failed";
        }
        return v & DEVICE_STATUS ? "the device answered status " + std::to_string(v & ~DEVICE_STATUS) : "unknown";
    }
};

inline const std::error_category& error_category() noexcept
{
    static const error_category_impl c;  // immutable, as std::generic_category()
    return c;
}
inline std::error_code make_error_code(errc e) noexcept { return {static_cast<int>(e), error_category()}; }

// A CUDA call that failed, as errc::cuda: "<where>: <what>: <error name> (<description>)". The lookups and the throw
// are out of line, so a caller's success path stays one compare and branch.
[[noreturn, gnu::noinline, gnu::cold]] inline void throw_cuda(cudaError_t e, const char* where, const char* what)
{
    throw std::system_error(make_error_code(errc::cuda), std::string(where) + ": " + what + ": " + cudaGetErrorName(e) +
                                                             " (" + cudaGetErrorString(e) + ")");
}
[[noreturn, gnu::noinline, gnu::cold]] inline void throw_cuda(CUresult e, const char* where, const char* what)
{
    const char *name = nullptr, *text = nullptr;
    cuGetErrorName(e, &name), cuGetErrorString(e, &text);
    throw std::system_error(make_error_code(errc::cuda), std::string(where) + ": " + what + ": " + (name ? name : "CUresult") +
                                                             " (" + (text ? text : std::to_string(int(e))) + ")");
}
inline void check_cuda(cudaError_t e, const char* where, const char* what)
{
    if (e != cudaSuccess) [[unlikely]]
        throw_cuda(e, where, what);
}
inline void check_cuda(CUresult e, const char* where, const char* what)
{
    if (e != CUDA_SUCCESS) [[unlikely]]
        throw_cuda(e, where, what);
}

// The code for the cache's first failure (xmem::error): {} for none.
inline std::error_code device_error(unsigned s) noexcept
{
    if (!s)
        return {};
    if (s == TIMEOUT)
        return make_error_code(errc::timeout);
    if (s == NOT_SENT)
        return make_error_code(errc::not_sent);
    if (s == OUT_OF_RANGE)
        return make_error_code(errc::out_of_range);
    return {static_cast<int>(DEVICE_STATUS | (s & STATUS_BITS)), error_category()};
}

}  // namespace xmem

namespace std {
template <> struct is_error_code_enum<xmem::errc> : true_type {};
}  // namespace std
