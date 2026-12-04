// cache_soft with another policy plugged in: a clock that admits every page to L2.
#include <cuda_runtime.h>

#include "xmem/policy.cuh"

// clock_policy with every page admitted: hiding the base's admit is the point (a static policy, no virtual call).
struct plain_clock : xmem::clock_policy {
    __device__ static bool admit(uint8_t, uint8_t) { return true; }
};
#define XMEM_POLICY plain_clock

#include "cache_soft.cu"

static_assert(std::is_same<xmem::policy, plain_clock>::value, "the policy named by XMEM_POLICY is the one in use");
