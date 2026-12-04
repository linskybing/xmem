// cache_soft with another policy plugged in: a clock that admits every page to L2.
#include <cuda_runtime.h>

#include "xmem/policy.cuh"

// A type with the same members as clock_policy (policy.cuh), admit aside: deriving would hide its admit.
struct plain_clock {
    using base = xmem::clock_policy;
    static constexpr uint8_t PROMOTE = base::PROMOTE, FREQ_MAX = base::FREQ_MAX;
    __device__ static bool l1_spare(bool used) { return base::l1_spare(used); }
    __device__ static bool l1_fresh(bool host_tier) { return base::l1_fresh(host_tier); }
    __device__ static bool l2_spare(uint32_t step, bool hit, bool dirty) { return base::l2_spare(step, hit, dirty); }
    __device__ static uint8_t aged(uint8_t freq) { return base::aged(freq); }
    __device__ static bool admit(uint8_t, uint8_t) { return true; }
    __device__ static unsigned visit(bool cursor, unsigned lanes) { return base::visit(cursor, lanes); }
};
#define XMEM_POLICY plain_clock

#include "cache_soft.cu"

static_assert(std::is_same<xmem::policy, plain_clock>::value, "the policy named by XMEM_POLICY is the one in use");
