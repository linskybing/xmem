// Where xmem's device code depends on the GPU vendor; CUDA only today (docs/porting.md: what a ROCm port changes).
// The cross-lane intrinsics (__shfl_sync, __ballot_sync, __activemask, __match_any_sync) and the fences keep their
// names on HIP, with 64-bit lane masks; __nanosleep, __ldcg, __ldcv and __stcg have no HIP namesake and would be
// defined here for it.
#pragma once
#if defined(__HIP_PLATFORM_AMD__)
#error "xmem has no ROCm port yet; docs/porting.md lists what one changes"
#endif

#include "xmem/core/ptx.cuh"

namespace xmem {

constexpr unsigned WARP = 32;  // lanes per warp; lane masks are 32-bit unsigned

}  // namespace xmem
