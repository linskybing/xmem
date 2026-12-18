// Process-level CUDA checks for attachments whose controller runs beside the app's kernels, and freeing in destructors.
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <stdexcept>

namespace xmem {

// Refuses lazy module loading, for controllers that run beside the app's kernels (a kernel first loaded then stalls).
inline void require_eager_loading()
{
    CUmoduleLoadingMode mode;
    if (cuInit(0) != CUDA_SUCCESS || cuModuleGetLoadingMode(&mode) != CUDA_SUCCESS)
        throw std::runtime_error("xmem: the CUDA driver did not answer for its module loading mode");
    if (mode != CU_MODULE_EAGER_LOADING)
        throw std::runtime_error("xmem: set CUDA_MODULE_LOADING=EAGER: kernels first loaded while the SSD's controller runs stall");
}

// A free in a destructor: a failure cannot be thrown there, so it is reported.
inline void freed(cudaError_t e, const char* what) noexcept
{
    if (e != cudaSuccess)
        fprintf(stderr, "xmem: freeing %s failed: %s\n", what, cudaGetErrorString(e));
}

}  // namespace xmem
