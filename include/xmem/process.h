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

// Warns when the GPU has no GPUDirect RDMA write ordering: below OWNER a running kernel may see a peer's writes out of
// order, so a page could be read stale after its completion.
inline void warn_write_ordering()
{
    int dev = 0, v = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&v, cudaDevAttrGPUDirectRDMAWritesOrdering, dev) != cudaSuccess)
        return;
    if (v < cudaGPUDirectRDMAWritesOrderingOwner)
        fprintf(stderr, "xmem: GPU %d has no GPUDirect RDMA write ordering: peer writes may be seen out of order\n", dev);
}

// A free in a destructor: a failure cannot be thrown there, so it is reported.
inline void freed(cudaError_t e, const char* what) noexcept
{
    if (e != cudaSuccess)
        fprintf(stderr, "xmem: freeing %s failed: %s\n", what, cudaGetErrorString(e));
}

}  // namespace xmem
