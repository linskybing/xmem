// The cache most code uses: the clock policy (policy.cuh) over GPU-issued NVMe (nvme_backend.cuh).
#pragma once
#include "xmem/cache.cuh"
#include "xmem/nvme_backend.cuh"

namespace xmem {

using cache = basic_cache<clock_policy, nvme_backend>;

}  // namespace xmem
