// The cache most code uses: the clock policy (policy.cuh) over GPU-issued NVMe (nvme_backend.cuh).
#pragma once
#include "xmem/cache.cuh"
#include "xmem/nvme/nvme_backend.cuh"

namespace xmem {

using cache = basic_cache<clock_policy, nvme_backend>;
using store_cache = basic_cache<with_zero_pages<clock_policy>, nvme_backend>;  // never-written pages read as zeros

}  // namespace xmem
