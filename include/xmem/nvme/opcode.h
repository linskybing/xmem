// NVMe I/O command opcodes (NVM command set), shared by GPU, host and arbiter code.
#pragma once
#include <cstdint>

namespace xmem {
enum : uint8_t { NVME_FLUSH = 0x00, NVME_WRITE = 0x01, NVME_READ = 0x02 };
}  // namespace xmem
