// Self-describing drive content for full-run read checks: the 8-byte word at byte offset a of the partition is a function
// of a alone and never zero, so a read that landed at the wrong place, came from the wrong LBA or never landed is seen.
#pragma once
#include <cstdint>

#ifdef __CUDACC__
#define XMEM_PATTERN_HD __host__ __device__
#else
#define XMEM_PATTERN_HD
#endif

namespace xmem::arbiter {

XMEM_PATTERN_HD inline uint64_t pattern_word(uint64_t a)  // splitmix64 finaliser
{
    uint64_t z = a + 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return (z ^ (z >> 31)) | 1;
}

}  // namespace xmem::arbiter
