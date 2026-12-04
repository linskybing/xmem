// What the tests share: a check that always runs (assert's side effects vanish under NDEBUG) and counts from the
// command line, checked (xmem::arg_u64).
#pragma once
#include <cstdio>
#include <cstdlib>

#include "xmem/drives.h"

// a macro, not a function: the message names the expression and its line
#define CK(x) do { if (!(x)) { fprintf(stderr, "failed: %s (line %d)\n", #x, __LINE__); exit(1); } } while (0)

// a count of at least 1 that fits 32 bits
inline unsigned arg_u32(int argc, char** argv, int i, unsigned def)
{
    return static_cast<unsigned>(xmem::arg_u64(argc, argv, i, def, 1, UINT32_MAX));
}
