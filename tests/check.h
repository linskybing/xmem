// What the tests and benches share: a check that always runs (assert's side effects vanish under NDEBUG) and numbers
// from the command line, checked.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "xmem/drives.h"

// a macro, not a function: the message names the expression and its line
#define CK(x) do { if (!(x)) { fprintf(stderr, "failed: %s (line %d)\n", #x, __LINE__); exit(1); } } while (0)

// argv[i] as an unsigned number (decimal or 0x) in [lo, hi]; def when there are not that many arguments. Throws naming
// the argument otherwise.
inline uint64_t arg_u64(int argc, char** argv, int i, uint64_t def, uint64_t lo = 0, uint64_t hi = UINT64_MAX)
{
    uint64_t v = def;
    if (i < argc && (!xmem::to_u64(argv[i], v) || v < lo || v > hi))
        throw std::invalid_argument("argument " + std::to_string(i) + " must be a number from " + std::to_string(lo) +
                                    " to " + std::to_string(hi) + ": " + argv[i]);
    return v;
}
