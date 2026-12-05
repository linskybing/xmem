// What the tests share: a check that always runs (assert's side effects vanish under NDEBUG); numbers from the command
// line through xmem::arg_u64 / arg_u32, the test's own variables through xmem::env_str.
#pragma once
#include <cstdio>
#include <cstdlib>

#include "xmem/options.h"

// a macro, not a function: the message names the expression and its line
#define CK(x) do { if (!(x)) { fprintf(stderr, "failed: %s (line %d)\n", #x, __LINE__); exit(1); } } while (0)
