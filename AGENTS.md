# Rules for this repository

## Code
- Least code that is correct: delete before adding, reuse what exists, no option, layer or abstraction nobody uses.
- SOLID: one responsibility per function and file; a new tier or backend is added beside existing code, not by
  rewriting callers; layers meet only at small contracts (kernel ioctl structs, the device/host interface).
- 12-factor: configuration only from environment variables and flags; no machine paths, hostnames, device names,
  users or credentials in code, scripts or docs; processes keep no hidden state; logs go to stdout/stderr.
- Clean code: names say what things are; a comment only for a why the code cannot show, in one line; no dead code.
- Performance first: no allocation, system call or lock on a per-request path unless a measurement shows it is needed.
- Validate at trust boundaries; never drop error handling.

## Content
- Only code, build files, reusable scripts (setup, test, benchmark) and the READMEs they need.
- No research material: no papers, PDFs, notes, raw logs, measurement output or one-off probes.
- Kernel changes are patch files against a named upstream version (`kernel/NNNN-*.patch`).

## Git
- Messages describe the change; no AI attribution or co-author trailers.
