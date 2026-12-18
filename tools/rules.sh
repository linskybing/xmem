#!/bin/bash
# rules.sh: the repository's structural rules, checked by `make check-host`; prints each broken rule and exits 1.
# Layers: the cache core (cache.cuh and what it may include) names no backend, no configuration and no container; only
# nvme_backend.cuh includes nvme.cuh; backends include no container; array.cuh builds on the core and default_cache.cuh
# only; the library includes only its own headers and system ones (so no plugin's header); arbiter/: core < sched <
# issue, check < serve, zerosm. Configuration: the
# environment is read only in options.h; setenv / putenv / unsetenv nowhere; no XMEM_POLICY. Logs: the library prints
# only on error or warning paths (the allow-list below, each with its reason). Ordering: completions leave the CPU
# issuers only through flushed() (WaveIssuer: inside WaveDone::count, before done[w]), skipped only through
# skip_flush_for_timing(), which only the programs' ARB_FLUSH=0 calls. Doorbells: GPU code picks a queue only in the places below, each with one queue per warp (a tripwire).
cd "$(dirname "$0")/.." || exit 2
bad=0
fail() { echo "rules: $*"; bad=1; }
if git rev-parse --is-inside-work-tree > /dev/null 2>&1; then
  files() { git ls-files --cached --others --exclude-standard "$@"; }
else  # an exported tree: every file under the named directories
  files() { for p in "$@"; do [ -d "${p%/\*}" ] && find "${p%/\*}" -type f; done | sort; }
fi
inc() { sed -nE 's/^[[:space:]]*#[[:space:]]*include[[:space:]]*[<"]([^>"]+)[>"].*/\1/p' "$1"; }  # what a file includes
code_of() { awk '{sub(/\/\/.*/, ""); print FILENAME ":" FNR ": " $0}' "$@"; }  # file:line: code, comments dropped
lib=() code=()
while IFS= read -r f; do lib+=("$f"); done < <(files 'include/*' | grep -E '\.(h|cuh|hpp)$')
while IFS= read -r f; do code+=("$f"); done < <(files 'include/*' 'tests/*' 'bench/*' 'arbiter/*' 'apps/*' 'tools/*' 'kernel/*' | grep -E '\.(h|cuh|hpp|cu|cpp|cc|cxx|c)$')
[ ${#lib[@]} -gt 0 ] || { echo "rules: no library files found under include/"; exit 2; }

core=(include/xmem/cache.cuh include/xmem/policy.cuh include/xmem/core/backend.h include/xmem/core/cuda_compat.h include/xmem/core/ptx.cuh)
for f in "${core[@]}"; do
  while IFS= read -r i; do
    case " ${core[*]} " in *" include/$i "*) ;; *) fail "$f (cache core) includes $i";; esac
  done < <(inc "$f" | grep '^xmem/')
  code_of "$f" | grep -E '\bnvme_|\boptions::|\bbasic_store\b|[^:]\barray<' &&
    fail "$f (cache core) names a backend, the configuration or a container above"
done
for f in "${lib[@]}"; do
  [ "$f" = include/xmem/nvme/nvme_backend.cuh ] || ! inc "$f" | grep -qx 'xmem/nvme/nvme.cuh' || fail "$f includes xmem/nvme/nvme.cuh (only nvme_backend.cuh may)"
  while IFS= read -r i; do
    fail "$f includes \"$i\", not a header of the library"
  done < <(sed -nE 's/^[[:space:]]*#[[:space:]]*include[[:space:]]*"([^"]+)".*/\1/p' "$f" | grep -v '^xmem/')
done
for f in include/xmem/nvme/nvme.cuh include/xmem/nvme/nvme_backend.cuh; do
  inc "$f" | grep -qE '^xmem/(store\.h|array\.cuh)$' && fail "$f (backend) includes a container"
done
if [ -f include/xmem/array.cuh ]; then
  while IFS= read -r i; do
    case " ${core[*]} include/xmem/default_cache.cuh " in *" include/$i "*) ;; *) fail "include/xmem/array.cuh includes $i";; esac
  done < <(inc include/xmem/array.cuh | grep '^xmem/')
fi

# The arbiter's folders include their own and lower layers only, and no code file sits loose in arbiter/.
arb_may() { case $1 in core) echo core;; sched) echo core sched;; issue|check) echo core sched "$1";;
  serve|zerosm) echo core sched issue check "$1";; esac; }
while IFS= read -r f; do
  d=${f#arbiter/}; d=${d%%/*}
  [ -n "$(arb_may "$d")" ] || { fail "$f is not in a feature folder of arbiter/ (core, sched, issue, check, serve, zerosm)"; continue; }
  while IFS= read -r i; do
    case " $(arb_may "$d") " in *" ${i%%/*} "*) ;; *) fail "$f ($d) includes $i";; esac
  done < <(inc "$f" | grep -E '^(core|sched|issue|check|serve|zerosm)/')
done < <(files 'arbiter/*' | grep -E '\.(h|cuh|cu|cpp)$')

# tests/paths/conformance.cpp snapshots the environment to check that a plugin leaves it unchanged
code_of "${code[@]}" | grep -E '\b(secure_)?getenv\b|\benviron\b' | grep -vE '^(include/xmem/options\.h|tests/paths/conformance\.cpp):' &&
  fail "the environment is read above (only include/xmem/options.h may)"
code_of "${code[@]}" | grep -E '\b(setenv|putenv|unsetenv|clearenv)\b' && fail "setenv / putenv / unsetenv above"
grep -n 'XMEM_POLICY' "${code[@]}" && fail "XMEM_POLICY above (the policy is a type: basic_cache<Policy, Backend>)"
code_of "${lib[@]}" | grep -E '\benv_(str|u64|f64|list)\b' | grep -v '^include/xmem/options.h:' && fail "library reads the environment outside options.h above"

# main.h: an exception that ended the program; registry.h: a plugin that failed to register (before main); process.h:
# a warning that peer writes may be seen out of order on this GPU, and a free that failed in a destructor; host.h: an
# unmap or release that failed in its destructor; unique_fd.h: a close that failed in its destructor.
allowed='^include/xmem/main\.h:.*fprintf\(stderr|^include/xmem/paths/registry\.h:.*fprintf\(stderr, "xmem: path type|^include/xmem/core/process\.h:.*fprintf\(stderr, "xmem: freeing %s failed|^include/xmem/nvme/queue_pair\.h:.*perror\("xmem: munmap|^include/xmem/nvme/host\.h:.*(perror\("xmem: munmap|fprintf\(stderr, "xmem: ((unmapping|releasing) pinned VRAM failed|GPU %d has no GPUDirect))|^include/xmem/core/unique_fd\.h:.*fprintf\(stderr, "xmem: close\(%d\) failed'
code_of "${lib[@]}" | grep -E '\b(printf|puts|fprintf|fputs|perror|vprintf|vfprintf|putchar)\b|std::(cout|cerr|clog)' | grep -vE "$allowed" &&
  fail "library prints above (only errors and warnings may, see allowed)"

# Ordering: the CPU issuers flush peer writes before they return completions (GPUs without write ordering): CpuP2P's reap
# returns through flushed() or through FlushHold with flushed() as its flush, MultiDriveCpuP2P's through flushed(); the
# only other caller of take_unflushed() is MultiDriveCpuP2P
flushed=$(code_of arbiter/issue/cpu_issuer.h | awk '/unsigned flushed\(unsigned n\)/, /return n;/')
grep -q 'cuFlushGPUDirectRDMAWrites(' <<< "$flushed" && grep -q 'if (n && flush_ && !timing_only_)' <<< "$flushed" ||
  fail "arbiter/issue/cpu_issuer.h: flushed() returns completions without cuFlushGPUDirectRDMAWrites, or skips it on another condition"
reap=$(code_of arbiter/issue/cpu_issuer.h | awk '/unsigned reap\(Done\* out, unsigned max, double now_ns\) override/, /: +}$/')
reap=$(sed -E 's/^[^:]*:[0-9]+: *//; s/ *$//' <<< "$reap")  # whole lines, so an allowed piece cannot carry another return
ok=('if (!flush_ || timing_only_) return flushed(take_unflushed(out, max, now_ns));'
  'return hold_.reap(out, max, now_ns, hold_ns(), in_flight_,'
  '[&](Done* d, unsigned m) { return take_unflushed(d, m, now_ns); }, [&](unsigned n) { flushed(n); });')
grep -qxF "${ok[0]}" <<< "$reap" && grep -qxF "${ok[2]}" <<< "$reap" &&
  ! grep 'return' <<< "$reap" | grep -qvxF -e "${ok[0]}" -e "${ok[1]}" -e "${ok[2]}" ||
  fail "arbiter/issue/cpu_issuer.h: CpuP2P::reap does not return through flushed(take_unflushed(...)) or FlushHold with flushed()"
code_of arbiter/issue/nvme_p2p_issuer.h | grep -qF 'return drives_[0].issuer->flushed(total);' ||
  fail "arbiter/issue/nvme_p2p_issuer.h: MultiDriveCpuP2P::reap does not return through flushed()"
code_of "${code[@]}" | grep -E '\btake_unflushed\(' | grep -vE '^arbiter/issue/(cpu_issuer|nvme_p2p_issuer)\.h:' &&
  fail "take_unflushed() called above (only the CPU issuers' reap may)"
code_of "${code[@]}" | grep -E '\btake_each\(' | grep -vE '^arbiter/issue/(cpu_issuer|nvme_p2p_issuer)\.h:|^arbiter/zerosm/(wave_issuer|test_wave_host)\.h:|^arbiter/zerosm/test_wave_issuer\.cpp:' &&
  fail "take_each() called above (only the CPU issuers and WaveIssuer may)"
code_of arbiter/zerosm/wave_issuer.h | grep -qF 'wd_.count(taken_, [&] { dev_.flushed(n); });' ||
  fail "arbiter/zerosm/wave_issuer.h: completions are not counted behind flushed() (WaveDone::count's flush)"
code_of "${code[@]}" | grep -E '\bskip_flush_for_timing\(\)' | grep -vE '^arbiter/(issue/cpu_issuer\.h|issue/nvme_p2p_issuer\.h|serve/arb_server\.cu|zerosm/bench_multireader\.cu|zerosm/bench_wave\.cu):' &&
  fail "skip_flush_for_timing() called above (only the programs' ARB_FLUSH=0 may)"
# Doorbells: the lanes of one warp write the doorbells of one queue per SSD (docs/design.md, NVMe queues). Reviewed:
# nvme_backend.cuh (queue() per warp; warp_queue() whole warps per queue, for ssd io and apps/vsearch; flush() one
# thread), the soft-controller tests.
# A tripwire for new places that index the queue array, not a proof: a change inside these files needs its own review.
code_of "${code[@]}" | grep -E '\b(dev|s)(\.|->)q *[[+]|nvme_queue *[&*] *[A-Za-z_]+ *= *[^;]*\[' |
  grep -vE '^(include/xmem/nvme/nvme_backend\.cuh|tests/cache/(nvme_soft|cache_soft)\.cu):' &&
  fail "a GPU queue is picked above outside the reviewed places (one queue per warp)"
[ $bad = 0 ] && echo "rules ok"
exit $bad
