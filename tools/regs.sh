#!/bin/bash
# regs.sh A B [ARCH]: registers, stack and spill bytes of every kernel in the programs of trees A and B (ptxas -v; ARCH
# default native), paired by demangled name with the cache's type spelled one way, then the kernels whose numbers differ
# and those in one tree only. Needs nvcc; compiles to cubins, writes nothing in the trees; a failed compile stops it.
set -u
[ $# -ge 2 ] || { echo "usage: regs.sh A B [ARCH]" >&2; exit 2; }
A=$1 B=$2 ARCH=${3:-native}
out=$(mktemp -d) || exit 2
trap 'rm -rf "$out"' EXIT
for t in "$A" "$B"; do
  inc=()
  if grep -q '^CCCL' "$t/Makefile"; then  # a tree with the pinned CCCL (Makefile: cccl)
    make -s -C "$t" cccl || exit 1
    c=${CCCL:-$(make -s -C "$t" print-cccl)}
    case $c in /*) ;; *) c="$t/$c" ;; esac
    inc=(-I"$c/libcudacxx/include" -I"$c/cub" -I"$c/thrust")
  fi
  read -ra progs <<< "$(sed -n 's/^PROGS := //p' "$t/Makefile")"
  for p in "${progs[@]}"; do
    nvcc -O3 -arch="$ARCH" "${inc[@]}" -I"$t/include" -cubin -Xptxas -v "$t/$p.cu" -o "$out/x.cubin" > "$out/log" 2>&1 ||
      { echo "regs.sh: $t/$p.cu does not compile"; tail -5 "$out/log"; exit 1; }
    sed "s|^|$p |" "$out/log" >> "$out/$([ "$t" = "$A" ] && echo A || echo B).ptxas"
  done
done
PYTHONPATH="$(dirname "$0")" python3 - "$out/A.ptxas" "$out/B.ptxas" <<'PY'
import re, sys
from sass import plain
def kernels(path):
    k, props, name = {}, {}, None
    for line in open(path):
        prog, _, text = line.partition(' ')
        m = re.search(r"Compiling entry function '(\S+)'", text)
        if m:
            name = (prog, m.group(1)); continue
        m = re.search(r'(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads', text)
        if m and name:
            props[name] = m.groups(); continue
        m = re.search(r'Used (\d+) registers', text)
        if m and name:
            k[name] = (m.group(1),) + props.get(name, ('?', '?', '?'))
    names = {n: plain(n) for n in {n for _, n in k}}
    return {(p, names[n]): v for (p, n), v in k.items()}
a, b = kernels(sys.argv[1]), kernels(sys.argv[2])
print(f'kernels: {len(a)} in A, {len(b)} in B, {len(set(a) & set(b))} paired')
if not set(a) & set(b):
    sys.exit('regs.sh: no kernel paired')
diff = 0
for n in sorted(set(a) & set(b)):
    if a[n] != b[n]:
        diff += 1
        print(f'{n[0]}: {n[1][:110]}: registers {a[n][0]} -> {b[n][0]}, stack {a[n][1]} -> {b[n][1]}, spills {a[n][2]}/{a[n][3]} -> {b[n][2]}/{b[n][3]}')
print(f'{diff} kernels differ')
for n in sorted(set(a) ^ set(b)):
    v = a.get(n) or b.get(n)
    print(f"only in {'A' if n in a else 'B'}: {n[0]}: {n[1][:110]}: registers {v[0]}, stack {v[1]}, spills {v[2]}/{v[3]}")
PY
