#!/usr/bin/env python3
"""SASS comparison (cuobjdump; needs CUDA). Two cubins: per function, whether the instructions (no addresses, no
encodings) are the same. One cubin and two function names: the instructions of the second that the first lacks and
the reverse, register numbers ignored (for the zero-overhead check: a container kernel against the same kernel on the
raw core calls).
    sass.py A.cubin B.cubin
    sass.py X.cubin --fn NAME_A NAME_B      (names: substrings of the mangled kernel names)"""
import difflib
import re
import subprocess
import sys


def plain(name):
    """A kernel's demangled name, the cache's type spelled one way (it was xmem::cache, then basic_cache<...>)."""
    s = subprocess.run(['c++filt', name], capture_output=True, text=True).stdout.strip() or name
    s = re.sub(r'\(anonymous namespace\)::', '', re.sub(r'^void ', '', s))
    s = re.sub(r'<[\w:]+, xmem::nvme_backend>(?=\()', '', s)
    return re.sub(r'xmem::basic_cache<[\w:]+, xmem::nvme_backend>|xmem::cache\b', 'cache', s)


def functions(path, pair_names=True):
    out = subprocess.run(['cuobjdump', '-sass', path], capture_output=True, text=True, check=True).stdout
    fns, name = {}, None
    for line in out.splitlines():
        m = re.match(r'\s*Function : (\S+)', line)
        if m:
            name = plain(m.group(1)) if pair_names else m.group(1)
            if name in fns:
                sys.exit(f'sass.py: two kernels named {name!r} once the cache type is spelled one way')
            fns[name] = []
            continue
        parts = line.split('*/', 1)  # "/*0123*/  INSTRUCTION ;  /* 0x... */"
        if name and len(parts) == 2 and re.fullmatch(r'\s*/\*[0-9a-f]{4,}', parts[0]):
            fns[name].append(' '.join(parts[1].split('/*', 1)[0].replace(';', ' ').split()))
    return fns


def shape(ins):
    """An instruction without register numbers, branch targets or constant-bank offsets."""
    ins = re.sub(r'\bU?R\d+\b', 'R', ins)
    ins = re.sub(r'\bU?P\d\b', 'P', ins)
    ins = re.sub(r'c\[0x[0-9a-f]+\]\[0x[0-9a-f]+\]', 'c[]', ins)
    return re.sub(r'0x[0-9a-f]+', 'N', ins)


def pick(fns, part):
    names = [n for n in fns if part in n]
    if len(names) != 1:
        sys.exit(f'sass.py: {part!r} matches {len(names)} functions')
    return names[0]


def main():
    if len(sys.argv) == 5 and sys.argv[2] == '--fn':
        fns = functions(sys.argv[1], pair_names=False)
        a, b = (fns[pick(fns, p)] for p in sys.argv[3:5])
        sa, sb = [shape(i) for i in a], [shape(i) for i in b]
        print(f'{sys.argv[3]}: {len(a)} instructions, {sys.argv[4]}: {len(b)}')
        for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, sa, sb, autojunk=False).get_opcodes():
            if op != 'equal':
                print(f'{op}: -{sa[i1:i2]} +{sb[j1:j2]}')
        return
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    a, b = functions(sys.argv[1]), functions(sys.argv[2])
    print(f'functions {len(a)} vs {len(b)}; only in A {len(set(a) - set(b))}, only in B {len(set(b) - set(a))}')
    for n in sorted(set(a) & set(b)):
        if a[n] != b[n]:
            print(f'DIFF {n[:100]} ({len(a[n])} vs {len(b[n])} instructions)')
    print('same:', sum(a[n] == b[n] for n in set(a) & set(b)))


if __name__ == '__main__':
    main()
