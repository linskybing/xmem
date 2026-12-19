"""Tables for the busy-host experiment (opt/twossd.sh with LOADS): python3 busyhost_report.py OUT_DIR

Medians over reps. Per run, CPU time is taken over the run's own measurement window (window_start_epoch, for the summary's
seconds) from cpusample.py's samples, interpolated at both ends:
  CPU s/10K q   CPU seconds vsearch's threads used per 10,000 queries (cores in use = that / the window's seconds)
  wait s/10K q  seconds its threads were ready to run but waited for a CPU, per 10,000 queries
vs none: against the same configuration without load. vs uring: against the first uring configuration at the same load.
"""

import glob
import os
import re
import statistics as st
import sys

NAN = float("nan")


def at(points, t, i):
    """Column i of the samples at time t, interpolated; nan outside them."""
    for a, b in zip(points, points[1:]):
        if a[0] <= t <= b[0]:
            return a[i] + (b[i] - a[i]) * ((t - a[0]) / (b[0] - a[0]) if b[0] > a[0] else 0)
    return NAN


def cpu(path, start, seconds, queries):
    if not os.path.exists(path):
        return NAN, NAN
    pts = []
    for line in open(path):
        v = line.split()
        if len(v) == 4:
            pts.append(tuple(map(float, v)))
    return tuple((at(pts, start + seconds, i) - at(pts, start, i)) / queries * 1e4 for i in (1, 2))


def med(rows, key):
    v = [r[key] for r in rows if r[key] == r[key]]
    return st.median(v) if v else NAN


def pct(a, b):
    return "%+.1f%%" % ((a / b - 1) * 100) if a == a and b == b and b else "-"


def num(x, spec):
    return format(x, spec) if x == x else "-"


def main(out):
    print("Memory bandwidth left to vsearch's CPUs (4-thread membw probe, logical read + written)")
    for path in sorted(glob.glob(os.path.join(out, "probe-*.mean"))):
        m = re.search(r"mean_GBps=([0-9.]+)", open(path).read())
        print("  %-5s %s GB/s" % (re.search(r"probe-(\w+)\.mean$", path).group(1), m.group(1) if m else "-"))

    rows, loads, cfgs = {}, [], []
    for line in open(os.path.join(out, "runs.txt")):  # load, configuration, log; in run order
        load, cfg, log = line.rstrip("\n").split("\t")
        text = open(os.path.join(out, log)).read()
        w = re.search(r"window_start_epoch ([0-9.]+)", text)
        f = [l for l in text.splitlines() if l.startswith("summary")][-1].split()
        r = {"qps": float(f[9]), "p50": float(f[10]), "p99": float(f[11]), "search": float(f[13]), "bad": int(f[26])}
        r["cpu"], r["wait"] = cpu(os.path.join(out, log[:-4] + ".cpu"), float(w.group(1)), float(f[8]), float(f[7])) if w else (NAN, NAN)
        rows.setdefault((load, cfg), []).append(r)
        if load not in loads:
            loads.append(load)
        if cfg not in cfgs:
            cfgs.append(cfg)
    uring = next((c for c in cfgs if c.startswith("uring")), None)
    print("\n%-5s %-58s %8s %8s %8s %7s %7s %7s %11s %12s %s" % (
        "load", "version", "QPS", "vs none", "vs uring", "p50", "p99", "search", "CPU s/10Kq", "wait s/10Kq", "bad(n)"))
    for load in loads:
        for c in cfgs:
            r = rows.get((load, c))
            if not r:
                continue
            q = med(r, "qps")
            print("%-5s %-58s %8.0f %8s %8s %7.2f %7.2f %7.2f %11s %12s %d(%d)" % (
                load, c, q, pct(q, med(rows.get(("none", c), []), "qps")), pct(q, med(rows.get((load, uring), []), "qps")),
                med(r, "p50"), med(r, "p99"), med(r, "search"), num(med(r, "cpu"), ".3f"), num(med(r, "wait"), ".3f"),
                sum(x["bad"] for x in r), len(r)))


if __name__ == "__main__":
    main(sys.argv[1])
