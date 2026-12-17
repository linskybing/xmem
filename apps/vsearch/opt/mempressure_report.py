"""Tables for the memory-pressure experiment (opt/mempressure.sh): python3 mempressure_report.py OUT_DIR

Background throughput is membw's logical memcpy throughput (bytes read + written by its copies), not a DRAM counter.
For each vsearch run it is averaged over that run's own measurement window: from window_start_epoch (stderr) for the
summary's seconds, using the membw samples (100 ms, wall clock) whose interval lies inside the window.
"""

import glob
import os
import re
import statistics as st
import sys

INTERVAL = 0.1  # membw sample interval, s


def samples(path):
    out = []
    if os.path.exists(path):
        for line in open(path):
            m = re.match(r"membw t=([0-9.]+) GBps=([0-9.]+)", line)
            if m:
                out.append((float(m.group(1)), float(m.group(2))))
    return out


def mean_in(points, start, end):
    inside = [g for t, g in points if t - INTERVAL >= start - 0.02 and t <= end + 0.02]
    return st.mean(inside) if inside else float("nan")


def mean_value(path):
    if not os.path.exists(path):
        return float("nan")
    m = re.search(r"mean_GBps=([0-9.]+)", open(path).read())
    return float(m.group(1)) if m else float("nan")


def run(log):
    text = open(log).read()
    w = re.search(r"window_start_epoch ([0-9.]+)", text)
    s = [l.split() for l in text.splitlines() if l.startswith("summary")]
    if not w or not s:
        return None
    f = s[-1]
    return {"start": float(w.group(1)), "seconds": float(f[8]), "qps": float(f[9]), "p50": float(f[10]),
            "read": float(f[17]), "host": float(f[23]), "recall": f[24] + "/" + f[25], "bad": int(f[26])}


def fmt(x, spec):
    return "-" if x != x else format(x, spec)  # nan -> "-"


def main(out):
    print("Background throughput = membw logical memcpy throughput (read + written by its copies), not a DRAM counter.\n")

    print("B1. membw alone on the background CPUs")
    print("%8s %12s" % ("threads", "GB/s"))
    for path in sorted(glob.glob(os.path.join(out, "ceiling-*.mean")), key=lambda p: int(re.search(r"-(\d+)\.mean", p).group(1))):
        print("%8s %12s" % (re.search(r"-(\d+)\.mean", path).group(1), fmt(mean_value(path), ".1f")))

    print("\nB2. calibration: 4-thread probe on vsearch's cores at each background level")
    print("%8s %18s %14s %16s" % ("level", "background GB/s", "probe GB/s", "probe vs level 0"))
    cal = {}
    for path in glob.glob(os.path.join(out, "cal-probe-*.mean")):
        level = int(re.search(r"-(\d+)\.mean", path).group(1))
        probe = samples(path.replace(".mean", ".samples"))
        start = re.search(r"membw start t=([0-9.]+)", open(path.replace(".mean", ".samples")).read())
        bgp = samples(os.path.join(out, "cal-bg-%d.samples" % level))
        bg = mean_in(bgp, float(start.group(1)), probe[-1][0]) if (start and probe and bgp) else (0.0 if level == 0 else float("nan"))
        cal[level] = (bg, mean_value(path))
    for level in sorted(cal):
        bg, pr = cal[level]
        rel = pr / cal[0][1] * 100 if 0 in cal and cal[0][1] == cal[0][1] else float("nan")
        print("%8d %18s %14s %15s%%" % (level, fmt(bg, ".1f"), fmt(pr, ".1f"), fmt(rel, ".0f")))

    rows = {}
    for log in glob.glob(os.path.join(out, "run-*.log")):
        m = re.search(r"run-(\d+)-(\w+)-(\d+)\.log$", log)
        r = run(log)
        if not m or not r:
            continue
        level, arm, rep = int(m.group(1)), m.group(2), int(m.group(3))
        bgp = samples(os.path.join(out, "bg-%d-%d.samples" % (level, rep)))
        r["bg"] = mean_in(bgp, r["start"], r["start"] + r["seconds"]) if level else 0.0
        rows.setdefault((level, arm), []).append(r)

    arms = ["uring", "gpu", "xcache"]
    base = {a: st.median(r["qps"] for r in rows[(0, a)]) for a in arms if (0, a) in rows}
    print("\nC. QPS under background memory load (medians over reps; background throughput during each arm's own window)")
    print("%6s %-7s %18s %14s %9s %8s %7s %8s %-13s %s" % ("level", "arm", "background GB/s", "probe GB/s", "QPS", "vs lvl 0",
                                                          "p50", "read", "recall", "bad(n)"))
    for level in sorted({k[0] for k in rows}):
        for a in arms:
            if (level, a) not in rows:
                continue
            r = rows[(level, a)]
            q = st.median(x["qps"] for x in r)
            bgs = [x["bg"] for x in r if x["bg"] == x["bg"]]
            rel = (q / base[a] - 1) * 100 if a in base else float("nan")
            print("%6d %-7s %18s %14s %9.0f %7s%% %7.2f %8.2f %-13s %d(%d)" % (
                level, a, fmt(st.median(bgs), ".1f") if bgs else "-", fmt(cal.get(level, (0, float("nan")))[1], ".1f"), q,
                fmt(rel, "+.1f"), st.median(x["p50"] for x in r), st.median(x["read"] for x in r), r[0]["recall"],
                sum(x["bad"] for x in r), len(r)))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/dev/shm/mp")
