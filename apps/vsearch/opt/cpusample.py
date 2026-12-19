"""CPU time of one running program, for the busy-host experiment (opt/twossd.sh, LOADS): cpusample.py APP OUT_FILE

Waits for the process whose argv[0] is APP, then every 10 ms writes one line, "epoch run_s wait_s threads": the CPU time
its threads have used and the time they were ready to run but waited for a CPU, summed over all threads
(/proc/PID/task/*/schedstat, ns resolution; a thread that exits keeps its last value). Reads /proc only. Ends with the
process, or after 10 minutes. Interrupt and io_uring completion work outside the process's own threads is not its CPU time.
"""

import os
import sys
import time


def find(app):
    for p in os.listdir("/proc"):
        if p.isdigit():
            try:
                with open("/proc/%s/cmdline" % p, "rb") as f:
                    if f.read().split(b"\0")[0] == app.encode():
                        return p
            except OSError:
                pass
    return None


def main(app, out):
    end = time.time() + 600
    pid = None
    while pid is None and time.time() < end:
        pid = find(app)
        if pid is None:
            time.sleep(0.05)
    seen = {}
    with open(out, "w") as f:
        while pid is not None and time.time() < end:
            try:
                tids = os.listdir("/proc/%s/task" % pid)
            except OSError:
                break
            t0 = time.time()
            for tid in tids:
                try:
                    with open("/proc/%s/task/%s/schedstat" % (pid, tid)) as s:
                        v = s.read().split()
                    seen[tid] = (int(v[0]), int(v[1]))
                except (OSError, IndexError, ValueError):
                    pass
            t = (t0 + time.time()) / 2
            f.write("%.6f %.6f %.6f %d\n" % (t, sum(v[0] for v in seen.values()) / 1e9, sum(v[1] for v in seen.values()) / 1e9, len(tids)))
            f.flush()
            time.sleep(0.01)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
