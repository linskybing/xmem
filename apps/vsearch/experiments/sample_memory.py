"""Sample NVIDIA device/process memory and Linux RSS for one vsearch process."""

import csv
from pathlib import Path
import re
import subprocess
import threading
import time


class MemorySampler:
    def __init__(self, directory, gpu, interval_ms):
        self.gpu = gpu
        self.interval = interval_ms / 1000
        self.stop = threading.Event()
        self.thread = None
        self.samples = (directory / "memory.csv").open("x", newline="", encoding="utf-8")
        self.errors = (directory / "memory_sampler.stderr").open("x", encoding="utf-8")
        self.writer = csv.writer(self.samples)
        self.writer.writerow(["phase", "epoch", "device_mib", "process_mib", "rss_kib", "hwm_kib",
                              "probe_seconds"])

    def query(self, fields):
        try:
            return subprocess.check_output(
                ["nvidia-smi", f"--id={self.gpu}", fields, "--format=csv,noheader,nounits"],
                stderr=subprocess.STDOUT, text=True, timeout=2
            ).splitlines()
        except (OSError, subprocess.SubprocessError) as error:
            print(error, getattr(error, "output", ""), file=self.errors, flush=True)
            return []

    def sample(self, phase, pid=None, stopped=None):
        started = time.time()
        rss, hwm = "", ""
        if pid is not None:
            try:
                data = Path(f"/proc/{pid}/status").read_text(encoding="ascii")
                numbers = dict(re.findall(r"^(VmRSS|VmHWM):\s+(\d+)\s+kB", data, re.MULTILINE))
                rss, hwm = numbers.get("VmRSS", ""), numbers.get("VmHWM", "")
            except (OSError, UnicodeError):
                pass
        device = self.query("--query-gpu=memory.used")
        device_mib = device[0].strip() if len(device) == 1 and device[0].strip().isdigit() else ""
        process_mib = ""
        if pid is not None and not stopped.is_set():
            rows = self.query("--query-compute-apps=pid,used_gpu_memory")
            for row in rows:
                fields = [value.strip() for value in row.split(",")]
                if len(fields) == 2 and fields[0] == str(pid) and fields[1].isdigit():
                    process_mib = fields[1]
                    break
        ended = time.time()
        self.writer.writerow([phase, (started + ended) / 2, device_mib, process_mib, rss, hwm,
                              ended - started])
        self.samples.flush()

    def baseline(self):
        self.sample("baseline")

    def start(self, pid):
        def poll():
            while not self.stop.is_set():
                self.sample("process", pid, self.stop)
                self.stop.wait(self.interval)
        self.thread = threading.Thread(target=poll)
        self.thread.start()

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join()
        self.samples.close()
        self.errors.close()
