"""Read-only hardware sampling. Missing observations are represented by null."""
import os
import csv
import math
from pathlib import Path
import re
import shutil
import subprocess
import time


def read(path):
    try:
        return Path(path).read_text()
    except OSError:
        return ""


def delta(now, before):
    if now is None or before is None or now < before:
        return None
    return now - before


def rate(now, before, seconds):
    change = delta(now, before)
    return change / seconds if change is not None and seconds > 0 else None


def cpu_percent(now, before):
    if before is None or len(now) != len(before):
        return None, None
    changes = [delta(a, b) for a, b in zip(now, before)]
    if None in changes or not sum(changes):
        return None, None
    total = sum(changes)
    return 100 * (total - changes[3] - changes[4]) / total, 100 * changes[4] / total


def disk_metrics(now, before, seconds):
    if now is None:
        return {}
    result = dict.fromkeys(DISK_FIELDS)
    result.update(linux_read_bytes=now[2] * 512, queue_depth=now[8])
    # In-flight depth (index 8) is a gauge; the other fields are cumulative.
    if before is None or seconds <= 0 or any(now[i] < before[i] for i in range(11) if i != 8):
        return result
    for name, index, factor in (("read_MBps", 2, 512 / 1e6), ("write_MBps", 6, 512 / 1e6),
                                ("read_iops", 0, 1), ("write_iops", 4, 1),
                                ("disk_util", 9, .1), ("avg_queue_depth", 10, .001)):
        value = rate(now[index], before[index], seconds)
        result[name] = value * factor if value is not None else None
    reads, ms = delta(now[0], before[0]), delta(now[3], before[3])
    result["read_latency_ms"] = ms / reads if reads and ms is not None else None
    return result


GPU_FIELDS = ("gpu_util", "gpu_memory_util", "vram_used", "vram_total",
              "gpu_power_w", "gpu_temp_c", "pcie_rx_KBps", "pcie_tx_KBps")
DISK_FIELDS = ("linux_read_bytes", "queue_depth", "read_MBps", "write_MBps",
               "read_iops", "write_iops", "disk_util", "avg_queue_depth", "read_latency_ms")
PROCESS_FIELDS = ("process_vram", "rss", "hwm", "locked", "pinned", "voluntary_switches",
                  "involuntary_switches", "process_user_seconds", "process_system_seconds", "process_cpu")


def disk_rows(text):
    """Read exact named block counters, enabling a different display disk during a run."""
    disks = {}
    for line in text.splitlines():
        fields = line.split()
        if len(fields) >= 14:
            disks[fields[2]] = list(map(int, fields[3:14]))
    return disks


class GPU:
    def __init__(self, index):
        self.index = index
        self.nvml = self.handle = None
        self.error = None
        self.fallback = {}
        self.last_fallback = -math.inf
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nvml = pynvml
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        except Exception as error:
            self.error = f"NVML unavailable: {error}"

    def smi(self):
        """One bounded query at most every five seconds when NVML is unavailable."""
        if time.monotonic() - self.last_fallback < 5:
            return dict(self.fallback)
        self.last_fallback = time.monotonic()
        result = dict.fromkeys(GPU_FIELDS)
        result.update(gpu_backend="unavailable", gpu_epoch=None)
        executable = shutil.which("nvidia-smi")
        if executable is None:
            result["gpu_error"] = f"{self.error}; nvidia-smi not found"
        else:
            try:
                output = subprocess.check_output(
                    [executable, f"--id={self.index}",
                     "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu",
                     "--format=csv,noheader,nounits"], text=True, stderr=subprocess.DEVNULL, timeout=2)
                rows = list(csv.reader(output.strip().splitlines()))
                if len(rows) != 1 or len(rows[0]) != 6:
                    raise ValueError("unexpected nvidia-smi response")
                for key, value in zip(GPU_FIELDS[:6], rows[0]):
                    try:
                        number = float(value.strip())
                        if math.isfinite(number) and number >= 0:
                            result[key] = number * 2**20 if key.startswith("vram_") else number
                    except ValueError:
                        pass
                result.update(gpu_backend="nvidia-smi (5s)", gpu_epoch=time.time(),
                              gpu_error=f"{self.error}; fallback: PCIe and process VRAM unavailable")
                missing = [key for key in GPU_FIELDS[:6] if result[key] is None]
                if missing:
                    result["gpu_error"] += "; unsupported: " + ", ".join(missing)
            except (OSError, subprocess.SubprocessError, ValueError) as error:
                result["gpu_error"] = f"{self.error}; nvidia-smi failed: {error}"
        self.fallback = result
        return dict(result)

    def sample(self, pid):
        if self.handle is None:
            return self.smi()
        n, h = self.nvml, self.handle
        result = dict(gpu_backend="NVML", gpu_epoch=time.time())
        probes = {
            "gpu_util": lambda: n.nvmlDeviceGetUtilizationRates(h).gpu,
            "gpu_memory_util": lambda: n.nvmlDeviceGetUtilizationRates(h).memory,
            "vram_used": lambda: n.nvmlDeviceGetMemoryInfo(h).used,
            "vram_total": lambda: n.nvmlDeviceGetMemoryInfo(h).total,
            "gpu_power_w": lambda: n.nvmlDeviceGetPowerUsage(h) / 1000,
            "gpu_temp_c": lambda: n.nvmlDeviceGetTemperature(h, n.NVML_TEMPERATURE_GPU),
            "pcie_rx_KBps": lambda: n.nvmlDeviceGetPcieThroughput(h, n.NVML_PCIE_UTIL_RX_BYTES),
            "pcie_tx_KBps": lambda: n.nvmlDeviceGetPcieThroughput(h, n.NVML_PCIE_UTIL_TX_BYTES),
        }
        for key, probe in probes.items():
            try:
                result[key] = probe()
            except Exception:
                result[key] = None
        missing = [key for key in GPU_FIELDS if result[key] is None]
        if missing:
            result["gpu_error"] = "NVML unavailable/unsupported fields: " + ", ".join(missing)
        if pid is not None:
            try:
                value = next((p.usedGpuMemory for p in n.nvmlDeviceGetComputeRunningProcesses(h)
                              if p.pid == pid), None)
                if value is not None and 0 <= value < 2**63:
                    result["process_vram"] = value
            except Exception:
                result["process_gpu_error"] = "NVML process VRAM unavailable"
        return result

    def close(self):
        if self.nvml:
            try:
                self.nvml.nvmlShutdown()
            except Exception as error:
                self.error = f"NVML shutdown failed: {error}"
            finally:
                self.nvml = self.handle = None


class Hardware:
    def __init__(self, gpu, disk):
        self.gpu = GPU(gpu)
        self.gpu_index = gpu
        self.disk = disk
        self.previous = {}
        self.last_time = None
        self.boot_id = read("/proc/sys/kernel/random/boot_id").strip()

    def adopt(self, sample):
        """Resume local rate calculations from a recent same-boot counter snapshot."""
        baseline = sample.get("counter_baseline") or {}
        now = time.monotonic()
        stamp = baseline.get("monotonic")
        if (self.boot_id and baseline.get("boot_id") == self.boot_id and
                isinstance(stamp, (float, int)) and 0 <= now - stamp <= 30 and
                (self.last_time is None or stamp > self.last_time)):
            self.previous = dict(baseline.get("cpus", {}))
            self.previous["disks"] = baseline.get("disks", {})
            self.last_time = stamp
            return True
        return False

    def sample(self, pid=None):
        gpu = self.gpu.sample(pid)
        now = time.monotonic()
        seconds = now - self.last_time if self.last_time is not None else 0
        self.last_time = now
        result = {"epoch": time.time(), **gpu, "gpu_index": self.gpu_index, "dram_bandwidth": None,
                  "counter_interval": seconds, "disk": self.disk}
        errors = {}
        if gpu.get("gpu_error"):
            errors["gpu"] = gpu["gpu_error"]
        cpus = {}
        for line in read("/proc/stat").splitlines():
            fields = line.split()
            if not fields:
                continue
            if re.fullmatch(r"cpu\d*", fields[0]) and len(fields) >= 9:
                cpus[fields[0]] = list(map(int, fields[1:9]))
            elif fields[0] == "ctxt":
                result["system_context_switches"] = int(fields[1])
        per_core = {}
        for name, values in cpus.items():
            busy, wait = cpu_percent(values, self.previous.get(name))
            if name == "cpu":
                result.update(cpu_util=busy, io_wait=wait)
                hz = os.sysconf("SC_CLK_TCK")
                result.update(system_user_seconds=(values[0] + values[1]) / hz,
                              system_kernel_seconds=values[2] / hz)
            else:
                per_core[name] = busy
        result["per_core"] = per_core
        if "cpu" not in cpus:
            errors["cpu"] = "/proc/stat CPU counters unavailable"
        elif result.get("cpu_util") is None:
            errors["cpu"] = "Awaiting two valid CPU counter samples (initial sample or reset)"
        for key in list(self.previous):
            if re.fullmatch(r"cpu\d*", key):
                del self.previous[key]
        self.previous.update(cpus)
        mem = {}
        for line in read("/proc/meminfo").splitlines():
            key, _, value = line.partition(":")
            if value.strip().endswith("kB"):
                mem[key] = int(value.split()[0]) * 1024
        result.update(ram_total=mem.get("MemTotal"), ram_available=mem.get("MemAvailable"))
        if "MemTotal" in mem and "MemAvailable" in mem:
            result["ram_used"] = mem["MemTotal"] - mem["MemAvailable"]
        else:
            errors["ram"] = "/proc/meminfo total/available memory unavailable"
        if pid is not None:
            status = dict(line.split(":", 1) for line in read(f"/proc/{pid}/status").splitlines() if ":" in line)
            for key, label in (("VmRSS", "rss"), ("VmHWM", "hwm"), ("VmLck", "locked"),
                               ("VmPin", "pinned"), ("voluntary_ctxt_switches", "voluntary_switches"),
                               ("nonvoluntary_ctxt_switches", "involuntary_switches")):
                if key in status:
                    fields = status[key].split()
                    result[label] = int(fields[0]) * (1024 if len(fields) > 1 and fields[1] == "kB" else 1)
            raw = read(f"/proc/{pid}/stat")
            if raw:
                fields = raw.rsplit(")", 1)[1].split()
                hz = os.sysconf("SC_CLK_TCK")
                user, system = int(fields[11]) / hz, int(fields[12]) / hz
                total = user + system
                old = self.previous.get("process")
                result.update(process_user_seconds=user, process_system_seconds=system)
                utilization = rate(total, old, seconds)
                result["process_cpu"] = 100 * utilization if utilization is not None else None
                self.previous["process"] = total
            else:
                errors["process"] = "Process counters unavailable or process exited"
        disks = disk_rows(read("/proc/diskstats"))
        previous_disks = self.previous.get("disks", {})
        result["disks"] = {name: disk_metrics(counters, previous_disks.get(name), seconds)
                           for name, counters in disks.items()}
        self.previous["disks"] = disks
        if self.disk in result["disks"]:
            result.update(result["disks"][self.disk])
        displayed = [self.disk] if self.disk else [name for name in disks if re.fullmatch(r"nvme\d+n\d+", name)]
        if self.disk and self.disk not in disks:
            errors["disk"] = f"{self.disk} unavailable in /proc/diskstats"
        elif not displayed:
            errors["disk"] = "No NVMe namespace counters available in /proc/diskstats"
        elif any(result["disks"][name].get("read_MBps") is None for name in displayed):
            errors["disk"] = "Awaiting two valid SSD counter samples (initial sample or reset)"
        result["errors"] = errors
        result["counter_baseline"] = dict(boot_id=self.boot_id, monotonic=now, cpus=cpus, disks=disks)
        return result

    def close(self):
        self.gpu.close()
