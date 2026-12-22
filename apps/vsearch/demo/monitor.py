"""Loopback-only dashboard with continuous hardware telemetry and session replay."""
import argparse
from collections import deque
import json
import os
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import tempfile
import threading
import time
from urllib.request import Request, urlopen
from hardware import Hardware, DISK_FIELDS, PROCESS_FIELDS

HERE = Path(__file__).resolve().parent


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def session_state(output, selected=None):
    latest = read_json(output / "latest.json") or {}
    name = selected or latest.get("session")
    if not name or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,100}", name):
        return {"session": None, "runs": {}, "simulated": False}
    session = output / name
    runs = {}
    for mode in ("baseline", "xmem"):
        state = read_json(session / mode / "state.json")
        if state:
            epoch = state.get("hardware", {}).get("epoch")
            if (state.get("status") == "running" and epoch is not None and
                    not -2 <= time.time() - epoch <= max(5, 3 * state.get("config", {}).get("interval", 1))):
                state["status"] = "stale"
                state["reason"] = "No recent samples; inspect runner and log"
            runs[mode] = state
    return {"session": name, "runs": runs, "simulated": False}


def active_run(state):
    running = [r for r in state["runs"].values() if r.get("status") == "running"
               and r.get("hardware", {}).get("epoch") is not None]
    return max(running, key=lambda r: r["hardware"]["epoch"], default=None)


def experiment_status(state):
    runs = state["runs"].values()
    if any(r["status"] == "running" for r in runs):
        return "RUNNING"
    if any(r["status"] in ("failed", "stale") for r in runs):
        return "FAILED" if any(r["status"] == "failed" for r in runs) else "STALE"
    return "COMPLETED" if any(r["status"] == "completed" for r in runs) else "IDLE"


def system_sample(sample, disk, source, config=None):
    """Project a sample onto the display device without changing saved run data."""
    config = config or {}
    result = {key: value for key, value in sample.items()
              if key not in (*PROCESS_FIELDS, *DISK_FIELDS, "counter_baseline", "process_gpu_error")}
    errors = {k: v for k, v in sample.get("errors", {}).items() if k != "process"}
    disks = sample.get("disks")
    if disks is None:  # historical / already-running pre-M12 runner
        name = config.get("disk")
        disks = {name: {key: sample.get(key) for key in DISK_FIELDS}} if name else {}
        errors["disk"] = "Runner provides only its selected disk; restart runner with M12 hardware.py"
    else:
        errors.pop("disk", None)
    if disk:
        if disk in disks:
            result.update(disks[disk])
            if disks[disk].get("read_MBps") is None:
                errors["disk"] = f"{disk}: awaiting two valid counter samples (initial sample or reset)"
        else:
            errors["disk"] = f"{disk} unavailable in current hardware samples"
        disks = {disk: disks[disk]} if disk in disks else {}
    elif sample.get("disks") is not None:
        disks = {name: values for name, values in disks.items() if re.fullmatch(r"nvme\d+n\d+", name)}
        if not disks:
            errors["disk"] = "No NVMe namespace counters available in /proc/diskstats"
        elif any(values.get("read_MBps") is None for values in disks.values()):
            errors["disk"] = "Awaiting two valid SSD counter samples (initial sample or reset)"
    result.update(disks=disks, disk=disk, source=source, errors=errors,
                  gpu_index=sample.get("gpu_index", config.get("gpu", 0)))
    baseline = sample.get("counter_baseline") or {}
    result.update(sample_monotonic=baseline.get("monotonic"), sample_boot=baseline.get("boot_id"))
    return result


class LiveHardware:
    """One server sampler, suspended while a fresh runner owns hardware sampling."""
    def __init__(self, output, interval, gpu, disk):
        self.output, self.interval, self.gpu, self.disk = output, interval, gpu, disk
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.thread = None
        self.collector = None
        self.next_idle = 0
        self.last_runner = None
        self.current = {}
        self.history = deque(maxlen=180)
        self.monitoring = dict(status="starting", source=None, last_updated=None,
                               interval=interval, selected_disk=disk, errors={})

    def start(self):
        self.thread = threading.Thread(target=self.loop, name="dashboard-hardware")
        self.thread.start()

    def loop(self):
        try:
            while not self.stop.is_set():
                started = time.monotonic()
                poll_interval = min(self.interval, 1)
                try:
                    poll_interval = self.tick()
                except Exception as error:
                    with self.lock:
                        self.current = {}
                        self.monitoring.update(status="error", source=None,
                                               runner_session=None, runner_mode=None,
                                               errors={"collector": str(error)})
                self.stop.wait(max(0, poll_interval - (time.monotonic() - started)))
        finally:
            if self.collector:
                self.collector.close()

    def tick(self):
        # Always follow the machine's latest active runner, even during historical replay.
        state = session_state(self.output)
        run = active_run(state)
        if run:
            raw = run["hardware"]
            interval = run["config"].get("interval", self.interval)
            counter_interval = raw.get("counter_interval")
            # The first runner sample and immediate post-launch sample can be
            # too close to establish meaningful rates. Keep idle telemetry
            # through this boundary until the runner has a usable interval.
            if (counter_interval is None or counter_interval >= min(.25, interval / 2)
                    or not self.current):
                self.last_runner = raw
                sample = system_sample(raw, self.disk, "runner", run["config"])
                self.publish(sample, interval, state["session"], run.get("mode"))
                return min(self.interval, interval, 1)
        # Poll session state promptly even when idle hardware sampling is slower.
        # This also lets a short-interval runner take over without waiting 10 s.
        now = time.monotonic()
        if self.last_runner is None and self.current and now < self.next_idle:
            return min(self.interval, 1, self.next_idle-now)
        if self.collector is None:
            self.collector = Hardware(self.gpu, self.disk)
        if self.last_runner is not None:
            if not self.collector.adopt(self.last_runner):
                # Avoid long rate windows after old/stale runners. A recent
                # local sample may already be newer than the boundary sample.
                previous = self.collector.last_time
                if previous is None or now-previous > max(2, 2*self.interval):
                    self.collector.previous.clear()
                    self.collector.last_time = None
            self.last_runner = None
        self.next_idle = now + self.interval
        sample = system_sample(self.collector.sample(), self.disk, "monitor")
        self.publish(sample, self.interval)
        return min(self.interval, 1)

    def publish(self, sample, interval, session=None, mode=None):
        with self.lock:
            if self.history:
                previous = self.history[-1]
                same_boot = sample.get("sample_boot") and sample["sample_boot"] == previous.get("sample_boot")
                if same_boot and sample.get("sample_monotonic") is not None and previous.get("sample_monotonic") is not None:
                    older = sample["sample_monotonic"] < previous["sample_monotonic"]
                else:
                    older = sample["epoch"] < previous["epoch"]
                if older:
                    return
            # An HTTP refresh or a slower runner must not invent additional observations.
            if not self.history or (sample["epoch"], sample["source"]) != (
                    self.history[-1]["epoch"], self.history[-1]["source"]):
                self.history.append(sample)
            self.current = sample
            errors = sample.get("errors", {})
            self.monitoring.update(status="degraded" if errors else "collecting", source=sample["source"],
                                   last_updated=sample["epoch"], interval=interval, errors=errors,
                                   selected_disk=self.disk, gpu_index=sample.get("gpu_index"),
                                   runner_session=session, runner_mode=mode)

    def snapshot(self):
        with self.lock:
            return dict(hardware=self.current, hardware_history=list(self.history),
                        monitoring=dict(self.monitoring))

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join()


def mock_state(seconds):
    import math
    runs = {}
    for i, mode in enumerate(("baseline", "xmem")):
        duration = 18 if i == 0 else 216000/14500
        elapsed = min(duration, max(0, seconds - i * 19))
        if seconds < i * 19:
            continue
        qps = 12000 if i == 0 else 14500
        def point(t):
            queries = 216000 if t == duration else int(t*qps/100)*100
            drive = queries * (240000 if i == 0 else 190000)
            h2d = queries*24000 if i == 0 else 0
            return {"hardware": dict(epoch=t, gpu_util=70+i*12+8*math.sin(t), cpu_util=28-i*15+4*math.cos(t),
                                    vram_used=(3+i*4)*2**30, vram_total=12*2**30,
                                    ram_used=(10-i*2)*2**30, ram_total=32*2**30,
                                    read_MBps=2800 if i == 0 else 0, rss=(3-i)*2**30,
                                    process_cpu=220-i*115, gpu_power_w=145+i*20, gpu_temp_c=61+i*4,
                                    process_vram=(2+i*4)*2**30),
                    "app": dict(completed_batches=queries//100, completed_queries=queries, elapsed_seconds=t,
                                rolling_qps=qps+200*math.sin(t), achieved_qps=qps,
                                latency_ms=16-i*2+math.sin(t), search_ms=3, pages_ms=0 if i else .4,
                                read_ms=8-i, rerank_ms=0 if i else .2, recall_id=.9655,
                                p50_ms=16-i*2, p99_ms=19-i*2, bad=0 if t == duration else None,
                                drive_bytes=drive, host_bytes=None if i else drive+3*h2d,
                                host_staging_bytes=0 if i else drive, h2d_bytes=None if i else h2d,
                                direct_bytes=drive if i else None, ssd_requests=drive//4096,
                                drive_bytes_per_query=190000 if i else 240000,
                                host_staging_per_query=0 if i else 240000, h2d_per_query=None if i else 24000,
                                cpu_seconds_per_10k_estimated=1.8-i*.9, cache_hit_rate=None,
                                **(dict(cache={"l1_hits": 1900000, "l2_hits": 200000, "ssd_reads": 800000,
                                               "ssd_writes": 0, "retries": 0},
                                        l1_fills_incl_warmup=1000000, l2_misses_incl_warmup=800000, l2_fill_share=20,
                                        l2_to_gpu_bytes_incl_warmup=200000*4096,
                                        l2_to_gpu_per_query_incl_warmup=200000*4096/216500)
                                   if i and t == duration else dict(cache={})))}
        current = point(elapsed)
        runs[mode] = dict(mode=mode, status="completed" if elapsed == duration else "running",
                          config=dict(dataset="DEEP30M", rows=30000000, dimension=96, length=12288000000,
                                      batch_size=100, batches=2160, warm=5, nprobe=128,
                                      candidates=60, offered_qps=0, threads=2, pipeline=2, copy="records",
                                      arm="xcache" if i else "uring", cache_pages=65536, l2_pages=1048576, chain="host",
                                      disk="mock-nvme", query_count=10000),
                          **current, peaks={"vram_used": current["hardware"]["vram_used"], "rss": current["hardware"]["rss"]},
                          history=[point(t) for t in range(int(elapsed))]+[current], wall_seconds=elapsed)
    result = {"session": "simulated", "runs": runs, "simulated": True}
    # A simulated live timeline continues independently of recorded mock runs.
    # All these timestamps are relative seconds, never real hardware readings.
    def live(t):
        baseline = 0 <= t < 18
        xmem = 19 <= t < 19 + 216000/14500
        busy = baseline or xmem
        disk = dict(read_MBps=2800 if baseline else 0, write_MBps=12 if busy else 2,
                    read_iops=56000 if baseline else 0, write_iops=200 if busy else 20,
                    disk_util=85 if baseline else 3)
        return dict(epoch=t, gpu_epoch=t, gpu_index=0, gpu_backend="simulated",
                    gpu_util=(70 if baseline else 82 if xmem else 4)+2*math.sin(t),
                    cpu_util=(28 if baseline else 13 if xmem else 7)+math.cos(t),
                    vram_used=(3 if baseline else 7 if xmem else 1)*2**30, vram_total=12*2**30,
                    ram_used=10*2**30, ram_available=22*2**30, ram_total=32*2**30,
                    gpu_power_w=145 if busy else 35, gpu_temp_c=61 if busy else 40,
                    disks={"mock-nvme": disk}, **disk)
    current = live(seconds)
    result.update(status=experiment_status(result), hardware=current,
                  hardware_history=[live(t) for t in range(max(0, int(seconds)-178), int(seconds))]+[current],
                  monitoring=dict(status="simulated", source="mock", last_updated=current.get("epoch"),
                                  interval=1, selected_disk="mock-nvme", errors={}, gpu_index=0))
    return result


def serve(args):
    started = time.monotonic()
    token = secrets.token_hex(32)
    control = control_path(args.port)
    collector = None if args.mock else LiveHardware(args.output, args.interval, args.gpu, args.disk)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                body = (HERE / "index.html").read_bytes()
                content_type = "text/html; charset=utf-8"
            elif self.path == "/api/state":
                seconds = args.mock_at if args.mock_at is not None else time.monotonic()-started
                if args.mock:
                    state = mock_state(seconds)
                else:
                    state = session_state(args.output, args.session)
                    state.update(collector.snapshot(), status=experiment_status(state))
                body = json.dumps(state, allow_nan=False).encode()
                content_type = "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

        def do_POST(self):
            if self.path != "/api/stop" or not secrets.compare_digest(
                    self.headers.get("Authorization", ""), "Bearer " + token):
                self.send_error(403)
                return
            self.send_response(204)
            self.end_headers()
            self.server.shutdown()

    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        # Only the server that successfully bound this port publishes its token.
        control.parent.mkdir(mode=0o700, exist_ok=True)
        if control.parent.is_symlink() or (hasattr(os, "getuid") and
                (control.parent.stat().st_uid != os.getuid() or control.parent.stat().st_mode & 0o077)):
            raise RuntimeError("monitor control directory must be private to the current user")
        fd, temporary = tempfile.mkstemp(dir=control.parent)
        with os.fdopen(fd, "w") as stream:
            stream.write(token)
        Path(temporary).replace(control)
        print(f"VSearch dashboard http://127.0.0.1:{args.port} (Ctrl+C to stop)", flush=True)
        try:
            if collector:
                collector.start()
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            if collector:
                collector.close()
            if control.exists() and control.read_text() == token:
                control.unlink()


def control_path(port):
    owner = str(os.getuid()) if hasattr(os, "getuid") else os.environ.get("USERNAME", "user")
    return Path(tempfile.gettempdir()) / f"vsearch-demo-{owner}" / f"{port}.token"


def stop(port):
    token = control_path(port).read_text()
    request = Request(f"http://127.0.0.1:{port}/api/stop", method="POST",
                      headers={"Authorization": "Bearer " + token})
    with urlopen(request, timeout=5) as response:
        print("Monitor stop requested" if response.status == 204 else "Unexpected response")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--mock-at", type=float, help="freeze simulated replay at a given second")
    parser.add_argument("--stop", action="store_true", help="stop the monitor owned by this user and port")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--output", type=Path, default=HERE / "sessions")
    parser.add_argument("--session", help="display a specific saved session")
    parser.add_argument("--interval", type=float, default=1, help="idle hardware sampling interval in seconds (0.5–10)")
    parser.add_argument("--gpu", type=int, default=0, help="physical GPU index when idle; follows runner GPU during experiments")
    parser.add_argument("--disk", help="Linux diskstats name, e.g. nvme1n1; default shows each NVMe namespace")
    args = parser.parse_args()
    if not .5 <= args.interval <= 10 or args.gpu < 0:
        parser.error("interval must be 0.5–10 seconds and GPU index must be nonnegative")
    if args.disk and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.disk):
        parser.error("--disk must be an exact /proc/diskstats device name, without /dev/")
    if args.stop:
        stop(args.port)
    else:
        serve(args)
