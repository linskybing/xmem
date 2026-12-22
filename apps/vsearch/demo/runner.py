"""Launch a matched, read-only VSearch demo using the existing experiment supervisor."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import threading
import time
import uuid
import xml.etree.ElementTree as ET

from hardware import Hardware
from metrics import Metrics, atomic_json
from common import (LOCK, Deadline, box_lock, clean_environment, file_metadata,
                    run_command, positive_int)
from workloads import datasets_from
from prepare_queries import make_prefix

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def command(*args):
    return subprocess.check_output(args, text=True, timeout=10).strip()


def require(condition, message):
    if not condition:
        raise ValueError(message)


# Only known system-installed Chromium-family browser GPU subprocesses qualify.
DESKTOP_GPU_EXECUTABLES = {
    "/opt/google/chrome/chrome",
    "/usr/lib/chromium/chromium",
    "/usr/lib/chromium-browser/chromium-browser",
    "/opt/microsoft/msedge/msedge",
}


def gpu_memory_mib(value):
    match = re.fullmatch(r"(\d+)\s*(?:MiB)?", (value or "").strip())
    return int(match[1]) if match else None


def compute_processes(gpu_uuid):
    output = command("nvidia-smi", f"--id={gpu_uuid}",
                     "--query-compute-apps=pid,process_name,used_gpu_memory",
                     "--format=csv,noheader,nounits")
    processes = {}
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        require(len(row) == 3 and row[0].strip().isdecimal(), "invalid NVIDIA compute process row")
        pid = int(row[0])
        require(pid > 0 and pid not in processes, "invalid or duplicate NVIDIA compute PID")
        processes[pid] = dict(pid=pid, process_name=row[1].strip() or "N/A", gpu_memory_mib=gpu_memory_mib(row[2]))
    return processes


def gpu_process_types(gpu_uuid):
    # query-compute-apps does not expose the graphics/compute classification.
    # The NVIDIA XML process listing provides type for the selected physical GPU.
    root = ET.fromstring(command("nvidia-smi", f"--id={gpu_uuid}", "-q", "-x"))
    gpus = root.findall("gpu")
    require(len(gpus) == 1 and (gpus[0].findtext("uuid") or "").strip() == gpu_uuid,
            "NVIDIA process type query did not identify the selected GPU")
    container = gpus[0].find("processes")
    require(container is not None, "NVIDIA process type listing unavailable")
    processes = {}
    for node in container.findall("process_info"):
        pid = int(node.findtext("pid", "0"))
        require(pid > 0 and pid not in processes, "invalid or ambiguous NVIDIA process type PID")
        processes[pid] = dict(pid=pid, process_type=(node.findtext("type") or "").strip(),
                              process_name=(node.findtext("process_name") or "").strip() or "N/A",
                              gpu_memory_mib=gpu_memory_mib(node.findtext("used_memory")))
    return processes


def inspect_process(pid):
    """Read identity from procfs and reject a disappearing or replaced PID."""
    proc = Path("/proc") / str(pid)
    def start_time():
        return (proc / "stat").read_text().rsplit(")", 1)[1].split()[19]

    started = start_time()
    executable = os.readlink(proc / "exe")
    arguments = [os.fsdecode(arg) for arg in (proc / "cmdline").read_bytes().rstrip(b"\0").split(b"\0")]
    require(bool(arguments[0]), "empty process command line")
    require(start_time() == started and os.readlink(proc / "exe") == executable,
            "process identity changed during inspection")
    return executable, arguments


def classify_gpu_process(process, allow_desktop_gpu, type_error):
    if not allow_desktop_gpu:
        return "strict policy: active compute contexts are refused"
    if type_error:
        return f"NVIDIA process type inspection failed: {type_error}"
    if process.get("process_type") not in ("C+G", "G+C"):
        return "process type is not a verified combined compute/graphics context"
    try:
        executable, arguments = inspect_process(process["pid"])
    except (OSError, ValueError, IndexError) as error:
        return f"process inspection failed: {error}"
    process["executable"] = executable
    # Record the relevant role arguments only; unrelated command-line values
    # can contain user-specific URLs or other information.
    roles = [arg for arg in arguments[1:] if arg == "--type" or arg.startswith("--type=")]
    process["role_arguments"] = roles
    if executable not in DESKTOP_GPU_EXECUTABLES:
        return "executable is not a recognized system-installed browser"
    if arguments[0] != executable or roles != ["--type=gpu-process"]:
        return "process arguments do not uniquely identify the browser GPU subprocess"
    reported_name = process["process_name"]
    if reported_name.startswith("/") and reported_name.split(maxsplit=1)[0] != executable:
        return "NVIDIA process name conflicts with the inspected executable"
    return None


def check_gpu_processes(gpu_uuid, allow_desktop_gpu, output, session, phase):
    """Audit all compute contexts before allowing a workload under the box lock."""
    report = dict(epoch=time.time(), gpu_uuid=gpu_uuid, allow_desktop_gpu=allow_desktop_gpu,
                  session=session, phase=phase, processes=[], accepted=False)
    try:
        processes = compute_processes(gpu_uuid)
    except (OSError, ValueError, subprocess.SubprocessError, csv.Error) as error:
        report["error"] = f"NVIDIA compute process query failed: {error}"
        processes = {}
    type_error = None
    if processes:
        try:
            typed = gpu_process_types(gpu_uuid)
            for pid, info in typed.items():
                if pid in processes:
                    processes[pid]["process_type"] = info["process_type"]
                elif info["process_type"] != "G":
                    # Include compute/unknown contexts which appeared between queries.
                    processes[pid] = info
        except (OSError, ValueError, subprocess.SubprocessError, ET.ParseError) as error:
            type_error = str(error)
            report["type_query_error"] = type_error
    for process in processes.values():
        process.setdefault("process_type", None)
        reason = classify_gpu_process(process, allow_desktop_gpu, type_error)
        process.update(allowed=reason is None, reason=reason or "verified browser GPU subprocess (explicit opt-in)")
        report["processes"].append(process)
        memory = process["gpu_memory_mib"]
        print(f"GPU process {'ALLOW' if process['allowed'] else 'REJECT'} "
              f"PID={process['pid']} name={process['process_name']!r} "
              f"memory={str(memory) + ' MiB' if memory is not None else 'N/A'} "
              f"type={process['process_type'] or 'N/A'} reason={process['reason']}", flush=True)
    report["accepted"] = "error" not in report and all(p["allowed"] for p in report["processes"])
    audit = output / ".preflight"
    audit.mkdir(parents=True, exist_ok=True)
    path = audit / f"gpu-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex}.json"
    report["report_file"] = str(path)
    atomic_json(path, report)
    print(f"GPU process preflight metadata: {path}", flush=True)
    require(report["accepted"], report.get("error", "GPU already has active compute processes"))
    return report


def check_gpu_memory(args, gpu_uuid):
    memory = command("nvidia-smi", f"--id={gpu_uuid}", "--query-gpu=memory.free,memory.total",
                     "--format=csv,noheader,nounits").split(",")
    free_mib, total_mib = (int(value.strip()) for value in memory)
    if args.mode != "baseline" and args.xmem_arm == "xcache":
        require(args.cache_pages * 4096 < free_mib * 2**20,
                "available VRAM cannot hold configured xcache L1 pool plus runtime allocations")
    print(f"GPU {gpu_uuid}: {free_mib} / {total_mib} MiB free before initialization", flush=True)


L2_HOST_RESERVE = 8 * 2**30  # left to the index, staging and the rest of the machine, as in opt/twossd.sh


def check_host_memory(args):
    """xcache's L2 is pinned host RAM (cudaHostAlloc): refuse it before launch when it does not fit."""
    if args.mode == "baseline" or not args.l2_pages:
        return
    match = re.search(r"^MemAvailable:\s+(\d+) kB$", Path("/proc/meminfo").read_text(), re.MULTILINE)
    require(match is not None, "MemAvailable unavailable; cannot size the pinned xcache L2")
    available, wanted = int(match[1]) * 1024, args.l2_pages * 4096 + L2_HOST_RESERVE
    require(available >= wanted, f"xcache L2 needs {wanted // 2**20} MiB MemAvailable "
            f"(L2 plus 8 GiB reserve), found {available // 2**20} MiB")
    print(f"xcache L1 {args.cache_pages * 4096 / 2**20:g} MiB VRAM, L2 {args.l2_pages * 4096 / 2**20:g} MiB pinned "
          f"host RAM; MemAvailable {available // 2**20} MiB", flush=True)


def controller_health(disk):
    controller = re.fullmatch(r"(nvme\d+)n\d+", disk)
    require(controller is not None, "expected a single NVMe namespace")
    state = Path("/sys/class/nvme") / controller[1] / "state"
    require(state.read_text().strip() == "live", f"NVMe controller {controller[1]} is not live")


def raw_preflight(args):
    require(args.confirm_raw, "operator must verify the registered read-only byte range and pass --confirm-raw")
    require(args.raw_first is not None and args.raw_first >= 0 and args.raw_first % 4096 == 0,
            "explicit aligned --raw-first required")
    require(args.raw_length == args.length, "explicit --raw-length must equal the dataset packed length")
    label = Path("/dev/disk/by-partlabel/xmem-sn850x")
    device = Path(args.raw_device).resolve(strict=True)
    require(label.resolve(strict=True) == device and stat.S_ISBLK(device.stat().st_mode),
            "only the verified xmem-sn850x partition is supported")
    require(os.access(device, os.R_OK), "raw partition read permission required")
    parent = command("lsblk", "-ndo", "PKNAME", str(device))
    require(re.fullmatch(r"nvme\d+n\d+", parent), "cannot identify NVMe parent")
    root = command("findmnt", "-n", "-o", "SOURCE", "/").split("[", 1)[0]
    require(root.startswith("/dev/"), "cannot identify root filesystem block device")
    ancestors = command("lsblk", "-snro", "KNAME", root).splitlines()
    require(bool(ancestors) and parent not in ancestors, "target is on the root filesystem disk")
    require(not command("lsblk", "-nro", "MOUNTPOINTS", f"/dev/{parent}"),
            "target disk has mounted filesystems or swap")
    require(args.raw_first + args.raw_length <= int(command("lsblk", "-bndo", "SIZE", str(device))),
            "raw range exceeds partition size")
    controller_health(parent)
    if args.mode != "baseline":
        require(os.access("/dev/xmem", os.R_OK | os.W_OK), "existing /dev/xmem read/write permission required")
    return str(device), parent


def configuration(args, dataset):
    for name, low, high in (("batch_size", 1, 1 << 18), ("batches", 1, 1 << 20),
                            ("warm", 0, 1 << 20), ("nprobe", 1, 2048), ("candidates", 10, 1024),
                            ("cache_pages", 1, 2**32-1), ("l2_pages", 0, 2**30-1), ("threads", 1, 256)):
        positive_int(getattr(args, name), name, low, high)
    require(args.batch_size * args.candidates * 4096 <= 1 << 30, "BATCH x R exceeds buffer limit")
    require(args.cache_pages >= 2 * args.batch_size * args.candidates, "cache too small")
    require(not args.l2_pages or args.xmem_arm == "xcache", "--l2-pages requires --xmem-arm xcache")
    require(.5 <= args.interval <= 10 and args.timeout > 0, "invalid sampling interval or timeout")
    require(args.gpu >= 0, "GPU index must be nonnegative")
    require(dataset.query_count >= args.batch_size, "batch exceeds query count")
    require(dataset.length == ((dataset.rows + 4096//(dataset.dimension*4)-1) //
                               (4096//(dataset.dimension*4))) * 4096, "manifest must describe exact packed length")
    args.length = dataset.length
    binary = Path(args.binary).expanduser().resolve()
    require(binary.is_file() and os.access(binary, os.X_OK), "missing executable binary")
    return dict(dataset=dataset.name, rows=dataset.rows, dimension=dataset.dimension,
                length=dataset.length, packed_first=dataset.first,
                files={name: file_metadata(path) for name, path in dataset.files().items()},
                binary=file_metadata(binary), batch_size=args.batch_size, batches=args.batches,
                warm=args.warm, nprobe=args.nprobe, candidates=args.candidates, threads=args.threads,
                copy=args.copy, pipeline=args.pipeline, xmem_arm=args.xmem_arm,
                cache_pages=args.cache_pages, l2_pages=args.l2_pages, chain=args.chain, fetch_threads=2048, queue_depth=256,
                rings=1, chunk_pages=1024, fixed=0, offered_qps=0, xmem_queues=8,
                gpu=args.gpu, interval=args.interval, query_count=dataset.query_count//args.batch_size*args.batch_size,
                raw_device=args.raw_device, raw_first=args.raw_first, raw_length=args.raw_length,
                disk=args.disk)


def environment(config, mode, query, truth, device):
    arm = "uring" if mode == "baseline" else config["xmem_arm"]
    env = clean_environment()
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.update(CUDA_VISIBLE_DEVICES=str(config["gpu"]), CUDA_DEVICE_ORDER="PCI_BUS_ID",
               OMP_NUM_THREADS=str(config["threads"]))
    values = dict(INDEX=config["files"]["index"]["path"], QUERIES=str(query), GT=str(truth),
                  BATCH=config["batch_size"], R=config["candidates"], NPROBE=config["nprobe"],
                  WARM=config["warm"], BATCHES=config["batches"], QPS=0, DEPTH=256, RINGS=1,
                  CHUNK=1024, FIXED=0, IOPOLL=0, SQPOLL=0, PIPELINE=config["pipeline"],
                  COPY=config["copy"] if mode == "baseline" else "pages",
                  CACHE_PAGES=config["cache_pages"], L2_PAGES=config["l2_pages"], FETCH_THREADS=2048, FETCH_OVERLAP=0,
                  XCACHE_CHAIN=config["chain"])
    if device:
        env.update(XMEM_PART=Path(device).name, XMEM_QUEUES="8", XMEM_PAGE="4096")
    else:
        values["FILE"] = config["files"]["packed"]["path"]
    env.update({f"VSEARCH_{k}": str(v) for k, v in values.items()})
    first = config["raw_first"] if device else config["packed_first"]
    return arm, ["stdbuf", "-oL", config["binary"]["path"], arm, str(first), str(config["length"])], env


class Sampler:
    def __init__(self, directory, config, mode, disk):
        self.directory, self.config, self.mode = directory, config, mode
        self.metrics = Metrics(config)
        self.hardware = Hardware(config["gpu"], disk)
        self.stop = threading.Event()
        self.thread = None
        self.history = []
        self.error = None
        self.started = time.time()
        self.record = (directory / "samples.jsonl").open("x", encoding="utf-8")

    def baseline(self):
        self.sample(None)

    def sample(self, pid):
        self.metrics.poll(self.directory)
        hardware = self.hardware.sample(pid)
        app = self.metrics.snapshot()
        row = dict(hardware=hardware, app=app)
        self.history.append(row)
        self.record.write(json.dumps(row, allow_nan=False) + "\n")
        self.record.flush()
        self.publish("running")

    def publish(self, status, reason=""):
        app = self.metrics.snapshot()
        hardware = self.history[-1]["hardware"] if self.history else {}
        peak = {}
        for field in ("rss", "hwm", "vram_used", "process_vram"):
            samples = [h["hardware"][field] for h in self.history if h["hardware"].get(field) is not None]
            peak[field] = max(samples) if samples else None
        # CPU time from samples bracketing the interior of the measurement window.
        window = app.get("window")
        elapsed = self.metrics.summary.get("elapsed_seconds")
        cpu = [h["hardware"] for h in self.history if window is not None and
               window <= h["hardware"]["epoch"] <= window + (elapsed if elapsed is not None else app["elapsed_seconds"])
               and "process_user_seconds" in h["hardware"]]
        cpu_time = None
        if len(cpu) >= 2 and app["completed_queries"] and elapsed and cpu[-1]["epoch"] > cpu[0]["epoch"]:
            seconds = sum(cpu[-1][k] - cpu[0][k] for k in ("process_user_seconds", "process_system_seconds"))
            cpu_time = seconds / (cpu[-1]["epoch"] - cpu[0]["epoch"]) * elapsed / app["completed_queries"] * 10000
        app["cpu_seconds_per_10k_estimated"] = cpu_time
        # Live reuse needs all device counters only in the latest snapshot.
        # Historical state retains selected-device fields; JSONL keeps every full sample.
        history = [dict(app=row["app"], hardware={k: v for k, v in row["hardware"].items()
                                                if k not in ("counter_baseline", "disks")})
                   for row in self.history[-180:]]
        atomic_json(self.directory / "state.json", dict(mode=self.mode, status=status, reason=reason,
                    config=self.config, app=app, hardware=hardware, peaks=peak,
                    history=history, wall_seconds=time.time()-self.started))

    def start(self, pid):
        def loop():
            try:
                while not self.stop.is_set():
                    self.sample(pid)
                    self.stop.wait(self.config["interval"])
            except Exception as error:
                self.error = str(error)
        self.thread = threading.Thread(target=loop)
        self.thread.start()

    def close(self):
        if self.record.closed:
            return
        self.stop.set()
        if self.thread:
            self.thread.join()
        self.hardware.close()
        self.record.close()

    def finish(self, result):
        self.metrics.poll(self.directory)
        reason = self.metrics.validate(result["exit_code"], result["reason"])
        reason = reason or self.error or ""
        self.publish("failed" if reason else "completed", reason)
        with (self.directory / "batch_metrics.csv").open("x", newline="", encoding="utf-8") as stream:
            from collect_results import BATCH
            writer = csv.DictWriter(stream, fieldnames=BATCH)
            writer.writeheader()
            writer.writerows(self.metrics.rows)
        return reason


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["baseline", "xmem", "compare"], default="compare")
    p.add_argument("--manifest", required=True, type=Path, help="experiment workload JSON")
    p.add_argument("--dataset", default="DEEP30M")
    p.add_argument("--binary", default=str(ROOT / "build/apps/vsearch/vsearch"))
    p.add_argument("--output", type=Path, default=HERE / "sessions")
    p.add_argument("--session", default=None, help="shared name for separate baseline/xmem invocations")
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--batches", type=int, default=4800)
    p.add_argument("--warm", type=int, default=5)
    p.add_argument("--nprobe", type=int, default=128)
    p.add_argument("--candidates", type=int, default=60)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--copy", choices=["records", "pages"], default="records")
    p.add_argument("--pipeline", type=int, choices=[1, 2], default=2)
    p.add_argument("--xmem-arm", choices=["xcache", "gpu"], default="xcache")
    p.add_argument("--cache-pages", type=int, default=1048576,
                   help="xcache L1 (GPU VRAM) in 4 KiB pages: 65536 = 256 MiB, 1048576 = 4 GiB (default)")
    p.add_argument("--l2-pages", type=int, default=0,
                   help="xcache L2 (pinned host RAM) in 4 KiB pages: 0 = no L2 (default), 1048576 = 4 GiB")
    p.add_argument("--chain", choices=["gpu", "host"], default="host")
    p.add_argument("--gpu", type=int, default=0, help="physical GPU index (single GPU host recommended)")
    p.add_argument("--allow-desktop-gpu", action="store_true",
                   help="allow only verified system-installed browser GPU subprocesses in combined compute/graphics contexts")
    p.add_argument("--disk", help="Linux diskstats namespace for file-backed baseline")
    p.add_argument("--raw-device", help="explicit xmem-sn850x label path")
    p.add_argument("--raw-first", type=int)
    p.add_argument("--raw-length", type=int)
    p.add_argument("--confirm-raw", action="store_true")
    p.add_argument("--interval", type=float, default=1)
    p.add_argument("--timeout", type=float, default=300)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--preflight", action="store_true")
    return p


def main(args):
    dataset = next((d for d in datasets_from(args.manifest) if d.name == args.dataset), None)
    require(dataset is not None, "dataset not found in manifest")
    dataset = dataset.validate()
    cfg = configuration(args, dataset)
    require(args.mode == "baseline" or args.raw_device, "xmem/compare requires explicit raw configuration")
    require(args.raw_device or (args.raw_first is None and args.raw_length is None and not args.confirm_raw),
            "raw offset/length/confirmation require --raw-device")
    require(not args.raw_device or (args.raw_first is not None and args.raw_first >= 0 and
            args.raw_first % 4096 == 0 and args.raw_length == dataset.length), "invalid raw byte range")
    modes = ["baseline", "xmem"] if args.mode == "compare" else [args.mode]
    if args.dry_run:
        plans = []
        for mode in modes:
            _, argv, env = environment(cfg, mode, dataset.queries, dataset.truth, args.raw_device)
            plans.append(dict(mode=mode, argv=argv, environment={
                k: v for k, v in env.items() if k.startswith(("VSEARCH_", "XMEM_", "OMP_"))}))
        print(json.dumps({"config": cfg, "plans": plans, "raw_requires_confirmation": bool(args.raw_device),
                          "allow_desktop_gpu": args.allow_desktop_gpu,
                          "query_prefix_required": cfg["query_count"] != dataset.query_count}, indent=2))
        return 0
    require(sys.platform == "linux", "real workload execution and preflight require Linux")
    require(shutil.which("stdbuf") and shutil.which("nvidia-smi"), "stdbuf and NVIDIA tools required")
    # GPU UUID binds CUDA selection to the same physical device NVML samples.
    deadline = Deadline(args.timeout * len(modes) + 30)
    deadline.install_signal_handlers()
    output = args.output.expanduser().resolve()
    session_name = args.session or (None if args.preflight else
                                   time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8])
    if session_name is not None:
        require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,100}", session_name), "invalid session name")
    with box_lock():
        gpu_uuid = command("nvidia-smi", f"--id={args.gpu}", "--query-gpu=uuid", "--format=csv,noheader")
        require(gpu_uuid.startswith("GPU-") and "\n" not in gpu_uuid, "GPU selection failed")
        gpu_audit = check_gpu_processes(gpu_uuid, args.allow_desktop_gpu, output, session_name,
                                       "preflight" if args.preflight else modes[0])
        check_gpu_memory(args, gpu_uuid)
        check_host_memory(args)
        device, disk = raw_preflight(args) if args.raw_device else (None, args.disk)
        if not device:
            require(disk and any(line.split()[2] == disk for line in Path("/proc/diskstats").read_text().splitlines()),
                    "file baseline requires valid --disk for Linux-visible SSD monitoring")
        cfg.update(resolved_device=device, disk=disk, gpu_uuid=gpu_uuid)
        if args.preflight:
            print(json.dumps({**cfg, "gpu_preflight": gpu_audit}, indent=2))
            print("Preflight passed; no workload launched.")
            return 0
        session = output / session_name
        if session.exists():
            require(not session.is_symlink() and json.loads((session / "config.json").read_text()) == cfg,
                    "session configuration differs; use a new session name")
        else:
            session.mkdir()
            atomic_json(session / "config.json", cfg)
        require(all(not (session / mode).exists() for mode in modes), "run already exists; use new session")
        query, truth = dataset.queries, dataset.truth
        if dataset.query_count != cfg["query_count"]:
            prefix = session / "queries"
            if not prefix.exists():
                prefix.mkdir()
                make_prefix(query, truth, cfg["query_count"], prefix)
            query, truth = prefix / "prefix.fbin", prefix / "prefix.truth"
        atomic_json(output / "latest.json", {"session": session_name})
        for index, mode in enumerate(modes):
            if index:
                gpu_audit = check_gpu_processes(gpu_uuid, args.allow_desktop_gpu, output, session_name, mode)
                check_gpu_memory(args, gpu_uuid)
                check_host_memory(args)
            if device:
                require(raw_preflight(args) == (device, disk), "raw device identity changed since preflight")
            directory = session / mode
            directory.mkdir()
            atomic_json(directory / "gpu_preflight.json", gpu_audit)
            arm, argv, env = environment(cfg, mode, query, truth, device)
            env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
            sampler = Sampler(directory, {**cfg, "arm": arm, "gpu_preflight": gpu_audit}, mode, disk)
            try:
                result = run_command(directory, argv, env, deadline, args.timeout, ROOT, sampler)
            except Exception as error:
                result = dict(exit_code=None, reason=str(error))
                sampler.close()
            if device:
                try:
                    controller_health(disk)
                except (ValueError, OSError) as error:
                    result["reason"] = str(error)
            reason = sampler.finish(result)
            print(f"{directory}: {reason or 'completed'}", flush=True)
            if reason:
                return 1
        # Export a compact comparison, preserving each arm's original batch CSV and JSONL.
        states = [json.loads((session / mode / "state.json").read_text())
                  for mode in ("baseline", "xmem") if (session / mode / "state.json").is_file()]
        if len(states) == 2 and all(s["status"] == "completed" for s in states):
            fields = ("achieved_qps", "p50_ms", "p99_ms", "cpu_seconds_per_10k_estimated",
                      "drive_bytes_per_query", "host_staging_per_query", "h2d_per_query",
                      "direct_bytes", "cache_hit_rate", "l1_fills_incl_warmup", "l2_misses_incl_warmup",
                      "l2_fill_share", "l2_to_gpu_per_query_incl_warmup", "recall_id", "recall_tie", "bad")
            with (session / "comparison.csv").open("x", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["mode", *fields, "l1_hits", "l2_hits", "ssd_reads",
                                                            "peak_device_vram",
                                                            "peak_process_vram", "peak_rss", "peak_hwm"])
                writer.writeheader()
                for state in states:
                    writer.writerow(dict(mode=state["mode"], **{k: state["app"].get(k) for k in fields},
                                         **{k: state["app"]["cache"].get(k) for k in ("l1_hits", "l2_hits", "ssd_reads")},
                                         peak_device_vram=state["peaks"]["vram_used"],
                                         peak_process_vram=state["peaks"]["process_vram"],
                                         peak_rss=state["peaks"]["rss"], peak_hwm=state["peaks"]["hwm"]))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(parser().parse_args()))
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as error:
        print(f"demo: {error}", file=sys.stderr)
        sys.exit(1)
