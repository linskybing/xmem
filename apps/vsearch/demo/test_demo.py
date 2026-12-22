import json
from contextlib import contextmanager, nullcontext, redirect_stdout
import io
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import xml.etree.ElementTree as ET
from urllib.request import urlopen

from hardware import GPU, Hardware, cpu_percent, delta, disk_metrics, rate
from metrics import Metrics, BATCH, SUMMARY, atomic_json
import monitor
from monitor import LiveHardware, experiment_status, mock_state, session_state, system_sample
import runner
from runner import configuration, environment, parser
from common import box_lock
from workloads import fixture

HERE = Path(__file__).resolve().parent


# A small DOM/canvas test double for the dashboard's embedded JS.
DOM_HARNESS = """
class Element {
 constructor(){this.children=[];this.classList={toggle(){}};this.clientWidth=400;this.clientHeight=70}
 append(...args){this.children.push(...args)}
 replaceChildren(...args){this.children=args}
 getContext(){return {scale(){},beginPath(){},moveTo(){},lineTo(){},stroke(){}}}
}
const elements={};
global.document={getElementById:id=>elements[id]??=new Element(),createElement:()=>new Element()};
global.window={devicePixelRatio:1};
global.fetch=()=>new Promise(()=>{});
const allText=e=>(e.textContent||'')+' '+e.children.map(allText).join(' ');
function check(value, message){if(!value)throw Error(message)}
"""


def config(arm="uring", copy="records"):
    return dict(arm=arm, batch_size=100, candidates=60, nprobe=128, batches=1, copy=copy)


def sample_metrics(arm="uring", copy="records"):
    m = Metrics(config(arm, copy))
    m.line("\t".join(BATCH))
    m.diagnostic("window_start_epoch 123.456")
    m.line("0\t0\t0\t2\t1\t5\t1\t10\t10\t5\t20480\t" +
           ("0" if arm != "uring" else "21632" if copy == "records" else "40960") + "\t0.96\t0.97")
    fields = dict(arm=arm, placement=copy, batch_size=100, candidates=60, nprobe=128,
                  completed_batches=1, completed_queries=100, elapsed_seconds=.01,
                  achieved_qps=10000, p50_ms=10, p99_ms=10, recall_id=.96, recall_tie=.97, bad=0)
    m.line("summary\t" + "\t".join(str(fields.get(k, 0)) for k in SUMMARY))
    if arm == "xcache":
        m.diagnostic("vsearch: xcache l1_hits=90 ssd_reads=5 ssd_writes=0 retries=0")
    return m


class DemoTests(unittest.TestCase):
    def fixture_dataset(self, path):
        dataset = fixture(path)
        dataset.packed.write_bytes(bytes(dataset.length))
        dataset.index.write_bytes(b"fixture")
        dataset.queries.write_bytes(struct.pack("<II", 4, 16) + bytes(4*16*4))
        dataset.truth.write_bytes(struct.pack("<II", 4, 10) + bytes(4*10*8))
        return dataset.validate()

    def test_deltas_and_reset(self):
        self.assertEqual(delta(9, 4), 5)
        self.assertIsNone(delta(4, 9))
        self.assertIsNone(rate(4, 2, 0))
        self.assertIsNone(delta(None, 4))
        now = [10,0,20,40,0,0,0,0]
        self.assertAlmostEqual(cpu_percent(now, [0]*8)[0], 30/70*100)
        self.assertEqual(cpu_percent(now, [20]*8), (None, None))
        old = [0]*11
        new = [10,0,2000,50,2,0,1000,20,3,500,2000]
        disk = disk_metrics(new, old, 1)
        self.assertEqual(disk["read_MBps"], 1.024)
        self.assertEqual(disk["read_latency_ms"], 5)
        self.assertEqual(disk["disk_util"], 50)
        self.assertIsNone(disk_metrics(old, new, 1)["read_MBps"])
        self.assertEqual(disk_metrics(None, old, 1), {})

    def test_metrics(self):
        m = sample_metrics()
        data = m.snapshot()
        self.assertEqual(m.validate(0, ""), "")
        self.assertEqual(data["host_staging_bytes"], 20480)
        self.assertEqual(data["h2d_bytes"], 384)
        self.assertEqual(data["completed_queries"], 100)
        self.assertEqual(sample_metrics(copy="pages").snapshot()["h2d_bytes"], 20480)
        x = sample_metrics("xcache")
        self.assertEqual(x.validate(0, ""), "")
        self.assertEqual(x.snapshot()["direct_bytes"], 20480)
        self.assertIsNone(x.snapshot()["cache_hit_rate"])
        self.assertIsNone(x.snapshot()["unique_pages"])
        self.assertTrue(x.validate(1, ""))
        self.assertEqual(x.validate(None, "command timeout"), "command timeout")
        x.cache["ssd_writes"] = 1
        self.assertTrue(x.validate(0, ""))

    def test_partial_and_missing(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)
            m = Metrics(config())
            self.assertIsNone(m.snapshot()["drive_bytes"])
            (path/"stdout.txt").write_text("\t".join(BATCH)+"\n0\t")
            m.poll(path)
            self.assertTrue(m.header)
            self.assertEqual(len(m.rows), 0)
            with (path/"stdout.txt").open("a") as f:
                f.write("0\t0\t2\t1\t5\t1\t10\t10\t5\t20480\t21632\tnan\tnan\n")
            m.poll(path)
            self.assertEqual(len(m.rows), 1)
            self.assertIsNone(m.snapshot()["recall_id"])
            self.assertTrue(m.validate(0, ""))

    def test_session_and_lock(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)
            lock = path/"lock"
            with box_lock(lock):
                with self.assertRaises(RuntimeError):
                    with box_lock(lock):
                        pass
                self.assertTrue(lock.exists())
            self.assertFalse(lock.exists())
            with self.assertRaises(ValueError):
                with box_lock(lock):
                    raise ValueError("failure")
            self.assertFalse(lock.exists())
            for name in ("first", "second"):
                d = path/name/"baseline"
                d.mkdir(parents=True)
                atomic_json(d/"state.json", {"status": name})
            atomic_json(path/"latest.json", {"session":"second"})
            self.assertEqual(session_state(path)["runs"]["baseline"]["status"], "second")
            self.assertEqual(session_state(path,"first")["runs"]["baseline"]["status"], "first")
            self.assertEqual(session_state(path,"../first")["runs"], {})

    def test_mock(self):
        self.assertTrue(mock_state(1)["simulated"])
        self.assertNotIn("xmem", mock_state(1)["runs"])
        self.assertEqual(mock_state(21)["runs"]["xmem"]["status"], "running")
        self.assertTrue(all(r["status"] == "completed" for r in mock_state(40)["runs"].values()))

    def test_config(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)
            args = parser().parse_args(["--manifest", "unused", "--binary", sys.executable, "--batch-size", "1"])
            dataset = self.fixture_dataset(path)
            cfg = configuration(args, dataset)
            arm, argv, env = environment(cfg,"baseline",dataset.queries,dataset.truth,None)
            self.assertEqual(arm, "uring")
            self.assertEqual(env["VSEARCH_COPY"], "records")
            self.assertEqual(env["VSEARCH_FILE"], str(dataset.packed))
            args.cache_pages = 1
            with self.assertRaises(ValueError):
                configuration(args, dataset)

    def test_supervisor_mock_and_failure(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)
            ds = self.fixture_dataset(path)
            manifest = path/"manifest.json"
            manifest.write_text(json.dumps(dict(name=ds.name, rows=ds.rows, dimension=ds.dimension,
                                                 first=ds.first, length=ds.length, **{k:str(v) for k,v in ds.files().items()})))
            argv = ["--manifest", str(manifest), "--dataset", ds.name, "--binary", sys.executable,
                    "--output", str(path/"out"), "--raw-device", "/dev/disk/by-partlabel/xmem-sn850x",
                    "--raw-first", "0", "--raw-length", str(ds.length), "--confirm-raw",
                    "--batch-size", "1", "--batches", "1"]
            def fake_command(*args):
                if "uuid" in args[-2]:
                    return "GPU-test"
                if "memory.free" in args[-2]:
                    return "10000, 12000"
                return ""
            def fake_run(directory, argv, env, deadline, timeout, cwd, sampler):
                arm = sampler.config["arm"]
                m = sample_metrics(arm)
                m.summary["batch_size"] = m.summary["completed_queries"] = 1
                (directory/"stdout.txt").write_text("\t".join(BATCH)+"\n"+
                    "\t".join(str(m.rows[0][k]) for k in BATCH)+"\nsummary\t"+
                    "\t".join(str(m.summary.get(k,0)) for k in SUMMARY)+"\n")
                (directory/"stderr.txt").write_text("window_start_epoch 123.456\n"+
                    ("vsearch: xcache l1_hits=90 ssd_reads=5 ssd_writes=0 retries=0\n" if arm=="xcache" else ""))
                sampler.close()
                return {"exit_code": 0, "reason": ""}
            def fake_fail(directory, argv, env, deadline, timeout, cwd, sampler):
                sampler.close()
                return {"exit_code": -15, "reason": "command timeout"}
            with patch.object(runner.sys,"platform","linux"), patch.object(runner.shutil,"which",return_value="tool"), \
                 patch.object(runner,"box_lock",return_value=nullcontext()), patch.object(runner.Deadline,"install_signal_handlers"), \
                 patch.object(runner,"command",side_effect=fake_command), patch.object(runner,"raw_preflight",
                     return_value=("/dev/nvme1n1p5","nvme1n1")), patch.object(runner,"controller_health"), \
                 patch.object(runner,"Hardware"), patch.object(runner,"run_command",side_effect=fake_run):
                self.assertEqual(runner.main(parser().parse_args(argv+["--session","matched"])),0)
                self.assertTrue((path/"out/matched/comparison.csv").is_file())
                state = session_state(path/"out")
                self.assertTrue(all(r["status"]=="completed" for r in state["runs"].values()))
                for mode in ("baseline", "xmem"):
                    audit = json.loads((path/"out/matched"/mode/"gpu_preflight.json").read_text())
                    self.assertEqual(audit["phase"], mode)
                    self.assertTrue(audit["accepted"])
                    self.assertFalse(audit["allow_desktop_gpu"])
                    self.assertEqual(state["runs"][mode]["config"]["gpu_preflight"], audit)
                    self.assertTrue(Path(audit["report_file"]).is_file())
                with patch.object(runner,"run_command",side_effect=fake_fail):
                    self.assertEqual(runner.main(parser().parse_args(argv+["--session","failure"])),1)
                    state = session_state(path/"out")
                    self.assertEqual(state["runs"]["baseline"]["status"],"failed")
                    self.assertNotIn("xmem",state["runs"])
                self.assertEqual(session_state(path/"out","matched")["runs"]["xmem"]["status"],"completed")
                checks = 0
                def process_appears(*args):
                    nonlocal checks
                    if "-x" in args:
                        return ("<nvidia_smi_log><gpu><uuid>GPU-test</uuid><processes><process_info>"
                                "<pid>123</pid><type>C</type><process_name>/usr/bin/python3</process_name>"
                                "<used_memory>400 MiB</used_memory></process_info></processes></gpu></nvidia_smi_log>")
                    if any(arg.startswith("--query-compute-apps=") for arg in args):
                        checks += 1
                        return "" if checks == 1 else "123, /usr/bin/python3, 400"
                    return fake_command(*args)
                with patch.object(runner, "command", side_effect=process_appears), \
                     patch.object(runner, "run_command", side_effect=fake_run) as run:
                    with self.assertRaisesRegex(ValueError, "active compute processes"):
                        runner.main(parser().parse_args(argv+["--session","blocked-second"]))
                    run.assert_called_once()
                    state = session_state(path/"out")
                    self.assertEqual(state["runs"]["baseline"]["status"], "completed")
                    self.assertNotIn("xmem", state["runs"])
                    reports = [json.loads(p.read_text()) for p in (path/"out/.preflight").glob("*.json")]
                    rejected = next(r for r in reports if r["session"] == "blocked-second" and r["phase"] == "xmem")
                    self.assertFalse(rejected["accepted"])

    def test_desktop_opt_in_keeps_preflight_checks(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)
            ds = self.fixture_dataset(path)
            manifest = path/"manifest.json"
            manifest.write_text(json.dumps(dict(name=ds.name, rows=ds.rows, dimension=ds.dimension,
                                                 first=ds.first, length=ds.length,
                                                 **{k: str(v) for k, v in ds.files().items()})))
            argv = ["--manifest", str(manifest), "--dataset", ds.name, "--binary", sys.executable,
                    "--output", str(path/"out"), "--raw-device", "/dev/disk/by-partlabel/xmem-sn850x",
                    "--raw-first", "0", "--raw-length", str(ds.length), "--confirm-raw",
                    "--batch-size", "1", "--batches", "1", "--preflight", "--allow-desktop-gpu"]
            chrome = "/opt/google/chrome/chrome"
            held = False
            free_mib = 10000
            @contextmanager
            def lock():
                nonlocal held
                held = True
                try:
                    yield
                finally:
                    held = False
            def fake_command(*args):
                self.assertTrue(held)
                if "-x" in args:
                    return ("<nvidia_smi_log><gpu><uuid>GPU-test</uuid><processes><process_info>"
                            f"<pid>123</pid><type>C+G</type><process_name>{chrome}</process_name>"
                            "<used_memory>144 MiB</used_memory></process_info></processes></gpu></nvidia_smi_log>")
                if "uuid" in args[-2]:
                    return "GPU-test"
                if "memory.free" in args[-2]:
                    return f"{free_mib}, 12000"
                return f"123, {chrome}, 144"
            with patch.object(runner.sys, "platform", "linux"), patch.object(runner.shutil, "which", return_value="tool"), \
                 patch.object(runner, "box_lock", side_effect=lock), patch.object(runner.Deadline, "install_signal_handlers"), \
                 patch.object(runner, "command", side_effect=fake_command), \
                 patch.object(runner, "inspect_process", return_value=(chrome, [chrome, "--type=gpu-process"])), \
                 patch.object(runner, "raw_preflight", return_value=("/dev/nvme1n1p5","nvme1n1")) as raw, \
                 patch.object(runner, "run_command") as workload, redirect_stdout(io.StringIO()):
                self.assertEqual(runner.main(parser().parse_args(argv)), 0)
                self.assertFalse(held)
                raw.assert_called_once()
                raw.reset_mock()
                free_mib = 1
                with self.assertRaisesRegex(ValueError, "available VRAM"):
                    runner.main(parser().parse_args(argv))
                self.assertFalse(held)
                raw.assert_not_called()
                free_mib = 10000
                raw.side_effect = ValueError("raw device safety check")
                with self.assertRaisesRegex(ValueError, "raw device safety check"):
                    runner.main(parser().parse_args(argv))
                self.assertFalse(held)
                raw.assert_called_once()
                workload.assert_not_called()

    def test_api(self):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        child = subprocess.Popen([sys.executable, "-B", str(HERE/"monitor.py"), "--mock", "--port", str(port)],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(40):
                try:
                    with urlopen(f"http://127.0.0.1:{port}/api/state", timeout=.5) as resp:
                        self.assertTrue(json.load(resp)["simulated"])
                    break
                except OSError:
                    time.sleep(.1)
            else:
                self.fail("dashboard API unavailable")
            with urlopen(f"http://127.0.0.1:{port}/") as resp:
                self.assertIn(b"VSearch Live Demo", resp.read())
            subprocess.run([sys.executable, "-B", str(HERE/"monitor.py"), "--stop", "--port", str(port)],
                           check=True, timeout=5)
            self.assertEqual(child.wait(timeout=5), 0)
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=5)


class GPUPreflightTests(unittest.TestCase):
    GPU = "GPU-test"
    CHROME = "/opt/google/chrome/chrome"

    def xml(self, rows):
        root = ET.Element("nvidia_smi_log")
        gpu = ET.SubElement(root, "gpu")
        ET.SubElement(gpu, "uuid").text = self.GPU
        processes = ET.SubElement(gpu, "processes")
        for pid, kind, name, memory in rows:
            process = ET.SubElement(processes, "process_info")
            for field, value in (("pid", str(pid)), ("type", kind), ("process_name", name),
                                 ("used_memory", f"{memory} MiB")):
                ET.SubElement(process, field).text = value
        return ET.tostring(root, encoding="unicode")

    def audit(self, compute, typed, allow, identities=None, accepted=False):
        def fake_command(*args):
            self.assertIn(f"--id={self.GPU}", args)
            if "-x" in args:
                if isinstance(typed, Exception):
                    raise typed
                return self.xml(typed)
            if isinstance(compute, Exception):
                raise compute
            return compute

        def inspect(pid):
            value = (identities or {})[pid]
            if isinstance(value, Exception):
                raise value
            return value

        with tempfile.TemporaryDirectory() as td, \
             patch("runner.command", side_effect=fake_command), \
             patch("runner.inspect_process", side_effect=inspect) as inspected, \
             redirect_stdout(io.StringIO()) as console:
            root = Path(td)
            if accepted:
                audit = runner.check_gpu_processes(self.GPU, allow, root, "demo", "baseline")
            else:
                with self.assertRaises(ValueError):
                    runner.check_gpu_processes(self.GPU, allow, root, "demo", "baseline")
                audit = json.loads(next((root/".preflight").glob("*.json")).read_text())
            saved = json.loads(Path(audit["report_file"]).read_text())
            self.assertEqual(saved, audit)
            self.assertEqual(saved["accepted"], accepted)
            self.assertEqual(saved["allow_desktop_gpu"], allow)
            self.assertEqual(saved["gpu_uuid"], self.GPU)
            return saved, console.getvalue(), inspected.call_count

    def test_chrome_cg_strict_default_and_explicit_allow(self):
        self.assertFalse(parser().parse_args(["--manifest", "unused"]).allow_desktop_gpu)
        self.assertTrue(parser().parse_args(["--manifest", "unused", "--allow-desktop-gpu"]).allow_desktop_gpu)
        rows = [(123, "C+G", self.CHROME, 144), (456, "G", "/usr/lib/xorg/Xorg", 30)]
        csv_text = f"123, {self.CHROME}, 144"
        report, console, inspected = self.audit(csv_text, rows, False)
        self.assertEqual(inspected, 0)
        self.assertIn("strict policy", report["processes"][0]["reason"])
        self.assertIn("REJECT PID=123", console)
        report, console, inspected = self.audit(csv_text, rows, True, {
            123: (self.CHROME, [self.CHROME, "--type=gpu-process", "--use-gl=angle"])
        }, accepted=True)
        self.assertEqual(inspected, 1)
        process = report["processes"][0]
        self.assertEqual(process["gpu_memory_mib"], 144)
        self.assertEqual(process["process_type"], "C+G")
        self.assertEqual(process["role_arguments"], ["--type=gpu-process"])
        self.assertTrue(process["allowed"])
        self.assertIn("ALLOW PID=123", console)
        self.assertIn("144 MiB", console)
        self.assertIn(self.CHROME, console)
        self.assertEqual(len(report["processes"]), 1)  # ordinary graphics context is not a compute app
        report, _, _ = self.audit(f"123, {self.CHROME} --type=gpu-process, 144", rows, True, {
            123: (self.CHROME, [self.CHROME, "--type=gpu-process"])
        }, accepted=True)
        self.assertTrue(report["processes"][0]["allowed"])

    def test_unknown_process_and_spoofed_chrome_role(self):
        csv_text = f"123, {self.CHROME}, 1"
        rows = [(123, "C+G", self.CHROME, 1)]
        report, _, _ = self.audit(csv_text, rows, True, {
            123: ("/tmp/chrome", ["/tmp/chrome", "--type=gpu-process"])
        })
        self.assertIn("executable", report["processes"][0]["reason"])
        for arguments in ([self.CHROME, "--type=renderer"],
                          [self.CHROME, "--type=gpu-process", "--type=renderer"],
                          ["chrome", "--type=gpu-process"]):
            with self.subTest(arguments=arguments):
                report, _, _ = self.audit(csv_text, rows, True, {123: (self.CHROME, arguments)})
                self.assertIn("arguments", report["processes"][0]["reason"])

    def test_cuda_workload_and_vsearch_are_rejected(self):
        csv_text = "123, /usr/bin/python3, 1\n456, /home/user/xmem/build/apps/vsearch/vsearch, 900"
        rows = [(123, "C", "/usr/bin/python3", 1),
                (456, "C+G", "/home/user/xmem/build/apps/vsearch/vsearch", 900)]
        report, _, inspected = self.audit(csv_text, rows, True,
            {456: ("/home/user/xmem/build/apps/vsearch/vsearch", ["vsearch", "gpu"])})
        self.assertEqual(inspected, 1)
        self.assertTrue(all(not p["allowed"] for p in report["processes"]))
        self.assertIn("process type", report["processes"][0]["reason"])

    def test_mixed_processes_and_new_compute_context(self):
        rows = [(123, "C+G", self.CHROME, 144), (456, "C", "/usr/bin/python3", 400)]
        identities = {123: (self.CHROME, [self.CHROME, "--type=gpu-process"])}
        # Both a mixed initial query and a CUDA context that appears before the
        # XML snapshot must refuse the run and preserve every decision.
        for compute in (f"123, {self.CHROME}, 144\n456, /usr/bin/python3, 400",
                        f"123, {self.CHROME}, 144"):
            with self.subTest(compute=compute):
                report, console, _ = self.audit(compute, rows, True, identities)
                self.assertEqual([p["allowed"] for p in report["processes"]], [True, False])
                self.assertIn("ALLOW PID=123", console)
                self.assertIn("REJECT PID=456", console)

    def test_inspection_failure_denied(self):
        rows = [(123, "C+G", self.CHROME, 144)]
        for error in (PermissionError("procfs permission denied"), FileNotFoundError("process exited"),
                      ValueError("process identity changed during inspection")):
            with self.subTest(error=error):
                report, _, _ = self.audit(f"123, {self.CHROME}, 144", rows, True, {123: error})
                self.assertIn("process inspection failed", report["processes"][0]["reason"])

    def test_procfs_identity_and_replacement(self):
        with tempfile.TemporaryDirectory() as td:
            proc = Path(td)/"123"
            proc.mkdir()
            # Linux /proc/PID/stat field 22 is the process start time.
            (proc/"stat").write_text("123 (chrome gpu) S " + "0 "*18 + "456789 0\n")
            (proc/"cmdline").write_bytes((self.CHROME+"\0--type=gpu-process\0").encode())
            with patch("runner.Path", return_value=Path(td)), \
                 patch("runner.os.readlink", side_effect=[self.CHROME, self.CHROME]):
                self.assertEqual(runner.inspect_process(123),
                                 (self.CHROME, [self.CHROME, "--type=gpu-process"]))
            with patch("runner.Path", return_value=Path(td)), \
                 patch("runner.os.readlink", side_effect=[self.CHROME, "/usr/bin/python3"]):
                with self.assertRaisesRegex(ValueError, "identity changed"):
                    runner.inspect_process(123)

    def test_missing_or_failed_type_query_denied(self):
        for typed in ([], subprocess.CalledProcessError(1, ["nvidia-smi", "-q", "-x"])):
            report, _, inspected = self.audit(f"123, {self.CHROME}, 144", typed, True)
            self.assertEqual(inspected, 0)
            self.assertFalse(report["processes"][0]["allowed"])
            self.assertIn("process type", report["processes"][0]["reason"])

    def test_compute_query_error_and_empty_list(self):
        report, _, _ = self.audit("", [], False, accepted=True)
        self.assertEqual(report["processes"], [])
        for compute in ("malformed process output", subprocess.CalledProcessError(1, ["nvidia-smi"])):
            report, _, _ = self.audit(compute, [], True)
            self.assertIn("compute process query failed", report["error"])


class ContinuousMonitoringTests(unittest.TestCase):
    def hardware_sample(self, utilization=12, epoch=None):
        return dict(epoch=time.time() if epoch is None else epoch, gpu_util=utilization,
                    gpu_index=0, cpu_util=15, counter_interval=1, errors={},
                    disks={"nvme0n1": {"read_MBps": 10, "write_MBps": 1, "read_iops": 100,
                                      "write_iops": 10, "disk_util": 20},
                           "nvme1n1": {"read_MBps": 25, "write_MBps": 2, "read_iops": 200,
                                      "write_iops": 20, "disk_util": 30},
                           "nvme1n1p5": {"read_MBps": 25}})

    def run_state(self, output, status, sample):
        directory = output/"trial"/"baseline"
        directory.mkdir(parents=True, exist_ok=True)
        atomic_json(output/"latest.json", {"session": "trial"})
        atomic_json(directory/"state.json", dict(mode="baseline", status=status, hardware=sample,
                                                  config=dict(interval=1, gpu=0, disk="nvme1n1"),
                                                  app=dict(achieved_qps=1234), history=[{"hardware": sample}]))

    def test_hardware_initialization_delta_and_handoff(self):
        proc = {
            "/proc/sys/kernel/random/boot_id": "test-boot",
            "/proc/stat": "cpu 10 0 10 80 0 0 0 0\ncpu0 10 0 10 80 0 0 0 0\nctxt 123\n",
            "/proc/meminfo": "MemTotal: 1000 kB\nMemAvailable: 600 kB\n",
            "/proc/diskstats": "259 0 nvme0n1 10 0 1000 50 2 0 200 10 0 100 200\n"
                               "259 1 nvme1n1 20 0 2000 100 4 0 400 20 0 200 400\n"
                               "259 2 nvme1n1p5 20 0 2000 100 4 0 400 20 0 200 400\n"}
        fake_gpu = Mock()
        fake_gpu.sample.return_value = dict(gpu_util=44, gpu_epoch=100, vram_used=333, vram_total=444)
        with patch("hardware.GPU", return_value=fake_gpu), patch("hardware.read", side_effect=lambda p: proc.get(str(p), "")), \
             patch("hardware.os.sysconf", return_value=100, create=True), patch("hardware.time.monotonic", return_value=100):
            first = Hardware(0, "nvme1n1")
            initial = first.sample()
            self.assertEqual(initial["ram_used"], 400*1024)
            self.assertEqual(initial["gpu_util"], 44)
            self.assertIsNone(initial["cpu_util"])
            self.assertIsNone(initial["read_MBps"])
            resumed = Hardware(0, "nvme1n1")
            self.assertTrue(resumed.adopt(initial))
            proc["/proc/stat"] = "cpu 30 0 20 150 0 0 0 0\ncpu0 30 0 20 150 0 0 0 0\nctxt 130\n"
            proc["/proc/diskstats"] = "259 0 nvme0n1 12 0 1100 60 3 0 300 20 0 120 240\n" \
                                     "259 1 nvme1n1 24 0 2400 120 6 0 600 30 2 250 500\n"
            with patch("hardware.time.monotonic", return_value=101):
                sample = resumed.sample()
            self.assertEqual(sample["cpu_util"], 30)
            self.assertEqual(sample["per_core"]["cpu0"], 30)
            self.assertAlmostEqual(sample["read_MBps"], .2048)
            self.assertAlmostEqual(sample["write_MBps"], .1024)
            self.assertEqual(sample["read_iops"], 4)
            self.assertEqual(sample["write_iops"], 2)
            self.assertEqual(sample["disk_util"], 5)
            self.assertEqual(sample["disks"]["nvme0n1"]["read_iops"], 2)
            self.assertNotIn("nvme1n1p5", sample["disks"])
            self.assertEqual(system_sample(sample, "nvme0n1", "runner")["read_iops"], 2)
            self.assertNotIn("read_MBps", system_sample(sample, None, "monitor"))
            self.assertEqual(set(system_sample(initial, None, "monitor")["disks"]), {"nvme0n1", "nvme1n1"})
            self.assertIsNone(disk_metrics([0]*11, [1]*11, 1)["write_iops"])
            self.assertFalse(resumed.adopt({**initial, "counter_baseline": {
                **initial["counter_baseline"], "boot_id": "different"}}))
            resumed.close()
            first.close()

    def test_missing_nvml_and_low_frequency_fallback(self):
        with patch.dict(sys.modules, {"pynvml": None}), patch("hardware.shutil.which", return_value=None), \
             patch("hardware.subprocess.check_output") as query:
            gpu = GPU(0)
            unavailable = gpu.sample(None)
            self.assertIsNone(unavailable["gpu_util"])
            self.assertIn("nvidia-smi not found", unavailable["gpu_error"])
            query.assert_not_called()
        with patch.dict(sys.modules, {"pynvml": None}), patch("hardware.shutil.which", return_value="nvidia-smi"), \
             patch("hardware.subprocess.check_output", return_value="37, 12, 1024, 8192, [N/A], 58\n") as query, \
             patch("hardware.time.monotonic", side_effect=[10, 10, 11, 16, 16]):
            gpu = GPU(1)
            sample = gpu.sample(None)
            self.assertEqual(sample["vram_used"], 1024*2**20)
            self.assertEqual(sample["gpu_temp_c"], 58)
            self.assertIsNone(sample["gpu_power_w"])
            self.assertIsNone(sample["pcie_rx_KBps"])
            self.assertEqual(gpu.sample(None), sample)
            gpu.sample(None)
            self.assertEqual(query.call_count, 2)
            self.assertEqual(query.call_args.kwargs["timeout"], 2)
            self.assertIn("--id=1", query.call_args.args[0])

    def test_idle_running_completed_and_replay(self):
        with tempfile.TemporaryDirectory() as td:
            output = Path(td)
            idle = self.hardware_sample(12)
            boundary = self.hardware_sample(14, idle["epoch"]+.01)
            running = self.hardware_sample(88, idle["epoch"]+.02)
            running["rss"] = 123
            after = self.hardware_sample(4, idle["epoch"]+.03)
            stale_recovery = self.hardware_sample(6, idle["epoch"]+.04)
            fake = Mock()
            fake.sample.side_effect = [idle, boundary, after, stale_recovery]
            fake.adopt.return_value = True
            with patch("monitor.Hardware", return_value=fake):
                collector = LiveHardware(output, 1, 0, "nvme0n1")
                collector.tick()
                collector.tick()
                self.assertEqual(fake.sample.call_count, 1)
                self.assertEqual(experiment_status(session_state(output)), "IDLE")
                self.assertEqual(collector.snapshot()["hardware"]["read_MBps"], 10)
                self.assertEqual(collector.snapshot()["monitoring"]["source"], "monitor")
                self.assertFalse((output/"latest.json").exists())
                self.run_state(output, "running", {**idle, "counter_interval": .01})
                collector.next_idle = 0
                collector.tick()
                self.assertEqual(collector.snapshot()["monitoring"]["source"], "monitor")
                self.assertEqual(collector.snapshot()["hardware"]["gpu_util"], 14)
                self.run_state(output, "running", running)
                collector.tick()
                collector.tick()  # same runner sample must never trigger another hardware query
                self.assertEqual(fake.sample.call_count, 2)
                self.assertEqual(experiment_status(session_state(output)), "RUNNING")
                self.assertEqual(collector.snapshot()["hardware"]["gpu_util"], 88)
                self.assertNotIn("rss", collector.snapshot()["hardware"])
                self.assertEqual(len(collector.snapshot()["hardware_history"]), 3)
                self.run_state(output, "completed", running)
                collector.tick()
                fake.adopt.assert_called_once_with(running)
                self.assertEqual(experiment_status(session_state(output)), "COMPLETED")
                self.assertEqual(collector.snapshot()["hardware"]["gpu_util"], 4)
                self.assertEqual(collector.snapshot()["monitoring"]["source"], "monitor")
                self.assertEqual(len(collector.snapshot()["hardware_history"]), 4)
                replay = session_state(output, "trial")["runs"]["baseline"]
                self.assertEqual(replay["hardware"]["gpu_util"], 88)
                self.assertEqual(replay["app"]["achieved_qps"], 1234)
                self.assertEqual(replay["history"][0]["hardware"]["rss"], 123)
                legacy = system_sample({"epoch": 1, "read_MBps": 17}, "nvme1n1", "runner", {"disk": "nvme1n1"})
                self.assertEqual(legacy["read_MBps"], 17)
                self.run_state(output, "running", {**running, "epoch": idle["epoch"]-60})
                collector.next_idle = 0
                collector.tick()
                self.assertEqual(experiment_status(session_state(output)), "STALE")
                self.assertEqual(collector.snapshot()["hardware"]["gpu_util"], 6)

    def test_collector_failure_recovers_and_thread_shutdown(self):
        with tempfile.TemporaryDirectory() as td:
            fake = Mock()
            retry = threading.Event()
            calls = 0
            def sample():
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise OSError("fixture read failure")
                retry.wait(2)
                return self.hardware_sample()
            fake.sample.side_effect = sample
            with patch("monitor.Hardware", return_value=fake):
                collector = LiveHardware(Path(td), .02, 0, None)
                collector.start()
                try:
                    for _ in range(100):
                        if collector.snapshot()["monitoring"]["status"] == "error":
                            break
                        time.sleep(.01)
                    self.assertIn("fixture read failure", collector.snapshot()["monitoring"]["errors"]["collector"])
                    self.assertEqual(collector.snapshot()["hardware"], {})
                    retry.set()
                    for _ in range(100):
                        if collector.snapshot()["monitoring"]["status"] == "collecting":
                            break
                        time.sleep(.01)
                    self.assertEqual(collector.snapshot()["monitoring"]["status"], "collecting")
                finally:
                    retry.set()
                    collector.close()
                self.assertFalse(collector.thread.is_alive())
                fake.close.assert_called_once()

    def test_ctrl_c_cleanup(self):
        with tempfile.TemporaryDirectory() as td:
            token = Path(td)/"monitor.token"
            args = SimpleNamespace(output=Path(td), interval=1, gpu=0, disk=None,
                                   port=8765, mock=False, mock_at=None, session=None)
            with patch("monitor.control_path", return_value=token), patch("monitor.LiveHardware") as collector, \
                 patch("monitor.ThreadingHTTPServer") as server:
                server.return_value.__enter__.return_value.serve_forever.side_effect = KeyboardInterrupt
                monitor.serve(args)
                collector.return_value.start.assert_called_once()
                collector.return_value.close.assert_called_once()
                self.assertFalse(token.exists())

    def test_real_idle_api_without_session_and_transition(self):
        with tempfile.TemporaryDirectory() as td, socket.socket() as probe:
            output = Path(td)/"no-sessions"
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
            probe.close()
            child = subprocess.Popen([sys.executable, "-B", str(HERE/"monitor.py"), "--output", str(output),
                                      "--interval", ".5", "--disk", "nvme-test", "--port", str(port)],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                def wait_state(predicate):
                    for _ in range(100):
                        try:
                            with urlopen(f"http://127.0.0.1:{port}/api/state", timeout=.5) as resp:
                                state = json.load(resp)
                            if predicate(state):
                                return state
                        except OSError:
                            pass
                        time.sleep(.1)
                    self.fail("hardware API did not reach expected state")
                state = wait_state(lambda s: s["monitoring"]["last_updated"] is not None)
                self.assertEqual(state["status"], "IDLE")
                self.assertEqual(state["runs"], {})
                self.assertFalse(state["simulated"])
                self.assertEqual(state["monitoring"]["selected_disk"], "nvme-test")
                self.assertIn("disk", state["monitoring"]["errors"])
                first = state["monitoring"]["last_updated"]
                wait_state(lambda s: (s["monitoring"]["last_updated"] or 0) > first)
                self.assertFalse(output.exists())
                run = self.hardware_sample(88)
                self.run_state(output, "running", run)
                running = wait_state(lambda s: s["status"] == "RUNNING" and s["monitoring"]["source"] == "runner")
                self.assertEqual(running["hardware"]["gpu_util"], 88)
                self.assertEqual(running["runs"]["baseline"]["app"]["achieved_qps"], 1234)
                self.assertNotIn("read_MBps", running["hardware"])
                self.run_state(output, "completed", run)
                completed = wait_state(lambda s: s["status"] == "COMPLETED" and s["monitoring"]["source"] == "monitor")
                self.assertGreater(completed["monitoring"]["last_updated"], run["epoch"])
                self.assertEqual(completed["runs"]["baseline"]["hardware"]["gpu_util"], 88)
                subprocess.run([sys.executable, "-B", str(HERE/"monitor.py"), "--stop", "--port", str(port)],
                               check=True, timeout=5)
                self.assertEqual(child.wait(timeout=5), 0)
            finally:
                if child.poll() is None:
                    child.terminate()
                    child.wait(timeout=5)

    @unittest.skipUnless(shutil.which("node"), "Node.js unavailable for dashboard logic check")
    def test_dashboard_idle_running_completed_dom(self):
        # Execute the actual embedded JS against a small DOM/canvas test double.
        js = (HERE/"index.html").read_text(encoding="utf-8").split("<script>", 1)[1].split("</script>", 1)[0]
        idle = system_sample(self.hardware_sample(12, 10), None, "monitor")
        live = system_sample(self.hardware_sample(88, 11), None, "runner")
        after = system_sample(self.hardware_sample(4, 12), None, "monitor")
        base = dict(session=None, runs={}, simulated=False, status="IDLE", hardware=idle,
                    hardware_history=[idle], monitoring=dict(status="collecting", source="monitor", selected_disk=None,
                                                            last_updated=10, interval=1, errors={}))
        run = dict(mode="baseline", status="running", config=dict(dataset="DEEP30M", arm="uring",
                   disk="nvme1n1"), app=dict(rolling_qps=1234, achieved_qps=1234),
                   hardware=self.hardware_sample(88, 11), history=[])
        running = {**base, "session":"trial", "status":"RUNNING", "runs":{"baseline":run},
                   "hardware":live, "hardware_history":[idle,live]}
        completed = {**running, "status":"COMPLETED", "runs":{"baseline":{**run,"status":"completed"}},
                     "hardware":after, "hardware_history":[idle,live,after]}
        assertions = f"""
state={json.dumps(base)};render();
check(elements.status.textContent==='IDLE','idle status');
check(allText(elements.cards).includes('12 %'),'live GPU without session');
check(elements['hardware-charts'].children.length===4,'separate NVMe timelines');
check(allText(elements.charts).includes('N/A'),'idle application metrics');
check(!allText(elements.path).includes('Pinned host RAM'),'idle architecture');
state={json.dumps(running)};render();
check(elements.status.textContent.startsWith('RUNNING'),'running status');
check(allText(elements.cards).includes('88 %'),'live runner GPU');
check(allText(elements.charts).includes('1,234'),'running QPS');
state={json.dumps(completed)};render();
check(elements.status.textContent==='COMPLETED','completed status');
check(allText(elements.cards).includes('4 %'),'new live GPU after completion');
check(!allText(elements.cards).includes('88 %'),'no old GPU in live card');
check(allText(elements['recorded-charts']).includes('88 %'),'recorded GPU kept');
check(allText(elements.compare).includes('1,234'),'final comparison persists');
check(elements.sim.hidden===true,'real samples not marked simulated');
"""
        subprocess.run(["node", "-"], input=DOM_HARNESS+js+assertions, encoding="utf-8", check=True, timeout=10)


class L2CacheTests(unittest.TestCase):
    """L1 256 MiB / L2 4 GiB; log lines as xcache.cuh prints them (xmem-opt 1ef478d)."""
    START = ("vsearch: xcache cache_pages=65536 l2_pages=1048576 dataset_pages=3000000 two_pass=1 "
             "fetch_threads=2048 fetch_block=128 fetch_regs=60 read_priority=normal")
    FINAL = "vsearch: xcache l1_hits=90 l2_hits=15 ssd_reads=5 ssd_writes=0 retries=1"

    def metrics(self, start=START, final=FINAL, l2_pages=1048576):
        m = sample_metrics("xcache")
        m.cache, m.config = {}, {**m.config, "warm": 1, "cache_pages": 65536, "l2_pages": l2_pages}
        for line in (start, final):
            m.diagnostic(line)
        return m

    def test_final_counters(self):
        m = self.metrics()
        self.assertEqual(m.validate(0, ""), "")
        data = m.snapshot()
        self.assertEqual(data["cache"], dict(l1_hits=90, l2_hits=15, ssd_reads=5, ssd_writes=0, retries=1))
        self.assertEqual(data["l1_fills_incl_warmup"], 20)
        self.assertEqual(data["l2_misses_incl_warmup"], 5)
        self.assertEqual(data["l2_fill_share"], 75)
        self.assertEqual(data["l2_to_gpu_bytes_incl_warmup"], 15 * 4096)
        self.assertEqual(data["l2_to_gpu_per_query_incl_warmup"], 15 * 4096 / 200)
        self.assertEqual(data["direct_bytes"], 20480)       # SSD reads still land in VRAM
        self.assertEqual(data["host_staging_bytes"], 0)
        for key in ("h2d_bytes", "h2d_per_query", "host_bytes", "host_bytes_per_query", "cache_hit_rate"):
            self.assertIsNone(data[key], key)               # unknown with an L2, not zero

    def test_live_counters_are_missing_not_zero(self):
        m = self.metrics()
        m.cache = {}
        data = m.snapshot()
        for key in ("l1_fills_incl_warmup", "l2_misses_incl_warmup", "l2_fill_share", "l2_to_gpu_bytes_incl_warmup"):
            self.assertIsNone(data[key], key)

    def test_no_l2_is_unchanged(self):
        m = self.metrics(l2_pages=0)
        data = m.snapshot()
        self.assertEqual(m.validate(0, ""), "")
        self.assertEqual(data["h2d_bytes"], 0)
        self.assertEqual(data["host_cache_bytes"], 0)
        self.assertNotIn("l2_fill_share", data)

    def test_old_binary_or_other_capacity_fails(self):
        old = "vsearch: xcache cache_pages=65536 dataset_pages=3000000 two_pass=1"
        self.assertIn("old build", self.metrics(start=old).validate(0, ""))
        self.assertIn("cache_pages", self.metrics(start=self.START.replace("65536", "1048576")).validate(0, ""))
        self.assertIn("L2 hit", self.metrics(final=self.FINAL.replace("l2_hits=15 ", "")).validate(0, ""))

    def test_configuration_and_environment(self):
        with tempfile.TemporaryDirectory() as td:
            dataset = DemoTests.fixture_dataset(self, Path(td))
            base = ["--manifest", "unused", "--binary", sys.executable, "--batch-size", "1"]
            default = configuration(parser().parse_args(base), dataset)
            self.assertEqual((default["cache_pages"], default["l2_pages"]), (1048576, 0))
            cfg = configuration(parser().parse_args(base + ["--cache-pages", "65536", "--l2-pages", "1048576"]), dataset)
            _, argv, env = environment({**cfg, "raw_first": 0}, "xmem", dataset.queries, dataset.truth, "/dev/nvme1n1p5")
            self.assertEqual(argv[3], "xcache")
            self.assertEqual(int(env["VSEARCH_CACHE_PAGES"]) * int(env["XMEM_PAGE"]), 256 * 2**20)
            self.assertEqual(int(env["VSEARCH_L2_PAGES"]) * int(env["XMEM_PAGE"]), 4 * 2**30)
            self.assertEqual(env["VSEARCH_XCACHE_CHAIN"], "host")
            self.assertEqual(env["VSEARCH_FETCH_OVERLAP"], "0")
            for extra in (["--l2-pages", "-1"], ["--l2-pages", str(2**30)], ["--l2-pages", "1", "--xmem-arm", "gpu"]):
                with self.subTest(extra=extra), self.assertRaises(ValueError):
                    configuration(parser().parse_args(base + extra), dataset)

    def test_host_memory_preflight(self):
        def check(mib, mode="xmem", l2=1048576):
            text = f"MemTotal: 32000000 kB\nMemAvailable: {mib * 1024} kB\n" if mib else "MemTotal: 1 kB\n"
            with patch("runner.Path") as path, redirect_stdout(io.StringIO()) as out:
                path.return_value.read_text.return_value = text
                runner.check_host_memory(SimpleNamespace(mode=mode, l2_pages=l2, cache_pages=65536))
            return out.getvalue()
        self.assertIn("L1 256 MiB VRAM, L2 4096 MiB pinned", check(12288))  # 4 GiB + 8 GiB reserve
        for mib in (12287, 0):
            with self.assertRaisesRegex(ValueError, "MemAvailable"):
                check(mib)
        self.assertEqual(check(1, mode="baseline"), "")
        self.assertEqual(check(1, l2=0), "")

    @unittest.skipUnless(shutil.which("node"), "Node.js unavailable for dashboard logic check")
    def test_dashboard_l2_panels(self):
        js = (HERE/"index.html").read_text(encoding="utf-8").split("<script>", 1)[1].split("</script>", 1)[0]
        with_l2, without = mock_state(40), mock_state(40)
        app = without["runs"]["xmem"]["app"]
        for key in [k for k in app if k.startswith(("l1_fills", "l2_"))]:
            del app[key]
        without["runs"]["xmem"]["config"].update(cache_pages=1048576, l2_pages=0)
        app.update(h2d_bytes=0)
        assertions = f"""
const text=id=>allText(elements[id]);
state={json.dumps(with_l2)};render();
check(text('path').includes('Host L2 4 GiB'),'L2 capacity');
check(text('path').includes('GPU cache 0.25 GiB'),'L1 capacity');
check(text('movement').includes('0.25 GiB / 4 GiB'),'capacities metric');
check(/L2 hits \\(pages, incl. warmup\\)\\s+200,000/.test(text('movement')),'L2 hits');
check(/L2 share of L1 fills\\s+20 %/.test(text('movement')),'L2 share');
check(/H2D vector payload\\s+N\\/A/.test(text('movement')),'H2D unknown with L2');
check(/L1 hit rate\\s+N\\/A\\s+N\\/A/.test(text('compare')),'no L1 hit rate');
state={json.dumps(without)};render();
check(text('path').includes('Host L2 disabled'),'L2 off');
check(/L2 hits \\(pages, incl. warmup\\)\\s+N\\/A/.test(text('movement')),'no L2 hits');
check(/H2D vector payload\\s+0 MB/.test(text('movement')),'H2D zero without L2');
"""
        subprocess.run(["node", "-"], input=DOM_HARNESS+js+assertions, encoding="utf-8", check=True, timeout=10)


if __name__ == "__main__":
    unittest.main()
