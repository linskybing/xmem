"""Local tests using fabricated logs and regular files, with no GPU dependency."""

import csv
import contextlib
import io
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

import collect_results as results
from records import HERE, output_root, session_path, write_json
from supervise import Deadline, box_lock, clean_environment, live_group_members, run_command
from prepare_queries import make_prefix
from suite import Suite, SuiteFailure, parser
from workloads import MissingDataset, default_dataset, load_dataset, run_order


SUMMARY_LINE = ("summary\turing\trecords\t100\t60\t128\t2\t200\t0.021\t9523.8\t10.500\t11.000\t"
                "11.000\t1.000\t2.000\t1.000\t2.000\t3.000\t4.000\t1.000\t2.000\t"
                "965.0\t39526\t23040\t0.9000\t0.9900\t0\n")
STDOUT = "\t".join(results.BATCH) + "\n" + (
    "0\t0.000\t0.250\t1.000\t1.000\t3.000\t1.000\t10.000\t10.250\t"
    "960\t3932160\t2304000\t0.8900\t0.9800\n"
    "1\t10.000\t10.500\t2.000\t2.000\t4.000\t2.000\t10.500\t11.000\t"
    "970\t3973120\t2304000\t0.9100\t1.0000\n"
) + SUMMARY_LINE
STDERR = (
    "vsearch: pipeline_depth=2\nwindow_start_epoch 1000.010000\n"
    "vsearch: verify mode=sampled status=pass reason=- attempted=8 valid=8 compared=8 "
    "failed_reference_reads=0 short_reference_reads=0 byte_mismatches=0 invalid_offsets=0\n"
)
CONFIG = dict(group="qps-sweep", case="E07-rate-10000", mode="v1-records", pipeline_depth=2,
              copy_mode="records", batch_size=100, candidates=60, nprobe=128, measured_batches=2,
              offered_qps=10000, verify="sampled")


class ExperimentsTest(unittest.TestCase):
    def test_stdout_schema_and_scheduled_arrivals(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "stdout"
            path.write_text(STDOUT, encoding="ascii")
            batches, summary = results.parse_stdout(path)
        self.assertEqual(summary["p999_ms"], 11.0)
        self.assertEqual(summary["read_p99_ms"], 4.0)
        self.assertEqual(batches[1]["host_bytes"], 2304000)
        markers, diagnostics = results.parse_diagnostics(STDERR)
        results.validate_search({"config": CONFIG}, batches, summary, markers, diagnostics)
        with self.assertRaisesRegex(ValueError, "wrong open-loop arrival"):
            results.validate_search({"config": {**CONFIG, "offered_qps": 5000}},
                                    batches, summary, markers, diagnostics)
        with self.assertRaisesRegex(ValueError, "missing successful explicit"):
            results.validate_search({"config": CONFIG}, batches, summary, markers, [])
        with self.assertRaisesRegex(ValueError, "wrong number of measured"):
            results.validate_search({"config": CONFIG}, batches[:1], summary, markers, diagnostics)

    def test_collect_all_outputs_and_interrupted_attempt(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "runs" / "a"
            interrupted = root / "runs" / "b"
            run.mkdir(parents=True)
            interrupted.mkdir()
            base = dict(kind="search", config=CONFIG, status="pass", source_identity="suite",
                        dataset_identity="dataset")
            write_json(run / "run.json", dict(**base, run_id="a", launch_epoch=999))
            write_json(interrupted / "run.json", {**base, "status": "running", "run_id": "b"})
            (run / "stdout.txt").write_text(STDOUT, encoding="ascii")
            (run / "stderr.txt").write_text(STDERR, encoding="ascii")
            (interrupted / "stderr.txt").write_text(STDERR, encoding="ascii")
            (interrupted / "stdout.txt").write_text("partial", encoding="ascii")
            (run / "memory.csv").write_text(
                "phase,epoch,device_mib,process_mib,rss_kib,hwm_kib,probe_seconds\n"
                "baseline,998,125,,,,0.01\n"
                "process,999,450,200,600,800,0.01\n"
                "process,1000.02,425,175,610,800,0.01\n", encoding="ascii")
            results.collect(root, root)

            def rows(name):
                with (root / f"{name}.csv").open(newline="", encoding="utf-8") as stream:
                    return list(csv.DictReader(stream))
            a, b = rows("runs")
            self.assertEqual(a["max_start_delay_ms"], "0.5")
            self.assertEqual(a["gpu_device_peak_observed_mib"], "450")
            self.assertEqual(a["gpu_device_search_peak_observed_mib"], "425")
            self.assertEqual(a["gpu_process_search_peak_observed_mib"], "175")
            self.assertEqual(b["achieved_qps"], "")
            self.assertEqual(rows("failed_runs")[0]["status"], "incomplete")
            self.assertEqual(rows("correctness")[0]["verify_compared"], "8")
            self.assertEqual(len(rows("batch_metrics")), 2)
            self.assertEqual(rows("summary")[0]["stdev"], "")
            self.assertFalse(rows("speedup"))

    def test_aggregate_stratifies_and_compares(self):
        benchmark = dict(kind="search", config=CONFIG, status="pass", source_identity="suite",
                         dataset_identity="dataset", achieved_qps=20, **CONFIG)
        b = {**benchmark, "mode": "vram", "pipeline_depth": 1, "copy_mode": "pages",
             "achieved_qps": 40}
        rows, speedups = results.aggregate([benchmark, {**benchmark, "achieved_qps": 30}, b,
                                           {**b, "dataset_identity": "other", "achieved_qps": 120}])
        mode = next(row for row in rows if row["mode"] == "v1-records")
        self.assertEqual((mode["median"], mode["min"], mode["max"]), (25, 20, 30))
        self.assertAlmostEqual(mode["stdev"], 7.0710678)
        self.assertEqual(speedups[0]["speedup"], 25 / 40)

    def test_only_exact_allocation_attribution_is_accepted(self):
        examples = [
            ("vsearch: vram_reader::all_ full-vector database allocation requested_bytes=500:"
             " cudaMalloc: out of memory", "full_vector_vram_oom"),
            ("vsearch: FAISS GPU index cloning: cudaMalloc: out of memory", "faiss_gpu_index_oom"),
            ("vsearch: CPU FAISS index loading: std::bad_alloc", "faiss_cpu_index_oom"),
            ("vsearch: io_uring setup fixed_effective=unavailable: Cannot allocate memory", "application_error"),
            ("vsearch: vram_reader::all_ full-vector database allocation: invalid argument",
             "full_vector_allocation_error"),
            ("vsearch: FIRST and LEN multiples of 4096, [FIRST, FIRST + LEN) inside f", "invalid_input"),
        ]
        for log, classification in examples:
            with self.subTest(classification=classification):
                self.assertEqual(results.classify_failure(log, 1), classification)
                with TemporaryDirectory() as tmp:
                    path = Path(tmp)
                    (path / "stderr.txt").write_text(log, encoding="ascii")
                    record = {"kind": "search", "exit_code": 1, "reason": ""}
                    Suite.check_job(None, record, path, "oom", False)
                    self.assertEqual(record["status"],
                                     "expected_oom" if classification == "full_vector_vram_oom" else "failed")

    def test_regular_files_ranges_and_truth_prefix(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = load_dataset(dict(name="tiny", rows=256, dimension=16, packed="p", index="i",
                                     queries="q", truth="t", first=0, length=16384), root)
            with self.assertRaisesRegex(MissingDataset, "missing dataset files"):
                data.validate()
            data.packed.mkdir()
            with self.assertRaisesRegex(ValueError, "not a regular file"):
                data.validate()
            data.packed.rmdir()
            data.packed.write_bytes(b"\x00" * 16383)
            data.index.write_bytes(b"mock")
            data.queries.write_bytes(struct.pack("<II", 4, 16) + b"q" * 256)
            data.truth.write_bytes(struct.pack("<II", 4, 10) + b"i" * 160 + b"d" * 160)
            with self.assertRaisesRegex(ValueError, "exceeds regular file size"):
                data.validate()
            data.packed.write_bytes(b"\x00" * 16384)
            self.assertEqual(data.validate().query_count, 4)
            make_prefix(data.queries, data.truth, 3, root)
            self.assertEqual((root / "prefix.truth").read_bytes(),
                             struct.pack("<II", 3, 10) + b"i" * 120 + b"d" * 120)
            self.assertEqual((root / "prefix.fbin").read_bytes(), struct.pack("<II", 3, 16) + b"q" * 192)

    def test_lock_and_output_paths(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            lock = root / "lock"
            with self.assertRaisesRegex(RuntimeError, "body error"):
                with box_lock(lock):
                    with self.assertRaisesRegex(RuntimeError, "retained untouched"):
                        with box_lock(lock):
                            self.fail("nested lock unexpectedly succeeded")
                    self.assertTrue(lock.is_dir())
                    raise RuntimeError("body error")
            self.assertFalse(lock.exists())
            lock.mkdir()
            (lock / "owner").write_text("someone else", encoding="ascii")
            with self.assertRaises(RuntimeError):
                with box_lock(lock):
                    self.fail("existing lock unexpectedly acquired")
            self.assertTrue((lock / "owner").is_file())
            with patch.dict(os.environ, {"VSEARCH_ROOT": str(root.resolve() / "data")}):
                self.assertEqual(output_root(), root.resolve() / "data" / "experiments")
            with patch.dict(os.environ):
                os.environ.pop("VSEARCH_LOCK", None)
                with self.assertRaisesRegex(RuntimeError, "VSEARCH_LOCK"), box_lock():
                    self.fail("lock taken without VSEARCH_LOCK")
            out = output_root(root)
            (out / "session-1").mkdir(parents=True)
            self.assertEqual(session_path(out, "session-1"), out / "session-1")
            for value in ("..", "../session-1", str(out), "foo/bar", "foo\\bar"):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    session_path(out, value)

    def test_resume_and_continue_preserve_attempts(self):
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            session = Path(tmp)
            (session / "runs").mkdir()
            invocation = session / "invocation-1"
            invocation.mkdir()
            args = parser().parse_args(["benchmark"])
            suite = Suite(args, Deadline(10), session, invocation, {})
            cfg = dict(group="benchmark", case="test")

            def mock_command(path, argv, *args):
                (path / "stdout.txt").write_text("", encoding="ascii")
                (path / "stderr.txt").write_text("mock diagnostic", encoding="ascii")
                return dict(exit_code=int(argv[0]), reason="", launch_epoch=100, wall_seconds=1)

            with patch("suite.run_command", side_effect=mock_command) as runner:
                with self.assertRaises(SuiteFailure):
                    suite.job("prepare", cfg, lambda _: (["3"], {}))
                self.assertEqual(runner.call_count, 1)
                args.continue_on_error = True
                _, status = suite.job("prepare", cfg, lambda _: (["3"], {}))
                self.assertEqual(status, "failed")
                first, status = suite.job("prepare", cfg, lambda _: (["0"], {}))
                self.assertEqual(status, "pass")
                args.resume = "session-test"
                resumed = Suite(args, Deadline(10), session, invocation, {})
                second, status = resumed.job("prepare", cfg, lambda _: self.fail("attempt reran"))
                self.assertEqual((second, status), (first, "pass"))
                self.assertEqual(runner.call_count, 3)
                self.assertEqual(len(list((session / "runs").iterdir())), 3)

    @unittest.skipUnless(sys.platform == "linux", "process-group stop is Linux runtime behavior")
    def test_timeout_and_logged_exit(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = run_command(root, [sys.executable, "-c", "import time; time.sleep(30)"],
                               clean_environment(), Deadline(10), 0.15, root)
            self.assertEqual(data["reason"], "command timeout")
            self.assertLess(data["exit_code"], 0)
            self.assertTrue((root / "command.sh").is_file())

    @unittest.skipUnless(sys.platform == "linux", "orphaned process-group cleanup requires Linux")
    def test_normal_exit_drains_owned_descendants(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ready = root / "group"
            grandchild = (
                "import os, pathlib, signal, sys, time; "
                "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                "ready = pathlib.Path(sys.argv[1]); pending = ready.with_suffix('.tmp'); "
                "pending.write_text(str(os.getpgrp())); pending.replace(ready); time.sleep(30)"
            )
            leader = (
                "import pathlib, subprocess, sys, time\n"
                "subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2]])\n"
                "while not pathlib.Path(sys.argv[2]).exists(): time.sleep(.01)\n"
            )
            result = run_command(root, [sys.executable, "-c", leader, grandchild, str(ready)],
                                 clean_environment(), Deadline(10), 5, root)
            self.assertEqual(result["exit_code"], 0)
            self.assertEqual(list(live_group_members(int(ready.read_text()))), [])

    @unittest.skipUnless(sys.platform == "linux", "real supervisor signals require Linux")
    def test_preparation_supervisor_holds_lock_through_signal_cleanup(self):
        descendant = """
import os, pathlib, signal, sys, time
lock, ready, term = map(pathlib.Path, sys.argv[1:])
signal.signal(signal.SIGTERM, lambda *_: term.write_text(str(lock.is_dir())))
pending = ready.with_suffix(".tmp")
pending.write_text(str(os.getpgrp()))
pending.replace(ready)
time.sleep(30)
"""
        worker = """
import subprocess, sys, time
import prepare_deep
def fixture(*_):
    subprocess.Popen([sys.executable, "-B", "-c", *sys.argv[1:]])
    time.sleep(30)
prepare_deep.run_stage = fixture
sys.exit(prepare_deep.worker_main(["cuda-benchmark"], ""))
"""
        supervisor = """
from pathlib import Path
import subprocess, sys
from unittest.mock import patch
from prepare_deep import Deadline, box_lock, supervise
deadline = Deadline(30)
deadline.install_signal_handlers()
launch = subprocess.Popen
def fixture(_, **kwargs):
    return launch([sys.executable, "-B", "-c", *sys.argv[1:]], **kwargs)
with patch("prepare_deep.guard"), patch("prepare_deep.subprocess.Popen", side_effect=fixture):
    sys.exit(supervise(["cuda-benchmark"], deadline, lambda: box_lock(Path(sys.argv[3]))))
"""
        env = dict(os.environ, PYTHONPATH=str(HERE.parent / "dataset"))
        for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            with self.subTest(signal=signum), TemporaryDirectory() as case:
                lock, ready, term = (Path(case) / name for name in ("lock", "ready", "term"))
                unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                                             start_new_session=True)
                manager = subprocess.Popen([sys.executable, "-B", "-c", supervisor, worker,
                                             descendant, str(lock), str(ready), str(term)], env=env)
                try:
                    until = time.monotonic() + 10
                    while not ready.exists() and manager.poll() is None and time.monotonic() < until:
                        time.sleep(.02)
                    group = int(ready.read_text())
                    self.assertTrue(lock.is_dir())
                    self.assertIn(group, live_group_members(group))
                    manager.send_signal(signum)
                    self.assertEqual(manager.wait(timeout=10), 128 + signum)
                    self.assertEqual(term.read_text(), "True")
                    self.assertFalse(lock.exists())
                    self.assertEqual(list(live_group_members(group)), [])
                    self.assertIsNone(unrelated.poll())
                finally:
                    if manager.poll() is None:
                        manager.terminate()
                        manager.wait(timeout=10)
                    unrelated.terminate()
                    unrelated.wait(timeout=5)

    def test_dry_run_matrix_and_sanitization(self):
        args = [sys.executable, "-B", str(HERE / "suite.py"), "all", "--all", "--dry-run", "--profile", "quick"]
        env = {**os.environ, "VSEARCH_RESULT_DUMP": "unwanted", "XMEM_PART": "/dev/unsafe"}
        proc = subprocess.run(args, env=env, capture_output=True, text=True, check=True)
        for group in ("correctness", "benchmark", "batch-sweep", "io-sweep", "qps-sweep", "memory", "scalability"):
            self.assertIn(f"group: {group}", proc.stdout)
        self.assertIn("VSEARCH_VERIFY=exhaustive", proc.stdout)
        self.assertIn("VSEARCH_VERIFY=sampled", proc.stdout)
        self.assertIn("VSEARCH_RESULT_DUMP= VSEARCH_RINGS=", proc.stdout)
        self.assertTrue(any("VSEARCH_BATCHES=3601 " in line for line in proc.stdout.splitlines()
                            if "VSEARCH_QPS=36000.0 " in line))
        self.assertIn("reject:VSEARCH_PIPELINE must be 1 or 2", proc.stdout)
        self.assertNotIn("unwanted", proc.stdout)
        self.assertNotIn("/dev/unsafe", proc.stdout)
        with patch.dict(os.environ, env):
            self.assertNotIn("XMEM_PART", clean_environment())
        first = [run_order(("a", "b", "c", "d", "e"), 13, rep)[0] for rep in range(1, 6)]
        self.assertEqual(set(first), set("abcde"))

    def test_benchmark_dry_run_requests_no_outputs(self):
        proc = subprocess.run([sys.executable, "-B", str(HERE / "suite.py"), "benchmark", "--dry-run"],
                              capture_output=True, text=True, check=True)
        commands = [line for line in proc.stdout.splitlines() if line.startswith("env ")]
        self.assertEqual(len(commands), 25)
        self.assertTrue(all("VSEARCH_BATCHES=100 " in command for command in commands))
        self.assertTrue(all("VSEARCH_VERIFY= " in command and "XMEM_LAT_DUMP= " in command
                            for command in commands))
        self.assertTrue(all(command.endswith(str(default_dataset().length)) for command in commands))


if __name__ == "__main__":
    unittest.main()
