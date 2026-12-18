"""Plan, execute, resume and collect conventional vsearch experiments."""

import argparse
import json
import math
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
from dataclasses import replace
from tempfile import mkdtemp

import collect_results as results
from records import (HERE, REPO, file_metadata, identity, nonnegative_float, output_root, positive_int, regular_file,
                     session_path, timestamp, write_json)
from supervise import Deadline, box_lock, clean_environment, logged_environment, run_command
from sample_memory import MemorySampler
from workloads import (GROUPS, MODES, NUMBERS, MissingDataset, datasets_from, default_dataset, fixture,
                       run_order, search_config, search_environment, settings)


class SuiteFailure(RuntimeError):
    pass


def csv_numbers(value, label, low, high):
    values = [positive_int(item.strip(), label, low, high) for item in value.split(",")]
    return list(dict.fromkeys(values))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("entry", choices=("all", *GROUPS))
    p.add_argument("groups", nargs="*", metavar="GROUP")
    p.add_argument("--all", action="store_true", help="select every experiment group explicitly")
    p.add_argument("--profile", choices=("quick", "full"), default="full")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--resume", metavar="SESSION")
    p.add_argument("--continue-on-error", action="store_true")
    p.add_argument("--max-runtime", type=float, default=21600, metavar="SECONDS")
    p.add_argument("--run-timeout", type=float, default=900, metavar="SECONDS")
    p.add_argument("--app", type=Path, default=REPO / "build/apps/vsearch/vsearch")
    p.add_argument("--dataset", type=Path, help="one dataset JSON object for groups using a single dataset")
    p.add_argument("--scale-datasets", type=Path, action="append", default=[],
                   help="explicit scalability dataset JSON object or array, repeatable")
    for key in NUMBERS:
        p.add_argument("--" + key.replace("_", "-"), dest=key)
    p.add_argument("--offered-qps", type=float, help="0 closed-loop, otherwise open-loop")
    p.add_argument("--tolerance", type=float)
    p.add_argument("--repetitions", type=int, help="full default 5, quick default 1")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--batch-sizes", default="32,64,100,128,256,512,1000")
    p.add_argument("--sweep-queries", type=int, help="maximum prefix rows per cycle")
    p.add_argument("--sweep-cycles", type=int, default=1)
    p.add_argument("--depths", default="64,128,256,512")
    p.add_argument("--ring-counts", default="1,2,4")
    p.add_argument("--chunks", default="128,512,1024,2048")
    p.add_argument("--rates", default="4000,9000,12000,18000,36000")
    p.add_argument("--qps-min-batches", type=int, help="full default 5000, quick default 1000")
    p.add_argument("--qps-seconds", type=float, help="minimum offered duration, full 30, quick 10")
    p.add_argument("--gpu", default="0", help="physical NVIDIA index or UUID for memory telemetry")
    p.add_argument("--sample-ms", type=int, default=200)
    p.add_argument("--memory-min-batches", type=int, help="full default 500, quick default 100")
    p.add_argument("--scale-check-batches", type=int, default=12)
    return p


def repo_snapshot():
    def git(*args):
        return subprocess.check_output(["git", "-C", str(REPO), *args], timeout=5,
                                       encoding="utf-8", errors="replace")
    return dict(commit=git("rev-parse", "HEAD").strip(),
                status=git("status", "--porcelain=v1", "--untracked-files=all"),
                diff=git("diff", "--no-ext-diff", "HEAD", "--"))


class Suite:
    def __init__(self, args, deadline, session, invocation, source):
        self.args = args
        self.deadline = deadline
        self.session = session
        self.invocation = invocation
        self.source = source
        self.source_id = identity(source)
        self.environment = clean_environment()
        self.settings = settings(args)
        self.reps = positive_int(args.repetitions if args.repetitions is not None else
                                 (1 if args.profile == "quick" else 5), "repetitions", 1, 1000)
        self.failed = False
        self.successful = {}
        if session and args.resume:
            for path in sorted((session / "runs").iterdir()):
                manifest = path / "run.json"
                if path.is_symlink() or manifest.is_symlink() or not manifest.is_file():
                    continue
                data = json.loads(manifest.read_text(encoding="utf-8"))
                if data["status"] in ("pass", "expected_oom", "expected_rejection"):
                    self.successful[data["configuration_id"]] = path, data

    def event(self, status, message, **details):
        print(f"{status}: {message}", flush=True)
        if self.invocation:
            with (self.invocation / "events.jsonl").open("a", encoding="utf-8") as stream:
                print(json.dumps(dict(utc=timestamp(), status=status, message=message, **details)), file=stream)

    def failure(self, message):
        self.failed = True
        if not self.args.continue_on_error:
            raise SuiteFailure(message)

    def job(self, kind, cfg, command, *, dataset=None, expected="", special=None, dump=False,
            sampler=False, references=None, skip=None, unavailable=None):
        if reason := self.deadline.stop_reason():
            raise SuiteFailure(reason)
        # Order is scheduling metadata. It can change without changing a run.
        input_metadata = dataset.metadata() if dataset and not self.args.dry_run and not skip else None
        job_key = identity([self.source_id, kind, {k: v for k, v in cfg.items() if k != "order"},
                            input_metadata, expected, special, dump, references,
                            logged_environment(self.environment), self.args.gpu if sampler else None])
        label = "/".join(str(cfg[k]) for k in ("group", "case", "mode", "repetition") if k in cfg)
        if job_key in self.successful and not (skip or unavailable):
            path, data = self.successful[job_key]
            products = [path / "stdout.txt", path / "stderr.txt"]
            if dump:
                products.append(path / "results.tsv")
            if cfg["case"] == "V12-fixture":
                products.extend(fixture(path / "fixture").files().values())
            if kind == "prepare" and "prefix_rows" in cfg:
                products.extend([path / "prefix.fbin", path / "prefix.truth"])
            if all(p.is_file() and not p.is_symlink() for p in products):
                self.event("resume", label, run_id=path.name)
                return path, data["status"]

        if self.args.dry_run:
            path = Path(f"DRY-RUN/{job_key[:12]}")
            self.event("skip" if skip else "plan", f"{label}: {skip or ''}".rstrip(": "))
        else:
            path = Path(mkdtemp(prefix=f"{job_key[:12]}-", dir=self.session / "runs"))
        if skip and self.args.dry_run:
            return path, "skipped"
        args, command_env = command(path) if not (skip or unavailable) else ([], {})
        env = {**self.environment, **command_env, "TMPDIR": str(path)}
        if self.args.dry_run:
            print(shlex.join(["env", *[f"{k}={v}" for k, v in sorted(command_env.items())], *args]))
            if expected:
                print(f"  acceptance: {expected}")
            return path, "pass"

        record = dict(run_id=path.name, kind=kind, configuration_id=job_key,
                      source_identity=self.source_id, invocation=self.invocation.name,
                      dataset_identity=identity(input_metadata) if input_metadata else "",
                      config=cfg, dataset_metadata=input_metadata, expected=expected,
                      environment=logged_environment(env), argv=args, cwd=str(path),
                      started_utc=timestamp(), status="running", exit_code=None,
                      **(references or {}))
        manifest = path / "run.json"
        write_json(manifest, record)
        if skip:
            record.update(status="skipped", reason=skip)
        elif unavailable:
            record.update(status="failed", failure_class="dataset_unavailable", reason=unavailable)
        else:
            monitor = MemorySampler(path, self.args.gpu, cfg["sample_ms"]) if sampler else None
            try:
                record.update(run_command(path, args, env, self.deadline, self.args.run_timeout, path, monitor))
                self.check_job(record, path, expected, dump)
            except (OSError, ValueError, KeyError, IndexError) as error:
                record.update(status="failed", failure_class="validation_error", reason=str(error))
        record["finished_utc"] = timestamp()
        write_json(manifest, record, update=True)
        self.event(record["status"], f"{label} [{path.name}] {record.get('reason', '')}".rstrip())
        if record["status"] == "failed":
            self.failure(f"{label}: {record['reason']} ({path})")
        elif record["status"] != "skipped":
            self.successful[job_key] = path, record
        return path, record["status"]

    def check_job(self, record, path, expected, dump):
        if record["reason"]:
            classification = "timeout" if "timeout" in record["reason"] or "deadline" in record["reason"] else (
                "interrupted" if self.deadline.signal else "launch_error")
            record.update(status="failed", failure_class=classification)
            return
        code = record["exit_code"]
        stderr = (path / "stderr.txt").read_text(encoding="utf-8", errors="replace")
        if code:
            classification = results.classify_failure(stderr, code) if record["kind"] == "search" else (
                "comparison_error" if record["kind"] == "compare" else "preparation_error")
            if code > 0 and classification == "full_vector_vram_oom" and expected in ("oom", "fit-or-oom"):
                record.update(status="expected_oom", failure_class=classification)
            elif code > 0 and expected.startswith("reject:") and expected.split(":", 1)[1] in stderr:
                record.update(status="expected_rejection", reason=expected.split(":", 1)[1])
            else:
                record.update(status="failed", failure_class=classification,
                              reason=f"exit {code}: {stderr.strip().splitlines()[-1] if stderr.strip() else classification}")
            return
        if expected == "oom" or expected.startswith("reject:"):
            record.update(status="failed", failure_class="unexpected_success",
                          reason=f"expected {expected}; executable exited successfully")
            return
        if record["kind"] == "search":
            batches, summary = results.parse_stdout(path / "stdout.txt")
            markers, diagnostics = results.parse_diagnostics(stderr)
            results.validate_search(record, batches, summary, markers, diagnostics)
            if dump:
                cfg = record["config"]
                with (path / "results.tsv").open(encoding="ascii") as stream:
                    header = stream.readline().strip().split("\t")
                dimensions = [cfg["warm_batches"], cfg["measured_batches"], cfg["batch_size"],
                              record["dataset_metadata"]["query_count"] // cfg["batch_size"],
                              cfg["candidates"], 10]
                if header != ["vsearch-results-v1", *map(str, dimensions)]:
                    raise ValueError(f"result dump header disagrees with requested schedule: {header}")
        record["status"] = "pass"

    def python(self, script, *args):
        return [sys.executable, "-B", str(script), *map(str, args)]

    def search(self, dataset, mode, group, case, *, knobs=None, repetition=1, order=1, dump=False,
               expected="", special=None, sampler=False, inputs_missing=None, **overrides):
        cfg = search_config(dataset, mode, group, case, knobs or self.settings,
                            repetition=repetition, order=order, **overrides)
        def command(path):
            arm = MODES[mode][0]
            env = search_environment(cfg, path / "results.tsv" if dump else None, special)
            return [str(self.args.app), arm, str(dataset.first), str(dataset.length)], env
        return self.job("search", cfg, command, dataset=dataset, expected=expected, special=special,
                        dump=dump, sampler=sampler, skip=inputs_missing)

    def compare(self, group, case, mode, left, right):
        a, a_status = left
        b, b_status = right
        cfg = dict(group=group, case=case, mode=mode)
        if not self.args.dry_run and b_status == "pass":
            cfg.update(json.loads((b / "run.json").read_text(encoding="utf-8"))["config"])
            cfg.update(case=case, mode=mode)
        self.job("compare", cfg,
                 lambda _: (self.python(HERE / "compare_results.py", a / "results.tsv",
                                        b / "results.tsv"), {}),
                 references=dict(left_run_id=a.name, right_run_id=b.name),
                 skip=None if a_status == b_status == "pass" else "comparison dependency failed")

    def validate_dataset(self, dataset, group):
        try:
            return dataset.validate()
        except MissingDataset as error:
            cfg = dict(group=group, case="dataset-availability", **dataset.labels())
            if group == "scalability" or self.args.dry_run:
                self.job("dataset", cfg, None, skip=str(error))
            else:
                self.job("dataset", cfg, None, unavailable=str(error))
            return dataset if self.args.dry_run else None
        except (OSError, ValueError) as error:
            self.event("failed", f"{dataset.name}: {error}")
            self.failure(str(error))
            return None

    def repeated(self, dataset, group, case, *, modes=MODES, repetitions=None, **kwargs):
        for repetition in range(1, (self.reps if repetitions is None else repetitions) + 1):
            for order, mode in enumerate(run_order(modes, self.args.seed, repetition), 1):
                self.search(dataset, mode, group, case, repetition=repetition, order=order, **kwargs)

    def correctness(self):
        group = "correctness"
        prepare = HERE.parent / "dataset" / "prepare_dataset.py"
        attempt, status = self.job("prepare", dict(group=group, case="V12-fixture"),
                                   lambda path: (self.python(prepare, "fixture", path / "fixture"), {}))
        if status != "pass":
            return
        data = fixture(attempt / "fixture")
        _, status = self.job("prepare", dict(group=group, case="V12-fixture-validation", **data.labels()),
                             lambda _: (self.python(prepare, "validate", attempt / "fixture", "--require-index"), {}),
                             dataset=data)
        if status != "pass":
            return
        if not self.args.dry_run:
            data = data.validate()
        knobs = {**self.settings, "batch_size": 1, "candidates": 60, "nprobe": 1,
                 "warm_batches": 1, "measured_batches": 5, "offered_qps": 0.0, "rings": 1,
                 "fixed_requested": 1, "iopoll": 0, "sqpoll": 0, "queue_depth": 256, "chunk_pages": 1024}

        def matrix(case, **overrides):
            runs = {}
            for mode in MODES:
                runs[mode] = self.search(data, mode, group, case, knobs=knobs, dump=True,
                                         verify="exhaustive", **overrides)
                if mode != "vram":
                    self.compare(group, case + "-vs-vram", mode, runs["vram"], runs[mode])
            for copy in ("pages", "records"):
                self.compare(group, case + "-v1-vs-v0", "v1-" + copy, runs["v0-" + copy], runs["v1-" + copy])
            return runs

        base = matrix("V12-exhaustive")
        for warm, batches, qps, rings in [(0, 1, 0, 1), (0, 2, 0, 1), (0, 3, 40, 1),
                                         (2, 7, 1000, 2), (3, 8, 0, 2)]:
            matrix(f"V13-w{warm}-b{batches}-q{qps}-r{rings}", warm_batches=warm,
                   measured_batches=batches, offered_qps=qps, rings=rings)
        for copy in ("pages", "records"):
            mode = "v1-" + copy
            sampled = self.search(data, mode, group, "V13-sampled", knobs=knobs, dump=True,
                                  verify="sampled", fixed_requested=0, chunk_pages=1)
            self.compare(group, "V13-sampled-vs-exhaustive", mode, base[mode], sampled)
        default = self.search(data, "v0-pages", group, "V13-default-depth", knobs=knobs,
                              dump=True, verify="exhaustive", special="default-depth")
        self.compare(group, "V13-default-vs-explicit", "v0-pages", base["v0-pages"], default)
        for mode, special, reason in (
            ("v0-pages", "invalid-depth", "VSEARCH_PIPELINE must be 1 or 2"),
            ("vram", "v1-vram", "VSEARCH_PIPELINE=2 requires the uring arm"),
            ("v1-pages", "v1-synth", "VSEARCH_PIPELINE=2 requires scored search"),
        ):
            self.search(data, mode, group, "V13-" + special, knobs=knobs,
                        special=special, expected="reject:" + reason)

    def batch_sweep(self, data):
        if data.query_count is None:
            raise ValueError("batch sweep requires readable query headers or a declared query_count for dry-run")
        sizes = csv_numbers(self.args.batch_sizes, "batch size", 1, 1 << 18)
        target = positive_int(self.args.sweep_queries if self.args.sweep_queries is not None else
                              (min(data.query_count, 1000) if self.args.profile == "quick" else data.query_count),
                              "sweep queries", 1, data.query_count)
        cycles = positive_int(self.args.sweep_cycles, "sweep cycles", 1, 1 << 20)
        for batch in sizes:
            rows = target // batch * batch
            if not rows:
                self.job("dataset", dict(group="batch-sweep", case=f"E03-batch-{batch}", **data.labels()),
                         None, skip="batch size exceeds the selected query prefix")
                continue
            if batch * self.settings["candidates"] > (1 << 18):
                self.job("dataset", dict(group="batch-sweep", case=f"E03-batch-{batch}", **data.labels()),
                         None, skip="batch size times candidates exceeds the 1 GiB staging bound")
                continue
            workload = data
            if rows != data.query_count:
                cfg = dict(group="batch-sweep", case="E03-prepare-prefix", prefix_rows=rows, **data.labels())
                path, status = self.job("prepare", cfg, lambda path: (
                    self.python(HERE / "prepare_queries.py", data.queries, data.truth, rows, path), {}),
                    dataset=data)
                if status != "pass":
                    continue
                workload = replace(data, query_count=rows, queries=path / "prefix.fbin", truth=path / "prefix.truth")
                if not self.args.dry_run:
                    workload = workload.validate()
            self.repeated(workload, "batch-sweep", f"E03-batch-{batch}", batch_size=batch,
                          measured_batches=rows // batch * cycles)

    def io_sweep(self, data):
        modes = {mode: MODES[mode] for mode in MODES if mode != "vram"}
        self.repeated(data, "io-sweep", "E04-E06-baseline", modes=modes)
        for key, values, label in (
            ("queue_depth", self.args.depths, "E04"),
            ("rings", self.args.ring_counts, "E05"),
            ("chunk_pages", self.args.chunks, "E06"),
        ):
            _, low, high, *_ = NUMBERS[key]
            for value in csv_numbers(values, key, low, high):
                if value != self.settings[key]:
                    self.repeated(data, "io-sweep", f"{label}-{value}", modes=modes, **{key: value})

    def qps_sweep(self, data):
        rates = list(dict.fromkeys(nonnegative_float(value, "offered rate") for value in self.args.rates.split(",")))
        if any(rate == 0 for rate in rates):
            raise ValueError("open-loop offered rates must be positive")
        quick = self.args.profile == "quick"
        minimum = positive_int(self.args.qps_min_batches if self.args.qps_min_batches is not None else
                               (1000 if quick else 5000), "qps minimum batches", 1000, 1 << 20)
        seconds = nonnegative_float(self.args.qps_seconds if self.args.qps_seconds is not None else
                                    (10 if quick else 30), "qps seconds")
        batch = self.settings["batch_size"]
        # Use the largest rate to select one measured batch count for all rates.
        count = max(minimum, 1 + math.ceil(seconds * max(rates) / batch))
        for rate in rates:
            self.repeated(data, "qps-sweep", f"E07-rate-{rate:g}", offered_qps=rate,
                          measured_batches=count, tail_samples=count)

    def memory(self, data):
        interval = positive_int(self.args.sample_ms, "sample interval milliseconds", 50, 60000)
        minimum = self.args.memory_min_batches
        if minimum is None:
            minimum = 100 if self.args.profile == "quick" else 500
        minimum = positive_int(minimum, "memory minimum batches", 1, 1 << 20)
        self.repeated(data, "memory", "E08-E10-sampled", repetitions=1, sampler=True, sample_ms=interval,
                      measured_batches=max(minimum, self.settings["measured_batches"]))

    def scalability(self):
        group = "scalability"
        if not self.args.scale_datasets:
            self.job("dataset", dict(group=group, case="E11-E13-availability"), None,
                     skip="no explicit --scale-datasets supplied")
            return
        configured = [data for path in self.args.scale_datasets for data in datasets_from(path)]
        if len({data.name for data in configured}) != len(configured):
            raise ValueError("scalability dataset names must be unique")
        capacity = []
        for candidate in sorted(configured, key=lambda data: data.rows):
            data = self.validate_dataset(candidate, group)
            if data is None:
                continue
            expectation = {"fit": "", "auto": "fit-or-oom", "oom": "oom"}[data.vram]
            path, status = self.search(data, "vram", group, "E11-capacity", expected=expectation,
                                       measured_batches=1)
            if self.args.dry_run and data.vram == "oom":
                status = "expected_oom"
            capacity.append(dict(dataset=data.name, rows=data.rows, length=data.length,
                                 expected=data.vram, outcome=status, run_id=path.name))
            checks = {}
            modes = {mode: MODES[mode] for mode in MODES if mode != "vram" or status == "pass"}
            count = positive_int(self.args.scale_check_batches, "scale-check batches", 1, 1 << 20)
            reference = "vram" if "vram" in modes else "v0-pages"
            for mode in modes:
                checks[mode] = self.search(data, mode, group, "E12-sampled-exact", dump=True,
                                           verify="sampled", measured_batches=count)
                if mode != reference:
                    self.compare(group, "E12-vs-" + reference, mode, checks[reference], checks[mode])
            self.repeated(data, group, "E13-throughput", modes=modes)
        if self.invocation:
            fits = [item for item in capacity if item["outcome"] == "pass"]
            misses = [item for item in capacity if item["outcome"] == "expected_oom"]
            write_json(self.invocation / "capacity.json", dict(
                trials=capacity, largest_observed_fit=max(fits, key=lambda item: item["length"], default=None),
                smallest_observed_full_vector_oom=min(misses, key=lambda item: item["length"], default=None)))

    def run(self, groups):
        for group in groups:
            self.event("group", group)
            try:
                if group in ("correctness", "scalability"):
                    getattr(self, group)()
                    continue
                configured = datasets_from(self.args.dataset) if self.args.dataset else [default_dataset()]
                if len(configured) != 1:
                    raise ValueError("--dataset must contain exactly one configuration")
                data = self.validate_dataset(configured[0], group)
                if data is None:
                    continue
                if group == "benchmark":
                    self.repeated(data, group, "E01-E02-formal")
                else:
                    getattr(self, group.replace("-", "_"))(data)
            except (ValueError, OSError) as error:
                self.event("failed", f"{group}: {error}")
                self.failure(str(error))


def main():
    p = parser()
    args = p.parse_intermixed_args()
    if invalid := set(args.groups) - set(GROUPS):
        p.error(f"unknown experiment group: {', '.join(sorted(invalid))}")
    if args.entry != "all" and (args.groups or args.all):
        p.error("use `suite.py all GROUP...` to select multiple groups")
    if args.entry == "all" and (bool(args.groups) == args.all):
        p.error("select group names or use --all")
    groups = list(dict.fromkeys(args.groups or GROUPS)) if args.entry == "all" else [args.entry]
    for name in ("max_runtime", "run_timeout"):
        value = nonnegative_float(getattr(args, name), name)
        if value == 0:
            p.error(f"{name} must be positive")
    args.app = args.app.expanduser().resolve()
    deadline = Deadline(args.max_runtime)
    source = {}
    if args.dry_run:
        suite = Suite(args, deadline, None, None, source)
        suite.run(groups)
        return int(suite.failed)
    if platform.system() != "Linux":
        raise RuntimeError("real runs require Linux; use --dry-run on this host")
    for name in ("git", "nvidia-smi"):
        if shutil.which(name) is None:
            raise RuntimeError(f"missing dependency: {name}")
    if "correctness" in groups:
        import importlib.util
        for module in ("numpy", "faiss"):
            if importlib.util.find_spec(module) is None:
                raise RuntimeError(f"correctness fixture requires the Python module {module}")
    app, _ = regular_file(args.app)
    if not os.access(app, os.X_OK):
        raise RuntimeError(f"vsearch is not executable: {app}")
    root = output_root()
    deadline.install_signal_handlers()
    with box_lock():
        root.mkdir(exist_ok=True, parents=True)
        session = session_path(root, args.resume) if args.resume else Path(
            mkdtemp(prefix="vsearch-", dir=root))
        runs = session / "runs"
        if runs.is_symlink():
            raise ValueError("session runs directory is a symlink")
        runs.mkdir(exist_ok=True)
        invocation = Path(mkdtemp(prefix="invocation-", dir=session))
        repo = repo_snapshot()
        source = dict(git_commit=repo["commit"], git_status=repo["status"],
                      tracked_diff_id=identity(repo["diff"]), executable=file_metadata(app),
                      harness_id=identity({p.name: p.read_text(encoding="utf-8") for p in HERE.glob("*.py")
                                           if not p.name.startswith("test_")}))
        if source["git_status"]:
            print("Working tree has changes. The recorded commit alone will not reproduce this run.",
                  file=sys.stderr)
        write_json(invocation / "metadata.json", dict(
            timestamp_utc=timestamp(), groups=groups, profile=args.profile, arguments=sys.argv[1:],
            source=source, host=platform.uname()._asdict(), python=sys.version))
        (invocation / "git.diff").write_text(repo["diff"], encoding="utf-8")
        for name, argv in (("gpu", ["nvidia-smi", "-q"]), ("cpu", ["lscpu"]),
                           ("storage", ["df", "-T", str(root)]), ("libraries", ["ldd", str(app)])):
            directory = invocation / name
            directory.mkdir()
            metadata = run_command(directory, argv, clean_environment(), deadline, 10, session)
            write_json(directory / "status.json", metadata)
        suite = Suite(args, deadline, session, invocation, source)
        print(f"Experiment session: {session}", flush=True)
        try:
            suite.run(groups)
        except SuiteFailure as error:
            suite.failed = True
            suite.event("stopped", str(error))
        finally:
            destination = Path(mkdtemp(prefix="collected-", dir=invocation))
            results.collect(session, destination)
            print(f"Parsed results: {destination}", flush=True)
    if deadline.signal is not None:
        return 128 + deadline.signal
    if deadline.remaining <= 0:
        return 124
    return int(suite.failed)


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)
    try:
        raise SystemExit(main())
    except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"experiment: {error}", file=sys.stderr)
        raise SystemExit(1)
