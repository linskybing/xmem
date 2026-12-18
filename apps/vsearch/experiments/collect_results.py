"""Validate and collect the unchanged vsearch TSV and diagnostic formats."""

import argparse
import csv
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

BATCH = ("batch arrival_ms start_ms search_ms pages_ms read_ms rerank_ms total_ms "
         "latency_ms pages drive_bytes host_bytes recall_id recall_tie").split()
SUMMARY = ("arm placement batch_size candidates nprobe completed_batches completed_queries "
           "elapsed_seconds achieved_qps p50_ms p99_ms p999_ms").split()
SUMMARY += [f"{stage}_{quantile}_ms" for stage in ("search", "pages", "read", "rerank")
            for quantile in ("p50", "p99")]
SUMMARY += "pages_per_batch drive_bytes_per_query host_bytes_per_query recall_id recall_tie bad".split()
INTEGER = set("batch pages drive_bytes host_bytes batch_size candidates nprobe completed_batches "
              "completed_queries bad".split())
CONFIG = ("group case dataset dataset_rows dimension packed_path index_path queries_path truth_path "
          "first length mode pipeline_depth copy_mode batch_size nprobe candidates warm_batches "
          "measured_batches offered_qps queue_depth rings chunk_pages fixed_requested iopoll sqpoll "
          "tolerance repetition verify sample_ms tail_samples order").split()
VERIFY = ("mode status reason attempted valid compared failed_reference_reads "
          "short_reference_reads byte_mismatches invalid_offsets").split()
RUN = ["run_id", "kind", "source_identity", "dataset_identity", "configuration_id", *CONFIG, "status", "exit_code", "failure_class",
       "reason", "wall_seconds", "window_start_epoch", "launch_to_window_seconds",
       "fixed_effective", "delayed_batches_gt_0_001ms", "max_start_delay_ms",
       "path", "started_utc", "finished_utc", "gpu_baseline_mib",
       "gpu_device_peak_observed_mib", "gpu_process_peak_observed_mib",
       "gpu_device_search_peak_observed_mib", "gpu_process_search_peak_observed_mib",
       "host_rss_peak_observed_kib", "host_vmhwm_max_observed_kib",
       "requested_bytes", "vram_available_bytes", "vram_total_bytes"]
RUN += [field for field in SUMMARY if field not in RUN]
COMPARISON = ["left_run_id", "right_run_id", "compared_batches", "compared_queries",
              "mismatch_counts", "first_mismatch", "max_finite_distance_error"]
OOM = re.compile(r"out of (?:GPU )?memory|cudaErrorMemoryAllocation|CUBLAS_STATUS_ALLOC_FAILED|std::bad_alloc",
                 re.IGNORECASE)
CUDA_OOM = re.compile(r"out of memory|cudaErrorMemoryAllocation", re.IGNORECASE)


def classify_failure(stderr, exit_code):
    if exit_code is None:
        return "launch_error"
    if exit_code < 0:
        return "signal"
    for line in stderr.splitlines():
        if not line.startswith("vsearch: "):
            continue
        if line.startswith("vsearch: vram_reader::all_ full-vector database allocation"):
            if CUDA_OOM.search(line):
                return "full_vector_vram_oom"
            return "full_vector_allocation_error"
        if line.startswith("vsearch: FAISS GPU index cloning"):
            return "faiss_gpu_index_oom" if OOM.search(line) else "faiss_gpu_index_error"
        if line.startswith("vsearch: CPU FAISS index loading"):
            return "faiss_cpu_index_oom" if OOM.search(line) else "faiss_cpu_index_error"
        if line.startswith("vsearch: FAISS search"):
            return "faiss_search_oom" if OOM.search(line) else "faiss_search_error"
        if line.startswith("vsearch: verify "):
            if " status=pass " not in line:
                return "verification_error"
            continue
        if re.search(r"FIRST and LEN|must be|not a regular file|size does not match|requires |"
                     r"range|invalid|FAISS index must|queries of the|BATCH x R|short read of", line):
            return "invalid_input"
    return "application_error"


def parse_values(names, values):
    if len(names) != len(values):
        raise ValueError(f"expected {len(names)} fields, got {len(values)}")
    row = {}
    for name, value in zip(names, values):
        if name in ("arm", "placement"):
            row[name] = value
        elif name in INTEGER:
            row[name] = int(value)
        else:
            number = float(value)
            if math.isfinite(number):
                row[name] = number
    return row


def parse_stdout(path):
    batches, summary = [], {}
    header_seen = False
    with path.open(encoding="ascii") as stream:
        for line in stream:
            if not line.endswith("\n"):
                raise ValueError("truncated stdout line")
            values = line.rstrip("\n").split("\t")
            if values == BATCH and not header_seen:
                header_seen = True
            elif header_seen and not summary:
                if values[0] == "summary":
                    summary = parse_values(SUMMARY, values[1:])
                else:
                    batches.append(parse_values(BATCH, values))
            else:
                raise ValueError(f"unexpected vsearch stdout: {line[:120].rstrip()}")
    return batches, summary


def parse_diagnostics(stderr):
    markers, diagnostics = {}, []
    for line in stderr.splitlines():
        if line.startswith("window_start_epoch "):
            if match := re.fullmatch(r"window_start_epoch (\d+\.\d+)", line):
                markers["window_start_epoch"] = float(match[1])
        elif line.startswith("vsearch: pipeline_depth="):
            if match := re.fullmatch(r"vsearch: pipeline_depth=(\d+)", line):
                markers["reported_pipeline_depth"] = int(match[1])
        elif line.startswith("vsearch: verify "):
            diagnostics.append(dict(re.findall(r"(\w+)=([^\s]+)", line)))
        if match := re.search(r"\bfixed_effective=(\w+)", line):
            markers["fixed_effective"] = match[1]
        if line.startswith("vsearch: vram_reader::all_ full-vector database allocation"):
            for field, value in re.findall(r"\b(requested_bytes|vram_available_bytes|vram_total_bytes)=(\d+)", line):
                markers[field] = int(value)
    return markers, diagnostics


def validate_search(record, batches, summary, markers, diagnostics):
    cfg = record["config"]
    expected = dict(arm="vram" if cfg["mode"] == "vram" else "uring",
                    placement="packed" if cfg["mode"] == "vram" else cfg["copy_mode"],
                    batch_size=cfg["batch_size"], candidates=cfg["candidates"],
                    nprobe=cfg["nprobe"], completed_batches=cfg["measured_batches"],
                    completed_queries=cfg["measured_batches"] * cfg["batch_size"])
    for field, value in expected.items():
        if summary.get(field) != value:
            raise ValueError(f"expected {field}={value}, got {summary.get(field)}")
    if summary["bad"] != 0:
        raise ValueError(f"summary verification reported bad={summary['bad']}")
    if not all(field in summary for field in ("elapsed_seconds", "achieved_qps", "p50_ms", "p99_ms",
                                              "p999_ms", "recall_id", "recall_tie")):
        raise ValueError("missing or nonfinite scored performance metrics")
    if "window_start_epoch" not in markers:
        raise ValueError("missing measurement window marker")
    if markers.get("reported_pipeline_depth", 1) != cfg["pipeline_depth"]:
        raise ValueError("unexpected pipeline depth marker")
    if len(batches) != cfg["measured_batches"]:
        raise ValueError("wrong number of measured batch rows")
    for i, row in enumerate(batches):
        if row["batch"] != i:
            raise ValueError(f"expected measured batch ID {i}, got {row['batch']}")
        arrival, start = row["arrival_ms"], row["start_ms"]
        if arrival < -0.001 or start + 0.001 < arrival:
            raise ValueError(f"invalid measured arrival/start at batch {i}")
        if cfg["offered_qps"]:
            expected_arrival = i * cfg["batch_size"] * 1000 / cfg["offered_qps"]
            if abs(arrival - expected_arrival) > 0.001:
                raise ValueError(f"wrong open-loop arrival at batch {i}")
    if cfg["verify"] and (
        len(diagnostics) != 1 or diagnostics[0].get("mode") != cfg["verify"]
        or diagnostics[0].get("status") != "pass" or int(diagnostics[0].get("compared", 0)) <= 0
    ):
        raise ValueError("missing successful explicit byte verification")
    if not cfg["verify"] and diagnostics:
        raise ValueError("unexpected explicit verifier diagnostics")


def comparison_metrics(stdout):
    fields = {}
    for line in stdout.splitlines():
        if match := re.fullmatch(r"Compared batches: (\d+), queries: (\d+)", line):
            fields.update(compared_batches=int(match[1]), compared_queries=int(match[2]))
        for prefix, key in (("Mismatch counts: ", "mismatch_counts"),
                            ("First mismatch: ", "first_mismatch"),
                            ("Maximum finite distance error: ", "max_finite_distance_error")):
            if line.startswith(prefix):
                fields[key] = line[len(prefix):]
    return fields


def memory_metrics(path, window):
    if not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8") as stream:
        samples = list(csv.DictReader(stream))
    result = {}

    def maximum(name, key, rows):
        values = [int(row[key]) for row in rows if row[key]]
        if values:
            result[name] = max(values)

    baseline = [row for row in samples if row["phase"] == "baseline"]
    active = [row for row in samples if row["phase"] == "process"]
    maximum("gpu_baseline_mib", "device_mib", baseline)
    maximum("gpu_device_peak_observed_mib", "device_mib", active)
    maximum("gpu_process_peak_observed_mib", "process_mib", active)
    maximum("host_rss_peak_observed_kib", "rss_kib", active)
    maximum("host_vmhwm_max_observed_kib", "hwm_kib", active)
    if window:
        start, end = window
        search = [row for row in active if start <= float(row["epoch"]) <= end]
        maximum("gpu_device_search_peak_observed_mib", "device_mib", search)
        maximum("gpu_process_search_peak_observed_mib", "process_mib", search)
    return result


def write_csv(directory, name, fields, rows):
    with (directory / name).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def collect(root, destination):
    with (destination / "batch_metrics.csv").open("x", newline="", encoding="utf-8") as stream:
        fields = ["run_id", *CONFIG, *BATCH]
        batch_writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        batch_writer.writeheader()
        runs, correctness = collect_runs(root, batch_writer)
    summary_rows, speedups = aggregate(runs)
    write_csv(destination, "runs.csv", RUN, runs)
    write_csv(destination, "summary.csv", SUMMARY_FIELDS, summary_rows)
    write_csv(destination, "correctness.csv", ["run_id", *CONFIG, "check", "status", "exit_code",
                                              "reason", *COMPARISON, *[f"verify_{k}" for k in VERIFY]],
              correctness)
    write_csv(destination, "speedup.csv", SPEEDUP_FIELDS, speedups)
    write_csv(destination, "failed_runs.csv", RUN, [r for r in runs if r["status"] not in (
        "pass", "expected_oom", "expected_rejection", "skipped")])


def collect_runs(root, batch_writer):
    runs, correctness = [], []
    for directory in sorted((root / "runs").iterdir()):
        manifest = directory / "run.json"
        if not manifest.is_file():
            continue
        record = json.loads(manifest.read_text(encoding="utf-8"))
        row = {**record, **record["config"], "path": str(directory)}
        # An immutable attempt without a final state remains visible after a crash.
        if row["status"] == "running":
            row.update(status="incomplete", failure_class="interrupted",
                       reason="attempt has no final state")
        stderr_path = directory / "stderr.txt"
        stderr = stderr_path.read_text(encoding="utf-8", errors="replace") if stderr_path.is_file() else ""
        markers, diagnostics = parse_diagnostics(stderr)
        row.update(markers)
        stdout = directory / "stdout.txt"
        if record["kind"] == "search" and stdout.is_file():
            try:
                batches, summary = parse_stdout(stdout)
            except (ValueError, OSError, UnicodeError):
                batches, summary = [], {}
            if summary:
                # Keep the planned dimensions in the main row even if stdout disagrees.
                row.update({k: v for k, v in summary.items() if k not in CONFIG})
            batch_writer.writerows({**row, **batch} for batch in batches)
            delays = [max(0, b["start_ms"] - b["arrival_ms"]) for b in batches
                      if "start_ms" in b and "arrival_ms" in b]
            if delays:
                row.update(delayed_batches_gt_0_001ms=sum(x > 0.001000001 for x in delays),
                           max_start_delay_ms=max(delays))
            window = None
            if "window_start_epoch" in row:
                start = row["window_start_epoch"]
                if "launch_epoch" in row:
                    row["launch_to_window_seconds"] = start - row["launch_epoch"]
                if "elapsed_seconds" in summary:
                    # Summary elapsed is rounded to milliseconds by vsearch.
                    window = (start, start + summary["elapsed_seconds"])
            row.update(memory_metrics(directory / "memory.csv", window))
            for detail in diagnostics or ([{}] if row.get("verify") else []):
                correctness.append({**row, "check": "byte_verification",
                                    **{f"verify_{key}": value for key, value in detail.items()}})
        elif record["kind"] == "compare":
            detail = comparison_metrics(stdout.read_text(encoding="utf-8")) if stdout.is_file() else {}
            correctness.append({**row, "check": "exact_comparison", **detail})
        elif record["kind"] == "search" and row.get("verify"):
            correctness.append({**row, "check": "byte_verification"})
        runs.append(row)

    return runs, correctness


GROUP_FIELDS = [key for key in CONFIG if key not in ("repetition", "order")]
METRICS = [field for field in SUMMARY if field not in (
    "arm", "placement", "batch_size", "candidates", "nprobe", "bad")]
SUMMARY_FIELDS = ["source_identity", "dataset_identity", *GROUP_FIELDS, "successful_runs", "metric",
                  "median", "stdev", "min", "max"]
SPEEDUP_FIELDS = ["source_identity", "dataset_identity", *GROUP_FIELDS, "baseline", "baseline_runs", "mode_runs",
                  "baseline_median_qps", "mode_median_qps", "speedup"]


def aggregate(runs):
    groups = defaultdict(list)
    fields = ["source_identity", "dataset_identity", *GROUP_FIELDS]
    for row in runs:
        if (row["status"] == "pass" and row["kind"] == "search"
                and "achieved_qps" in row and row["group"] != "correctness"):
            groups[tuple(row.get(key) for key in fields)].append(row)
    summary, speedups = [], []
    qps_groups = defaultdict(dict)
    comparison_fields = [key for key in fields if key not in ("mode", "copy_mode", "pipeline_depth")]
    for key, rows in groups.items():
        labels = dict(zip(fields, key))
        for metric in METRICS:
            values = [r[metric] for r in rows if metric in r]
            if values:
                summary.append({**labels, "successful_runs": len(values), "metric": metric,
                                "median": statistics.median(values),
                                "stdev": statistics.stdev(values) if len(values) > 1 else None,
                                "min": min(values), "max": max(values)})
        qps_groups[tuple(labels[k] for k in comparison_fields)][labels["mode"]] = (labels, rows)
    for modes in qps_groups.values():
        for mode, (labels, rows) in modes.items():
            counterpart = mode.replace("v1-", "v0-", 1) if mode.startswith("v1-") else None
            for baseline in ("vram", counterpart):
                if baseline not in modes or mode == baseline:
                    continue
                base = modes[baseline][1]
                base_qps = statistics.median(row["achieved_qps"] for row in base)
                mode_qps = statistics.median(row["achieved_qps"] for row in rows)
                if base_qps > 0:
                    speedups.append({**labels, "baseline": baseline, "baseline_runs": len(base),
                                     "mode_runs": len(rows), "baseline_median_qps": base_qps,
                                     "mode_median_qps": mode_qps, "speedup": mode_qps / base_qps})
    return summary, speedups


def main():
    from records import output_root, session_path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", help="existing session name under the experiment output root")
    args = parser.parse_args()
    root = session_path(output_root(), args.session)
    from tempfile import mkdtemp
    destination = Path(mkdtemp(prefix="collected-", dir=root))
    collect(root, destination)
    print(destination)


if __name__ == "__main__":
    main()
