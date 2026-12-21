"""Incremental VSearch TSV and logical data-movement accounting."""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from collect_results import BATCH, SUMMARY, parse_values


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


class Metrics:
    def __init__(self, config):
        self.config = config
        self.header = False
        self.rows = []
        self.summary = {}
        self.cache = {}
        self.window = None
        self.offsets = {}
        self.error = None

    def line(self, line):
        fields = line.rstrip("\r\n").split("\t")
        if fields == BATCH and not self.header:
            self.header = True
        elif self.header and not self.summary:
            if fields[0] == "summary":
                self.summary = parse_values(SUMMARY, fields[1:])
            else:
                row = parse_values(BATCH, fields)
                if row["batch"] != len(self.rows):
                    raise ValueError("unexpected batch sequence")
                self.rows.append(row)
        else:
            raise ValueError("unexpected stdout line")

    def diagnostic(self, line):
        if line.startswith("window_start_epoch "):
            self.window = float(line.split()[1])
        if line.startswith("vsearch: xcache l1_hits="):
            self.cache.update({k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", line)})

    def poll(self, directory):
        for name, handler in (("stdout.txt", self.line), ("stderr.txt", self.diagnostic)):
            path = directory / name
            if not path.exists():
                continue
            with path.open("rb") as stream:
                stream.seek(self.offsets.get(name, 0))
                for raw in stream:
                    if not raw.endswith(b"\n"):
                        break
                    self.offsets[name] = self.offsets.get(name, 0) + len(raw)
                    try:
                        handler(raw.decode("utf-8", errors="replace"))
                    except (ValueError, KeyError, IndexError) as error:
                        self.error = str(error)

    def snapshot(self):
        cfg, rows = self.config, self.rows
        batch = cfg["batch_size"]
        queries = len(rows) * batch
        drive = sum(r["drive_bytes"] for r in rows)
        host = sum(r["host_bytes"] for r in rows)
        pages = sum(r["pages"] for r in rows)
        is_base = cfg["arm"] == "uring"
        h2d = (drive if cfg["copy"] == "pages" else (host - drive) / 3) if is_base else None
        last = rows[-1] if rows else {}
        end = last.get("start_ms", 0) + last.get("total_ms", 0)
        recent = [r for r in reversed(rows) if r["start_ms"] + r["total_ms"] >= end - 1000]
        elapsed = end / 1000
        result = dict(completed_batches=len(rows), completed_queries=queries,
                      elapsed_seconds=elapsed, rolling_qps=len(recent)*batch/min(1, elapsed) if elapsed > 0 else None,
                      achieved_qps=queries/elapsed if elapsed > 0 else None,
                      drive_bytes=drive if rows else None, host_bytes=host if rows else None,
                      ssd_requests=pages if rows else None, unique_pages=pages if rows and cfg["arm"] != "xcache" else None,
                      host_staging_bytes=drive if rows and is_base else (0 if rows else None),
                      h2d_bytes=(h2d if is_base else 0) if rows else None,
                      direct_bytes=drive if rows and not is_base else None,
                      host_cache_bytes=0 if rows and cfg["arm"] == "xcache" else None,
                      drive_bytes_per_query=drive/queries if queries else None,
                      host_staging_per_query=drive/queries if queries and is_base else (0 if queries else None),
                      h2d_per_query=(h2d/queries if is_base else 0) if queries else None,
                      cache=dict(self.cache), cache_hit_rate=None, window=self.window,
                      latency_ms=last.get("latency_ms"), search_ms=last.get("search_ms"),
                      pages_ms=last.get("pages_ms"), read_ms=last.get("read_ms"), rerank_ms=last.get("rerank_ms"),
                      recall_id=sum(r["recall_id"] for r in rows)/len(rows)
                      if rows and all("recall_id" in r for r in rows) else None)
        result.update(self.summary)
        return result

    def validate(self, exit_code, reason):
        if exit_code != 0 or reason:
            return reason or f"exit status {exit_code}"
        if self.error:
            return self.error
        cfg = self.config
        expected = dict(arm=cfg["arm"], batch_size=cfg["batch_size"], candidates=cfg["candidates"],
                        nprobe=cfg["nprobe"], completed_batches=cfg["batches"],
                        completed_queries=cfg["batches"] * cfg["batch_size"], bad=0)
        if cfg["arm"] == "uring":
            expected["placement"] = cfg["copy"]
        for key, value in expected.items():
            if self.summary.get(key) != value:
                return f"summary {key}: expected {value}, observed {self.summary.get(key)}"
        if len(self.rows) != cfg["batches"] or self.window is None:
            return "incomplete measured batch stream"
        if any(key not in row for row in self.rows for key in BATCH):
            return "missing or nonfinite measured batch field"
        if not all(key in self.summary for key in ("achieved_qps", "p50_ms", "p99_ms", "recall_id", "recall_tie")):
            return "missing summary metric"
        if self.summary.get("elapsed_seconds", 0) <= 0 or self.summary["achieved_qps"] <= 0:
            return "invalid final measurement duration or QPS"
        if cfg["arm"] == "xcache" and self.cache.get("ssd_writes") != 0:
            return "missing or nonzero xcache SSD write counter"
        return ""
