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
        self.cache_config = {}  # what the binary reports at startup, not what was requested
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
        if line.startswith("vsearch: xcache cache_pages="):
            self.cache_config.update({k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", line)})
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

    def l2_metrics(self):
        """Final xcache counters, warm-up included; the binary prints them once, at the end.

        The arm asks the cache for whole pages, so each L2 hit is one 4 KiB copy from an L2 slot to L1, and each
        page put into L1 came either from L2 or from the SSD (cache.cuh claim). L1 hits count warps' lookups instead,
        in both the fetch and the re-rank kernel, so no L1 hit rate can be formed from them.
        Copies from L1 to L2 (admissions) and evictions have no counter.
        """
        l2, ssd = self.cache.get("l2_hits"), self.cache.get("ssd_reads")
        known = l2 is not None and ssd is not None
        queries = (self.config.get("warm", 0) + self.config.get("batches", 0)) * self.config["batch_size"]
        return dict(l2_misses_incl_warmup=ssd if known else None,
                    l1_fills_incl_warmup=l2 + ssd if known else None,
                    l2_fill_share=100 * l2 / (l2 + ssd) if known and l2 + ssd else None,
                    l2_to_gpu_bytes_incl_warmup=l2 * 4096 if known else None,
                    l2_to_gpu_per_query_incl_warmup=l2 * 4096 / queries if known and queries else None)

    def snapshot(self):
        cfg, rows = self.config, self.rows
        batch = cfg["batch_size"]
        queries = len(rows) * batch
        drive = sum(r["drive_bytes"] for r in rows)
        host = sum(r["host_bytes"] for r in rows)
        pages = sum(r["pages"] for r in rows)
        is_base = cfg["arm"] == "uring"
        # With an L2, pages also cross host RAM and PCIe outside the SSD path, and the TSV's host_bytes stays 0:
        # those columns are then unknown, not zero. L2 to GPU bytes are reported apart (l2_metrics).
        l2_on = cfg["arm"] == "xcache" and cfg.get("l2_pages", 0) > 0
        h2d = (drive if cfg["copy"] == "pages" else (host - drive) / 3) if is_base else None
        last = rows[-1] if rows else {}
        end = last.get("start_ms", 0) + last.get("total_ms", 0)
        recent = [r for r in reversed(rows) if r["start_ms"] + r["total_ms"] >= end - 1000]
        elapsed = end / 1000
        result = dict(completed_batches=len(rows), completed_queries=queries,
                      elapsed_seconds=elapsed, rolling_qps=len(recent)*batch/min(1, elapsed) if elapsed > 0 else None,
                      achieved_qps=queries/elapsed if elapsed > 0 else None,
                      drive_bytes=drive if rows else None, host_bytes=host if rows and not l2_on else None,
                      ssd_requests=pages if rows else None, unique_pages=pages if rows and cfg["arm"] != "xcache" else None,
                      host_staging_bytes=drive if rows and is_base else (0 if rows else None),
                      h2d_bytes=(h2d if is_base else 0) if rows and not l2_on else None,
                      direct_bytes=drive if rows and not is_base else None,
                      host_cache_bytes=0 if rows and cfg["arm"] == "xcache" and not l2_on else None,
                      drive_bytes_per_query=drive/queries if queries else None,
                      host_staging_per_query=drive/queries if queries and is_base else (0 if queries else None),
                      h2d_per_query=(h2d/queries if is_base else 0) if queries and not l2_on else None,
                      cache=dict(self.cache), cache_hit_rate=None, window=self.window,
                      latency_ms=last.get("latency_ms"), search_ms=last.get("search_ms"),
                      pages_ms=last.get("pages_ms"), read_ms=last.get("read_ms"), rerank_ms=last.get("rerank_ms"),
                      recall_id=sum(r["recall_id"] for r in rows)/len(rows)
                      if rows and all("recall_id" in r for r in rows) else None)
        if l2_on:
            result.update(self.l2_metrics())
            result["host_cache_bytes"] = result["l2_to_gpu_bytes_incl_warmup"]
        result["cache_config"] = dict(self.cache_config)
        result.update(self.summary)
        if l2_on and "host_bytes_per_query" in result:
            result["host_bytes_per_query"] = None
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
        if cfg["arm"] == "xcache" and cfg.get("l2_pages", 0) > 0:
            # A binary older than ba19055 ignores VSEARCH_L2_PAGES and would run without the tier.
            for key in ("cache_pages", "l2_pages"):
                if self.cache_config.get(key) != cfg[key]:
                    return f"xcache {key}: configured {cfg[key]}, binary reports {self.cache_config.get(key)} (old build?)"
            if "l2_hits" not in self.cache:
                return "missing xcache L2 hit counter"
        return ""
