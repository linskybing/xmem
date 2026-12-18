"""Dataset validation and workload definitions for conventional search only."""

from dataclasses import asdict, dataclass, replace
import json
import math
import os
from pathlib import Path
import random

from records import PAGE, binary_header, file_metadata, nonnegative_float, positive_int

MODES = {
    "vram": ("vram", 1, "pages"),
    "v0-pages": ("uring", 1, "pages"),
    "v0-records": ("uring", 1, "records"),
    "v1-pages": ("uring", 2, "pages"),
    "v1-records": ("uring", 2, "records"),
}
GROUPS = ("correctness", "benchmark", "batch-sweep", "io-sweep", "qps-sweep", "memory", "scalability")

# name: application environment, minimum, maximum, formal default, quick default
NUMBERS = {
    "batch_size": ("VSEARCH_BATCH", 1, 1 << 18, 100, 100),
    "candidates": ("VSEARCH_R", 10, 1024, 60, 60),
    "nprobe": ("VSEARCH_NPROBE", 1, 2048, 128, 128),
    "warm_batches": ("VSEARCH_WARM", 0, 1 << 20, 5, 2),
    "measured_batches": ("VSEARCH_BATCHES", 1, 1 << 20, 100, 10),
    "queue_depth": ("VSEARCH_DEPTH", 1, 1 << 16, 256, 256),
    "rings": ("VSEARCH_RINGS", 1, 256, 1, 1),
    "chunk_pages": ("VSEARCH_CHUNK", 1, 1 << 20, 1024, 1024),
    "fixed_requested": ("VSEARCH_FIXED", 0, 1, 0, 0),
    "iopoll": ("VSEARCH_IOPOLL", 0, 1, 0, 0),
    "sqpoll": ("VSEARCH_SQPOLL", 0, 1, 0, 0),
}


class MissingDataset(ValueError):
    pass


@dataclass(frozen=True)
class Dataset:
    name: str
    rows: int
    dimension: int
    packed: Path
    index: Path
    queries: Path
    truth: Path
    first: int
    length: int
    query_count: int | None = None
    vram: str = "auto"

    def files(self):
        return {name: getattr(self, name) for name in ("packed", "index", "queries", "truth")}

    def validate(self):
        metadata, missing = {}, []
        for name, path in self.files().items():
            try:
                metadata[name] = file_metadata(path)
            except FileNotFoundError:
                missing.append(str(path))
        if missing:
            raise MissingDataset("missing dataset files: " + ", ".join(missing))
        if self.first + self.length > metadata["packed"]["bytes"]:
            raise ValueError(f"{self.name}: packed logical range exceeds regular file size")
        count, dim = binary_header(self.queries, 4)
        truth_count, k = binary_header(self.truth, 8)
        if count != truth_count or dim != self.dimension or k < 10:
            raise ValueError(f"{self.name}: query/truth headers disagree with workload")
        if self.query_count is not None and self.query_count != count:
            raise ValueError(f"{self.name}: query count disagrees with declared count")
        return replace(self, query_count=count, **{key: Path(info["path"]) for key, info in metadata.items()})

    def metadata(self):
        return {**asdict(self), **{name: file_metadata(path) for name, path in self.files().items()}}

    def labels(self):
        return dict(dataset=self.name, dataset_rows=self.rows, dimension=self.dimension,
                    packed_path=str(self.packed), index_path=str(self.index),
                    queries_path=str(self.queries), truth_path=str(self.truth),
                    first=self.first, length=self.length)


def load_dataset(data, base):
    if not isinstance(data, dict):
        raise ValueError("each dataset configuration must be a JSON object")
    required = {"name", "rows", "dimension", "packed", "index", "queries", "truth", "first", "length"}
    if extra := data.keys() - required - {"query_count", "vram"}:
        raise ValueError(f"unknown dataset fields: {', '.join(sorted(extra))}")
    if missing := required - data.keys():
        raise ValueError(f"missing dataset fields: {', '.join(sorted(missing))}")
    name = data["name"]
    if not isinstance(name, str) or not name.strip():
        raise ValueError("dataset name must be nonempty")
    dim = positive_int(data["dimension"], "dimension", 1, PAGE // 4)
    rows = positive_int(data["rows"], "rows", 1, (1 << 63) - 1)
    first = positive_int(data["first"], "first", 0, (1 << 63) - 1)
    length = positive_int(data["length"], "length", PAGE, (1 << 63) - 1)
    per_page = PAGE // (dim * 4)
    required_length = (rows + per_page - 1) // per_page * PAGE
    if first % PAGE or length % PAGE or first + length >= 1 << 63 or length < required_length:
        raise ValueError(f"{name}: invalid packed byte range for {rows} rows of dimension {dim}")
    paths = {}
    for field in ("packed", "index", "queries", "truth"):
        value = data[field]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name}: {field} must be a nonempty regular-file path")
        paths[field] = (base / Path(os.path.expandvars(value)).expanduser()).absolute()
    query_count = data.get("query_count")
    if query_count is not None:
        query_count = positive_int(query_count, "query_count", 1, (1 << 32) - 1)
    vram = data.get("vram", "auto")
    if vram not in ("auto", "fit", "oom"):
        raise ValueError("vram expectation must be auto, fit, or oom")
    return Dataset(name, rows, dim, **paths, first=first, length=length, query_count=query_count, vram=vram)


def datasets_from(path):
    source = Path(path).expanduser().resolve()
    data = json.loads(source.read_text(encoding="utf-8"))
    entries = data if isinstance(data, list) else [data]
    if not entries:
        raise ValueError(f"dataset configuration is empty: {source}")
    return [load_dataset(entry, source.parent) for entry in entries]


def default_dataset():
    root = Path.home() / "deps" / "data"
    return Dataset("DEEP10M", 10_000_000, 96, root / "deep10M.packed",
                   root / "deep10M.ivf65536_pq32.faissindex",
                   root / "query.public.10K.fbin", root / "gt10M-top100.bin",
                   0, 4_096_000_000, 10_000, "fit")


def fixture(directory):
    return Dataset("fixture-256", 256, 16, directory / "packed-256.bin",
                   directory / "index-256.faiss", directory / "queries.fbin",
                   directory / "truth-256.bin", 0, 16_384, 4)


def settings(args):
    quick = args.profile == "quick"
    result = {}
    for key, (env, low, high, full, small) in NUMBERS.items():
        value = getattr(args, key)
        if value is None:
            value = os.getenv(env, str(small if quick else full))
        result[key] = positive_int(value, env, low, high)
    result["offered_qps"] = nonnegative_float(
        args.offered_qps if args.offered_qps is not None else os.getenv("VSEARCH_QPS", "0"), "VSEARCH_QPS")
    result["tolerance"] = nonnegative_float(
        args.tolerance if args.tolerance is not None else os.getenv("VSEARCH_TOL", "1e-5"), "VSEARCH_TOL")
    return result


def search_config(dataset, mode, group, case, settings, **overrides):
    _, depth, copy = MODES[mode]
    config = dict(**dataset.labels(), mode=mode, pipeline_depth=depth, copy_mode=copy,
                  group=group, case=case, verify="", **settings)
    config.update(overrides)
    if config["batch_size"] * config["candidates"] > (1 << 18):
        raise ValueError("VSEARCH_BATCH x VSEARCH_R x 4 KiB must fit 1 GiB")
    if dataset.query_count is not None and dataset.query_count % config["batch_size"]:
        raise ValueError(f"{dataset.name}: batch size {config['batch_size']} must divide "
                         f"{dataset.query_count} queries")
    if not 1 <= config["measured_batches"] <= 1 << 20:
        raise ValueError("effective VSEARCH_BATCHES must be in 1..1048576")
    qps = config["offered_qps"]
    if qps and not math.isfinite(1000.0 * config["batch_size"] * config["measured_batches"] / qps):
        raise ValueError("open-loop schedule is too long")
    return config


def search_environment(config, dump=None, special=None):
    effective = {env: str(config[key]) for key, (env, *_) in NUMBERS.items()}
    effective.update(VSEARCH_FILE=config["packed_path"], VSEARCH_INDEX=config["index_path"],
                     VSEARCH_QUERIES=config["queries_path"], VSEARCH_GT=config["truth_path"],
                     VSEARCH_PIPELINE=str(config["pipeline_depth"]), VSEARCH_COPY=config["copy_mode"],
                     VSEARCH_QPS=str(config["offered_qps"]), VSEARCH_TOL=str(config["tolerance"]),
                     VSEARCH_VERIFY=config["verify"], VSEARCH_RESULT_DUMP=str(dump or ""),
                     VSEARCH_SYNTH="0", XMEM_LAT_DUMP="")
    if special == "default-depth":
        del effective["VSEARCH_PIPELINE"]
    elif special == "invalid-depth":
        effective["VSEARCH_PIPELINE"] = "3"
    elif special == "v1-vram":
        effective["VSEARCH_PIPELINE"] = "2"
    elif special == "v1-synth":
        effective["VSEARCH_SYNTH"] = "1"
    return effective


def run_order(modes, seed, repetition):
    order = list(modes)
    random.Random(seed).shuffle(order)
    offset = (repetition - 1) % len(order)
    order = order[offset:] + order[:offset]
    return order if (repetition - 1) // len(order) % 2 == 0 else list(reversed(order))
