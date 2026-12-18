"""Prepare or validate page-packed vsearch datasets using bounded input chunks."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import struct
import sys
import time

PAGE = 4096
UINT32 = 2**32 - 1
HEADER = struct.Struct("<II")
FORMATS = ("raw", "fbin", "generated")
DISTRIBUTIONS = ("uniform", "gaussian", "clustered")


def bounded(value, upper, name):
    if type(value) is not int or not 1 <= value <= upper:
        raise ValueError(f"{name} must be in [1, {upper}]")
    return value


def read_exact(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("truncated input")
    return data


def finite(raw):
    if any(not math.isfinite(value) for (value,) in struct.iter_unpack("<f", raw)):
        raise ValueError("nonfinite vector value")


class Source:
    def __init__(self, kind, dim, path=None, count=None, seed=1, distribution="uniform"):
        self.dim = bounded(dim, PAGE // 4, "dimension")
        self.record = dim * 4
        self.kind = kind
        self.path = Path(path).resolve() if path is not None else None
        self.seed, self.distribution = seed, distribution
        self.offset = HEADER.size if kind == "fbin" else 0
        if kind == "generated":
            if path is not None or distribution not in DISTRIBUTIONS:
                raise ValueError("invalid generated input configuration")
            self.count = bounded(count, UINT32, "generated row count")
        else:
            if kind not in FORMATS or self.path is None or count is not None:
                raise ValueError("external input requires an FP32 file and format")
            with self.path.open("rb") as stream:
                if kind == "fbin":
                    declared, declared_dim = HEADER.unpack(read_exact(stream, HEADER.size))
                    if declared_dim != dim:
                        raise ValueError("fbin dimension disagrees with configuration")
                size = self.path.stat().st_size - self.offset
                self.count, remainder = divmod(size, self.record)
                if remainder or (kind == "fbin" and declared != self.count):
                    raise ValueError("input length disagrees with its rows or header")
                bounded(self.count, UINT32, "source row count")

    def provenance(self):
        config = {"kind": self.kind, "rows": self.count}
        if self.path is None:
            config.update(seed=self.seed, distribution=self.distribution, generator="python-random-v1")
        else:
            config.update(path=str(self.path))
        return config

    def chunks(self, count, chunk):
        bounded(count, self.count, "selected row count")
        bounded(chunk, UINT32, "chunk size")
        if self.path is not None:
            with self.path.open("rb") as stream:
                stream.seek(self.offset)
                for start in range(0, count, chunk):
                    raw = read_exact(stream, min(chunk, count - start) * self.record)
                    finite(raw)
                    yield raw
        else:
            rng = random.Random(self.seed)
            # Fixed centers let independently seeded queries sample the same mixture.
            centers_rng = random.Random(0)
            centers = [[centers_rng.uniform(-4, 4) for _ in range(self.dim)] for _ in range(8)]
            row = struct.Struct(f"<{self.dim}f")
            for start in range(0, count, chunk):
                data = bytearray()
                for _ in range(min(chunk, count - start)):
                    if self.distribution == "uniform":
                        values = [rng.uniform(-1, 1) for _ in range(self.dim)]
                    elif self.distribution == "gaussian":
                        values = [rng.gauss(0, 1) for _ in range(self.dim)]
                    else:
                        values = [x + rng.gauss(0, .25) for x in centers[rng.randrange(len(centers))]]
                    data.extend(row.pack(*values))
                yield data


class Packed:
    def __init__(self, dim):
        self.record = bounded(dim, PAGE // 4, "dimension") * 4
        self.per_page = PAGE // self.record

    def size(self, count):
        return (count + self.per_page - 1) // self.per_page * PAGE

    def write(self, path, source, count, chunk):
        page = bytearray()
        used = self.per_page * self.record
        with path.open("xb") as stream:
            for raw in source.chunks(count, chunk):
                start = 0
                while start < len(raw):
                    take = min(used - len(page), len(raw) - start)
                    page.extend(raw[start:start + take])
                    start += take
                    if len(page) == used:
                        stream.write(page + bytes(PAGE - used))
                        page.clear()
            if page:
                stream.write(page + bytes(PAGE - len(page)))
        if path.stat().st_size != self.size(count):
            raise ValueError("unexpected packed file size")

    def validate(self, path, count, source=None, chunk=1):
        if path.stat().st_size != self.size(count):
            raise ValueError("packed file size disagrees with layout")
        expected = iter(source.chunks(count, chunk)) if source is not None else None
        pending = b""
        cursor = 0
        with path.open("rb") as stream:
            for start in range(0, count, self.per_page):
                page = read_exact(stream, PAGE)
                used = min(count - start, self.per_page) * self.record
                if any(page[used:]):
                    raise ValueError(f"nonzero padding in packed page {start // self.per_page}")
                if expected is None:
                    finite(page[:used])
                    continue
                for offset in range(0, used, self.record):
                    if cursor == len(pending):
                        pending = next(expected)
                        cursor = 0
                    if page[offset:offset + self.record] != pending[cursor:cursor + self.record]:
                        raise ValueError(f"packed bytes disagree with source at row {start + offset // self.record}")
                    cursor += self.record


class PackedSource:
    """Read the validated packed snapshot for both index and truth construction."""

    def __init__(self, path, dim, count):
        self.path, self.dim, self.count = path, dim, count
        self.layout = Packed(dim)

    def chunks(self, count, chunk):
        bounded(count, self.count, "selected row count")
        bounded(chunk, UINT32, "chunk size")
        record, per_page = self.layout.record, self.layout.per_page
        with self.path.open("rb") as stream:
            for start in range(0, count, chunk):
                remaining = min(count - start, chunk)
                row = start
                data = bytearray()
                while remaining:
                    page, slot = divmod(row, per_page)
                    take = min(remaining, per_page - slot)
                    stream.seek(page * PAGE + slot * record)
                    data.extend(read_exact(stream, take * record))
                    remaining -= take
                    row += take
                yield data


def write_queries(path, source, chunk):
    with path.open("xb") as stream:
        stream.write(HEADER.pack(source.count, source.dim))
        for raw in source.chunks(source.count, chunk):
            stream.write(raw)


def numpy_module():
    try:
        import numpy
    except ImportError as error:
        raise ValueError("this operation requires installed NumPy") from error
    return numpy


def faiss_module(required):
    try:
        import faiss
    except ImportError as error:
        if not required:
            return None
        raise ValueError("index construction requires installed FAISS Python bindings") from error
    return faiss


def matrix(raw, dim, np):
    return np.frombuffer(raw, dtype="<f4").reshape(-1, dim)


def top_k(distances, ids, k, np):
    if len(ids) > k:
        cutoff = np.partition(distances, k - 1)[k - 1]
        below = np.flatnonzero(distances < cutoff)
        tied = np.flatnonzero(distances == cutoff)
        need = k - len(below)
        if len(tied) > need:
            tied = tied[np.argpartition(ids[tied], need - 1)[:need]]
        selected = np.concatenate((below, tied))
        distances, ids = distances[selected], ids[selected]
    order = np.lexsort((ids, distances))
    return distances[order], ids[order]


def exact_tiles(base, queries, count, k, base_tile, query_tile):
    bounded(k, count, "truth top-k")
    bounded(count, base.count, "truth base rows")
    if base.dim != queries.dim:
        raise ValueError("query and base dimensions disagree")
    np = numpy_module()
    for query_raw in queries.chunks(queries.count, query_tile):
        q = matrix(query_raw, base.dim, np).astype(np.float64)
        best = [(np.empty(0, dtype=np.float64), np.empty(0, dtype=np.uint32)) for _ in q]
        start = 0
        for base_raw in base.chunks(count, base_tile):
            tile = matrix(base_raw, base.dim, np).astype(np.float64)
            ids = np.arange(start, start + len(tile), dtype=np.uint32)
            start += len(tile)
            for i, query in enumerate(q):
                delta = tile - query
                np.square(delta, out=delta)
                distances = delta.sum(axis=1, dtype=np.float64)
                local_dist, local_ids = top_k(distances, ids, k, np)
                best[i] = top_k(np.concatenate((best[i][0], local_dist)),
                                np.concatenate((best[i][1], local_ids)), k, np)
        yield best


def reference(base, queries, k):
    """Small-fixture oracle using scalar coordinate differences and math.fsum."""
    return [sorted((math.fsum((a - b) ** 2 for a, b in zip(row, query)), i)
                   for i, row in enumerate(base))[:k] for query in queries]


def write_truth(path, base, queries, count, k, base_tile, query_tile):
    np = numpy_module()
    with path.open("x+b") as ids, path.open("r+b") as distances:
        ids.write(HEADER.pack(queries.count, k))
        distances.seek(HEADER.size + queries.count * k * 4)
        for batch in exact_tiles(base, queries, count, k, base_tile, query_tile):
            for dist, idx in batch:
                if not np.isfinite(dist).all() or (dist > np.finfo(np.float32).max).any():
                    raise ValueError("squared L2 distance does not fit finite FP32")
                ids.write(idx.astype("<u4", copy=False).tobytes())
                distances.write(dist.astype("<f4").tobytes())


def validate_truth(path, queries, k, count):
    with path.open("rb") as ids, path.open("rb") as distances:
        if HEADER.unpack(read_exact(ids, HEADER.size)) != (queries, k):
            raise ValueError("ground truth header disagrees with manifest")
        if path.stat().st_size != HEADER.size + queries * k * 8:
            raise ValueError("ground truth length disagrees with header")
        distances.seek(HEADER.size + queries * k * 4)
        for _ in range(queries):
            row = struct.unpack(f"<{k}I", read_exact(ids, k * 4))
            dist = struct.unpack(f"<{k}f", read_exact(distances, k * 4))
            if max(row) >= count or len(set(row)) != k:
                raise ValueError("ground truth IDs are duplicated or outside the prefix")
            if any(not math.isfinite(d) or d < 0 for d in dist) or any(a > b for a, b in zip(dist, dist[1:])):
                raise ValueError("ground truth distances must be finite, nonnegative and ordered")
            # Distinct FP64 distances can round to the same FP32 word.


def index_config(dim, nlist, m, nbits, sample, seed, count):
    bounded(nlist, count, "nlist")
    bounded(m, dim, "PQ subquantizers")
    bounded(nbits, 8, "PQ bits per code")
    bounded(sample, count, "training sample")
    if dim % m or sample < max(nlist, 1 << nbits):
        raise ValueError("PQ must divide the dimension and training must cover both codebooks")
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("training seed must be a nonnegative int32")
    return dict(nlist=nlist, m=m, nbits=nbits, sample=sample, seed=seed, metric="l2")


def validate_index(faiss, index, dim, config, count):
    if not isinstance(index, faiss.IndexIVFPQ) or not index.is_trained:
        raise ValueError("expected a trained CPU IndexIVFPQ")
    if (index.d, index.nlist, index.pq.M, index.pq.nbits, index.metric_type, index.ntotal) != (
            dim, config["nlist"], config["m"], config["nbits"], faiss.METRIC_L2, count):
        raise ValueError("FAISS index dimension, configuration, metric or row count disagrees")
    if not index.by_residual or index.quantizer.metric_type != faiss.METRIC_L2:
        raise ValueError("expected residual L2 IVF-PQ")


def start_index(faiss, base, training_count, config, chunk, trained=None, *, precompute=True,
                verbose=False, progress=None):
    np = numpy_module()
    if trained is not None:
        index = faiss.read_index(str(trained))
    else:
        quantizer = faiss.IndexFlatL2(base.dim)
        index = faiss.IndexIVFPQ(quantizer, base.dim, config["nlist"], config["m"],
                                 config["nbits"], faiss.METRIC_L2)
        if not precompute:
            index.use_precomputed_table = -1
        if verbose:
            for component in (index, index.cp, index.pq, index.pq.cp):
                if hasattr(component, "verbose"):
                    component.verbose = True
        index.cp.seed = index.pq.cp.seed = config["seed"]
        started = time.monotonic()
        n = config["sample"]
        picks = np.asarray(sorted(random.Random(config["seed"]).sample(range(training_count), n)), dtype=np.int64)
        sample = np.empty((n, base.dim), dtype=np.float32)
        start = filled = 0
        for raw in base.chunks(training_count, chunk):
            data = matrix(raw, base.dim, np)
            end = int(np.searchsorted(picks, start + len(data)))
            sample[filled:end] = data[picks[filled:end] - start]
            start += len(data)
            filled = end
            if filled == n:
                break
        if filled != n:
            raise ValueError("training sample was incomplete")
        if progress:
            progress("Training sample preparation", time.monotonic() - started)
        started = time.monotonic()
        index.train(sample)
        if progress:
            progress("FAISS training", time.monotonic() - started)
    validate_index(faiss, index, base.dim, config, 0)
    return index


def add_prefixes(faiss, index, base, checkpoints, chunk):
    np = numpy_module()
    added = 0
    remaining = iter(checkpoints.items())
    target, path = next(remaining)
    for raw in base.chunks(max(checkpoints), chunk):
        data = matrix(raw, base.dim, np).astype(np.float32, copy=False)
        start = 0
        while start < len(data):
            size = min(target - added, len(data) - start)
            index.add(data[start:start + size])
            added += size
            start += size
            if index.ntotal != added:
                raise ValueError("FAISS did not add all sequential IDs")
            if added == target:
                faiss.write_index(index, str(path))
                next_checkpoint = next(remaining, None)
                if next_checkpoint is None:
                    return
                target, path = next_checkpoint
    raise ValueError("FAISS input ended before the final checkpoint")


def artifact(path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(bytes=path.stat().st_size, sha256=digest)


def prepare(args):
    base = Source(args.base_format, args.dim, args.base, args.rows, args.base_seed, args.distribution)
    query = Source(args.query_format, args.dim, args.queries, args.query_rows,
                   args.query_seed, args.distribution)
    if base.path is None and query.path is None and base.seed == query.seed:
        raise ValueError("generated base and queries require distinct seeds")
    prefixes = sorted(args.prefix or [base.count])
    if len(set(prefixes)) != len(prefixes):
        raise ValueError("duplicate prefixes")
    for count in prefixes:
        bounded(count, base.count, "prefix")
    bounded(args.k, prefixes[0], "truth top-k")
    for value in (args.chunk, args.base_tile, args.query_tile):
        bounded(value, UINT32, "chunk or tile size")
    packing = Packed(base.dim)
    if args.share_packed and any(count % packing.per_page for count in prefixes[:-1]):
        raise ValueError("shared packed file requires page-aligned smaller prefixes")
    controls = (args.nlist, args.m, args.nbits, args.train_size, args.train_seed)
    config = None
    if args.without_index:
        if args.trained or args.shared_training or args.metric is not None or any(value is not None for value in controls):
            raise ValueError("index options require index construction")
    else:
        if args.metric != "l2" or any(value is None for value in controls):
            raise ValueError("supply metric l2, nlist, m, nbits, train-size and train-seed explicitly")
        training_limit = UINT32 if args.trained else prefixes[-1 if args.shared_training else 0]
        config = index_config(args.dim, *controls, count=training_limit)
    numpy_module()
    faiss = faiss_module(True) if config else None
    trained_info = None
    if args.trained:
        trained_info = {"path": str(args.trained.resolve()), **artifact(args.trained)}
    out = args.output.resolve()
    out.mkdir()
    try:
        paths = set()
        def record(name):
            paths.add(name)
            return out / name

        query_path = record("queries.fbin")
        write_queries(query_path, query, args.chunk)
        query_snapshot = Source("fbin", args.dim, query_path)
        shared = record("packed.bin") if args.share_packed else None
        if shared is not None:
            packing.write(shared, base, prefixes[-1], args.chunk)
            packing.validate(shared, prefixes[-1], base, args.chunk)
        entries, checkpoints = [], {}
        for count in prefixes:
            packed = shared or record(f"packed-{count}.bin")
            physical = prefixes[-1] if shared else count
            if not shared:
                packing.write(packed, base, count, args.chunk)
                packing.validate(packed, count, base, args.chunk)
            snapshot = PackedSource(packed, args.dim, physical)
            truth = record(f"truth-{count}.bin")
            write_truth(truth, snapshot, query_snapshot, count, args.k, args.base_tile, args.query_tile)
            validate_truth(truth, query.count, args.k, count)
            entry = dict(rows=count, packed=packed.name, packed_rows=physical, first=0,
                         length=packing.size(count), truth=truth.name)
            if config:
                index_path = record(f"index-{count}.faiss")
                entry["index"] = index_path.name
                checkpoints[count] = index_path
                if not args.shared_training:
                    model = start_index(faiss, snapshot, count, config, args.chunk, args.trained)
                    model_path = record(f"trained-{count}.faiss")
                    faiss.write_index(model, str(model_path))
                    entry["trained"] = model_path.name
                    add_prefixes(faiss, model, snapshot, {count: index_path}, args.chunk)
            entries.append(entry)
        if config and args.shared_training:
            model = start_index(faiss, snapshot, prefixes[-1], config, args.chunk, args.trained)
            model_path = record("trained-shared.faiss")
            faiss.write_index(model, str(model_path))
            add_prefixes(faiss, model, snapshot, checkpoints, args.chunk)
            for entry in entries:
                entry["trained"] = model_path.name
        if config:
            for entry in entries:
                validate_index(faiss, faiss.read_index(str(out / entry["index"])), args.dim, config, entry["rows"])
            for name in {entry["trained"] for entry in entries}:
                validate_index(faiss, faiss.read_index(str(out / name)), args.dim, config, 0)
        manifest = dict(version=1, dataset_type="generated" if base.path is None else "external",
                        base=base.provenance(), query_source=query.provenance(), dim=args.dim, element_type="float32-le",
                        page_size=PAGE, record_bytes=packing.record, vectors_per_page=packing.per_page,
                        ids="zero-based source row", queries=query_path.name, query_count=query.count, top_k=args.k,
                        index_config=config, fixture=args.command == "fixture", shared_training=args.shared_training,
                        input_trained_index=trained_info, experiments=entries,
                        artifacts={name: artifact(out / name) for name in sorted(paths)},
                        preparation=dict(chunk=args.chunk, base_tile=args.base_tile, query_tile=args.query_tile,
                                         share_packed=args.share_packed,
                                         python=sys.version.split()[0], numpy=numpy_module().__version__,
                                         faiss=getattr(faiss, "__version__", None)))
        temporary = out / "manifest.tmp"
        temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        temporary.rename(out / "manifest.json")
    except BaseException:
        shutil.rmtree(out)
        raise


def validate(root, require_index=False):
    if not root.is_dir():
        raise ValueError("expected a prepared dataset directory")
    metadata = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    dim = metadata["dim"]
    packing = Packed(dim)
    if (metadata["version"], metadata["element_type"], metadata["page_size"], metadata["record_bytes"],
        metadata["vectors_per_page"], metadata["ids"]) != (
            1, "float32-le", PAGE, packing.record, packing.per_page, "zero-based source row"):
        raise ValueError("unsupported manifest format or layout")
    base = metadata["base"]
    source_rows = bounded(base["rows"], UINT32, "source rows")
    for provenance in (base, metadata["query_source"]):
        if provenance["kind"] not in FORMATS:
            raise ValueError("invalid source format")
        if provenance["kind"] == "generated":
            if provenance["distribution"] not in DISTRIBUTIONS or provenance["generator"] != "python-random-v1":
                raise ValueError("invalid generation parameters")
            if type(provenance["seed"]) is not int:
                raise ValueError("invalid generation seed")
        elif not provenance["path"]:
            raise ValueError("external source path is missing")
    if metadata["dataset_type"] != ("generated" if base["kind"] == "generated" else "external"):
        raise ValueError("dataset type disagrees with source")
    artifacts = metadata["artifacts"]
    for name, info in artifacts.items():
        if Path(name).name != name or name in ("", ".", "..") or "/" in name or "\\" in name:
            raise ValueError("invalid artifact path")
        path = root / name
        if path.is_symlink() or artifact(path) != info:
            raise ValueError(f"artifact size or checksum failed for {name}")
    referenced = set()
    def resolve(name):
        if name not in artifacts:
            raise ValueError(f"missing artifact {name}")
        referenced.add(name)
        return root / name

    query = Source("fbin", dim, resolve(metadata["queries"]))
    if query.count != metadata["query_count"] or query.count != metadata["query_source"]["rows"]:
        raise ValueError("query count disagrees with manifest")
    for _ in query.chunks(query.count, 4096):
        pass
    entries = metadata["experiments"]
    if not isinstance(entries, list) or not entries:
        raise ValueError("manifest has no experiments")
    config = metadata["index_config"]
    shared_packing = metadata["preparation"]["share_packed"]
    shared_training = metadata["shared_training"]
    if type(shared_packing) is not bool or type(shared_training) is not bool:
        raise ValueError("invalid shared artifact settings")
    if config is not None:
        training_limit = UINT32 if metadata["input_trained_index"] else entries[-1 if shared_training else 0]["rows"]
        if config != index_config(dim, config["nlist"], config["m"], config["nbits"],
                                  config["sample"], config["seed"], training_limit):
            raise ValueError("invalid index configuration")
    elif require_index:
        raise ValueError("manifest has no FAISS index")
    faiss = faiss_module(require_index) if config is not None else None
    seen_packed, seen_models = {}, set()
    single_use = {query.path}

    def unique(name):
        path = resolve(name).resolve()
        if path in single_use:
            raise ValueError(f"artifact must belong to one experiment and role: {name}")
        single_use.add(path)
        return path

    previous = 0
    for entry in entries:
        count = bounded(entry["rows"], source_rows, "experiment rows")
        physical = bounded(entry["packed_rows"], source_rows, "physical rows")
        k = bounded(metadata["top_k"], count, "truth top-k")
        if (count <= previous or physical < count or entry["first"] != 0
                or entry["length"] != packing.size(count) or (physical > count and count % packing.per_page)):
            raise ValueError("invalid experiment prefix or logical range")
        previous = count
        packed_path = resolve(entry["packed"]).resolve()
        if physical != (entries[-1]["rows"] if shared_packing else count):
            raise ValueError("packed row count disagrees with shared artifact configuration")
        if packed_path not in seen_packed:
            unique(entry["packed"])
            packing.validate(packed_path, physical)
            seen_packed[packed_path] = physical
        elif not shared_packing or seen_packed[packed_path] != physical:
            raise ValueError("shared packed file has conflicting row counts")
        validate_truth(unique(entry["truth"]), query.count, k, count)
        if config is not None:
            index_path, model_path = unique(entry["index"]), resolve(entry["trained"]).resolve()
            if faiss is not None:
                validate_index(faiss, faiss.read_index(str(index_path)), dim, config, count)
            if model_path not in seen_models:
                unique(entry["trained"])
                if faiss is not None:
                    validate_index(faiss, faiss.read_index(str(model_path)), dim, config, 0)
                seen_models.add(model_path)
            elif not shared_training:
                raise ValueError("trained index unexpectedly shared across experiments")
        elif "index" in entry or "trained" in entry:
            raise ValueError("unexpected FAISS artifact")
    if referenced != artifacts.keys():
        raise ValueError("manifest contains unreferenced artifacts")
    if (shared_packing and len(seen_packed) != 1) or (shared_training and len(seen_models) != 1):
        raise ValueError("manifest declares a shared artifact but references different files")
    return "checked" if faiss else "unavailable" if config is not None else "absent"


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    actions = root.add_subparsers(dest="command", required=True)
    prep = actions.add_parser("prepare", help="prepare production-configured artifacts")
    prep.add_argument("output", type=Path)
    prep.add_argument("--dim", type=int, required=True)
    prep.add_argument("--base-format", choices=FORMATS, required=True)
    prep.add_argument("--base", type=Path)
    prep.add_argument("--rows", type=int, help="source count for generated base")
    prep.add_argument("--prefix", type=int, action="append")
    prep.add_argument("--query-format", choices=FORMATS, required=True)
    prep.add_argument("--queries", type=Path)
    prep.add_argument("--query-rows", type=int)
    prep.add_argument("--distribution", choices=DISTRIBUTIONS, default="uniform")
    prep.add_argument("--base-seed", type=int, default=1)
    prep.add_argument("--query-seed", type=int, default=2)
    prep.add_argument("--k", type=int, default=10)
    prep.add_argument("--chunk", type=int, default=8192)
    prep.add_argument("--base-tile", type=int, default=8192)
    prep.add_argument("--query-tile", type=int, default=16)
    for flag in ("nlist", "m", "nbits", "train-size", "train-seed"):
        prep.add_argument("--" + flag, type=int)
    prep.add_argument("--metric", choices=("l2",))
    prep.add_argument("--trained", type=Path, help="compatible trained empty IVF-PQ")
    prep.add_argument("--shared-training", action="store_true", help="train once on largest prefix")
    prep.add_argument("--share-packed", action="store_true", help="share packed bytes across page-aligned prefixes")
    prep.add_argument("--without-index", action="store_true", help="prepare data and truth only")
    fixture = actions.add_parser("fixture", help="generate a tiny clustered correctness fixture")
    fixture.add_argument("output", type=Path)
    fixture.add_argument("--without-index", action="store_true")
    fixture.set_defaults(dim=16, base_format="generated", base=None, rows=256, prefix=None,
                         query_format="generated", queries=None, query_rows=4, distribution="clustered",
                         base_seed=1, query_seed=2, k=10, chunk=13, base_tile=19, query_tile=3,
                         nlist=1, m=4, nbits=8, train_size=256, train_seed=3, metric="l2", trained=None,
                         shared_training=False, share_packed=False)
    check = actions.add_parser("validate", help="validate artifacts and, when installed, CPU FAISS metadata")
    check.add_argument("output", type=Path)
    check.add_argument("--require-index", action="store_true")
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "validate":
            print(f"Dataset valid. FAISS metadata {validate(args.output, args.require_index)}.")
        else:
            if args.command == "fixture" and args.without_index:
                args.nlist = args.m = args.nbits = args.train_size = args.train_seed = None
                args.metric = None
            prepare(args)
            print(args.output / "manifest.json")
    except (OSError, TypeError, ValueError, KeyError, RuntimeError) as error:
        print(f"prepare_dataset: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
