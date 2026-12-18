"""Staged preparation of nested DEEP scalability datasets on Linux."""

import argparse
from contextlib import nullcontext
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time

from deep_io import (available_disk, checked, download_paths, download_prefix, download_receipt,
                     json_read, json_write, publish, receipt, rename_noreplace, small_get, sync_directory)
from deep_truth import (CUDA_ALGORITHM, CUDA_RESERVE, cuda_benchmark, cuda_bytes, cuda_production_check,
                        cuda_selftest, cuda_worker, exact_prefixes, official_truth, publish_snapshot)
from prepare_dataset import (HEADER, PAGE, Packed, Source, artifact, faiss_module, index_config,
                             matrix, numpy_module, read_exact, start_index, validate_index,
                             validate_truth)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # apps/vsearch, home of the experiments package
from experiments.records import data_root, identity
from experiments.supervise import Deadline, box_lock, process_exited, stop_process

M = 10**6
GIB = 1 << 30
DIM, NQ, OFFICIAL_K = 96, 10000, 100
ROWS = (10*M, 20*M, 30*M, 40*M, 50*M, 100*M)
BASE_URL = "https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP/base.1B.fbin"
QUERY_URL = BASE_URL.rsplit("/", 1)[0] + "/query.public.10K.fbin"
GT_URL = "https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/GT_{0}M/deep-{0}M"
CUDA_FIXTURE_STAGES = ("cuda-check", "cuda-benchmark")
STAGES = ("download", "pack", "official", "exact", *CUDA_FIXTURE_STAGES, "train", "indexes", "validate", "export")
WORKSPACE = {"format": 1, "dataset": "DEEP1B public scalability prefixes"}
EXPECTATIONS = dict(zip(ROWS, ("fit", "fit", "auto", "oom", "oom", "oom")))


class Fbin(Source):
    """Validated, seekable FP32 source with vectorized finite checks."""

    def __init__(self, path, dim=DIM):
        checked(path)
        super().__init__("fbin", dim, path)

    def tiles(self, end, tile, start=0):
        np = numpy_module()
        if not 0 <= start <= end <= self.count or tile < 1:
            raise ValueError("invalid fbin slice")
        with self.path.open("rb") as stream:
            stream.seek(self.offset + start * self.record)
            for first in range(start, end, tile):
                raw = read_exact(stream, min(tile, end - first) * self.record)
                vectors = matrix(raw, self.dim, np)
                if not np.isfinite(vectors).all():
                    raise ValueError("nonfinite fbin vectors")
                yield first, vectors

    def chunks(self, count, chunk):
        for _, vectors in self.tiles(count, chunk):
            yield vectors.tobytes()


def pack(base, path, tile):
    np = numpy_module()
    layout = Packed(base.dim)
    per_page = layout.per_page
    tile = max(per_page, tile // per_page * per_page)
    used = per_page * base.record
    with path.open("xb") as stream:
        for _, vectors in base.tiles(base.count, tile):
            pages = np.zeros(((len(vectors) + per_page - 1) // per_page, PAGE), dtype=np.uint8)
            full, tail = divmod(len(vectors), per_page)
            raw = vectors.view(np.uint8)
            pages[:full, :used] = raw[:full * per_page].reshape(full, used)
            if tail:
                pages[full, :tail * base.record] = raw[full * per_page:].ravel()
            stream.write(pages.tobytes())
    if path.stat().st_size != layout.size(base.count):
        raise ValueError("packed bytes disagree with layout")
    with path.open("rb") as stream:
        for first, vectors in base.tiles(base.count, tile):
            blocks = (len(vectors) + per_page - 1) // per_page
            pages = np.frombuffer(read_exact(stream, blocks * PAGE), dtype=np.uint8).reshape(-1, PAGE)
            raw = pages[:, :used].ravel()
            if (not np.array_equal(raw[:vectors.nbytes], vectors.view(np.uint8).ravel())
                    or raw[vectors.nbytes:].any() or pages[:, used:].any()):
                raise ValueError(f"packed vectors or zero padding disagree near row {first}")


def host_available():
    if os.name == "nt":
        # MEMORYSTATUSEX, with ullAvailPhys at byte offset 16.
        data = (ctypes.c_uint64 * 8)()
        data[0] = ctypes.sizeof(data)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(data)):
            return int(data[2])
    if sys.platform == "linux":
        match = re.search(r"^MemAvailable:\s+(\d+) kB", Path("/proc/meminfo").read_text(), re.M)
        if match:
            available = int(match[1]) * 1024
            # Account for cgroup v2 ceilings when the kernel exposes the process path.
            group = re.search(r"^0::(/.*)$", Path("/proc/self/cgroup").read_text(), re.M)
            mount = Path("/sys/fs/cgroup")
            scope = mount / group[1].lstrip("/") if group else mount
            for path in (scope, *scope.parents):
                if path != mount and mount not in path.parents:
                    break
                if (path / "memory.max").is_file() and (path / "memory.current").is_file():
                    limit = (path / "memory.max").read_text().strip()
                    if limit != "max":
                        available = min(available, max(0, int(limit) - int((path / "memory.current").read_text())))
            return available
    raise ValueError("could not measure available host memory")


def index_bytes(rows):
    return 40 * rows + 32 * (1 << 20)  # Allow for the 24 MiB coarse centers and auxiliary arrays.


def rolling_targets(prefixes, interval):
    if not interval or max(prefixes) != ROWS[-1] or ROWS[-2] not in prefixes:
        return range(0)
    return range(ROWS[-2] + interval, ROWS[-1], interval)


def current_host():
    try:
        return host_available()
    except (OSError, ValueError):
        return None


def cuda_fixture_plan(args):
    # The fixture only keeps one base tile, query tiles and retained top-k.
    bench_host = GIB + 16 * (args.query_tile + args.bench_queries) * (DIM + args.k) + 16 * DIM * args.base_tile
    allocation = (max(cuda_bytes(4, 1030, 2, 5), cuda_bytes(DIM, 1153, 5, 100))
                  if args.command == "cuda-check" else cuda_bytes(DIM, args.base_tile, args.query_tile, args.k))
    return dict(available_host_bytes=current_host(), host_reserve_bytes=args.host_reserve,
                estimated_stage_host_bytes={"cuda-check": GIB, "cuda-benchmark": bench_host},
                gpu_worker_allocation_bytes=allocation, gpu_worker_budget_bytes=args.gpu_budget,
                gpu_device_headroom_bytes=CUDA_RESERVE)


def plan(root, args):
    truth_size = lambda k: 8 + NQ * k * 8
    items = {"base": (root / "base.fbin", 8 + ROWS[-1] * DIM * 4),
             "packed": (root / "packed", Packed(DIM).size(ROWS[-1])),
             "queries": (root / "queries", 8 + NQ * DIM * 4),
             "trained": (root / "trained", index_bytes(0))}
    for rows in ROWS:
        items[f"index-{rows}"] = (root / f"index-{rows}", index_bytes(rows))
        items[f"truth-{rows}"] = (root / f"truth-{rows}",
                                  truth_size(OFFICIAL_K if rows in (ROWS[0], ROWS[-1]) else args.k))
    reusable = {}
    for name, (path, expected) in items.items():
        if checked(path, directory=name != "base") is not None:
            meta = (download_receipt(path, BASE_URL, 1000*M, 100*M, DIM) if name == "base"
                    else receipt(path))
            if name in ("base", "packed", "queries") or name.startswith("truth-"):
                if meta["bytes"] != expected:
                    raise ValueError(f"{path} does not match the current preparation plan")
            member = path if name == "base" else path / "data"
            info = member.stat()
            if getattr(info, "st_blocks", (info.st_size + 511) // 512) * 512 < info.st_size:
                raise ValueError(f"artifact contains unallocated bytes: {member}")
            reusable[name] = meta["bytes"]
    part, journal = download_paths(root / "base.fbin")
    credit = 0
    if checked(part) and checked(journal) and "base" not in reusable:
        state = json_read(journal)
        value = state.get("completed", 0)
        if (state.get("url") == BASE_URL and state.get("bytes") == items["base"][1]
                and state.get("validator") and type(value) is int and 8 <= value <= part.stat().st_size
                and value <= state["bytes"]):
            info = part.stat()
            credit = min(value, getattr(info, "st_blocks", (info.st_size + 511) // 512) * 512)
    # When two rolling snapshots temporarily coexist, the reserved final-index
    # space covers the older one. Only one rolling snapshot overlaps the final write.
    rolling = rolling_targets(ROWS, args.index_checkpoint_millions*M)
    rolling_bytes = index_bytes(rolling[-1]) if rolling and "index-100000000" not in reusable else 0
    # Publication renames its staging directory or links its partial file on the same filesystem.
    state_path = root / "exact.npz"
    state_bytes = 2 * (truth_size(args.k) + 8192)
    state_info = checked(state_path)
    state_credit = min(state_info.st_size, state_bytes // 2) if state_info else 0
    overhead = 128 << 20
    scratch = state_bytes + overhead + rolling_bytes
    additional = sum(size for name, (_, size) in items.items() if name not in reusable)
    additional += scratch - credit - state_credit
    try:
        disk = available_disk(root)
    except OSError:
        disk = None
    host = current_host()
    # Default FAISS precomputed tables would add another 2 GiB at 65,536 x 32 x 256.
    sample_bytes = args.train_size * DIM * 4
    train_host = 6 * sample_bytes + 3 * GIB
    # Geometric list-vector capacity can approach 2x payload. A growth operation
    # may hold the old list buffers while allocating replacements.
    index_host = 3 * index_bytes(ROWS[-1]) + 2 * GIB
    exact_host = GIB + 16 * (args.query_tile * args.k + NQ * args.k) + 16 * DIM * args.base_tile
    stage_host = dict(download=GIB, pack=GIB, official=GIB, exact=exact_host, train=train_host,
                      indexes=index_host, validate=index_host, export=index_host)
    remaining = None if disk is None else disk - additional
    gpu_bytes = cuda_bytes(DIM, args.base_tile, args.query_tile, args.k)
    return dict(root=str(root), final_artifact_bytes={key: size for key, (_, size) in items.items()},
                dataset_ranges=dataset_entries(getattr(args, "expectations", EXPECTATIONS)),
                estimated_training_sample_bytes=sample_bytes, reusable_bytes=reusable,
                committed_download_bytes=credit, exact_checkpoint_and_temp_bytes=state_bytes,
                rolling_index_extra_disk_bytes=rolling_bytes, extra_temporary_allowance_bytes=overhead,
                peak_additional_disk_bytes=additional, filesystem_available_bytes=disk,
                remaining_free_after_peak_bytes=remaining, available_host_bytes=host,
                estimated_stage_host_bytes=stage_host, disk_reserve_bytes=args.disk_reserve,
                host_reserve_bytes=args.host_reserve, gpu_worker_budget_bytes=args.gpu_budget,
                gpu_worker_allocation_bytes=gpu_bytes, gpu_device_headroom_bytes=CUDA_RESERVE,
                disk_safe=remaining is not None and remaining >= args.disk_reserve,
                host_safe=host is not None and host >= max(stage_host.values()) + args.host_reserve)


def guard(report, stage=None):
    if stage in CUDA_FIXTURE_STAGES:
        if (report["available_host_bytes"] is None
                or report["available_host_bytes"] < report["estimated_stage_host_bytes"][stage] + report["host_reserve_bytes"]):
            raise ValueError("insufficient available host memory for the CUDA fixture and reserve")
        if report["gpu_worker_allocation_bytes"] > report["gpu_worker_budget_bytes"]:
            raise ValueError("CUDA fixture tile allocations exceed the configured GPU budget")
        return
    if report["filesystem_available_bytes"] is None or report["available_host_bytes"] is None:
        raise ValueError("filesystem or host memory availability could not be measured")
    if not report["disk_safe"]:
        raise ValueError("insufficient filesystem space for the planned artifacts and reserve")
    need = (report["estimated_stage_host_bytes"][stage] if stage
            else max(report["estimated_stage_host_bytes"].values()))
    if report["available_host_bytes"] < need + report["host_reserve_bytes"]:
        raise ValueError("insufficient available host memory for this stage and reserve")
    if stage in (None, "exact") and report["gpu_worker_allocation_bytes"] > report["gpu_worker_budget_bytes"]:
        raise ValueError("exact-search tile allocations exceed the configured GPU budget")


def options(args):
    for attr, low, high in (("train_size", 65536, 4*M), ("chunk", 10, 262144),
                            ("threads", 1, 16), ("k", 10, 1024), ("base_tile", 1, 262144),
                            ("query_tile", 1, 1024), ("interval", 1, 50*M),
                            ("index_checkpoint_millions", 0, 49), ("index_progress_rows", 1, 100*M),
                            ("bench_rows", 100, M), ("bench_queries", 1, 8192), ("bench_repeats", 1, 10),
                            ("gpu_budget", 1, 8*GIB), ("disk_reserve", 0, 100*GIB),
                            ("host_reserve", 0, 30*GIB), ("train_seed", 0, (1 << 31) - 1)):
        if not low <= getattr(args, attr) <= high:
            raise ValueError(f"{attr} must be in [{low}, {high}]")
    if args.command == "cuda-benchmark" and (args.k > args.bench_rows
            or args.bench_rows * args.bench_queries * args.bench_repeats > 1_000_000_000):
        raise ValueError("benchmark needs at least k rows and at most one billion total distances")
    if not re.fullmatch(r"deep-[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.name):
        raise ValueError("workspace name must start with deep- and contain no path separators")
    if not re.fullmatch(r"scalability(?:-[A-Za-z0-9_-]{1,64})?\.json", args.config_name):
        raise ValueError("configuration name must be scalability.json or scalability-NAME.json")
    expectations = EXPECTATIONS.copy()
    for value in args.vram:
        prefix, eq, expectation = value.partition("=")
        if not eq or not prefix.isdecimal() or int(prefix)*M not in ROWS or expectation not in ("fit", "oom", "auto"):
            raise ValueError("VRAM overrides use 10=fit, 20=auto, etc.")
        expectations[int(prefix)*M] = expectation
    args.expectations = expectations
    root = data_root() / "datasets" / args.name
    if args.command in CUDA_FIXTURE_STAGES:
        return root
    for path in (root.parents[1], root.parent, root):
        info = checked(path, directory=True)
        if sys.platform == "linux" and info and (info.st_uid != os.getuid() or info.st_mode & 0o022):
            raise ValueError(f"workspace directories must be owned by you and protected from writes: {path}")
    if checked(root, directory=True) and json_read(root / "workspace.json") != WORKSPACE:
        raise ValueError(f"unrelated preparation workspace: {root}")
    return root


def queries(root, existing=None, staging=None):
    bundle = root / "queries"
    provenance = dict(url=QUERY_URL, rows=NQ, dimension=DIM)
    if checked(bundle, directory=True) is None:
        data = small_get(QUERY_URL, 8 + NQ * DIM * 4)
        if HEADER.unpack_from(data) != (NQ, DIM):
            raise ValueError("unexpected public DEEP query header")
        compare_queries(existing, dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
        with publish(bundle, provenance, staging) as output:
            output.write_bytes(data)
            for _ in Fbin(output).tiles(NQ, 4096):
                pass
    meta = receipt(bundle, provenance, verify=True)
    compare_queries(existing, meta)
    return Fbin(bundle / "data"), meta


def compare_queries(existing, meta):
    if existing is not None:
        path = Path(os.path.abspath(existing.expanduser()))
        checked(path)
        if path.stat().st_size != meta["bytes"] or artifact(path) != meta:
            raise ValueError("existing query fbin differs from the official public DEEP queries")


def base_source(root, verify=True):
    path = root / "base.fbin"
    base_meta = download_receipt(path, BASE_URL, 1000*M, 100*M, DIM, verify=verify)
    return Fbin(path), base_meta


def model_config(args):
    return index_config(DIM, 65536, 32, 8, args.train_size, args.train_seed, ROWS[-1])


def discard_rolling(bundle, staging):
    if set(item.name for item in bundle.iterdir()) != {"data", "receipt.json"}:
        raise ValueError(f"unexpected contents in rolling checkpoint: {bundle}")
    with tempfile.TemporaryDirectory(prefix=".retired-index-", dir=staging or bundle.parent) as scratch:
        rename_noreplace(bundle, Path(scratch) / bundle.name)
        sync_directory(bundle.parent)


def add_indexes(faiss, base, trained, root, prefixes, chunk, config, provenance, staging=None,
                *, interval=0, progress_rows=M):
    targets = {rows: root / f"index-{rows}" for rows in prefixes}
    start, latest = 0, trained
    missing = False
    for rows, bundle in targets.items():
        if checked(bundle, directory=True) is None:
            missing = True
        else:
            if missing:
                raise ValueError("index checkpoints contain a gap")
            receipt(bundle, dict(**provenance, rows=rows), verify=True)
            probe = read_index(faiss, bundle / "data", mapped=True)
            validate_index(faiss, probe, base.dim, config, rows)
            del probe
            latest, start = bundle / "data", rows
    previous_rolls = {}
    if max(prefixes) == ROWS[-1]:
        for bundle in root.glob("index-resume-*"):
            match = re.fullmatch(r"index-resume-([1-9][0-9]*)", bundle.name)
            if not match or not ROWS[-2] < int(match[1]) < ROWS[-1] or start < ROWS[-2]:
                raise ValueError(f"unexpected rolling checkpoint: {bundle}")
            rows = int(match[1])
            receipt(bundle, dict(**provenance, rows=rows), verify=True)
            previous_rolls[rows] = bundle
        if previous_rolls and missing:
            start = max(previous_rolls)
            latest = previous_rolls[start] / "data"
    retained = previous_rolls.pop(start, None) if missing else None
    for bundle in previous_rolls.values():
        discard_rolling(bundle, staging)
    if not missing:
        return
    index = read_index(faiss, latest)
    validate_index(faiss, index, base.dim, config, start)
    index.use_precomputed_table = -1
    rolling = rolling_targets(prefixes, interval)
    for rows in sorted(set(targets) | set(rolling)):
        if rows <= start:
            continue
        official = rows in targets
        bundle = targets[rows] if official else root / f"index-resume-{rows}"
        encoding = 0.0
        last_log = start
        for first, vectors in base.tiles(rows, chunk, start):
            started = time.monotonic()
            index.add(vectors)
            encoding += time.monotonic() - started
            if index.ntotal != first + len(vectors):
                raise ValueError("FAISS failed to add every sequential row")
            if index.ntotal - last_log >= progress_rows or index.ntotal == rows:
                rate = (index.ntotal - start) / max(encoding, 1e-9)
                print(f"Encoded {index.ntotal:,}/{max(prefixes):,} rows at {rate:,.0f} rows/s "
                      f"since row {start:,}", flush=True)
                last_log = index.ntotal
        validate_index(faiss, index, base.dim, config, rows)
        with publish(bundle, dict(**provenance, rows=rows), staging) as output:
            started = time.monotonic()
            faiss.write_index(index, str(output))
            print(f"Serialized {rows:,}-row checkpoint in {time.monotonic()-started:.2f} s", flush=True)
            validate_index(faiss, read_index(faiss, output, mapped=True), base.dim, config, rows)
        print(f"Published {'prefix' if official else 'rolling'} IVF-PQ checkpoint for {rows:,} rows", flush=True)
        if retained is not None:
            discard_rolling(retained, staging)
        retained = None if official else bundle
        start = rows


def index_ids(faiss, index, rows):
    np = numpy_module()
    seen = np.zeros(rows, dtype=np.bool_)
    for slot in range(index.nlist):
        size = index.invlists.list_size(slot)
        if not size:
            continue
        pointer = index.invlists.get_ids(slot)
        try:
            values = faiss.rev_swig_ptr(pointer, size)
            for start in range(0, size, 65536):
                ids = values[start:start+65536]
                if (np.any(ids < 0) or np.any(ids >= rows) or np.any(seen[ids])
                        or len(np.unique(ids)) != len(ids)):
                    raise ValueError("FAISS inverted lists contain invalid or duplicate IDs")
                seen[ids] = True
        finally:
            index.invlists.release_ids(slot, pointer)
    if not seen.all():
        raise ValueError("FAISS inverted lists omit sequential IDs")


def read_index(faiss, path, *, mapped=False):
    flags = faiss.IO_FLAG_SKIP_PRECOMPUTE_TABLE
    if mapped and sys.platform == "linux":
        flags |= faiss.IO_FLAG_MMAP | faiss.IO_FLAG_READ_ONLY
    return faiss.read_index(str(path), flags)


def codebook_hash(faiss, index):
    quantizer = faiss.downcast_index(index.quantizer)
    if not isinstance(quantizer, faiss.IndexFlatL2) or quantizer.ntotal != index.nlist:
        raise ValueError("expected a populated IndexFlatL2 coarse quantizer")
    digest = hashlib.sha256(quantizer.reconstruct_n(0, index.nlist))
    digest.update(faiss.vector_to_array(index.pq.centroids))
    return digest.hexdigest()


def dataset_entries(expectations):
    return [dict(name=f"DEEP{rows//M}M", rows=rows, dimension=DIM, packed="packed/data",
                 index=f"index-{rows}/data", queries="queries/data", truth=f"truth-{rows}/data",
                 first=0, length=Packed(DIM).size(rows), query_count=NQ, vram=expectations[rows])
            for rows in ROWS]


def official_receipt(bundle, provenance):
    actual = json_read(bundle / "receipt.json")["provenance"]
    kind, source_hash = actual.get("input_distances"), actual.get("source_sha256", "")
    if kind not in ("squared", "euclidean") or not re.fullmatch(r"[0-9a-f]{64}", source_hash):
        raise ValueError("invalid official truth source or metric provenance")
    meta = receipt(bundle, dict(**provenance, input_distances=kind, source_sha256=source_hash), verify=True)
    if kind == "squared" and meta["sha256"] != source_hash:
        raise ValueError("official squared L2 file was unexpectedly transformed")


def validate_all(root, args, base_meta):
    # workloads.py is also run directly by the existing suite with this import path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    try:
        from workloads import load_dataset
    finally:
        sys.path.pop(0)
    query = receipt(root / "queries", dict(url=QUERY_URL, rows=NQ, dimension=DIM), verify=True)
    packed = receipt(root / "packed", dict(base=base_meta, layout=1), verify=True)
    if packed["bytes"] != Packed(DIM).size(ROWS[-1]):
        raise ValueError("shared packed size mismatch")
    config = model_config(args)
    trained = receipt(root / "trained", dict(base=base_meta, config=config, backend="cpu-flat-v1"),
                      verify=True)
    faiss = faiss_module(True)
    model = read_index(faiss, root / "trained/data")
    validate_index(faiss, model, DIM, config, 0)
    codebooks = codebook_hash(faiss, model)
    del model
    entries = dataset_entries(args.expectations)
    worker_hash = None
    for entry in entries:
        load_dataset(entry, root).validate()
        rows = entry["rows"]
        truth = root / f"truth-{rows}"
        provenance = dict(base=base_meta, queries=query, metric="squared_l2", rows=rows)
        if rows in (ROWS[0], ROWS[-1]):
            expected = dict(**provenance, k=OFFICIAL_K, url=GT_URL.format(rows//M))
            official_receipt(truth, expected)
        else:
            actual = json_read(truth / "receipt.json")["provenance"]
            if actual.get("algorithm") != CUDA_ALGORITHM or not re.fullmatch(
                    r"[0-9a-f]{64}", actual.get("worker", "")):
                raise ValueError("unexpected exact truth backend or worker provenance")
            if worker_hash is not None and actual["worker"] != worker_hash:
                raise ValueError("intermediate prefix truth snapshots use different workers")
            worker_hash = actual["worker"]
            expected = dict(**provenance, k=args.k, algorithm=CUDA_ALGORITHM, worker=actual["worker"])
            receipt(truth, expected, verify=True)
        validate_truth(truth / "data", NQ, expected["k"], rows)
        bundle = root / f"index-{rows}"
        receipt(bundle, dict(base=base_meta, model=trained, rows=rows), verify=True)
        index = read_index(faiss, bundle / "data", mapped=True)
        validate_index(faiss, index, DIM, config, rows)
        if codebook_hash(faiss, index) != codebooks:
            raise ValueError("index codebooks differ from the shared trained IVF-PQ model")
        index_ids(faiss, index, rows)
        del index
    return entries


def run_exact(root, args, staging):
    worker = executable(args)
    prefixes = ROWS[1:-1]
    complete = all(checked(root / f"truth-{rows}", directory=True) for rows in prefixes)
    session = nullcontext() if complete else cuda_worker(
        worker, DIM, args.base_tile, args.query_tile, args.k, args.gpu_budget)
    with session as gpu:
        base, base_meta = base_source(root)
        query, query_meta = queries(root, args.existing_queries, staging)
        provenance = dict(base=base_meta, queries=query_meta, metric="squared_l2", k=args.k,
                          algorithm=CUDA_ALGORITHM, worker=artifact(worker)["sha256"])

        def snapshot(rows, best):
            publish_snapshot(root / f"truth-{rows}", dict(**provenance, rows=rows),
                             best, NQ, args.k, rows, staging)
            print(f"Verified exact truth for {rows:,} rows", flush=True)

        if complete:
            for rows in prefixes:
                snapshot(rows, None)
        else:
            exact_prefixes(base, query, prefixes, args.k, args.base_tile, args.query_tile,
                           args.interval, root / "exact.npz", identity(provenance), gpu, snapshot,
                           staging)


def run_stage(root, args, staging):
    command = args.command
    if command == "download":
        download_prefix(root / "base.fbin", BASE_URL, 1000*M, 100*M, DIM, staging=staging)
        return
    if command == "cuda-check":
        cuda_selftest(executable(args), args.gpu_budget)
        print(json.dumps(cuda_production_check(executable(args), args.gpu_budget), indent=2))
        return
    if command == "cuda-benchmark":
        print(json.dumps(cuda_benchmark(executable(args), args), indent=2))
        return
    numpy_module()
    if command == "exact":
        run_exact(root, args, staging)
        return
    if command in ("train", "indexes", "validate", "export"):
        faiss = faiss_module(True)
        faiss.omp_set_num_threads(args.threads)
        # Detect unsupported bindings before hashing the large inputs.
        if not hasattr(faiss, "IO_FLAG_SKIP_PRECOMPUTE_TABLE"):
            raise ValueError("CPU FAISS lacks IO_FLAG_SKIP_PRECOMPUTE_TABLE")
    base, base_meta = base_source(root)
    provenance = dict(base=base_meta)
    if command == "pack":
        bundle = root / "packed"
        if checked(bundle, directory=True):
            receipt(bundle, dict(**provenance, layout=1), verify=True)
        else:
            with publish(bundle, dict(**provenance, layout=1), staging) as output:
                pack(base, output, args.chunk)
    if command == "official":
        query, query_meta = queries(root, args.existing_queries, staging)
        provenance.update(queries=query_meta, metric="squared_l2")
        for rows in (ROWS[0], ROWS[-1]):
            bundle = root / f"truth-{rows}"
            url = GT_URL.format(rows//M)
            info = dict(**provenance, rows=rows, k=OFFICIAL_K, url=url)
            if checked(bundle, directory=True):
                official_receipt(bundle, info)
            else:
                data = small_get(url, 8 + NQ * OFFICIAL_K * 8)
                with publish(bundle, info, staging) as output:
                    info["input_distances"] = official_truth(data, base, query, rows, OFFICIAL_K,
                                                              output, "auto")
                    info["source_sha256"] = hashlib.sha256(data).hexdigest()
    if command in ("train", "indexes"):
        config = model_config(args)
        trained = root / "trained"
        info = dict(**provenance, config=config, backend="cpu-flat-v1")
        if command == "train" and checked(trained, directory=True) is None:
            start = time.monotonic()
            with publish(trained, info, staging) as output:
                def progress(phase, elapsed):
                    print(f"{phase} completed in {elapsed:.2f} s", flush=True)

                index = start_index(faiss, base, base.count, config, args.chunk, precompute=False,
                                    verbose=args.train_verbose, progress=progress)
                serialized = time.monotonic()
                faiss.write_index(index, str(output))
                progress("Trained model serialization", time.monotonic() - serialized)
                validate_index(faiss, read_index(faiss, output), DIM, config, 0)
            print(f"Published trained IVF-PQ model after {time.monotonic()-start:.1f} seconds", flush=True)
        meta = receipt(trained, info, verify=True)
        validate_index(faiss, read_index(faiss, trained / "data"), DIM, config, 0)
        if command == "indexes":
            prefixes = tuple(rows for rows in ROWS if args.through is None or rows <= args.through*M)
            add_indexes(faiss, base, trained / "data", root, prefixes, args.chunk, config,
                        dict(**provenance, model=meta), staging,
                        interval=args.index_checkpoint_millions*M, progress_rows=args.index_progress_rows)
    if command in ("validate", "export"):
        entries = validate_all(root, args, base_meta)
        if command == "export":
            path = root / args.config_name
            if checked(path) is None:
                json_write(path, entries)
            elif json_read(path) != entries:
                raise FileExistsError(f"retained existing configuration: {path}")
            print(path)
        else:
            print(f"Validated {len(entries)} DEEP scalability prefixes")


def executable(args):
    if args.cuda_worker is None:
        raise ValueError("supply --cuda-worker with the built standalone worker path")
    path = Path(os.path.abspath(args.cuda_worker.expanduser()))
    if not checked(path) or not os.access(path, os.X_OK):
        raise ValueError("CUDA worker is missing or not executable")
    return path


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("plan", "preflight", *STAGES))
    cli.add_argument("--dry-run", action="store_true", help="print estimates without running a stage")
    cli.add_argument("--name", default="deep-scalability-v1")
    cli.add_argument("--existing-queries", type=Path,
                     help="read-only fbin to compare byte for byte with the published queries")
    cli.add_argument("--cuda-worker", type=Path, help="standalone CUDA executable")
    cli.add_argument("--config-name", default="scalability.json", help="export filename inside the workspace")
    cli.add_argument("--through", type=int, choices=tuple(rows//M for rows in ROWS),
                     help="stop index construction after this prefix in millions")
    cli.add_argument("--vram", action="append", default=[], metavar="MILLIONS=EXPECTATION")
    cli.add_argument("--train-verbose", action="store_true", help="show FAISS clustering iteration progress")
    cli.add_argument("--cuda-profile", action="store_true", help="collect CUDA event timings in the benchmark")
    cli.add_argument("--index-checkpoint-millions", type=int, default=0, metavar="MILLIONS",
                     help="rolling checkpoint interval from 50M to 100M, zero disables writes")
    for name, default in (("disk-reserve", 12*GIB), ("host-reserve", 4*GIB),
                          ("chunk", 65536), ("threads", 8), ("train-size", 2560000),
                          ("train-seed", 12345), ("k", 100), ("base-tile", 65536),
                          ("query-tile", 128), ("interval", M), ("gpu-budget", 512 << 20),
                          ("index-progress-rows", M), ("bench-rows", 262177),
                          ("bench-queries", 512), ("bench-repeats", 2)):
        cli.add_argument("--" + name, type=int, default=default)
    return cli


def worker_main(argv, staging):
    # Internal process entry point. Only the supervisor acquires the machine lock.
    def finish(number, _frame):
        raise SystemExit(128 + number)

    for name in ("SIGINT", "SIGTERM", "SIGHUP"):
        signal.signal(getattr(signal, name), finish)
    try:
        args = parser().parse_args(argv)
        root = options(args)
        run_stage(root, args, Path(staging) if staging else None)
        return 0
    except (OSError, ValueError, KeyError, RuntimeError, AssertionError) as error:
        print(f"{error.__class__.__name__}: {error}", file=sys.stderr)
        return 1


def supervise(argv, deadline, lock=box_lock):
    # Defer signals to the parent so a Python/FAISS/CUDA child can be cleaned up
    # as a group before releasing the shared-machine lock.
    with lock():
        if deadline.signal is not None:
            return 128 + deadline.signal
        args = parser().parse_args(argv)
        root = options(args)
        scratch = nullcontext("")
        report = cuda_fixture_plan(args) if args.command in CUDA_FIXTURE_STAGES else plan(root, args)
        guard(report, args.command)
        if args.command not in CUDA_FIXTURE_STAGES:
            root.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            if checked(root, directory=True) is None:
                with tempfile.TemporaryDirectory(prefix=".workspace-", dir=root.parent) as pending:
                    source = Path(pending)
                    json_write(source / "workspace.json", WORKSPACE)
                    rename_noreplace(source, root)
                    sync_directory(root.parent)
            scratch = tempfile.TemporaryDirectory(prefix=".stage-", dir=root)
        with scratch as staging:
            return supervise_child(argv, deadline, args, staging)


def supervise_child(argv, deadline, args, staging):
    if deadline.signal is not None:
        return 128 + deadline.signal
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = str(args.threads)
    # -P avoids importing a same-named module from the caller's directory.
    env["PYTHONPATH"] = str(Path(__file__).resolve().parent) + os.pathsep + env.get("PYTHONPATH", "")
    child = subprocess.Popen(
        [sys.executable, "-B", "-P", "-u", "-c",
         "import sys; from prepare_deep import worker_main; sys.exit(worker_main(sys.argv[2:], sys.argv[1]))",
         staging, *argv], env=env, start_new_session=True)
    try:
        while deadline.signal is None and not process_exited(child):
            time.sleep(.15)
    finally:
        stop_process(child)
    return 128 + deadline.signal if deadline.signal is not None else child.returncode


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args = parser().parse_args(argv)
    try:
        root = options(args)
        if args.through is not None and args.command != "indexes":
            raise ValueError("--through applies to indexes")
        if args.dry_run or args.command in ("plan", "preflight"):
            report = cuda_fixture_plan(args) if args.command in CUDA_FIXTURE_STAGES else plan(root, args)
            print(json.dumps(report, indent=2))
            if args.command == "preflight" and not args.dry_run:
                guard(report)
            return 0
        if sys.platform != "linux" or sys.byteorder != "little":
            raise ValueError("production stages require little-endian Linux; use --dry-run for planning")
        deadline = Deadline(float("inf"))
        deadline.install_signal_handlers()
        return supervise(argv, deadline)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print(f"{error.__class__.__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
