"""Official DEEP truth validation and the tiled CUDA worker protocol."""

from contextlib import contextmanager, suppress
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import time

from deep_io import checked, publish, receipt, sync_directory
from prepare_dataset import HEADER, matrix, numpy_module, read_exact, reference, validate_truth

MISSING = (1 << 64) - 1
CUDA_ALGORITHM = "fp32-sub-fma-lexicographic-v1"
CUDA_RESERVE = 256 << 20
PRODUCTION_PAIRS = 50_000_000 * 10_000
CUDA_PHASES = ("base_h2d", "base_transpose", "query_h2d_and_clear", "rank", "reduce", "results_d2h")


def cuda_bytes(dim, base_tile, query_tile, k):
    groups = (base_tile + 1023) // 1024
    return (2 * base_tile + query_tile) * dim * 4 + 16 * groups * query_tile * k + 4


def write_truth(path, ids, distances):
    with path.open("xb") as stream:
        stream.write(HEADER.pack(*ids.shape))
        stream.write(ids.astype("<u4", copy=False).tobytes())
        stream.write(distances.astype("<f4", copy=False).tobytes())


def official_truth(data, base, queries, rows, k, out, distance_kind="squared", tile=65536):
    """Check every official returned pair against its prefix row and public query."""
    np = numpy_module()
    if (distance_kind not in ("squared", "euclidean", "auto") or not 0 < k <= rows <= base.count
            or tile <= 0 or base.dim != queries.dim):
        raise ValueError("invalid truth conversion controls")
    if len(data) != 8 + queries.count * k * 8 or HEADER.unpack_from(data) != (queries.count, k):
        raise ValueError("unexpected official truth header or size")
    ids = np.frombuffer(data, dtype="<u4", count=queries.count * k, offset=8).reshape(-1, k)
    dist = np.frombuffer(data, dtype="<f4", offset=8 + ids.size * 4).reshape(-1, k)
    if (np.any(ids >= rows) or np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0)
            or not np.isfinite(dist).all() or np.any(dist < 0) or np.any(np.diff(dist, axis=1) < 0)):
        raise ValueError("invalid official IDs or distances")
    query = matrix(next(queries.chunks(queries.count, queries.count)), base.dim, np).astype(np.float64)
    if not np.isfinite(query).all():
        raise ValueError("nonfinite public query")
    values = dist.astype(np.float64)
    candidates = {"squared": values, "euclidean": np.square(values)}
    if distance_kind != "auto":
        candidates = {distance_kind: candidates[distance_kind]}
    order = np.argsort(ids.ravel(), kind="stable")
    sorted_ids = ids.ravel()[order]
    consumed = 0
    for start, vectors in base.tiles(rows, tile):
        end = int(np.searchsorted(sorted_ids, start + len(vectors)))
        for low in range(consumed, end, 16384):
            positions = order[low:min(low + 16384, end)]
            delta = vectors[ids.ravel()[positions] - start].astype(np.float64) - query[positions // k]
            np.square(delta, out=delta)
            actual = delta.sum(axis=1, dtype=np.float64)
            candidates = {kind: squared for kind, squared in candidates.items()
                          if np.allclose(actual, squared.ravel()[positions], rtol=2e-4, atol=2e-6)}
            if not candidates:
                raise ValueError("official truth disagrees with squared L2 on this query/base pair")
        consumed = end
    kind, squared = next(iter(candidates.items()))
    if consumed != ids.size or np.any(squared > np.finfo(np.float32).max):
        raise ValueError("official distances or base rows are incomplete")
    write_truth(out, ids, squared)
    validate_truth(out, queries.count, k, rows)
    return kind


def merge(best, candidate):
    """Merge disjoint ranges by (FP32 distance bits, uint32 ID)."""
    np = numpy_module()
    k = best.shape[1]
    combined = np.concatenate((best, candidate), axis=1)
    return np.sort(np.partition(combined, k - 1, axis=1)[:, :k], axis=1)


@contextmanager
def cuda_worker(path, dim, base_tile, query_tile, k, budget, *, reporting=None):
    np = numpy_module()
    command = [str(path), *map(str, (dim, base_tile, query_tile, k, budget))]
    if reporting:
        command.append(reporting)
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    class Worker:
        memory = None

        def load(self, vectors, first):
            process.stdin.write(b"B" + HEADER.pack(len(vectors), first))
            process.stdin.write(vectors.astype("<f4", copy=False).tobytes())
            process.stdin.flush()

        def search(self, queries):
            process.stdin.write(b"Q" + HEADER.pack(len(queries), 0))
            process.stdin.write(queries.astype("<f4", copy=False).tobytes())
            process.stdin.flush()
            return np.frombuffer(read_exact(process.stdout, len(queries) * k * 8),
                                 dtype="<u8").reshape(len(queries), k)

        def timings(self):
            process.stdin.write(b"P" + HEADER.pack(0, 0))
            process.stdin.flush()
            return dict(zip(CUDA_PHASES, struct.unpack("<6d", read_exact(process.stdout, 48))))

    try:
        if read_exact(process.stdout, 1) != b"R":
            raise ValueError("unexpected CUDA worker handshake")
        worker = Worker()
        if reporting:
            worker.memory = dict(zip(("explicit_bytes", "free_after_context_bytes", "free_after_buffers_bytes"),
                                     struct.unpack("<3Q", read_exact(process.stdout, 24))))
            if worker.memory["explicit_bytes"] != cuda_bytes(dim, base_tile, query_tile, k):
                raise ValueError("CUDA worker allocation disagrees with the host estimate")
        yield worker
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("CUDA worker failed")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        with suppress(BrokenPipeError):
            process.stdin.close()
        process.stdout.close()


def cuda_selftest(executable, budget):
    np = numpy_module()
    # Tied IDs cross both the merge between DB tiles and the CUDA block boundary.
    base = np.full((2052, 4), 8, dtype=np.float32)
    base[[1, 1024, 1030, 2049]] = [1, 0, 0, 0]
    base[1031] = [0, 1e-12, 0, 0]
    base[2051] = [0, 0, 0, 0]
    queries = np.array([[0, 0, 0, 0], [1, 0, 0, 0], [8, 8, 8, 8],
                        [0, 2e-12, 0, 0]], dtype=np.float32)
    k = 5
    with cuda_worker(executable, 4, 1030, 2, k, budget) as worker:
        best = np.full((len(queries), k), MISSING, dtype="<u8")
        for start in (0, 1030, 2049):
            stop = {0: 1030, 1030: 2049, 2049: len(base)}[start]
            worker.load(base[start:stop], start)
            for first in (0, 2):
                end = min(first + 2, len(queries))
                best[first:end] = merge(best[first:end], worker.search(queries[first:end]))
            oracle = reference(base[:stop].tolist(), queries.tolist(), k)
            ids, distances = unpack(best)
            np.testing.assert_array_equal(ids, [[item[1] for item in row] for row in oracle])
            np.testing.assert_allclose(distances, [[item[0] for item in row] for row in oracle],
                                       rtol=2e-6, atol=0)


def unpack(keys):
    np = numpy_module()
    return keys.astype("<u4"), (keys >> 32).astype("<u4").view("<f4")


def fixture_search(worker, tiles, queries, query_tile, k):
    np = numpy_module()
    best = np.full((len(queries), k), MISSING, dtype="<u8")
    for first, vectors in tiles:
        worker.load(vectors, first)
        for low in range(0, len(queries), query_tile):
            high = min(low + query_tile, len(queries))
            best[low:high] = merge(best[low:high], worker.search(queries[low:high]))
    return best


def production_fixture():
    np = numpy_module()
    rng = np.random.default_rng(701)
    base = rng.standard_normal((3572, 96), dtype=np.float32)
    queries = rng.standard_normal((13, 96), dtype=np.float32)
    queries[0] = 0
    # Duplicate rows nearer than the random cloud. Equal distances occupy the
    # cutoff, including pairs with different vectors but the same norm.
    near = np.arange(5, len(base), 29)
    base[near] = 0
    base[near, 0] = 0.5
    base[near[1::2], 0] = -0.5
    base[near[[0, -1]], 0] = np.nextafter(np.float32(0.5), np.float32(0))
    base[near[[1, -2]], 0] = np.nextafter(np.float32(0.5), np.float32(1))
    return base, queries


def compare_fixture(base, queries, keys):
    """Allow FP32-scale changes around the FP64 cutoff while checking every returned pair."""
    np = numpy_module()
    k = keys.shape[1]
    ids, distances = unpack(keys)
    if (np.any(ids >= len(base)) or not np.isfinite(distances).all()
            or np.any(keys[:, 1:] <= keys[:, :-1])
            or np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0)):
        raise ValueError("invalid CUDA fixture IDs, distances or FP32 tie ordering")
    oracle = reference(base.tolist(), queries.tolist(), k)
    expected_ids = np.array([[i for _, i in row] for row in oracle])
    cutoff = np.array([[row[-1][0]] for row in oracle])
    exact = np.array([[math.fsum((float(a) - float(b))**2 for a, b in zip(base[i], q))
                       for i in row] for q, row in zip(queries, ids)])
    error = np.abs(distances - exact)
    # Direct FP32 subtraction and 96 rounded multiply-adds. Allow a small
    # relative envelope for both sides of each FP64 ranking comparison.
    tolerance = 8e-6
    if (np.any(error > tolerance * exact)
            or np.any(exact > cutoff * (1 + 2*tolerance))
            or np.any(np.maximum.accumulate(exact, axis=1) > exact * (1 + 2*tolerance))):
        raise ValueError("CUDA distances or ranking exceed the FP64 fixture tolerance")
    substitutions = 0
    for actual, expected in zip(ids, oracle):
        present = set(actual)
        missing = [(d, i) for d, i in expected if i not in present]
        if missing and missing[0][0] < expected[-1][0] * (1 - 2*tolerance):
            raise ValueError("CUDA omitted a neighbor separated from the FP64 cutoff")
        substitutions += len(missing)
    relative = np.divide(error, exact, out=np.zeros_like(error), where=exact != 0)
    return dict(rows=len(base), queries=len(queries), dimension=base.shape[1], k=k,
                exact_order_query_count=int(np.all(ids == expected_ids, axis=1).sum()),
                cutoff_membership_substitutions=substitutions, max_absolute_error=float(error.max()),
                mean_absolute_error=float(error.mean()), max_relative_error=float(relative.max()))


def cuda_production_check(executable, budget):
    np = numpy_module()
    base, queries = production_fixture()
    base_tile, query_tile, k = 1153, 5, 100
    tiles = ((start, base[start:start+base_tile]) for start in range(0, len(base), base_tile))
    with cuda_worker(executable, 96, base_tile, query_tile, k, budget) as worker:
        result = fixture_search(worker, tiles, queries, query_tile, k)
    # Query zero has one-coordinate distances which retain their order in
    # both precisions, including the lowest IDs at its exact tied cutoff.
    expected = reference(base.tolist(), queries[:1].tolist(), k)[0]
    np.testing.assert_array_equal(unpack(result)[0][0], [i for _, i in expected])
    return dict(**compare_fixture(base, queries, result), base_tile=base_tile, query_tile=query_tile)


def cuda_benchmark(executable, args):
    np = numpy_module()
    rows, nq, repeats = args.bench_rows, args.bench_queries, args.bench_repeats
    base_tile, query_tile, k = args.base_tile, args.query_tile, args.k
    with cuda_worker(executable, 96, base_tile, query_tile, k, args.gpu_budget,
                     reporting="profile" if args.cuda_profile else "report") as worker:
        started = time.perf_counter()
        for _ in range(repeats):
            rng = np.random.default_rng(701)
            queries = rng.standard_normal((nq, 96), dtype=np.float32)
            tiles = ((first, rng.standard_normal((min(base_tile, rows-first), 96), dtype=np.float32))
                     for first in range(0, rows, base_tile))
            fixture_search(worker, tiles, queries, query_tile, k)
        elapsed = time.perf_counter() - started
        timings = worker.timings() if args.cuda_profile else None
    evaluations = rows * nq * repeats
    rate = evaluations / elapsed
    return dict(dimension=96, rows=rows, queries=nq, repeats=repeats, k=k, base_tile=base_tile,
                query_tile=query_tile, distance_evaluations=evaluations, end_to_end_seconds=elapsed,
                distance_evaluations_per_second=rate, gpu_memory=worker.memory, cuda_phase_ms=timings,
                estimated_production_distance_evaluations=PRODUCTION_PAIRS,
                estimated_production_seconds_at_fixture_rate=PRODUCTION_PAIRS / rate)


def save_checkpoint(path, cursor, best, signature, staging=None):
    np = numpy_module()
    checked(path)
    fd, name = tempfile.mkstemp(prefix=".exact-", suffix=".npz", dir=staging or path.parent)
    temp = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            np.savez(stream, cursor=cursor, best=best, signature=signature)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
        sync_directory(path.parent)
    finally:
        temp.unlink(missing_ok=True)


def exact_prefixes(base, queries, prefixes, k, base_tile, query_tile, interval, checkpoint,
                   signature, worker, snapshot, staging=None):
    """Checkpoint a common database cursor after updating every query."""
    np = numpy_module()
    if (not prefixes or list(prefixes) != sorted(set(prefixes))
            or not 0 < k <= min(prefixes) or max(prefixes) > base.count
            or min(base_tile, query_tile, interval) <= 0 or base.dim != queries.dim):
        raise ValueError("invalid exact-search controls")
    q = matrix(next(queries.chunks(queries.count, queries.count)), base.dim, np)
    shape = (queries.count, k)
    if checked(checkpoint) is not None:
        if checkpoint.stat().st_size > queries.count * k * 8 + 8192:
            raise ValueError("oversized exact checkpoint")
        with np.load(checkpoint, allow_pickle=False) as state:
            start, best = int(state["cursor"]), state["best"]
            if str(state["signature"]) != signature:
                raise ValueError("exact checkpoint provenance changed")
        if (best.shape != shape or best.dtype != np.dtype("<u8") or not 0 < start <= max(prefixes)
                or np.any(best[:, 1:] < best[:, :-1])):
            raise ValueError("invalid exact checkpoint shape, ordering or cursor")
        ids, distances = unpack(best)
        hits = best != MISSING
        if (np.any(hits.sum(axis=1) != min(start, k))
                or np.any(ids[hits] >= start) or not np.isfinite(distances[hits]).all()):
            raise ValueError("invalid exact checkpoint neighbors")
        for rows in prefixes:
            if rows < start:
                snapshot(rows, None)
            elif rows == start:
                snapshot(rows, best)
    else:
        start = 0
        best = np.full(shape, MISSING, dtype="<u8")
    boundaries = sorted(set(prefixes) | set(range(start + interval, max(prefixes), interval)))
    for end in boundaries:
        if end <= start:
            continue
        for first, vectors in base.tiles(end, base_tile, start):
            worker.load(vectors, first)
            for low in range(0, len(q), query_tile):
                high = min(low + query_tile, len(q))
                best[low:high] = merge(best[low:high], worker.search(q[low:high]))
        save_checkpoint(checkpoint, end, best, signature, staging)
        print(f"Exact CUDA truth checkpoint committed at {end:,} rows", flush=True)
        if end in prefixes:
            snapshot(end, best)
        start = end


def publish_snapshot(bundle, provenance, best, query_count, k, rows, staging=None):
    if checked(bundle, directory=True) is not None:
        receipt(bundle, provenance, verify=True)
        validate_truth(bundle / "data", query_count, k, rows)
    elif best is None:
        raise ValueError(f"checkpoint references a missing truth snapshot: {bundle}")
    else:
        with publish(bundle, provenance, staging) as path:
            write_truth(path, *unpack(best))
            validate_truth(path, query_count, k, rows)
