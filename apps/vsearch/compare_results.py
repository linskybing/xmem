"""Compare two vsearch-results-v1 streams using the Python standard library."""

import argparse
from collections import Counter
from itertools import zip_longest
import math
import re
import struct


def fields(line, count):
    if not line.endswith("\n"):
        raise ValueError("missing newline or truncated file")
    parts = line[:-1].split("\t")
    if len(parts) != count:
        raise ValueError(f"expected {count} fields, got {len(parts)}")
    return parts


def header(stream):
    version, *values = fields(stream.readline(), 7)
    if version != "vsearch-results-v1":
        raise ValueError("unknown result format")
    warm, batches, size, blocks, r, k = map(int, values)
    if warm < 0 or min(batches, size, blocks, k) <= 0 or r < k:
        raise ValueError("invalid result dimensions")
    return warm, batches, size, blocks, r, k


def ids(field, count):
    values = list(map(int, field.split(",")))
    if len(values) != count or any(i < -1 or i >= 2**63 for i in values):
        raise ValueError("invalid ID list or ID count")
    return values


def missing(field, values):
    positions = list(map(int, field.split(","))) if field else []
    if positions != [i for i, value in enumerate(values) if value == -1]:
        raise ValueError("missing positions disagree with ID list")
    return positions


def records(stream, dimensions, side, note):
    warm, batches, size, blocks, r, k = dimensions
    for batch in range(warm + batches):
        block = batch % blocks
        phase = "W" if batch < warm else "M"
        for index in range(size):
            query = block * size + index
            line = stream.readline()
            if not line or line == "end\n":
                note("missing_records", batch, query, detail=side)
                raise ValueError(f"{side}: premature end at batch {batch}, query {query}")
            try:
                b, g, q, status, candidates, top, dist, mc, mt, rid, tie = fields(line, 11)
                key = (int(b), int(g), int(q), status)
                if key != (batch, block, query, phase):
                    note("query_order", batch, query, detail=f"{side}: got {key}")
                candidates, top = ids(candidates, r), ids(top, k)
                bits = dist.split(",")
                if len(bits) != k or any(not re.fullmatch(r"[0-9a-fA-F]{8}", x) for x in bits):
                    raise ValueError("invalid FP32 words or distance count")
                recall = float(rid), float(tie)
                if not 0 <= recall[0] <= recall[1] <= 1:
                    raise ValueError("invalid recalls")
                yield key, (candidates, top, [bytes.fromhex(x) for x in bits],
                            missing(mc, candidates), missing(mt, top)), recall
            except (ValueError, OverflowError) as error:
                note("malformed", batch, query, detail=f"{side}: {error}")
                raise
    if stream.readline() != "end\n" or stream.read(1):
        note("invalid_end", warm + batches - 1, detail=side)
        raise ValueError(f"{side}: missing end marker or extra records/data")


def compare(left, right, atol=None, rtol=None):
    counts = Counter()
    first = None
    paired = 0
    paired_batches = 0
    max_error = None
    totals = [[0.0, 0.0], [0.0, 0.0]]
    measured = [0, 0]

    def note(category, batch="-", query="-", position="-", detail=""):
        nonlocal first
        counts[category] += 1
        if first is None:
            first = f"{category} batch={batch} query={query} position={position} {detail}".rstrip()

    try:
        a_header, b_header = header(left), header(right)
        aw, ab, az, ag, ar, ak = a_header
        bw, bb, bz, bg, br, bk = b_header
        if aw + ab != bw + bb:
            note("batch_count", detail=f"{aw + ab} vs {bw + bb}")
        if (aw + ab) * az != (bw + bb) * bz:
            note("query_count", detail=f"{(aw + ab) * az} vs {(bw + bb) * bz}")
        if (aw, ab, az, ag) != (bw, bb, bz, bg):
            note("schedule", detail=f"{a_header[:4]} vs {b_header[:4]}")
        if ar != br:
            note("candidate_count", detail=f"{ar} vs {br}")
        if ak != bk:
            note("top_count", detail=f"{ak} vs {bk}")
        for a, b in zip_longest(records(left, a_header, "left", note), records(right, b_header, "right", note)):
            for side, row in enumerate((a, b)):
                if row is not None and row[0][3] == "M":
                    measured[side] += 1
                    for i, value in enumerate(row[2]):
                        totals[side][i] += value
            if a is None or b is None:
                batch, _, query, _ = (b if a is None else a)[0]
                note("unpaired_query", batch, query)
                continue
            batch, _, query, _ = a[0]
            if paired % az == 0:
                paired_batches += 1
            paired += 1
            if a[0] != b[0]:
                note("query_identity", batch, query, detail=f"right={b[0]}")
                continue
            for category, av, bv in zip(("candidate_id", "top_id", "distance", "missing_candidate", "missing_result"), a[1], b[1]):
                if category.startswith("missing"):
                    for pos in sorted(set(av) ^ set(bv)):
                        note(category, batch, query, pos)
                    continue
                for pos, (x, y) in enumerate(zip(av, bv)):
                    equal = x == y
                    if category == "distance":
                        dx, = struct.unpack(">f", x)
                        dy, = struct.unpack(">f", y)
                        if math.isfinite(dx) and math.isfinite(dy):
                            error = abs(dx - dy)
                            max_error = error if max_error is None else max(max_error, error)
                            if atol is not None or rtol is not None:
                                equal = math.isclose(dx, dy, abs_tol=atol or 0.0, rel_tol=rtol or 0.0)
                        x, y = x.hex(), y.hex()
                    if not equal:
                        note(category, batch, query, pos, f"{x} vs {y}")
            for category, x, y in zip(("id_recall", "tie_recall"), a[2], b[2]):
                if x != y:
                    note(category, batch, query, detail=f"{x} vs {y}")
    except (ValueError, OverflowError, OSError) as error:
        note("input_error", detail=str(error))
        print(f"Input error: {error}")
    else:
        aggregate = [[x / n for x in total] if n else None for total, n in zip(totals, measured)]
        for side, label in enumerate(("left", "right")):
            print(f"Measured aggregate recall ({label}, ID/tie): {aggregate[side]} over {measured[side]} queries")
        if aggregate[0] != aggregate[1]:
            note("aggregate_recall", detail=f"{aggregate[0]} vs {aggregate[1]}")

    print("FAIL" if counts else "PASS")
    print(f"Compared batches: {paired_batches}, queries: {paired}")
    print("Mismatch counts:", ", ".join(f"{key}={value}" for key, value in sorted(counts.items())) or "none")
    if first is not None:
        print(f"First mismatch: {first}")
    if max_error is not None:
        print(f"Maximum finite distance error: {max_error:.17g}")
    return 1 if counts else 0


def tolerance(value):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("expected a finite nonnegative tolerance")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left")
    parser.add_argument("right")
    parser.add_argument("--atol", type=tolerance)
    parser.add_argument("--rtol", type=tolerance)
    args = parser.parse_args()
    try:
        with open(args.left, encoding="ascii", newline="") as left, open(args.right, encoding="ascii", newline="") as right:
            return compare(left, right, args.atol, args.rtol)
    except OSError as error:
        print(f"FAIL: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
