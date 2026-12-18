"""Write matched prefix files for a batch sweep without altering the inputs."""

import argparse
import shutil
import struct
from pathlib import Path

from records import binary_header


def copy_bytes(source, destination, count):
    while count:
        block = source.read(min(count, 1 << 20))
        if not block:
            raise ValueError("query or truth input became shorter during extraction")
        destination.write(block)
        count -= len(block)


def make_prefix(queries, truth, rows, output):
    count, dim = binary_header(queries, 4)
    truth_count, k = binary_header(truth, 8)
    if count != truth_count or not 1 <= rows <= count:
        raise ValueError("invalid query/truth prefix length")
    with queries.open("rb") as src, (output / "prefix.fbin").open("xb") as dst:
        dst.write(struct.pack("<II", rows, dim))
        src.seek(8)
        copy_bytes(src, dst, rows * dim * 4)
    with truth.open("rb") as src, (output / "prefix.truth").open("xb") as dst:
        dst.write(struct.pack("<II", rows, k))
        src.seek(8)
        copy_bytes(src, dst, rows * k * 4)
        src.seek(8 + count * k * 4)
        copy_bytes(src, dst, rows * k * 4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queries", type=Path)
    parser.add_argument("truth", type=Path)
    parser.add_argument("rows", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    make_prefix(args.queries, args.truth, args.rows, args.output)
