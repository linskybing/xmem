"""Experiment records and their checked inputs: where runs are kept, run identities, JSON files, input files, numbers."""

import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PAGE = 4096


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def identity(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def write_json(path, value, *, update=False):
    target = path.with_name(path.name + ".tmp") if update else path
    with target.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    if update:
        target.replace(path)


def data_root(home=None):
    """Where datasets and experiment runs are kept: VSEARCH_ROOT, else HOME/vsearch-baseline (home: for tests)."""
    given = os.environ.get("VSEARCH_ROOT") if home is None else None
    return Path(given) if given else (Path.home() if home is None else home).resolve() / "vsearch-baseline"


def output_root(home=None):
    root = data_root(home) / "experiments"
    if root.resolve() != root or root.parent.is_symlink() or root.is_symlink():
        raise ValueError(f"experiment output root may not traverse a symlink: {root}")
    return root


def session_path(root, name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", name):
        raise ValueError("resume/collection requires a session name, without path separators")
    session = root / name
    if session.is_symlink() or not session.is_dir():
        raise ValueError(f"experiment session does not exist or is a symlink: {session}")
    return session


def regular_file(path):
    path = Path(path).resolve()
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"not a regular file: {path}")
    if info.st_size <= 0:
        raise ValueError(f"empty file: {path}")
    return path, info


def file_metadata(path):
    path, info = regular_file(path)
    return dict(path=str(path), bytes=info.st_size, mtime_ns=info.st_mtime_ns,
                device=info.st_dev, inode=info.st_ino)


def binary_header(path, element_bytes):
    path, info = regular_file(path)
    with path.open("rb") as stream:
        header = stream.read(8)
    if len(header) != 8:
        raise ValueError(f"missing binary header: {path}")
    rows, width = struct.unpack("<II", header)
    if not rows or not width or info.st_size != 8 + rows * width * element_bytes:
        raise ValueError(f"binary size disagrees with header: {path}")
    return rows, width


def positive_int(value, name, low, high):
    if isinstance(value, bool) or not re.fullmatch(r"[0-9]+", str(value)):
        raise ValueError(f"{name} must be a decimal integer ({low} to {high})")
    number = int(value)
    if not low <= number <= high:
        raise ValueError(f"{name} must be in {low}..{high}")
    return number


def nonnegative_float(value, name):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return number
