"""Publication, provenance and transfer primitives for DEEP preparation."""

from contextlib import contextmanager
import ctypes
from email.utils import parsedate_to_datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tempfile
from urllib.request import Request, urlopen

from prepare_dataset import HEADER, Source, artifact, read_exact

AT_FDCWD = -100
RENAME_NOREPLACE = 1


def checked(path, directory=False):
    """Return an existing regular path's stat, or None for an absent path."""
    if path.absolute().resolve() != path.absolute():
        raise ValueError(f"path traverses a symlink or is not canonical: {path}")
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    expected = stat.S_ISDIR if directory else stat.S_ISREG
    if path.is_symlink() or not expected(info.st_mode):
        raise ValueError(f"unexpected path type: {path}")
    return info


def sync_directory(path):
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def sync_file(path):
    with path.open("r+b") as stream:
        os.fsync(stream.fileno())


def rename_noreplace(source, target):
    if sys.platform == "linux":
        # Ordinary POSIX rename can replace an unrelated empty directory.
        rename = ctypes.CDLL(None, use_errno=True).renameat2
        rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
        rename.restype = ctypes.c_int
        if rename(AT_FDCWD, os.fsencode(source), AT_FDCWD, os.fsencode(target), RENAME_NOREPLACE):
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code), str(target))
    else:
        # The local Windows implementation already refuses an existing destination.
        source.rename(target)


def json_write(path, value, *, replace=False):
    checked(path)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}-", dir=path.parent)
    temp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(temp, path)
        else:
            os.link(temp, path)
        sync_directory(path.parent)
    finally:
        temp.unlink(missing_ok=True)


def json_read(path):
    checked(path)
    return json.loads(path.read_text(encoding="utf-8"))


def receipt(bundle, provenance=None, verify=False):
    if checked(bundle, directory=True) is None:
        raise FileNotFoundError(bundle)
    path = bundle / "data"
    info = checked(path)
    record = json_read(bundle / "receipt.json")
    meta = record["artifact"]
    if (info is None or info.st_size != meta["bytes"]
            or (provenance is not None and record["provenance"] != provenance)
            or (verify and artifact(path) != meta)):
        raise ValueError(f"artifact or provenance disagrees: {bundle}")
    return meta


@contextmanager
def publish(bundle, provenance, staging=None):
    """Publish data and its receipt together inside the private workspace."""
    if checked(bundle, directory=True) is not None:
        raise FileExistsError(bundle)
    temp = Path(tempfile.mkdtemp(prefix=f".{bundle.name}-", dir=staging or bundle.parent))
    try:
        path = temp / "data"
        yield path
        sync_file(path)
        json_write(temp / "receipt.json", dict(provenance=provenance, artifact=artifact(path)))
        if checked(bundle, directory=True) is not None:
            raise FileExistsError(bundle)
        rename_noreplace(temp, bundle)
        sync_directory(bundle.parent)
    finally:
        # This directory was created here and contains only these known names.
        if temp.exists():
            (temp / "data").unlink(missing_ok=True)
            (temp / "receipt.json").unlink(missing_ok=True)
            temp.rmdir()


def available_disk(path):
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free


def validator(headers):
    tag = headers.get("ETag", "")
    if re.fullmatch(r'"[^"]*"', tag):
        return ["ETag", tag]
    modified = headers.get("Last-Modified")
    if modified:
        try:
            if parsedate_to_datetime(modified).utcoffset() is not None:
                return ["Last-Modified", modified]
        except (ValueError, TypeError, OverflowError):
            pass
    return None


def ranged(url, first, last, total, identity=None, effective=None):
    headers = {"Range": f"bytes={first}-{last}", "Accept-Encoding": "identity"}
    if identity:
        headers["If-Range"] = identity[1]
    response = urlopen(Request(url, headers=headers), timeout=30)
    try:
        if (response.status != 206
                or response.headers.get_all("Content-Range") != [f"bytes {first}-{last}/{total}"]
                or response.headers.get_all("Content-Length") != [str(last - first + 1)]
                or response.headers.get("Content-Encoding", "identity").lower() != "identity"):
            raise ValueError("server did not return the exact requested HTTP 206 byte range")
        if url.startswith("https:") and not response.geturl().startswith("https:"):
            raise ValueError("dataset URL redirected away from HTTPS")
        if identity and response.headers.get(identity[0]) != identity[1]:
            raise ValueError("remote object validator changed")
        if effective is not None and response.geturl() != effective:
            raise ValueError("effective dataset URL changed")
        return response
    except BaseException:
        response.close()
        raise


def download_paths(path):
    return path.with_suffix(".part"), path.with_suffix(".download.json")


def download_receipt(path, url, original_rows, rows, dim, verify=False):
    _, journal = download_paths(path)
    checked(path)
    state = json_read(journal)
    size = 8 + rows * dim * 4
    expected = dict(url=url, original_rows=original_rows, rows=rows, dimension=dim, bytes=size)
    if (any(state.get(key) != value for key, value in expected.items())
            or state["completed"] != size or Source("fbin", dim, path).count != rows
            or not re.fullmatch(r"[0-9a-f]{64}", state["sha256"])):
        raise ValueError("invalid completed download or provenance")
    meta = dict(bytes=size, sha256=state["sha256"])
    if verify and artifact(path) != meta:
        raise ValueError("completed download checksum mismatch")
    return meta


def download_prefix(path, url, original_rows, rows, dim, block=64 << 20, *, staging=None):
    """One validated HTTP range per durable progress update."""
    if not (0 < rows <= original_rows and dim > 0 and 0 < block <= 64 << 20):
        raise ValueError("invalid prefix or HTTP range size")
    part, journal = download_paths(path)
    digest = hashlib.sha256()
    total, size = 8 + original_rows * dim * 4, 8 + rows * dim * 4
    if checked(path) is not None:
        meta = download_receipt(path, url, original_rows, rows, dim, verify=True)
        if checked(part) is not None and path.samefile(part):
            part.unlink()
            sync_directory(path.parent)
        return meta
    existing, progress = checked(part), checked(journal)
    with ranged(url, 0, 7, total) as response:
        if HEADER.unpack(read_exact(response, 8)) != (original_rows, dim) or response.read(1):
            raise ValueError("remote fbin header disagrees with the published collection")
        identity, effective = validator(response.headers), response.geturl()
        observed = {key: response.headers[key] for key in ("ETag", "Last-Modified") if key in response.headers}
    if not identity:
        raise ValueError("remote object lacks a strong ETag or Last-Modified")
    source = dict(url=url, effective_url=effective, validator=identity, original_rows=original_rows,
                  rows=rows, dimension=dim, bytes=size)
    if progress:
        state = json_read(journal)
        if any(state.get(key) != value for key, value in source.items()):
            raise ValueError("download source or parameters changed; partial retained")
    else:
        if existing:
            raise ValueError("unrelated partial file exists")
        state = dict(**source, observed_headers=observed, completed=0, sha256=digest.hexdigest())
    completed = state["completed"]
    if type(completed) is not int or not (completed == 0 or 8 <= completed <= size):
        raise ValueError("invalid download checkpoint")
    if completed and (existing is None or existing.st_size < completed):
        raise ValueError("partial file is shorter than its committed checkpoint")
    if existing and "partial_file" not in state:
        raise ValueError("partial file ownership was not established; retained untouched")
    if not existing:
        fd, name = tempfile.mkstemp(prefix=".base-part-", dir=staging or part.parent)
        candidate = Path(name)
        try:
            with os.fdopen(fd, "rb") as stream:
                info = os.fstat(stream.fileno())
                state["partial_file"] = [info.st_dev, info.st_ino]
            # The empty partial becomes reachable only after its ownership is durable.
            json_write(journal, state, replace=progress is not None)
            rename_noreplace(candidate, part)
            sync_directory(part.parent)
        finally:
            candidate.unlink(missing_ok=True)
    with part.open("r+b") as stream:
        info = os.fstat(stream.fileno())
        file_id = [info.st_dev, info.st_ino]
        if info.st_nlink != 1 or state["partial_file"] != file_id:
            raise ValueError("partial file identity changed; retained untouched")
        remaining = completed
        while remaining:
            block_bytes = read_exact(stream, min(remaining, 1 << 20))
            digest.update(block_bytes)
            remaining -= len(block_bytes)
        if digest.hexdigest() != state["sha256"]:
            raise ValueError("partial file checksum mismatch")
        stream.truncate(completed)

        def commit():
            stream.flush()
            os.fsync(stream.fileno())
            state.update(completed=stream.tell(), sha256=digest.hexdigest())
            json_write(journal, state, replace=True)

        if not completed:
            header = HEADER.pack(rows, dim)
            stream.write(header)
            digest.update(header)
            commit()
        while stream.tell() < size:
            first = stream.tell()
            last = min(first + block, size) - 1
            with ranged(url, first, last, total, identity, effective) as response:
                remaining = last - first + 1
                while remaining:
                    payload = read_exact(response, min(remaining, 1 << 20))
                    stream.write(payload)
                    digest.update(payload)
                    remaining -= len(payload)
                if response.read(1):
                    raise ValueError("unexpected trailing HTTP range bytes")
            commit()
            if stream.tell() // (1 << 30) != first // (1 << 30) or stream.tell() == size:
                print(f"Download committed {stream.tell():,} of {size:,} bytes", flush=True)
    if Source("fbin", dim, part).count != rows:
        raise ValueError("downloaded fbin is incomplete")
    os.link(part, path)
    sync_directory(path.parent)
    part.unlink()
    sync_directory(path.parent)
    return dict(bytes=size, sha256=digest.hexdigest())


def small_get(url, expected):
    with urlopen(Request(url, headers={"Accept-Encoding": "identity"}), timeout=30) as response:
        if (response.status != 200 or response.headers.get_all("Content-Length") != [str(expected)]
                or response.headers.get("Content-Encoding", "identity").lower() != "identity"
                or (url.startswith("https:") and not response.geturl().startswith("https:"))):
            raise ValueError(f"unexpected response or length from {url}")
        data = read_exact(response, expected)
        if response.read(1):
            raise ValueError(f"unexpected trailing bytes from {url}")
        return data
