"""Filesystem, process and recording primitives for the experiment entry points."""

import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import stat
import struct
import subprocess
import sys
from datetime import datetime, timezone
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
LOCK = Path("/tmp/sky-box-lock")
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


def output_root(home=None):
    home = Path.home().resolve() if home is None else home.resolve()
    root = home / "vsearch-baseline" / "experiments"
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


def clean_environment():
    prefixes = ("VSEARCH_", "XMEM_", "ARB_")
    return {key: value for key, value in os.environ.items() if not key.startswith(prefixes)}


def logged_environment(env):
    prefixes = ("VSEARCH_", "XMEM_", "CUDA_", "NVIDIA_", "OMP_", "MKL_", "OPENBLAS_")
    names = {"PATH", "LD_LIBRARY_PATH", "LD_PRELOAD", "LC_ALL", "TMPDIR", "PYTHONPATH",
             "PYTHONUNBUFFERED"}
    return {key: value for key, value in env.items() if key in names or key.startswith(prefixes)}


@contextlib.contextmanager
def box_lock(path=LOCK):
    try:
        path.mkdir(mode=0o700)
    except FileExistsError as error:
        raise RuntimeError(f"box lock already exists; retained untouched: {path}") from error
    owned = path.stat(follow_symlinks=False)
    # Keep the inode pinned so a removed and recreated lock cannot reuse it.
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW) if sys.platform == "linux" else None
    try:
        if fd is not None and not os.path.samestat(owned, os.fstat(fd)):
            raise RuntimeError(f"box lock was replaced during acquisition: {path}")
        yield
    finally:
        try:
            current = path.stat(follow_symlinks=False)
            if os.path.samestat(current, owned):
                path.rmdir()  # Only the empty directory created here.
        except FileNotFoundError:
            pass
        finally:
            if fd is not None:
                os.close(fd)


class Deadline:
    def __init__(self, seconds):
        self.end = time.monotonic() + seconds
        self.signal = None

    @property
    def remaining(self):
        return self.end - time.monotonic()

    def install_signal_handlers(self):
        def stop(number, _frame):
            if self.signal is None:
                self.signal = number
        for name in ("SIGINT", "SIGTERM", "SIGHUP"):
            signal.signal(getattr(signal, name), stop)

    def stop_reason(self):
        if self.signal is not None:
            return f"interrupted by {signal.Signals(self.signal).name}"
        if self.remaining <= 0:
            return "suite deadline reached"
        return ""


def process_exited(process):
    # Keep the new session leader unreaped until group cleanup. Its PID anchors
    # the process-group ID and cannot be recycled for an unrelated session.
    return os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None


def live_group_members(group):
    for path in Path("/proc").iterdir():
        if not path.name.isdecimal():
            continue
        try:
            fields = (path / "stat").read_bytes().rsplit(b")", 1)[1].split()
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        state, _, pgid, session = fields[:4]
        if int(pgid) == group and int(session) == group and state not in (b"Z", b"X"):
            yield int(path.name)


def stop_process(process, grace=2):
    """Drain a new-session Popen group before reaping its leader."""
    group = process.pid
    if process.returncode is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        os.killpg(group, signal.SIGTERM)
    until = time.monotonic() + grace
    while time.monotonic() < until and next(live_group_members(group), None) is not None:
        time.sleep(.05)
    # Also signal after a scan that found no live members. A process could have
    # forked while /proc was being enumerated. Keep the lock while SIGKILL drains.
    with contextlib.suppress(ProcessLookupError):
        os.killpg(group, signal.SIGKILL)
    while next(live_group_members(group), None) is not None:
        time.sleep(.05)
    process.wait()


def run_command(directory, args, env, deadline, timeout, cwd, sampler=None):
    command = shlex.join(["env", *[f"{key}={value}" for key, value in
                                   sorted(logged_environment(env).items())], *args])
    with (directory / "command.sh").open("x", encoding="utf-8") as stream:
        stream.write('for name in $(compgen -e); do\n'
                     '    case "$name" in VSEARCH_*|XMEM_*|ARB_*) unset "$name";; esac\n'
                     'done\n')
        stream.write(f"cd -- {shlex.quote(str(cwd))}\n{command}\n")
    if sampler:
        sampler.baseline()
    started = time.monotonic()
    launch_epoch = time.time()
    process = None
    exit_code, reason = None, ""
    try:
        with (directory / "stdout.txt").open("xb") as stdout, (directory / "stderr.txt").open("xb") as stderr:
            reason = deadline.stop_reason()
            if not reason:
                try:
                    process = subprocess.Popen(args, cwd=cwd, env=env, stdout=stdout, stderr=stderr,
                                               stdin=subprocess.DEVNULL, start_new_session=True)
                except OSError as error:
                    reason = f"launch failed: {error}"
                else:
                    if sampler:
                        sampler.start(process.pid)
                    while True:
                        reason = deadline.stop_reason()
                        per_command_left = started + timeout - time.monotonic()
                        if not reason and per_command_left <= 0:
                            reason = "command timeout"
                        if reason:
                            break
                        if process_exited(process):
                            break
                        time.sleep(min(0.05, per_command_left, max(0.001, deadline.remaining)))
    finally:
        if process is not None:
            stop_process(process)
            exit_code = process.returncode
        if sampler:
            sampler.close()
    return dict(exit_code=exit_code, reason=reason, launch_epoch=launch_epoch,
                wall_seconds=time.monotonic() - started)
