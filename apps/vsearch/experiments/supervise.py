"""Run supervision on a shared machine: the machine lock, deadlines, process groups and the children's environment."""

import contextlib
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time



def machine_lock():
    """VSEARCH_LOCK: the lock directory every experiment job on this machine takes, other tools' included."""
    path = os.environ.get("VSEARCH_LOCK")
    if not path:
        raise RuntimeError("set VSEARCH_LOCK to the machine's experiment lock directory")
    return Path(path)


def clean_environment():
    prefixes = ("VSEARCH_", "XMEM_", "ARB_")
    env = {key: value for key, value in os.environ.items() if not key.startswith(prefixes)}
    return env | {"LC_ALL": "C", "PYTHONUNBUFFERED": "1"}  # children's output parsed and logged as it comes


def logged_environment(env):
    prefixes = ("VSEARCH_", "XMEM_", "CUDA_", "NVIDIA_", "OMP_", "MKL_", "OPENBLAS_")
    names = {"PATH", "LD_LIBRARY_PATH", "LD_PRELOAD", "LC_ALL", "TMPDIR", "PYTHONPATH",
             "PYTHONUNBUFFERED"}
    return {key: value for key, value in env.items() if key in names or key.startswith(prefixes)}


@contextlib.contextmanager
def box_lock(path=None):
    path = machine_lock() if path is None else path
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
