#!/usr/bin/env bash
# Shared shell entry point. The Python supervisor owns the lock and the child
# process groups so signal handling and timeout cleanup share one lifecycle.
experiment_require() {
    command -v "$1" >/dev/null 2>&1 || {
        printf 'Required command is unavailable: %s\n' "$1" >&2
        return 1
    }
}

experiment_main() {
    local group=$1 directory interpreter
    shift
    directory=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
    interpreter=${EXPERIMENT_PYTHON:-python3}
    experiment_require "$interpreter"
    export LC_ALL=C PYTHONUNBUFFERED=1
    exec "$interpreter" -B "$directory/suite.py" "$group" "$@"
}
