#!/bin/sh
# Usage: run_hook.sh <claude|antigravity> <gate, relative to core/>
#
# Launches one Python gate and guarantees an answer the host will honour. A missing
# interpreter or a crash is an ordinary non-zero exit, which both hosts treat as
# "allow" by default, so every such case is converted into an explicit denial here.

host=$1
gate=$2

deny() {
    if [ "$host" = antigravity ]; then
        printf '{"decision":"deny","reason":"%s"}\n' "$1"
        exit 0
    fi
    printf '%s\n' "$1" >&2
    exit 2
}

core=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd) || deny "SiliconMoon: cannot locate core/; failing closed"

python=${SILICONMOON_PYTHON:-}
if [ -z "$python" ]; then
    python=$(command -v python3 || command -v python) || deny "SiliconMoon: no Python interpreter on PATH; failing closed"
fi

# -I ignores PYTHONPATH and the working directory, so a stray json.py cannot hijack a gate.
out=$("$python" -I "$core/$gate" --hook "$host")
status=$?

case "$host:$status" in
    claude:0)
        [ "$out" = allow ] || deny "SiliconMoon: gate gave no verdict; failing closed"
        exit 0
        ;;
    claude:2) exit 2 ;; # the gate already wrote its reason to stderr
    antigravity:0)
        [ -n "$out" ] || deny "SiliconMoon: gate gave no verdict; failing closed"
        printf '%s\n' "$out"
        exit 0
        ;;
    *) deny "SiliconMoon: gate could not run (exit $status); failing closed" ;;
esac
