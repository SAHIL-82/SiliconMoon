"""PreToolUse gate: agents may read the referees but never change them.

Referees are the files that decide whether a design is right: golden references,
scoreboards and formal constraints. The evidence the other gates rely on (Stage-0 lint
records and oracle receipts) is locked too, since one Write call could otherwise forge it.

So are the gates themselves and the files that wire them in. To propose a change, an agent
can work on a copy outside this repository; a human installs the result.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
import hook_common as hc  # noqa: E402

LOCKED = (
    ("golden_ref",),
    ("scoreboards",),
    ("formal", "constraints"),
    (".siliconmoon",),
    ("okf", "receipts"),
)
# Locked only inside this repository (worktrees below it included), so that drafts
# elsewhere and the user's own ~/.claude/settings.json are left alone.
SELF = (
    ("core", "hooks"),
    (".claude", "settings.json"),
    (".claude", "settings.local.json"),
    (".agents", "hooks.json"),
)


def _parts(path: Path) -> tuple:
    # Casefolded because the default macOS filesystem ignores case.
    return tuple(p.casefold() for p in str(path).replace("\\", "/").split("/") if p)


def _contains(parts: tuple, runs: tuple) -> bool:
    return any(parts[i : i + len(run)] == run for run in runs for i in range(len(parts) - len(run) + 1))


def is_locked(path: Path) -> bool:
    parts, root = _parts(path), _parts(hc.ROOT)
    return _contains(parts, LOCKED) or (parts[: len(root)] == root and _contains(parts[len(root) :], SELF))


def _spelled(runs: tuple) -> str:
    return "(?:" + "|".join("/+".join(map(re.escape, run)) for run in runs) + r")(?![\w.-])"


GUARD = hc.Guard(
    owns=is_locked,
    pattern=re.compile(
        r"(?<![\w.-])" + _spelled(LOCKED)
        # Relative, or absolute within this repository.
        + r"|(?<![\w./~-])(?:\./)*(?:" + re.escape(str(hc.ROOT)) + r"/+)?" + _spelled(SELF),
        re.I,
    ),
)
ADVICE = (
    "Golden references, scoreboards, formal constraints, verification evidence and these gates are read-only "
    "to agents. Fix the design, or ask a human to make this change."
)


def check(call: hc.Call) -> None:
    command = call.command
    if command is not None:
        problem = hc.shell_mutation(command, call.cwd, GUARD)
        if problem:
            raise hc.Deny(f"{problem}. {ADVICE}")
        return
    target = call.write_target
    if target is not None:
        if GUARD.covers(target, call.cwd):
            raise hc.Deny(f"{call.name} targets '{target}'. {ADVICE}")
        return
    if call.name in hc.READ_TOOLS:
        return
    for value in call.path_like_args():  # MCP and future tools: unknown means it may write
        if len(value) < 4096 and "\0" not in value and GUARD.covers(value, call.cwd):
            raise hc.Deny(f"{call.name} is not a known read-only tool and it names '{value}'. {ADVICE}")


if __name__ == "__main__":
    sys.exit(hc.run_gate("referee_lock", sys.argv[-1], check))
