"""PreToolUse gate: keep foundry PDK and NDA material out of prompts, files and network calls.

It scans every argument of every tool call, and also the contents of any file the call
would read, because on a hosted model reading a file is what discloses it. Denials name
the category and where it was found but never quote the match.

Open PDKs (sky130, gf180mcu, ihp-sg13g2, asap7, nangate45) are not matched. Compressed or
encrypted containers (.gz, .zip, most PDFs) are opaque to this scan.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Iterator, Optional

sys.path.append(str(Path(__file__).resolve().parent))
import hook_common as hc  # noqa: E402

_FOUNDRY = rb"(?:tsmc|samsung(?:\s+foundry)?|global\s?foundries|smic|umc|intel(?:\s+foundry)?|tower\s?semiconductor)"
_LEGEND = rb"(?:confidential|proprietary|restricted|(?:top\s+)?secret)"
_GAP = rb"[\s\W_]{1,12}"

# (category, cheap literals of which one must be present, pattern). All lowercase.
MARKERS = tuple(
    (category, anchors, re.compile(pattern))
    for category, anchors, pattern in (
        (
            "foundry confidentiality banner",
            (b"confidential", b"proprietary", b"restricted", b"secret"),
            rb"\b" + _FOUNDRY + rb"\b" + _GAP + rb"(?:(?:company|security|strictly)\s+)?" + _LEGEND + rb"\b"
            rb"|\b" + _LEGEND + rb"\b(?:" + _GAP + rb"\w+){0,4}?" + _GAP + rb"(?:of|to|by)\s+" + _FOUNDRY + rb"\b",
        ),
        (
            "confidentiality legend",
            (b"confidential",),
            rb"\bconfidential\s+(?:and|&)\s+proprietary\b|\bproprietary\s+(?:and|&)\s+confidential\b"
            rb"|\b(?:company|strictly)\s+confidential\b",
        ),
        (
            "NDA restriction",
            (b"nda", b"disclosure"),
            rb"\b(?:under|subject\s+to|covered\s+by|protected\s+by|bound\s+by)\s+(?:an?\s+|the\s+|our\s+)?"
            rb"(?:\w+\s+){0,2}?(?:nda\b|non-?\s?disclosure\s+agreement)"
            rb"|\bnda[\s_-]+(?:only|restricted|protected|required|confidential)\b",
        ),
        (
            "proprietary foundry cell, device or process name",
            (b"tcb", b"tphn", b"ts1n", b"ts5n", b"ts6n", b"cln", b"crn", b"_mac", b"ln"),
            rb"\btcb[nx]\d{1,2}[a-z]|\btphn\d{2}[a-z]|\bts[156]n\d{1,2}[a-z]|\bc[lr]n\d{2}(?:hp|lp|ff|ulp|g\b)"
            rb"|\bln\d{2}lp[pehu]\b|\b[np]ch_(?:[a-z0-9]{1,8}_)?mac\b",
        ),
        (
            "encrypted vendor IP",
            (b"pragma", b"cdnencstart"),
            rb"\bpragma\s+protect\s+(?:begin_protected|data_block|key_block|data_method)\b|[$]cdnencstart",
        ),
    )
)

_CHUNK = 1 << 20
_OVERLAP = 512
# These name files without emitting or transmitting their contents.
_NO_CONTENT = frozenset("ls stat test [ [[ rm rmdir mkdir touch chmod chown cd pushd popd which type du".split())
# These descend into directories and emit what they find.
_RECURSIVE = frozenset("grep egrep fgrep rg ag tar zip scp rsync cp".split())
# Text being replaced: letting it through is what allows a marker to be deleted.
_OUTGOING = frozenset({"old_string", "Target", "TargetContent"})


def scan_bytes(data: bytes) -> Optional[str]:
    """Category of the first marker in data, or None."""
    low = data.lower()
    views = [low]
    if b"\0" in low:
        views.append(low.replace(b"\0", b""))  # UTF-16 text
    for view in views:
        for category, anchors, pattern in MARKERS:
            if any(a in view for a in anchors) and pattern.search(view):
                return category
    return None


def scan_file(path: Path) -> Optional[str]:
    tail = b""
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(_CHUNK)
            if not chunk:
                return None
            found = scan_bytes(tail + chunk)
            if found:
                return found
            tail = chunk[-_OVERLAP:]


def _files(word: str, cwd: Optional[Path], recurse: bool) -> Iterator[Path]:
    if not word or len(word) > 4096 or "\0" in word:
        return
    for option in hc.expand(word, cwd):
        for path in hc.spellings(option, cwd)[:1]:
            if path.is_file():
                yield path
            elif recurse and path.is_dir():
                for here, subdirs, names in os.walk(path):
                    subdirs[:] = [d for d in subdirs if d not in (".git", "node_modules", ".venv")]
                    yield from (p for p in (Path(here, n) for n in names) if p.is_file())


def _sources(call: hc.Call) -> Iterator[tuple]:
    """(word, cwd, recurse) for each file operand whose contents the call would expose."""
    command = call.command
    if command is not None:
        for seg in hc.walk_shell(command, call.cwd):
            if seg.cmd not in _NO_CONTENT:
                for word in [*seg.args, *seg.inputs]:
                    yield word, seg.cwd, seg.cmd in _RECURSIVE
                    if "=" in word or "@" in word:  # --data=FILE, curl -d @FILE
                        yield re.split(r"[=@]+", word, maxsplit=1)[1].lstrip("@"), seg.cwd, False
    elif call.name not in hc.WRITE_FIELDS:
        for value in call.path_like_args():
            yield value, call.cwd, call.name in ("Grep", "grep_search")


def check(call: hc.Call) -> None:
    for key, value in hc.walk_strings(call.args):
        if key in _OUTGOING:
            continue
        found = scan_bytes(value.encode("utf-8", "surrogatepass"))
        if found:
            raise hc.Deny(f"PDK/NDA material ({found}) in the '{key}' argument of {call.name}. Remove it and retry.")
    for word, cwd, recurse in _sources(call):
        for path in _files(word, cwd, recurse):
            # The word itself was scanned above, but a glob or walk can reach a file with a marker in its name.
            found = scan_bytes(str(path).encode("utf-8", "surrogateescape")) or scan_file(path)
            if found:
                raise hc.Deny(
                    f"'{word}' contains PDK/NDA material ({found}). It must not be read into the model or "
                    "sent anywhere; ask a human for a sanitised copy."
                )


if __name__ == "__main__":
    sys.exit(hc.run_gate("pdk_dlp_guard", sys.argv[-1], check))
