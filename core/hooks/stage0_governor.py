"""PreToolUse gate: no heavy formal or regression run until Verilator lint is clean.

`python3 core/hooks/stage0_governor.py lint [--top T] FILE...` runs `verilator --lint-only
-Wall`. Only a run with zero warnings is recorded, together with a hash of every file it
depended on. The gate then allows `sby` or a regression when every RTL file that run needs
is covered by a record whose hashes still match, so any later edit closes the gate again.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Optional

sys.path.append(str(Path(__file__).resolve().parent))
import hook_common as hc  # noqa: E402

RECORDS = hc.ROOT / ".siliconmoon" / "stage0"
SOURCES = {".v", ".sv"}
HEADERS = {".vh", ".svh"}
RTL = SOURCES | HEADERS
LINT = "python3 core/hooks/stage0_governor.py lint"

SBY = frozenset({"sby", "symbiyosys"})
OTHER_FORMAL = frozenset({"yosys-smtbmc", "jg", "jaspergold", "vcf"})
_FORMAL_WORD = re.compile(
    r"(?<![\w.-])(?:" + "|".join(map(re.escape, sorted(SBY | OTHER_FORMAL))) + r")(?![\w.-])"
)
_REGRESSION = re.compile(r"^run_benchmark\.py$|(?<![a-z])regress(?:ion)?s?(?![a-z])", re.I)
_INTERPRETER = re.compile(r"python[\d.]*|uv|poetry|perl|tclsh|make|gmake|ninja|just|npm|tox|nox")
# Commands that may name a formal tool or regression script without running it.
_INERT = hc.READ_ONLY - SBY | frozenset(
    "git pip pip3 brew apt apt-get dnf yum conda find sed awk mkdir touch rm cp mv ln chmod tee vim nano code open".split()
)


# --------------------------------------------------------------------------- lint records


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rtl_tree(root: Path) -> list:
    """Every RTL file under root, skipping tool output (sby work dirs hold RTL copies)."""
    found = []
    for here, subdirs, files in os.walk(root):
        if "config.sby" in files:
            subdirs[:] = []
            continue
        subdirs[:] = [
            d for d in subdirs if d not in (".git", ".venv", ".siliconmoon", "node_modules", "obj_dir", "work")
        ]
        found += [Path(here, f).resolve() for f in files if Path(f).suffix.lower() in RTL]
    return sorted(found)


def _headers(tree: Iterable[Path]) -> set:
    """Header files, plus any source file that something pulls in with `include."""
    tree = list(tree)
    included = set()
    for path in tree:
        for name in re.findall(rb'`include\s+"([^"]+)"', path.read_bytes()):
            included.add(os.path.basename(name.decode("utf-8", "replace")))
    return {p for p in tree if p.suffix.lower() in HEADERS or p.name in included}


def lint(files: list, top: Optional[str], includes: list, defines: list) -> int:
    sources = [Path(f).resolve() for f in files]
    for path in sources:
        if path.suffix.lower() not in RTL or not path.is_file():
            # Also refuses .vlt files and flags such as -Wno-*, which would hide warnings.
            print(f"stage0: '{path.name}' is not an existing Verilog/SystemVerilog file", file=sys.stderr)
            return 1
    verilator = shutil.which("verilator")
    if verilator is None:
        print("stage0: verilator is not installed, so lint cannot pass", file=sys.stderr)
        return 1

    # Hash before linting: a file edited while Verilator runs then fails the later check.
    record = {str(p): digest(p) for p in {*sources, *_headers([*rtl_tree(hc.ROOT), *sources])}}
    argv = [verilator, "--lint-only", "-Wall"]
    argv += ["--top-module", top] if top else []
    argv += [f"-I{d}" for d in includes] + [f"-D{d}" for d in defines] + [str(p) for p in sources]
    run = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    sys.stdout.write(run.stdout)
    if run.returncode != 0 or re.search(r"%(Warning|Error)", run.stdout):
        print("stage0: FAILED, lint must finish with zero warnings", file=sys.stderr)
        return 1

    RECORDS.mkdir(parents=True, exist_ok=True)
    name = hashlib.sha256("\n".join(sorted(map(str, sources))).encode()).hexdigest()[:16]
    partial = RECORDS / f".{name}.tmp"
    partial.write_text(json.dumps({"files": record, "command": argv}, indent=2))
    os.replace(partial, RECORDS / f"{name}.json")
    print(f"stage0: PASSED, {len(sources)} file(s) recorded")
    return 0


def clean_files() -> set:
    """Files covered by a lint record in which nothing has changed since."""
    clean: set = set()
    current: dict = {}
    for record in sorted(RECORDS.glob("*.json")):
        try:
            files = json.loads(record.read_text())["files"].items()
        except (ValueError, KeyError, AttributeError):
            continue  # an unreadable record proves nothing
        for name, _ in files:
            if name not in current:
                current[name] = digest(Path(name)) if Path(name).is_file() else None
        if all(current[name] == expected for name, expected in files):
            clean.update(Path(name) for name, _ in files)
    return clean


def require_clean(needed: Iterable[Path], what: str) -> None:
    needed = sorted(set(needed))
    if not needed:
        raise hc.Deny(f"{what} has no RTL that Stage-0 could have linted")
    dirty = [p for p in needed if p not in clean_files()]
    if dirty:
        names = [os.path.relpath(p, hc.ROOT) for p in dirty]
        shown = " ".join(names[:8]) + (f" (+{len(names) - 8} more)" if len(names) > 8 else "")
        raise hc.Deny(
            f"{what} needs a zero-warning Verilator lint of its current RTL first. Not clean: {shown}. "
            f"Run `{LINT} [--top TOP] FILES...` from the repository root, fix every warning, then retry."
        )


# ---------------------------------------------------------------------------- .sby files


def sby_sources(config: Path, cwd: Path) -> set:
    """RTL files a .sby job reads. Refuses anything whose sources cannot be pinned down."""
    needed: set = set()
    section = ""
    for raw in config.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if "--pycode-begin--" in line:
            raise hc.Deny(f"{config.name} generates its contents with pycode, so its RTL cannot be checked")
        header = re.fullmatch(r"\[(.*)\]", line)
        if header:
            section = header.group(1).strip()
            if section.startswith("file ") and Path(section[5:].strip()).suffix.lower() in RTL:
                raise hc.Deny(f"{config.name} embeds RTL inline; move it to a file so it can be linted")
            continue
        if not line or line.startswith("#"):
            continue
        words = re.sub(r"^~?[\w ~]+:\s+", "", line).split()  # drop a leading task tag
        if section == "script":
            for word in words:
                if Path(word).suffix.lower() in RTL and re.search(r"^[/~]|\.\.|\$", word):
                    raise hc.Deny(f"{config.name} reads '{word}' from outside its [files] section")
        elif section == "files" and words:
            source = words[-1]
            found = {
                p.resolve()
                for base in (cwd, config.parent)
                for p in [base / os.path.expanduser(source)]
                if p.exists()
            }
            if not found:
                raise hc.Deny(f"{config.name} lists '{source}', which cannot be found")
            for path in found:
                if path.is_dir():
                    needed.update(rtl_tree(path))
                elif path.suffix.lower() in RTL:
                    needed.add(path)
    return needed


# --------------------------------------------------------------------------------- gate


def _check_sby(seg: hc.Segment) -> None:
    configs = [a for a in seg.args if a.endswith(".sby")]
    if not configs:
        if seg.args and all(a in ("--version", "--help", "-h") for a in seg.args):
            return
        raise hc.Deny("sby was started without a .sby file, so its RTL cannot be checked")
    for name in configs:
        if seg.cwd is None and not os.path.isabs(name):
            raise hc.Deny(f"cannot tell which directory '{name}' is in; use a plain `cd` or an absolute path")
        config = (seg.cwd or hc.ROOT) / os.path.expanduser(name)
        if not config.is_file():
            raise hc.Deny(f"'{name}' cannot be found, so its RTL cannot be checked")
        require_clean(sby_sources(config, seg.cwd or config.parent), f"sby {name}")


def _runs_regression(seg: hc.Segment) -> bool:
    if {"--help", "-h"} & set(seg.args):
        return False
    if _REGRESSION.search(seg.cmd):
        return True
    if not (_INTERPRETER.fullmatch(seg.cmd) or seg.cmd in hc.SHELLS):
        return False
    return any(_REGRESSION.search(os.path.basename(a)) for a in seg.args if not a.startswith("-"))


def _make_runs_formal(seg: hc.Segment) -> bool:
    if seg.cmd not in ("make", "gmake") or seg.cwd is None:
        return False
    goals = [a for a in seg.args if not a.startswith("-") and "=" not in a]
    if goals and all(g in ("lint", "clean", "distclean", "help") for g in goals):
        return False
    where = seg.cwd
    if "-C" in seg.args[:-1]:
        where = where / seg.args[seg.args.index("-C") + 1]
    names = ["GNUmakefile", "makefile", "Makefile"]
    if "-f" in seg.args[:-1]:
        names = [seg.args[seg.args.index("-f") + 1]]
    return any(
        _FORMAL_WORD.search((where / n).read_text(errors="replace")) for n in names if (where / n).is_file()
    )


def check(call: hc.Call) -> None:
    command = call.command
    if command is None:
        return
    for seg in hc.walk_shell(command, call.cwd):
        if seg.cmd in SBY:
            _check_sby(seg)
        elif seg.cmd in OTHER_FORMAL or _runs_regression(seg) or _make_runs_formal(seg):
            tree = [p for p in rtl_tree(hc.ROOT) if p.suffix.lower() in SOURCES]
            require_clean(tree, f"'{seg.cmd}' (full formal/regression run)")
        elif seg.cmd in _INERT or seg.args[:2] == ["-m", "pip"] or hc.is_harness_cli(seg):
            continue
        elif any(_FORMAL_WORD.search(w) for w in seg.args) or (
            seg.stdin and seg.cmd not in hc.SHELLS and _FORMAL_WORD.search(seg.stdin)
        ):
            raise hc.Deny(
                f"'{seg.cmd}' appears to launch a formal tool indirectly, so its RTL cannot be checked. "
                "Run `sby FILE.sby` directly."
            )


def main(argv: list) -> int:
    if argv[:1] == ["--hook"]:
        return hc.run_gate("stage0_governor", argv[-1], check)
    parser = argparse.ArgumentParser(description="Stage-0 lint gate")
    commands = parser.add_subparsers(dest="action", required=True)
    cli = commands.add_parser("lint", help="lint RTL and record a zero-warning pass")
    cli.add_argument("--top")
    cli.add_argument("-I", dest="includes", action="append", default=[])
    cli.add_argument("-D", dest="defines", action="append", default=[])
    cli.add_argument("files", nargs="+")
    args = parser.parse_args(argv)
    return lint(args.files, args.top, args.includes, args.defines)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
