"""Shift-left PPA proxy: what an RTL edit costs in area and logic depth, seconds after it is made.

    python3 engines/ppa_postsilicon/ppa_proxy.py measure --top TOP RTL...
    python3 engines/ppa_postsilicon/ppa_proxy.py diff --top TOP --baseline RTL... --candidate RTL...

Yosys maps the flattened design to NAND2, NOR2 and inverters. From that come

    cells    gates and flip-flops
    flops    flip-flops alone, and latches, which are nearly always a mistake
    area_ge  area in gate equivalents (one NAND2), from the weights below
    depth    gates on the longest path between registers or ports, a stand-in for the critical path

These are estimates before placement: no wires, no cell sizing, no library. They are only good for
comparing two versions of one design measured the same way. `diff` calls it a regression, and exits
with 1, if area or depth grows by more than 10 percent, or if there are more latches than before.

A design whose cost cannot be seen (black boxes, combinational loops) is refused, not measured.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Optional

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "wave_rca")]
import toolchain  # noqa: E402

MAX_INCREASE = 0.10
TIMEOUT = 300  # seconds per design
WORKERS = 3  # Yosys runs at a time, to stay small in memory

# Gate equivalents, from transistor counts of textbook static CMOS cells (NAND2 = 4 transistors).
_GATE_GE = {"$_NAND_": 1.0, "$_NOR_": 1.0, "$_NOT_": 0.5}
_FLOP_GE, _LATCH_GE = 5.0, 3.0
_RESET_GE, _ENABLE_GE, _LOAD_GE = 1.0, 2.5, 3.5  # set or reset, clock enable, asynchronous load
_STORAGE = re.compile(r"\$_(?P<sync>S?)(?P<load>AL)?(?P<kind>DFF|DLATCH)(?P<both>SR)?(?P<enable>C?E)?_(?P<pins>[PN01]+)_")
_IGNORED = ("$scopeinfo",)


class PpaError(Exception):
    pass


@dataclass(frozen=True)
class Ppa:
    cells: int
    flops: int
    latches: int
    area_ge: float
    depth: int


def _storage(kind: str) -> Optional[tuple]:
    """(is a latch, area) of a flip-flop or latch cell, None for anything else."""
    match = _STORAGE.fullmatch(kind)
    if match is None:
        return None
    latch = match["kind"] == "DLATCH"
    area = _LATCH_GE if latch else _FLOP_GE
    if match["both"]:
        area += 2 * _RESET_GE
    elif re.search("[01]", match["pins"]):
        area += _RESET_GE
    return latch, area + (_ENABLE_GE if match["enable"] else 0) + (_LOAD_GE if match["load"] else 0)


def measure(rtl: Iterable[Path], top: str, params: Optional[dict] = None) -> Ppa:
    files = " ".join(f'"{Path(p).resolve()}"' for p in rtl)
    with tempfile.TemporaryDirectory(prefix="ppa_proxy_") as work:
        stat, path = Path(work, "stat.json"), Path(work, "ltp.txt")
        script = [f"read_verilog -sv {files}", *(f"chparam -set {k} {v} {top}" for k, v in (params or {}).items())]
        script += [f"synth -flatten -top {top}", "abc -g cmos2", "opt_clean"]
        script += [f'tee -q -o "{stat}" stat -json', f'tee -q -o "{path}" ltp -noff']
        try:
            run = subprocess.run(
                [toolchain.tool("yosys"), "-q", "-p", "; ".join(script)], capture_output=True, text=True, timeout=TIMEOUT
            )
        except subprocess.TimeoutExpired:
            raise PpaError(f"{top}: synthesis took more than {TIMEOUT} s") from None
        if run.returncode:
            raise PpaError(f"{top}: yosys: {run.stderr.strip()[-400:]}")
        counts = json.loads(stat.read_text())["design"]["num_cells_by_type"]
        longest = path.read_text()
    if "Detected loop" in longest:
        raise PpaError(f"{top} has a combinational loop, so it has no longest path")
    length = re.search(r"\(length=(\d+)\)", longest)
    cells = flops = latches = 0
    area = 0.0
    for kind, count in counts.items():
        if kind in _IGNORED:
            continue
        storage = _storage(kind)
        if storage is None and kind not in _GATE_GE:
            raise PpaError(f"{top} contains {count} x {kind.lstrip(chr(92))}, whose cost is unknown")
        cells += count
        if storage:
            latches, flops = latches + count * storage[0], flops + count * (not storage[0])
        area += count * (storage[1] if storage else _GATE_GE[kind])
    return Ppa(cells, flops, latches, round(area, 1), int(length[1]) if length else 0)


def compare(baseline: Ppa, candidate: Ppa, max_increase: float = MAX_INCREASE) -> dict:
    """What the candidate costs relative to the baseline, and which of that is a regression."""
    before, after = asdict(baseline), asdict(candidate)
    change = {k: round(after[k] / before[k] - 1, 4) if before[k] else None for k in before}
    regressions = [
        f"{name} {before[key]} -> {after[key]}" + (f" ({change[key]:+.1%})" if before[key] else "")
        for key, name in (("area_ge", "area"), ("depth", "depth"))
        if after[key] > before[key] * (1 + max_increase)
    ]
    if candidate.latches > baseline.latches:
        regressions.append(f"latches {baseline.latches} -> {candidate.latches}")
    return {
        "baseline": before,
        "candidate": after,
        "change": change,  # as a fraction, None if the baseline has none
        "max_increase": max_increase,
        "regressions": regressions,
        "verdict": "REGRESSION" if regressions else "OK",
    }


def diff(
    baseline: Iterable[Path], candidate: Iterable[Path], top: str, params: Optional[dict] = None,
    max_increase: float = MAX_INCREASE,
) -> dict:  # fmt: skip
    with ThreadPoolExecutor(2) as pool:
        return compare(*pool.map(lambda rtl: measure(rtl, top, params), (baseline, candidate)), max_increase)


def table(comparison: dict) -> str:
    lines = [f"{'':<10}{'baseline':>10}{'candidate':>11}{'change':>9}"]
    for key, before in comparison["baseline"].items():
        change = comparison["change"][key]
        shown = "" if change is None else f"{change:+.1%}"
        lines.append(f"{key:<10}{before:>10}{comparison['candidate'][key]:>11}{shown:>9}")
    return "\n".join([*lines, f"{comparison['verdict']} {'; '.join(comparison['regressions'])}".strip()])


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description="Pre-layout PPA proxy")
    commands = parser.add_subparsers(dest="action", required=True)
    one = commands.add_parser("measure", help="cost of one design")
    one.add_argument("rtl", nargs="+", type=Path)
    two = commands.add_parser("diff", help="cost of an edit; exit status 1 if it is a regression")
    two.add_argument("--baseline", nargs="+", type=Path, required=True)
    two.add_argument("--candidate", nargs="+", type=Path, required=True)
    two.add_argument("--max-increase", type=float, default=MAX_INCREASE, help="as a fraction (default: %(default)s)")
    for cli in (one, two):
        cli.add_argument("--top", required=True)
        cli.add_argument("--param", action="append", default=[], metavar="NAME=VALUE")
        cli.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        params = dict(p.split("=", 1) for p in args.param)
        if args.action == "measure":
            result = asdict(measure(args.rtl, args.top, params))
            print(json.dumps(result, indent=2) if args.json else "\n".join(f"{k:<10}{v:>10}" for k, v in result.items()))
            return 0
        result = diff(args.baseline, args.candidate, args.top, params, args.max_increase)
    except (PpaError, toolchain.MissingTool, OSError, ValueError) as exc:
        print(f"no measurement: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2) if args.json else table(result))
    return 1 if result["regressions"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
