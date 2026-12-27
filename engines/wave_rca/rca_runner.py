"""Root-cause analysis from a passing and a failing waveform of the same test.

    python3 engines/wave_rca/rca_runner.py --pass P.fst --fail F.fst --top TOP RTL...

1. wave-mcp's `diff_waveforms` compares every register of the design and finds the first clock
   edge after which one holds the wrong value. Until then the runs were in the same state, so
   whatever went wrong did so in this cycle. (Combinational signals may differ earlier without
   any consequence, for example while in reset.)
2. From that register, `signal_fanin` leads back through the signals that already differed just
   before the edge, to one whose own inputs all agreed. Same inputs, different output: only the
   logic driving that signal can explain it, and the report names those source lines.

That argument needs every input. wave-mcp keeps one netlist per module, so it cannot see into
generate blocks or tell instances with different parameters apart. Its fan-in is therefore merged
with that of the elaborated design.

If the trail ends at an input of the design, the runs were given different stimulus and the RTL
has not been shown to be at fault.

`diff_waveforms` is never given an `after` time. wave-mcp 1.1.1 then forgets values that were set
earlier, and overlooks a signal that is wrong because it did not change.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

sys.path[:0] = [str(Path(__file__).resolve().parent)]
from pyslang import ast  # noqa: E402
from wave_mcp import server as wave_mcp  # noqa: E402
from wave_mcp.timeutil import format_fst_time  # noqa: E402

from elab import ElaborationError, elaborate, read_source  # noqa: E402
from rtl_mutate import Cone  # noqa: E402

LOGIC, STIMULUS = "logic", "stimulus"


class RcaError(Exception):
    pass


def _ask(tool, *args, **kwargs) -> dict:
    """Call a wave-mcp tool, turning its error replies into exceptions."""
    reply = tool(*args, **kwargs)
    if reply.get("status") == "error" or reply.get("error"):
        raise RcaError(f"wave-mcp {tool.__name__}: {reply.get('error', reply)}")
    return reply


@dataclass(frozen=True)
class Request:
    passing: Path
    failing: Path
    rtl: tuple  # sources of the failing design
    top: str
    clock: str = "clk"
    scope: Optional[str] = None  # where the top module sits in the waveform, default TOP.<top>
    params: dict = field(default_factory=dict)


class _Structure:
    """The elaborated design. Paths start at the top module."""

    def __init__(self, request: Request):
        paths = {p.name: p.resolve() for p in request.rtl}
        design = elaborate({n: read_source(p) for n, p in paths.items()}, request.top, request.params)
        cone = Cone(design)
        self.sources = cone.sources
        self.registers = cone.registers
        self.lines = {signal: {(str(paths[f]), n) for f, n in found} for signal, found in cone.lines.items()}
        self.inputs = {
            port.internalSymbol.hierarchicalPath
            for port in design.top.body.portList
            if isinstance(port, ast.PortSymbol) and port.direction == ast.ArgumentDirection.In
        }
        self.signals: set = set()

        def visit(node) -> None:
            if isinstance(node, (ast.NetSymbol, ast.VariableSymbol)):
                self.signals.add(node.hierarchicalPath)

        design.top.visit(visit)


class _Analysis:
    def __init__(self, request: Request, sessions: Path):
        self.request = request
        self.structure = _Structure(request)
        scope = request.scope or f"TOP.{request.top}"
        self.prefix = scope[: -len(request.top)]
        if scope != self.prefix + request.top:
            raise RcaError(f"scope '{scope}' does not end in the top module's name '{request.top}'")
        self.clock = f"{request.top}.{request.clock}"
        self.runs = [
            _ask(
                wave_mcp.prepare_session, str(fst.resolve()), out_dir=str(sessions / name), top=request.top,
                filelist=[str(p.resolve()) for p in request.rtl],
            )
            for name, fst in (("pass", request.passing), ("fail", request.failing))
        ]  # fmt: skip
        self.failing = self.runs[1]["session_id"]
        self.exponent = self.runs[1]["timescale_exp"]

    def close(self) -> None:
        for run in self.runs:
            wave_mcp.close_session(run["session_id"])

    def time(self, units: int) -> str:
        return format_fst_time(units, self.exponent)

    def values(self, paths: list, units: int) -> dict:
        """path -> (passing value, failing value) at one instant."""
        if not paths:
            return {}
        both = []
        for run in self.runs:
            reply = _ask(
                wave_mcp.signal_values, [self.prefix + p for p in paths], time=self.time(units),
                session_id=run["session_id"],
            )  # fmt: skip
            both.append({s["path"]: s.get("value") for s in reply["signals"]})
        return {p: (both[0].get(self.prefix + p), both[1].get(self.prefix + p)) for p in paths}

    def differences(self, signals: set, clock: Optional[str]) -> dict:
        fsts = [str(self.request.passing.resolve()), str(self.request.failing.resolve())]
        paths = sorted(self.prefix + s for s in signals)
        return _ask(wave_mcp.diff_waveforms, fsts, signals=paths, clock=clock and self.prefix + clock)

    def cycle(self, units: int) -> int:
        """Index, from 0, of the clock's rising edge at or next after an instant."""
        clock = self.prefix + self.clock
        reply = _ask(
            wave_mcp.sample_at_clock, [clock], clock=clock, end=self.time(units), limit=10_000_000,
            session_id=self.failing,
        )  # fmt: skip
        return sum(cycle["time_units"] < units for cycle in reply["cycles"])

    # -- following causes

    def _is_clock(self, path: str) -> bool:
        while path != self.clock:
            sources = self.structure.sources.get(path, ())
            if len(sources) != 1 or path in self.structure.registers:
                return False
            (path,) = sources
        return True

    def drivers(self, path: str) -> tuple:
        """The signals `path` is computed from, and the source lines that do it."""
        fanin = _ask(wave_mcp.signal_fanin, self.prefix + path, session_id=self.failing)
        located = _ask(wave_mcp.signal_drivers, self.prefix + path, session_id=self.failing)
        inputs = {p[len(self.prefix) :] for p in fanin.get("fan_in", [])} & self.structure.signals
        inputs |= self.structure.sources.get(path, set())
        if path not in self.structure.registers:
            inputs.discard(path)  # an always_comb block that builds a value up in steps
        lines = {(str(Path(d["file"]).resolve()), d["line"]) for d in located.get("drivers", [])}
        lines |= self.structure.lines.get(path, set())
        return sorted(p for p in inputs if not self._is_clock(p)), sorted(lines)

    def trace(self, start: str, shown: tuple, instant: int) -> list:
        """Roots behind one wrong signal, each with the trail that leads to it.

        `shown` is the signal's own (pass, fail) pair; everything behind it is compared at `instant`.
        """
        roots, waiting, seen = [], [([start], shown)], {start}
        while waiting:
            trail, own = waiting.pop(0)
            names, lines = self.drivers(trail[-1])
            inputs = self.values(names, instant)
            wrong = [p for p, (a, b) in inputs.items() if a != b]
            for path in wrong:
                if path not in seen:
                    seen.add(path)
                    waiting.append((trail + [path], inputs[path]))
            if not wrong:
                roots.append(
                    {
                        "signal": trail[-1],
                        "kind": STIMULUS if trail[-1] in self.structure.inputs else LOGIC,
                        "pass": own[0],
                        "fail": own[1],
                        "inputs": {p: b for p, (_, b) in inputs.items()},
                        "unseen": [p for p, values in inputs.items() if None in values],
                        "drivers": [{"file": f, "line": n, "code": _line(f, n)} for f, n in lines],
                        "trail": trail,
                    }
                )
        return roots

    def run(self) -> dict:
        registers = self.differences(self.structure.registers, self.clock)
        diff, state = registers, registers["first_divergence"] is not None
        if not state:  # no register ever goes wrong, so look at everything else
            diff = self.differences(self.structure.signals, None)
        report = {
            "passing": str(self.request.passing),
            "failing": str(self.request.failing),
            "coverage": diff["coverage"],
            "compared": diff["compared"],
            "first_divergence": None,
            "root_causes": [],
        }
        if diff["first_divergence"] is None:
            return report
        instant = diff["first_divergence"]["time_units"]
        first = [d for d in diff["diverging_signals"] if d["time_units"] == instant]
        report["first_divergence"] = {
            "cycle": self.cycle(instant),
            "time": self.time(instant),
            "state": state,
            "signals": [d["path"][len(self.prefix) :] for d in first],
            # wave-mcp lists the 50 earliest; more than that at one instant would be cut off
            "complete": len(first) < len(diff["diverging_signals"]) or "diverging_truncated" not in diff,
        }
        found: dict = {}
        for signal in first:
            path = signal["path"][len(self.prefix) :]
            for root in self.trace(path, (signal["value_a"], signal["value_b"]), max(instant - state, 0)):
                found.setdefault(root["signal"], root)
        report["root_causes"] = list(found.values())
        return report


def _line(file: str, number: int) -> str:
    lines = Path(file).read_text(encoding="utf-8", errors="replace").splitlines()
    return lines[number - 1].strip() if 0 < number <= len(lines) else ""


def analyse(request: Request) -> dict:
    with tempfile.TemporaryDirectory(prefix="wave_rca_") as sessions:
        try:
            analysis = _Analysis(request, Path(sessions))
        except ElaborationError as exc:
            raise RcaError(str(exc)) from None
        try:
            return analysis.run()
        finally:
            analysis.close()


def summary(report: dict) -> str:
    first = report["first_divergence"]
    if first is None:
        return f"no divergence in {report['compared']['signals']} signals ({report['coverage']} coverage)"
    what = "state goes wrong" if first["state"] else "signals differ, though no register does"
    lines = [f"cycle {first['cycle']} ({first['time']}): {what} in {', '.join(first['signals'])}"]
    for root in report["root_causes"]:
        lines.append(f"root cause: {root['signal']} is {root['fail']}, expected {root['pass']}")
        if root["kind"] == STIMULUS:
            lines.append("    an input of the design: the runs were given different stimulus")
        lines += [f"    {d['file']}:{d['line']}: {d['code']}" for d in root["drivers"]]
        if root["inputs"]:
            values = ", ".join(f"{p.rsplit('.', 1)[-1]}={v}" for p, v in root["inputs"].items())
            lines.append(f"    with the same inputs in both runs: {values}")
        if root["unseen"]:
            lines.append(f"    UNPROVEN, these inputs are not in the waveforms: {', '.join(root['unseen'])}")
    return "\n".join(lines)


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description="Waveform root-cause analysis")
    parser.add_argument("rtl", nargs="+", type=Path, help="sources of the failing design")
    parser.add_argument("--pass", dest="passing", required=True, type=Path)
    parser.add_argument("--fail", dest="failing", required=True, type=Path)
    parser.add_argument("--top", required=True)
    parser.add_argument("--clock", default="clk")
    parser.add_argument("--scope", help="where the top module sits in the waveform (default: TOP.<top>)")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = analyse(Request(args.passing, args.failing, tuple(args.rtl), args.top, args.clock, args.scope))
    except (RcaError, OSError) as exc:
        print(f"no analysis: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2) if args.json else summary(report))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
