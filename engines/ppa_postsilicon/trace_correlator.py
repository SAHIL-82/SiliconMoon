"""Finds the RTL driver behind a failure of real silicon, of which only a few signals can be seen.

    python3 engines/ppa_postsilicon/trace_correlator.py TRACE --top TOP [--reference TRACE] --rtl RTL...

There is no waveform of a chip. There is a capture of at most 8 signals, some of them pins and some
from an on-chip trace buffer, and ideally the same signals of a run that is known to be right. What
can be said about all others follows from the RTL: if an AND gate gives 1, all its inputs are 1.
Such implications are applied to every gate in every cycle, forwards and backwards, until nothing
new follows. If a gate then contradicts itself, the RTL cannot behave as the trace says.

    the silicon trace contradicts the RTL    the chip does not do what its netlist says: SILICON
    only the reference contradicts it        the chip does, but the netlist is wrong: DESIGN
    neither does                             too little was visible to tell: INCONCLUSIVE

Every signal in the fan-in cone of the failing ones is then a candidate. The logic that drives it
is taken out, so that it may have any value, and the implications are applied again. A trace that
still contradicts the RTL cannot be explained by this signal, whatever its driver might do, so it
is exonerated. That is a proof, provided there is a single faulty driver. Suspects whose driver
only has to be wrong in one cycle rank before those that must be wrong repeatedly, then the ones
closer to the failure come first.

The reverse is not a proof. Implications do not find every contradiction, so a suspect may turn out
to be innocent. Signals that are the same net (aliases) cannot be told apart and are one candidate.

Without a reference, the capture can say what a tester does: `"fail": {"cycle": 283, "expected":
{"w_vld": 0}}`, the first cycle with wrong outputs. Then only the pins until there are known to be
right, which leaves more suspects.

The design must have one clock. A row holds the values just before the active edge of its cycle.
"""
from __future__ import annotations

import argparse
import csv
import functools
import itertools
import json
import subprocess
import sys
import tempfile
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "wave_rca")]
from wave_mcp import server as wave_mcp  # noqa: E402

import toolchain  # noqa: E402
from elab import ElaborationError, elaborate, read_source  # noqa: E402
from rtl_mutate import Cone  # noqa: E402

MAX_SIGNALS = 8  # what fits in a trace buffer next to the pins
MAX_CYCLES = 256
DESIGN, SILICON, INCONCLUSIVE = "DESIGN", "SILICON", "INCONCLUSIVE"


class CorrelationError(Exception):
    pass


# --------------------------------------------------------------------------------- captures


@dataclass(frozen=True)
class Capture:
    rows: dict  # cycle -> {signal: value, or None where it was not captured}
    signals: tuple
    clock: str = "clk"
    constants: dict = field(default_factory=dict)  # signals that kept one value all along, e.g. reset
    fail: Optional[dict] = None  # the first cycle with wrong outputs, as a tester reports it

    @staticmethod
    def load(path: Path, clock: Optional[str] = None, constants: Optional[dict] = None) -> "Capture":
        """JSON with `signals` and `samples`, or CSV with a `cycle` column and one per signal.

        Values are integers, or strings such as "0x1f", "0b11" and "x" for unknown."""
        try:
            if path.suffix.lower() == ".csv":
                table = list(csv.reader(path.read_text().splitlines()))
                header, samples, stored = table[0], table[1:], {}
            else:
                stored = json.loads(path.read_text())
                header, samples = ["cycle", *stored["signals"]], stored["samples"]
            if header[0] != "cycle" or any(len(row) != len(header) for row in samples):
                raise ValueError("every row needs a cycle and one value per signal")
            rows = {int(row[0]): dict(zip(header[1:], map(_value, row[1:]))) for row in samples}
            held = {k: _value(v) for k, v in (stored.get("constants", {}) if constants is None else constants).items()}
            fail = stored.get("fail")
            if fail is not None:
                fail = {"cycle": int(fail["cycle"]), "expected": {k: _value(v) for k, v in fail["expected"].items()}}
        except (KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
            raise CorrelationError(f"{path.name} is not a trace capture: {exc}") from None
        cycles = list(rows)
        if len(rows) != len(samples) or not rows or cycles != list(range(cycles[0], cycles[0] + len(cycles))):
            raise CorrelationError(f"{path.name}: cycles must be consecutive")
        if len(rows) > MAX_CYCLES:
            raise CorrelationError(f"{path.name}: {len(rows)} cycles, more than the {MAX_CYCLES} supported")
        signals = tuple(header[1:])
        if not 1 <= len(signals) <= MAX_SIGNALS or len(set(signals)) != len(signals):
            raise CorrelationError(f"{path.name}: needs 1 to {MAX_SIGNALS} different signals, has {len(signals)}")
        return Capture(rows, signals, clock or stored.get("clock", "clk"), held, fail)

    @property
    def first(self) -> int:
        return next(iter(self.rows))


def _value(text) -> Optional[int]:
    if text is None or isinstance(text, str) and text.strip().lower() in ("", "x"):
        return None
    if isinstance(text, bool) or not isinstance(text, (int, str)):
        raise ValueError(f"not a value: {text!r}")
    return int(text, 0) if isinstance(text, str) else text


# ---------------------------------------------------------------------------------- netlist

# Every gate as a function of its inputs, in the order given.
_GATES = {
    "$_BUF_": ("A", lambda a: a),
    "$_NOT_": ("A", lambda a: not a),
    "$_AND_": ("AB", lambda a, b: a and b),
    "$_NAND_": ("AB", lambda a, b: not (a and b)),
    "$_OR_": ("AB", lambda a, b: a or b),
    "$_NOR_": ("AB", lambda a, b: not (a or b)),
    "$_XOR_": ("AB", lambda a, b: a != b),
    "$_XNOR_": ("AB", lambda a, b: a == b),
    "$_ANDNOT_": ("AB", lambda a, b: a and not b),
    "$_ORNOT_": ("AB", lambda a, b: a or not b),
    "$_MUX_": ("ABS", lambda a, b, s: b if s else a),
    "$_NMUX_": ("ABS", lambda a, b, s: not (b if s else a)),
}
_REGISTER = "$_DFF_P_"
_IGNORED = ("$scopeinfo",)
_X = 2


@functools.lru_cache(maxsize=None)
def _implied(kind: str, known: tuple) -> Optional[tuple]:
    """What the pins (inputs, then output) of a gate must be, given what is known. None if impossible."""
    inputs, function = _GATES[kind]
    rows = [(*bits, int(function(*bits))) for bits in itertools.product((0, 1), repeat=len(inputs))]
    rows = [row for row in rows if all(k in (_X, v) for k, v in zip(known, row))]
    if not rows:
        return None
    return tuple(column[0] if len(set(column)) == 1 else _X for column in zip(*rows))


class Netlist:
    """The design as single-bit gates and registers, with the names of the RTL still in place."""

    def __init__(self, rtl: Iterable[Path], top: str, params: dict):
        files = " ".join(f'"{Path(p).resolve()}"' for p in rtl)
        with tempfile.TemporaryDirectory(prefix="postsilicon_") as work:
            out = Path(work, "netlist.json")
            script = [f"read_verilog -sv {files}", *(f"chparam -set {k} {v} {top}" for k, v in params.items())]
            # No optimization beyond removing dead logic: it would merge signals that the RTL keeps apart.
            script += [f"hierarchy -check -top {top}", "proc", "flatten", "memory_map", "async2sync", "dffunmap"]
            script += ["techmap", "opt_clean", f'write_json "{out}"']
            run = subprocess.run([toolchain.tool("yosys"), "-q", "-p", "; ".join(script)], capture_output=True, text=True)
            if run.returncode:
                raise CorrelationError(f"yosys: {run.stderr.strip()[-400:]}")
            module = json.loads(out.read_text())["modules"][top]
        self.nets = {name: tuple(net["bits"]) for name, net in module["netnames"].items() if not net["hide_name"]}
        ports = {name: port["direction"] for name, port in module["ports"].items()}
        self.outputs = {name for name, direction in ports.items() if direction == "output"}
        self.inputs = {bit for name, direction in ports.items() if direction == "input" for bit in self.nets[name]}
        self.gates: list = []  # (kind, pins), the output last
        self.registers: list = []  # (d, q)
        clocks = set()
        for name, cell in module["cells"].items():
            kind, pins = cell["type"], {port: bits[0] for port, bits in cell["connections"].items() if bits}
            if kind in _IGNORED:
                continue
            if kind == _REGISTER:
                clocks.add(pins["C"])
                self.registers.append((pins["D"], pins["Q"]))
            elif kind in _GATES:
                self.gates.append((kind, (*(pins[p] for p in _GATES[kind][0]), pins["Y"])))
            else:
                raise CorrelationError(f"{name} is a {kind}, which this analysis cannot follow")
        if len(clocks) > 1:
            raise CorrelationError("the design has more than one clock")
        self.attached: dict = {}  # bit -> gates it is a pin of
        for index, (_, pins) in enumerate(self.gates):
            for bit in set(pins):
                self.attached.setdefault(bit, []).append(index)
        self.into: dict = {}  # d -> [q]
        self.out_of = {q: d for d, q in self.registers}
        for d, q in self.registers:
            self.into.setdefault(d, []).append(q)

    def bits(self, name: str) -> tuple:
        """The nets of a signal, lowest bit first. Elements of an array have names of their own."""
        if name in self.nets:
            return self.nets[name]
        found = [bits for net, bits in self.nets.items() if net.startswith(f"{name}[")]
        if not found:
            raise CorrelationError(f"the netlist has no signal '{name}'")
        return tuple(bit for bits in found for bit in bits)

    def contradicts(
        self, facts: dict, cycles: int, freed: frozenset = frozenset(), when: Optional[range] = None
    ) -> Optional[int]:
        """The cycle of a contradiction between `facts` ({(bit, cycle): value}) and the RTL, or None if
        implications find none. The logic driving the `freed` bits is ignored, always or in cycles `when`."""
        known: dict = {}
        waiting: deque = deque()

        def learn(bit, cycle: int, value: int) -> bool:
            if bit in ("0", "1"):
                return value == int(bit)
            old = known.get((bit, cycle))
            if old is None and bit not in ("x", "z"):
                known[bit, cycle] = value
                waiting.append((bit, cycle))
            return old in (None, value)

        def value_of(bit, cycle: int) -> int:
            return int(bit) if bit in ("0", "1") else known.get((bit, cycle), _X)

        def free(bit, cycle: int) -> bool:
            return bit in freed and (when is None or cycle in when)

        def apply(index: int, cycle: int) -> bool:
            kind, pins = self.gates[index]
            if free(pins[-1], cycle):
                return True
            now = tuple(value_of(bit, cycle) for bit in pins)
            implied = _implied(kind, now)
            return implied is not None and all(
                learn(bit, cycle, new) for bit, old, new in zip(pins, now, implied) if old != new
            )

        for (bit, cycle), value in facts.items():
            if not learn(bit, cycle, value):
                return cycle
        for index in {i for constant in ("0", "1") for i in self.attached.get(constant, ())}:
            for cycle in range(cycles):
                if not apply(index, cycle):
                    return cycle
        for constant in ("0", "1"):
            for q in self.into.get(constant, ()):
                for cycle in range(1, cycles):
                    if not free(q, cycle) and not learn(q, cycle, int(constant)):
                        return cycle
        while waiting:
            bit, cycle = waiting.popleft()
            value = known[bit, cycle]
            for index in self.attached.get(bit, ()):
                if not apply(index, cycle):
                    return cycle
            if cycle + 1 < cycles:
                for q in self.into.get(bit, ()):
                    if not free(q, cycle + 1) and not learn(q, cycle + 1, value):
                        return cycle + 1
            if bit in self.out_of and cycle > 0 and not free(bit, cycle):
                if not learn(self.out_of[bit], cycle - 1, value):
                    return cycle
        return None

    def single_cycles(self, facts: dict, cycles: int, freed: frozenset, among: Optional[range] = None) -> list:
        """The cycles in which freeing the bits is enough, all by itself, to remove the contradiction."""
        among = range(cycles) if among is None else among
        # Freeing a signal in fewer cycles can only leave more contradictions, so halves can be ruled out.
        if self.contradicts(facts, cycles, freed, among) is not None:
            return []
        if len(among) == 1:
            return list(among)
        middle = len(among) // 2
        return [c for half in (among[:middle], among[middle:]) for c in self.single_cycles(facts, cycles, freed, half)]


# --------------------------------------------------------------------------------- the cone


class _Cone:
    """Who drives whom, according to both wave-mcp and the elaborated design.

    Neither is enough: see engines/wave_rca/rca_runner.py. Names start below the top module."""

    def __init__(self, rtl: Iterable[Path], top: str, params: dict, work: Path):
        paths = {Path(p).name: Path(p).resolve() for p in rtl}
        self._top, self._paths = top, paths
        try:
            self._cone = Cone(elaborate({name: read_source(p) for name, p in paths.items()}, top, params))
        except ElaborationError as exc:
            raise CorrelationError(str(exc)) from None
        self._known = {name for signal, inputs in self._cone.sources.items() for name in (signal, *inputs)}
        reply = _ask(wave_mcp.open_static_session, str(work), top=top, filelist=[str(p) for p in paths.values()])
        self._session = reply["session_id"]

    def close(self) -> None:
        wave_mcp.close_session(self._session)

    def inputs(self, name: str) -> list:
        path = f"{self._top}.{name}"
        reply = _ask(wave_mcp.signal_fanin, path, session_id=self._session)
        found = set(reply.get("fan_in", [])) & self._known | self._cone.sources.get(path, set())
        return sorted(p[len(self._top) + 1 :] for p in found - {path})

    def drivers(self, name: str) -> list:
        path = f"{self._top}.{name}"
        reply = _ask(wave_mcp.signal_drivers, path, session_id=self._session)
        lines = {(str(Path(d["file"]).resolve()), d["line"]) for d in reply.get("drivers", [])}
        lines |= {(str(self._paths[f]), n) for f, n in self._cone.lines.get(path, ())}
        return [{"file": f, "line": n, "code": _line(f, n)} for f, n in sorted(lines)]

    def trails(self, starts: Iterable[str]) -> dict:
        """Every signal of the cone -> a shortest way there from one of `starts`."""
        found = {name: [name] for name in starts}
        waiting = deque(found)
        while waiting:
            name = waiting.popleft()
            for source in self.inputs(name):
                if source not in found:
                    found[source] = [*found[name], source]
                    waiting.append(source)
        return found


def _ask(tool, *args, **kwargs) -> dict:
    reply = tool(*args, **kwargs)
    if reply.get("status") == "error" or reply.get("error"):
        raise CorrelationError(f"wave-mcp {tool.__name__}: {reply.get('error', reply)}")
    return reply


def _line(file: str, number: int) -> str:
    lines = Path(file).read_text(encoding="utf-8", errors="replace").splitlines()
    return lines[number - 1].strip() if 0 < number <= len(lines) else ""


# ------------------------------------------------------------------------------- correlation


def _facts(netlist: Netlist, capture: Capture) -> dict:
    """{(bit, row): value} of everything a capture shows."""
    facts = {}
    for index, row in enumerate(capture.rows.values()):
        for signal, value in {**capture.constants, **row}.items():
            bits = netlist.bits(signal)
            if value is None:
                continue
            if not 0 <= value < 1 << len(bits):
                raise CorrelationError(f"{signal} has {len(bits)} bits, so it cannot be {value}")
            facts.update(((bit, index), value >> n & 1) for n, bit in enumerate(bits))
    return facts


def _tester_reference(netlist: Netlist, silicon: Capture) -> Capture:
    """What the run should have looked like, as far as a tester that only sees the pins can know."""
    cycle, expected = silicon.fail["cycle"], silicon.fail["expected"]
    if cycle not in silicon.rows or not expected or set(expected) - set(silicon.signals):
        raise CorrelationError(f"the failure reported for cycle {cycle} is not in the capture")
    if all(silicon.rows[cycle][s] == value for s, value in expected.items()):
        raise CorrelationError(f"cycle {cycle} is reported as failing, but has all its expected values")
    inputs = [s for s in silicon.signals if set(netlist.bits(s)) <= netlist.inputs]
    pins = [*inputs, *(s for s in silicon.signals if s in netlist.outputs)]
    rows = {c: {s: row[s] for s in pins} for c, row in silicon.rows.items() if c < cycle}
    rows[cycle] = {**{s: silicon.rows[cycle][s] for s in inputs}, **expected}
    return Capture(rows, silicon.signals, silicon.clock, silicon.constants)


def _first_failure(silicon: Capture, reference: Capture) -> Optional[dict]:
    shared = [s for s in silicon.signals if s in reference.signals]
    for cycle, row in silicon.rows.items():
        right = reference.rows.get(cycle, {})
        wrong = [s for s in shared if None not in (row[s], right.get(s)) and row[s] != right[s]]
        if wrong:
            return {
                "cycle": cycle,
                "signals": [{"signal": s, "silicon": row[s], "expected": right[s]} for s in wrong],
            }
    return None


def correlate(
    silicon: Capture, rtl: Iterable[Path], top: str, params: Optional[dict] = None, reference: Optional[Capture] = None
) -> dict:
    """Ranked suspects for the failure in `silicon`. `rtl` is what the chip was made from."""
    rtl, params = [Path(p) for p in rtl], params or {}
    netlist = Netlist(rtl, top, params)
    if reference is None and silicon.fail:
        reference = _tester_reference(netlist, silicon)
    if reference is not None and reference.first != silicon.first:
        raise CorrelationError("the silicon trace and its reference must start in the same cycle")
    failure = _first_failure(silicon, reference) if reference else None

    fault, blamed, contradiction = INCONCLUSIVE, reference or silicon, None
    for kind, capture in ((SILICON, silicon), (DESIGN, reference)):
        if capture is not None and contradiction is None:
            contradiction = netlist.contradicts(_facts(netlist, capture), len(capture.rows))
            if contradiction is not None:
                fault, blamed = kind, capture
    if failure is None and contradiction is None:
        raise CorrelationError("nothing is wrong in this trace: it agrees with the RTL and with the reference, if any")

    if failure:
        starts = [entry["signal"] for entry in failure["signals"]]
    else:
        starts = [s for s in silicon.signals if not set(netlist.bits(s)) <= netlist.inputs]
    with tempfile.TemporaryDirectory(prefix="postsilicon_") as work:
        cone = _Cone(rtl, top, params, Path(work))
        try:
            found = _candidates(netlist, cone, blamed, starts, conclusive=fault != INCONCLUSIVE)
        finally:
            cone.close()
    return {
        "top": top,
        "signals": list(silicon.signals),
        "window": {"first": silicon.first, "cycles": len(silicon.rows)},
        "fault": fault,
        "failure": failure,
        "contradiction": None if contradiction is None else blamed.first + contradiction,
        **found,
    }


def explains(capture: Capture, rtl: Iterable[Path], top: str, params: Optional[dict] = None) -> bool:
    """Whether the RTL can behave as the capture shows, as far as implications can tell."""
    netlist = Netlist(rtl, top, params or {})
    return netlist.contradicts(_facts(netlist, capture), len(capture.rows)) is None


def _candidates(netlist: Netlist, cone: _Cone, blamed: Capture, starts: list, conclusive: bool) -> dict:
    """Sorts the cone of `starts` into those that can and cannot explain the trace `blamed`."""
    facts, cycles = _facts(netlist, blamed), len(blamed.rows)
    still = {bit for name in (blamed.clock, *blamed.constants) for bit in netlist.bits(name)}
    trails = cone.trails(starts)
    suspects, exonerated, untested = [], [], []
    groups: dict = {}  # nets -> names, nearest first
    for name in trails:
        try:
            groups.setdefault(netlist.bits(name), []).append(name)
        except CorrelationError:
            untested.append(name)  # lost in synthesis, so there is nothing to test
    for bits, names in groups.items():
        nets = frozenset(b for b in bits if not isinstance(b, str))  # strings are constants
        shared = len(names) > 1 or any(n not in names and nets & set(other) for n, other in netlist.nets.items())
        if nets <= still or nets <= netlist.inputs and not shared:
            continue  # the clock, a constant or an input pin: no logic of the design drives it
        # If a net has several names, the wire between them may be the culprit. What was seen at one
        # end then says nothing about the other.
        kept = {k: v for k, v in facts.items() if k[0] not in nets} if shared else facts
        if conclusive and netlist.contradicts(kept, cycles, nets) is not None:
            exonerated.append(names[0])
            continue
        once = netlist.single_cycles(kept, cycles, nets) if conclusive else []
        suspects.append(
            {
                "signal": names[0],
                "aliases": names[1:],
                "distance": len(trails[names[0]]) - 1,
                "wrong_once": bool(once),
                "cycles": [blamed.first + c for c in once],  # in any one of these it may have gone wrong
                "trail": trails[names[0]],
                "drivers": [d for n in names for d in cone.drivers(n)],
            }
        )
    suspects.sort(key=lambda s: (not s["wrong_once"], s["distance"], s["signal"]))
    return {
        "suspects": [{"rank": n, **s} for n, s in enumerate(suspects, 1)],
        "exonerated": sorted(exonerated),
        "untested": sorted(untested),
    }


def summary(report: dict) -> str:
    lines = []
    if report["failure"]:
        wrong = ", ".join(f"{e['signal']} is {e['silicon']}, not {e['expected']}" for e in report["failure"]["signals"])
        lines.append(f"cycle {report['failure']['cycle']}: {wrong}")
    lines.append(
        {
            DESIGN: "DESIGN fault: the chip does what its RTL says, and that is wrong",
            SILICON: "SILICON fault: the chip does something that its RTL cannot do",
            INCONCLUSIVE: "INCONCLUSIVE: these signals do not show enough, so suspects are ranked by distance only",
        }[report["fault"]]
    )
    for s in report["suspects"]:
        how = f" (wrong once, in cycle {_span(s['cycles'])})" if s["wrong_once"] else " (wrong repeatedly)"
        names = " = ".join([s["signal"], *s["aliases"]])
        lines.append(f"{s['rank']:>3}. {names}{'' if report['fault'] == INCONCLUSIVE else how}")
        lines += [f"       {d['file']}:{d['line']}: {d['code']}" for d in s["drivers"]]
    lines.append(f"exonerated: {', '.join(report['exonerated']) or 'none'}")
    if report["untested"]:
        lines.append(f"not in the netlist, so not tested: {', '.join(report['untested'])}")
    return "\n".join(lines)


def _span(cycles: list) -> str:
    if len(cycles) > 2 and cycles == list(range(cycles[0], cycles[-1] + 1)):
        return f"{cycles[0]} to {cycles[-1]}"
    return " or ".join(map(str, cycles))


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description="Post-silicon trace to RTL correlation")
    parser.add_argument("trace", type=Path, help="JSON or CSV capture of the failing chip")
    parser.add_argument("--rtl", nargs="+", type=Path, required=True, help="sources that the chip was made from")
    parser.add_argument("--reference", type=Path, help="the same signals in a run that is right")
    parser.add_argument("--top", required=True)
    parser.add_argument("--clock", help="default: as the capture says, or clk")
    parser.add_argument("--constant", action="append", metavar="NAME=VALUE", help="a signal that never changed")
    parser.add_argument("--param", action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        held = dict(c.split("=", 1) for c in args.constant) if args.constant else None
        silicon, reference = (p and Capture.load(p, args.clock, held) for p in (args.trace, args.reference))
        report = correlate(silicon, args.rtl, args.top, dict(p.split("=", 1) for p in args.param), reference)
    except (CorrelationError, toolchain.MissingTool, OSError, ValueError) as exc:
        print(f"no correlation: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2) if args.json else summary(report))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
