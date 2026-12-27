"""Judges an RTL fix for a silicon failure, and exports the results of this engine.

    python3 engines/ppa_postsilicon/fix_auditor.py audit BENCHMARK [--candidate RTL...]
    python3 engines/ppa_postsilicon/fix_auditor.py verify RECEIPT.json
    python3 engines/ppa_postsilicon/fix_auditor.py report     write work/ppa_postsilicon/report.json

A fix is a new version of the RTL that the failing chip was made from. All of these must PASS:

    referees_locked       the reference trace is installed where agents cannot write
    stage0_lint           both versions pass lint without warnings
    silicon_matches_rtl   the chip does what the old RTL says, so a change of the RTL is the answer
    fix_at_suspect        the edit changes the driver of the first-ranked suspect
    reference_reproduced  the reference trace contradicted the old RTL and no longer contradicts the new
    ppa_area, ppa_depth   neither grew by more than 10 percent
    ppa_latches           no new latches

The verdict is TRUSTWORTHY, PROVISIONAL (only the referee is not installed yet) or REJECTED. Only a
TRUSTWORTHY fix gets a sealed receipt, which core/okf/validator.py accepts.

A receipt says that the fix is in the right place, explains this one trace and is not bloated. It
does not say that the design is now correct. That takes the sign-off of engine 1 or 2.
"""
from __future__ import annotations

import argparse
import contextlib
import difflib
import io
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / p) for p in ("engines/ppa_postsilicon", "engines/wave_rca", "benchmarks", "core/hooks", "core/okf")]
import bench as benchmarks  # noqa: E402
import ppa_proxy  # noqa: E402
import referee_lock  # noqa: E402
import stage0_governor  # noqa: E402
import toolchain  # noqa: E402
import trace_correlator as tc  # noqa: E402
import validator  # noqa: E402
from bench import Bench, BenchError  # noqa: E402
from elab import elaborate, read_source  # noqa: E402
from rtl_mutate import Cone  # noqa: E402
from sva_firewall import rtl_commit  # noqa: E402

ORACLE = "ppa_postsilicon"
TRUSTWORTHY, PROVISIONAL, REJECTED = "TRUSTWORTHY", "PROVISIONAL", "REJECTED"
REPORT = ROOT / "work" / "ppa_postsilicon" / "report.json"


class AuditError(Exception):
    """There is no verdict, because the fix could not be judged at all."""


def localize(bench: Bench) -> dict:
    """Suspects for the silicon failure of a benchmark, using its reference trace."""
    if bench.name not in benchmarks.SILICON:
        raise AuditError(f"{bench.name} has no silicon trace")
    silicon, reference = map(tc.Capture.load, (bench.silicon_trace, bench.silicon_reference))
    return tc.correlate(silicon, bench.rtl(benchmarks.SHIPPED), bench.config["top"], reference=reference)


def _lint(rtl: Iterable[Path], top: str) -> bool:
    toolchain.activate()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return stage0_governor.lint([str(p) for p in rtl], top, [], []) == 0


def changed_lines(old: Path, new: Path) -> set:
    """Line numbers in `old` that `new` replaces or removes, or after which it inserts something."""
    before, after = (p.read_text(encoding="utf-8", errors="replace").splitlines() for p in (old, new))
    changed: set = set()
    for tag, start, end, _, _ in difflib.SequenceMatcher(None, before, after, autojunk=False).get_opcodes():
        if tag != "equal":
            changed.update(range(start + 1, end + 1) if end > start else [start])
    return changed


def _changes_driver(suspect: dict, pairs: list, top: str) -> bool:
    """Does the edit touch a statement that drives the suspect? A statement is taken to reach from
    its first line to the next one that drives any signal of the design."""
    cone = Cone(elaborate({old.name: read_source(old) for old, _ in pairs}, top, {}))
    known = {place for places in cone.lines.values() for place in places}
    mine = {(Path(d["file"]).name, d["line"]) for d in suspect["drivers"]}
    for old, new in pairs:
        starts = [line for file, line in known | mine if file == old.name]
        for line in changed_lines(old, new):
            if (old.name, max((s for s in starts if s <= line), default=0)) in mine:
                return True
    return False


def audit(bench: Bench, candidate: Optional[Iterable[Path]] = None, located: Optional[dict] = None) -> dict:
    """The verdict on a fix, as an unsealed receipt. By default, the fix is the benchmark's golden RTL.
    `located` is what `localize` said, if it has been asked already."""
    top = bench.config["top"]
    old = [p.resolve() for p in bench.rtl(benchmarks.SHIPPED)]
    new = [Path(p).resolve() for p in (candidate or bench.rtl(benchmarks.GOLDEN))]
    if sorted(p.name for p in old) != sorted(p.name for p in new):
        raise AuditError("the fix must consist of the same files as the design")
    by_name = {p.name: p for p in new}
    pairs = [(p, by_name[p.name]) for p in old]

    located = located or localize(bench)
    reference = tc.Capture.load(bench.silicon_reference)
    linted = _lint(old, top) and _lint(new, top)
    costs = ppa_proxy.diff(old, new, top)
    first = located["suspects"][0] if located["suspects"] else None
    at_suspect = first is not None and first["wrong_once"] and _changes_driver(first, pairs, top)
    explained = located["fault"] == tc.DESIGN and tc.explains(reference, new, top)
    grew = {name for name in ("area", "depth", "latches") if any(r.startswith(name) for r in costs["regressions"])}
    passed = {
        "referees_locked": referee_lock.is_locked(bench.silicon_reference.resolve()),
        "stage0_lint": linted,
        "silicon_matches_rtl": located["fault"] == tc.DESIGN,
        "fix_at_suspect": at_suspect,
        "reference_reproduced": explained,
        "ppa_area": "area" not in grew,
        "ppa_depth": "depth" not in grew,
        "ppa_latches": "latches" not in grew,
    }
    reasons = {
        "referees_locked": "the reference trace is a draft that a human still has to install",
        "stage0_lint": "lint is not clean",
        "silicon_matches_rtl": "the trace does not show a fault of the RTL",
        "fix_at_suspect": f"the edit does not change the driver of {first['signal'] if first else 'a suspect'}",
        "reference_reproduced": "the reference trace still contradicts the RTL",
        "ppa_area": "", "ppa_depth": "", "ppa_latches": "",
    }  # fmt: skip
    failed = [name for name, ok in passed.items() if not ok]
    problems = [reasons[name] for name in failed if reasons[name]] + costs["regressions"]
    verdict = TRUSTWORTHY if not failed else PROVISIONAL if failed == ["referees_locked"] else REJECTED
    evidence = [*old, *new, bench.silicon_trace.resolve(), bench.silicon_reference.resolve()]
    return {
        "oracle": ORACLE,
        "verdict": verdict,
        "reason": "; ".join(problems) or f"fixes the driver of {first['signal']}, as the silicon trace demands",
        "rtl_commit": rtl_commit(tuple(dict.fromkeys(evidence))),
        "tool_version": tool_version(),
        "checks": {name: "PASS" if ok else "FAIL" for name, ok in passed.items()},
        "benchmark": bench.name,
        "suspect": first and {k: first[k] for k in ("signal", "aliases", "cycles", "trail")},
        "ppa": costs,
        "files": {
            "silicon": {_name(p): stage0_governor.digest(p) for p in old},
            "fix": {_name(p): stage0_governor.digest(p) for p in new},
            "traces": {_name(p): stage0_governor.digest(p) for p in evidence[-2:]},
        },
        "created": _now(),
    }


def _name(path: Path) -> str:
    return os.path.relpath(path, ROOT) if path.is_relative_to(ROOT) else path.name


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def tool_version() -> str:
    run = subprocess.run([toolchain.tool("yosys"), "-V"], capture_output=True, text=True)
    return f"fix_auditor 1, yosys {run.stdout.split()[1]}"


def issue(receipt: dict, directory: Optional[Path] = None) -> Path:
    """Seal a TRUSTWORTHY receipt and store it where the OKF validator looks."""
    if receipt["verdict"] != TRUSTWORTHY:
        raise AuditError(f"a {receipt['verdict']} fix gets no receipt")
    return validator.store(receipt, directory)


# ---------------------------------------------------------------------------------- report


def report(receipts: Optional[Path] = None) -> dict:
    """PPA of every RTL benchmark, shipped against fixed, and what the silicon traces lead to."""

    def cost(name: str) -> dict:
        bench = Bench(name)
        return ppa_proxy.diff(bench.rtl(benchmarks.SHIPPED), bench.rtl(benchmarks.GOLDEN), bench.config["top"])

    names = benchmarks.NAMES + benchmarks.COMPOSITIONAL
    with ThreadPoolExecutor(2) as pool:  # each runs Yosys twice at a time
        ppa = dict(zip(names, pool.map(cost, names)))
    silicon = {}
    for name in benchmarks.SILICON:
        bench = Bench(name)
        found = localize(bench)
        truth = json.loads(bench.referee("golden_ref", "root_cause.json").read_text())["signal"]
        injected = truth.removeprefix(f"{found['top']}.")
        verdict = audit(bench, located=found)
        for driver in (d for s in found["suspects"] for d in s["drivers"]):
            driver["file"] = _name(Path(driver["file"]))
        silicon[name] = {
            **found,
            "injected_bug": injected,
            "rank_of_injected_bug": next(
                (s["rank"] for s in found["suspects"] if injected in (s["signal"], *s["aliases"])), None
            ),
            "fix_audit": verdict,
            "receipt": issue(verdict, receipts).name if verdict["verdict"] == TRUSTWORTHY else None,
        }
    return {
        "schema": "siliconmoon.ppa_postsilicon/1",
        "created": _now(),
        "tool_version": tool_version(),
        "ppa": {"baseline": "shipped", "candidate": "golden", "benchmarks": ppa},
        "post_silicon": silicon,
    }


def summary(receipt: dict) -> str:
    lines = [f"{receipt['verdict']:<12} {receipt['benchmark']}: {receipt['reason']}"]
    lines.append("             " + "  ".join(f"{name}={result}" for name, result in receipt["checks"].items()))
    lines += [f"             {line}" for line in ppa_proxy.table(receipt["ppa"]).splitlines()]
    if receipt["rtl_commit"] is None:
        lines.append("             some of these files differ from HEAD, so this audit cannot back an OKF document")
    return "\n".join(lines)


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description="Audit of RTL fixes for silicon failures")
    commands = parser.add_subparsers(dest="action", required=True)
    one = commands.add_parser("audit", help="judge a fix and, if it passes, issue a receipt")
    one.add_argument("benchmark", choices=sorted(benchmarks.SILICON))
    one.add_argument("--candidate", nargs="+", type=Path, help="the fixed RTL (default: the golden version)")
    check = commands.add_parser("verify", help="check a receipt's name and seal")
    check.add_argument("receipt", type=Path)
    everything = commands.add_parser("report", help="export all results of this engine for the dashboard")
    everything.add_argument("--out", type=Path, default=REPORT)
    for cli in (one, everything):
        cli.add_argument("--receipts", type=Path, help="store receipts here instead of where OKF looks for them")
    args = parser.parse_args(argv)
    try:
        if args.action == "verify":
            receipt = validator.authenticate(args.receipt)
            print(f"ok {receipt['verdict']} {receipt['benchmark']}")
            return 0
        if args.action == "report":
            data = report(args.receipts)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(data, indent=2) + "\n")
            for name, costs in data["ppa"]["benchmarks"].items():
                print(f"{name}\n{ppa_proxy.table(costs)}\n")
            for found in data["post_silicon"].values():
                print(f"{tc.summary(found)}\n{summary(found['fix_audit'])}")
            print(f"wrote {args.out}")
            return 0
        receipt = audit(Bench(args.benchmark), args.candidate)
        print(summary(receipt))
        if receipt["verdict"] == TRUSTWORTHY:
            print(f"             receipt {issue(receipt, args.receipts)}")
        return 0 if receipt["verdict"] == TRUSTWORTHY else 1
    except (
        AuditError, BenchError, ppa_proxy.PpaError, tc.CorrelationError, toolchain.MissingTool, validator.Invalid,
        OSError, ValueError, KeyError,
    ) as exc:  # fmt: skip
        print(f"no verdict: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
