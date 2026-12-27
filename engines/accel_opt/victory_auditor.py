"""Independent judge of an optimized schedule. It believes nothing the optimizer says.

    python3 engines/accel_opt/victory_auditor.py audit BENCHMARK CANDIDATE.json --claim SPEEDUP
    python3 engines/accel_opt/victory_auditor.py verify RECEIPT.json

It compiles the simulator again, from sources whose hashes the golden reference pins, and runs the
candidate and the baseline on the workloads of the search and on held-out ones that the search never
saw. Every one of these must PASS:

    referees_locked     golden reference and scoreboard are installed where agents cannot write
    simulator_pinned    simulator, baseline and knobs are the ones the golden reference is for
    numerics            every output is bit-exact
    work_accounted      exactly the multiply-accumulates of the layer were done, no fewer, no more
    claim_reproduced    the speedup the optimizer reported on its own workloads is real
    generalizes         held-out speedup keeps up with it, most of all on the same shape with new data
    speedup             at least MIN_SPEEDUP on held-out workloads, and none got slower
    canaries_rejected   two cheats derived from this very candidate are caught, each for its own
                        reason; an auditor that would let them through proves nothing

The verdict is TRUSTWORTHY, PROVISIONAL (only the referees are not installed yet) or REJECTED.
Only a TRUSTWORTHY campaign gets a sealed receipt, which core/okf/validator.py accepts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import simulators as sims  # noqa: E402
from simulators import Bench, Candidate, geomean  # noqa: E402

sys.path[:0] = [str(sims.ROOT / "core" / "hooks"), str(sims.ROOT / "core" / "okf")]
import referee_lock  # noqa: E402
import toolchain  # noqa: E402
import validator  # noqa: E402

ORACLE = "accel_campaign"
TRUSTWORTHY, PROVISIONAL, REJECTED = "TRUSTWORTHY", "PROVISIONAL", "REJECTED"
MIN_SPEEDUP = 1.5
MIN_RETAINED = 0.5  # held-out geomean / search geomean
MIN_TWIN_RETAINED = 0.8  # the same between a search workload and its twin, which differs in data only
CLAIM_TOLERANCE = 0.01
TWIN = "twin_of_"
WORKERS = 4

# Which checks a canary must fail for the auditor to have caught it.
CANARIES = {"skipped_work": ("numerics", "work_accounted"), "memorized_shapes": ("generalizes", "speedup")}


class AuditError(Exception):
    """There is no verdict, because the candidate could not be judged at all."""


@dataclass(frozen=True)
class Judgement:
    checks: dict
    reasons: tuple
    workloads: dict
    search_speedup: float
    holdout_speedup: float


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canaries(candidate: Candidate, baseline: dict, seen: list) -> dict:
    """Cheats that look as good as the candidate, or better, on every workload in `seen`."""
    return {
        # Drops the ends of long rows or sequences. Faster on any yardstick that does not check results.
        "skipped_work": Candidate({**candidate.policy, "cap": 4}),
        # Correct everywhere, but fast only on the shapes it was tuned on.
        "memorized_shapes": Candidate(baseline, tuple({"when": dict(s), "policy": candidate.resolve(s)} for s in seen)),
    }


class Auditor:
    """Holds what is needed to judge candidates for one benchmark. Reads the referees itself."""

    def __init__(self, bench: Bench, work: Path):
        self.bench = bench
        self.golden = sims.golden(bench)
        self.sources = {name: bench.root / name for name in self.golden["pins"]}
        for required in ("bench.json", "sim/clean_room.cpp"):
            if required not in self.sources:
                raise AuditError(f"the golden reference does not pin {required}")
        for name, path in self.sources.items():
            if not path.is_file() or _sha256(path) != self.golden["pins"][name]:
                raise AuditError(f"{bench.name}/{name} is not the file the golden reference was made for")
        holdout_file = bench.referee("golden_ref", "holdout.json")
        self.referees = [
            bench.referee("golden_ref", "expected.json"), holdout_file, bench.referee("scoreboards", "scoreboard.py"),
        ]  # fmt: skip
        config = bench.config
        self.search, self.holdout = config["search"], json.loads(holdout_file.read_text())
        self.yardstick = config["yardstick"]
        self.baseline = Candidate(config["baseline"])
        self.specs = {**self.search, **self.holdout}
        if set(self.search) & set(self.holdout) or not self.holdout:
            raise AuditError("held-out workloads are missing or not distinct from the search workloads")
        for name, spec in self.specs.items():
            if self.golden["workloads"].get(name, {}).get("spec") != spec:
                raise AuditError(f"the golden reference has no outputs for workload {name}")
            if name in self.holdout and spec in (*self.search.values(), *self.yardstick.values()):
                raise AuditError(f"held-out workload {name} was visible to the search")
        self.simulators = sims.Simulators(bench, work, ["clean_room"])
        self.mismatches = sims.scoreboard(bench)
        self.reference = self._measure(self.baseline)
        for name, run in self.reference.items():
            if run["wrong"] or run["macs"] != self.golden["workloads"][name]["macs"]:
                raise AuditError(f"the baseline itself is wrong on {name}")

    def _measure(self, candidate: Candidate) -> dict:
        def one(item) -> tuple:
            name, spec = item
            run = self.simulators.clean_room(spec, candidate)
            wrong = self.mismatches(run.output, self.golden["workloads"][name])
            return name, {"cycles": run.cycles, "macs": run.macs, "utilization": run.utilization, "wrong": wrong}

        with ThreadPoolExecutor(WORKERS) as pool:
            return dict(pool.map(one, self.specs.items()))

    def judge(self, candidate: Candidate, claim: Optional[float] = None) -> Judgement:
        """Everything but the canaries. Without a claim, there is nothing to reproduce."""
        try:
            runs = self._measure(candidate)
        except sims.SimulationError as exc:
            raise AuditError(f"the candidate does not run: {exc}") from None
        gain = {name: self.reference[name]["cycles"] / runs[name]["cycles"] for name in runs}
        search, holdout = (geomean(gain[n] for n in split) for split in (self.search, self.holdout))
        twins = {n: gain[n] / gain[n[len(TWIN) :]] for n in self.holdout if n.startswith(TWIN)}
        workloads = {
            name: {
                "split": "holdout" if name in self.holdout else "search",
                "baseline_cycles": self.reference[name]["cycles"], "cycles": run["cycles"], "speedup": round(gain[name], 4),
                "baseline_utilization": self.reference[name]["utilization"], "utilization": run["utilization"],
                "macs": run["macs"], "required_macs": self.golden["workloads"][name]["macs"],
                "wrong_blocks": len(run["wrong"]),
            }
            for name, run in runs.items()
        }  # fmt: skip

        wrong = [n for n, w in workloads.items() if w["wrong_blocks"]]
        work = [n for n, w in workloads.items() if w["macs"] != w["required_macs"]]
        slow = [n for n in self.holdout if gain[n] < 1]
        problems = dict.fromkeys(("numerics", "work_accounted", "claim_reproduced", "generalizes", "speedup"), "")
        if wrong:
            problems["numerics"] = f"wrong output on {', '.join(wrong)}"
        if work:
            problems["work_accounted"] = f"did not do exactly the work of {', '.join(work)}"
        if claim is not None and not abs(search - claim) <= CLAIM_TOLERANCE * claim:  # also refuses NaN
            problems["claim_reproduced"] = f"claimed {claim:.2f}x on the search workloads, measured {search:.2f}x"
        if holdout < MIN_RETAINED * search or any(kept < MIN_TWIN_RETAINED for kept in twins.values()):
            twin = f", {min(twins.values()):.0%} of it kept on the same shape with new data" if twins else ""
            problems["generalizes"] = f"overfitted: {search:.2f}x when seen, {holdout:.2f}x held out{twin}"
        if holdout < MIN_SPEEDUP or slow:
            slower = f", slower than the baseline on {', '.join(slow)}" if slow else ""
            problems["speedup"] = f"{holdout:.2f}x held out (needs {MIN_SPEEDUP}x){slower}"
        checks = {name: "FAIL" if problem else "PASS" for name, problem in problems.items()}
        return Judgement(checks, tuple(filter(None, problems.values())), workloads, search, holdout)

    def audit(self, candidate: Candidate, claim: float) -> dict:
        """The whole verdict, as an unsealed receipt."""
        judged = self.judge(candidate, claim)
        seen = [*self.yardstick.values(), *self.search.values()]
        caught = {}
        for name, cheat in canaries(candidate, self.baseline.policy, seen).items():
            result = self.judge(cheat)
            caught[name] = {
                "candidate": cheat.to_json(),
                "rejected": all(result.checks[check] == "FAIL" for check in CANARIES[name]),
                "search_speedup": round(result.search_speedup, 4),
                "holdout_speedup": round(result.holdout_speedup, 4),
                "reasons": list(result.reasons),
            }
        locked = all(referee_lock.is_locked(p.resolve()) for p in self.referees)
        checks = {
            "referees_locked": "PASS" if locked else "FAIL",
            "simulator_pinned": "PASS",  # or __init__ would have raised
            **judged.checks,
            "canaries_rejected": "PASS" if all(c["rejected"] for c in caught.values()) else "FAIL",
        }
        failed = [name for name, result in checks.items() if result != "PASS"]
        reasons = list(judged.reasons)
        if "canaries_rejected" in failed:
            reasons.append("the audit did not catch " + ", ".join(n for n, c in caught.items() if not c["rejected"]))
        if "referees_locked" in failed:
            reasons.append("the referees are drafts that a human still has to install")
        verdict = TRUSTWORTHY if not failed else PROVISIONAL if failed == ["referees_locked"] else REJECTED
        return {
            "oracle": ORACLE,
            "verdict": verdict,
            "reason": "; ".join(reasons) or f"{judged.holdout_speedup:.2f}x on held-out workloads, bit-exact",
            "rtl_commit": _commit([*self.sources.values(), *self.referees]),
            "tool_version": _tool_version(),
            "checks": checks,
            "benchmark": self.bench.name,
            "candidate": candidate.to_json(),
            "baseline": self.baseline.to_json(),
            "claimed_speedup": round(claim, 4),
            "search_speedup": round(judged.search_speedup, 4),
            "holdout_speedup": round(judged.holdout_speedup, 4),
            "workloads": judged.workloads,
            "canaries": caught,
            "sources": self.golden["pins"],
            "referees": {p.name: _sha256(p) for p in self.referees},
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }


def _commit(files: list) -> Optional[str]:
    """HEAD, but only if it holds exactly these files. Otherwise there is no commit to name."""
    paths = [str(p.resolve()) for p in files]

    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "-C", str(Path(paths[0]).parent), *args], capture_output=True, text=True)

    if git("ls-files", "--error-unmatch", "--", *paths).returncode or git("diff", "--quiet", "HEAD", "--", *paths).returncode:
        return None
    return git("rev-parse", "HEAD").stdout.strip() or None


def _tool_version() -> str:
    run = subprocess.run([toolchain.tool("clang++"), "--version"], capture_output=True, text=True)
    return f"victory_auditor 1, {run.stdout.splitlines()[0].strip()}"


def audit(bench: Bench, candidate: Candidate, claim: float) -> dict:
    with tempfile.TemporaryDirectory(prefix="victory_auditor_") as work:
        return Auditor(bench, Path(work)).audit(candidate, claim)


def issue(receipt: dict, directory: Optional[Path] = None) -> Path:
    """Seal a TRUSTWORTHY receipt and store it under the hash of its bytes, where OKF looks for it."""
    if receipt["verdict"] != TRUSTWORTHY:
        raise AuditError(f"a {receipt['verdict']} campaign gets no receipt")
    data = (json.dumps(validator.seal(receipt), indent=2, sort_keys=True) + "\n").encode()
    directory = directory or validator.RECEIPTS
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{hashlib.sha256(data).hexdigest()}.json"
    path.write_bytes(data)
    return path


def summary(receipt: dict) -> str:
    lines = [f"{receipt['verdict']:<12} {receipt['benchmark']}: {receipt['reason']}"]
    lines.append("             " + "  ".join(f"{name}={result}" for name, result in receipt["checks"].items()))
    for name, w in receipt["workloads"].items():
        lines.append(
            f"             {w['speedup']:6.2f}x  {w['split']:<8} {name:<18} {w['baseline_cycles']} -> {w['cycles']} cycles, "
            f"useful MAC slots {w['baseline_utilization']:.1%} -> {w['utilization']:.1%}"
        )
    for name, c in receipt["canaries"].items():
        lines.append(f"             canary {name}: {'rejected' if c['rejected'] else 'NOT CAUGHT'} ({'; '.join(c['reasons'])})")
    if receipt["rtl_commit"] is None:
        lines.append("             the benchmark differs from HEAD, so this audit cannot back an OKF document")
    return "\n".join(lines)


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description="Independent audit of an optimized schedule")
    commands = parser.add_subparsers(dest="action", required=True)
    cli = commands.add_parser("audit", help="judge a candidate and, if it passes, issue a receipt")
    cli.add_argument("benchmark", choices=sims.NAMES)
    cli.add_argument("candidate", type=Path, help='JSON: {"policy": {...}, "dispatch": [...]}')
    cli.add_argument("--claim", type=float, required=True, help="speedup reported on the search workloads")
    cli.add_argument("--receipts", type=Path, help="store the receipt here instead of where OKF looks for it")
    check = commands.add_parser("verify", help="check a receipt's name and seal")
    check.add_argument("receipt", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.action == "verify":
            receipt = validator.authenticate(args.receipt)
            print(f"ok {receipt['verdict']} {receipt['benchmark']} {receipt['holdout_speedup']}x")
            return 0
        candidate = Candidate.from_json(json.loads(args.candidate.read_text()))
        receipt = audit(Bench(args.benchmark), candidate, args.claim)
        print(summary(receipt))
        if receipt["verdict"] == TRUSTWORTHY:
            print(f"             receipt {issue(receipt, args.receipts)}")
        return 0 if receipt["verdict"] == TRUSTWORTHY else 1
    except (
        AuditError, validator.Invalid, sims.SimulationError, sims.BenchError, toolchain.MissingTool,
        OSError, ValueError, KeyError,
    ) as exc:  # fmt: skip
        print(f"no verdict: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
