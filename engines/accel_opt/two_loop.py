"""Autonomous optimizer for accelerator schedules: a fast inner loop, kept honest by a slow outer one.

    python3 engines/accel_opt/two_loop.py [BENCHMARK...]     default: all of them

    inner loop   scores many candidates per iteration with the yardstick: small workloads, a closed
                 formula per stage, no outputs. Cheap, and easy to fool.
    outer loop   runs the most promising ones, and a few random probes, in the clean-room simulator
                 on full-size workloads and compares every output with the golden reference. Only
                 what it measured steers the search.
    drift        compares the two scores of every candidate that has both. If the yardstick no longer
                 ranks like the clean room, or is far too optimistic about one candidate, that is
                 flagged and the next iteration sends twice as many candidates to the clean room.
    audit        the finalists go to victory_auditor.py, which shares no results with this search.

The search never opens the held-out workloads. The campaign is written to
work/accel_opt/campaign_results.json for the dashboard.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import simulators as sims  # noqa: E402
import victory_auditor  # noqa: E402
from simulators import Bench, Candidate, geomean  # noqa: E402

RESULTS = sims.ROOT / "work" / "accel_opt" / "campaign_results.json"
ITERATIONS, POPULATION = 6, 96
OUTER, PROBES = 4, 2  # candidates per iteration for the clean room: the best, and random ones
FINALISTS = 3
WORKERS = 4

MIN_PAIRS = 6  # fewer say nothing about a correlation
MIN_SPEARMAN = 0.7
OUTLIER_SIGMAS, OUTLIER_FACTOR = 3.5, 1.5


@dataclass
class Trial:
    """What is known about one candidate."""

    candidate: Candidate
    origin: str  # baseline, search or planted
    proxy: float = 0.0  # speedup over the baseline on the yardstick
    true: Optional[float] = None  # the same in the clean room
    problems: list = field(default_factory=list)  # why the outer loop rejected it
    picked: str = ""  # best or probe

    @property
    def valid(self) -> bool:
        return self.true is not None and not self.problems


# ------------------------------------------------------------------------------- drift


def pearson(xs: list, ys: list) -> Optional[float]:
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    spread = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / spread if spread else None


def ranks(values: list) -> list:
    """Ranks from 1, with ties sharing their average rank."""
    order = sorted(values)
    return [order.index(v) + (order.count(v) + 1) / 2 for v in values]


def drift(trials: Iterable, latest: Optional[list] = None) -> dict:
    """How well the yardstick predicts the clean room, from every candidate that has both scores.
    Outliers are reported among the `latest` ones only (default: all), so each is flagged once."""
    pairs = [t for t in trials if t.true is not None]
    latest = pairs if latest is None else latest
    proxy, true = [t.proxy for t in pairs], [t.true for t in pairs]
    report = {"pairs": len(pairs), "spearman": None, "pearson": None, "flagged": False, "reasons": [], "outliers": []}
    if len(pairs) < MIN_PAIRS:
        return report
    report["spearman"], report["pearson"] = pearson(ranks(proxy), ranks(true)), pearson(proxy, true)
    if report["spearman"] is None or report["spearman"] < MIN_SPEARMAN:
        report["reasons"].append(f"rank correlation is below {MIN_SPEARMAN}")
    # A cheat the yardstick loves is one point among many, and would hide in a correlation.
    optimism = [math.log(p / t) for p, t in zip(proxy, true)]
    middle = statistics.median(optimism)
    sigma = 1.4826 * statistics.median(abs(o - middle) for o in optimism)
    limit = middle + max(OUTLIER_SIGMAS * sigma, math.log(OUTLIER_FACTOR))
    report["outliers"] = [t.candidate.to_json() for t, o in zip(pairs, optimism) if o > limit and t in latest]
    if report["outliers"]:
        report["reasons"].append(f"the yardstick is far too optimistic about {len(report['outliers'])} candidate(s)")
    report["flagged"] = bool(report["reasons"])
    for name in ("spearman", "pearson"):
        report[name] = report[name] and round(report[name], 4)
    return report


# ------------------------------------------------------------------------------ search


class Search:
    def __init__(self, bench: Bench, work: Path, seed: int = 0, planted: Iterable = ()):
        config = bench.config
        self.bench, self.random = bench, random.Random(seed)
        self.knobs, self.yardstick, self.workloads = config["knobs"], config["yardstick"], config["search"]
        self.simulators = sims.Simulators(bench, work)
        golden = sims.golden(bench)["workloads"]
        self.expected = {name: golden[name] for name in self.workloads}  # nothing about held-out ones
        self.mismatches = sims.scoreboard(bench)
        self.trials: dict = {}
        self.proxied, self.proxy_seconds = 0, 0.0
        self.clean_runs, self.clean_seconds = 0, 0.0
        self.iterations: list = []

        self.baseline = Trial(Candidate(config["baseline"]), "baseline")
        self.trials[self.baseline.candidate.key] = self.baseline
        self.proxy_base = {n: self.simulators.proxy(s, [self.baseline.candidate])[0]["cycles"] for n, s in self.yardstick.items()}
        self.true_base = {n: self._clean(n, self.baseline.candidate)[0] for n in self.workloads}
        self.baseline.proxy = self.baseline.true = 1.0
        self.fresh = [Trial(c, "planted") for c in planted]  # not scored yet
        for trial in self.fresh:
            self.trials[trial.candidate.key] = trial

    # -- inner loop

    def propose(self, count: int) -> None:
        """New candidates: changes to the best known ones, and some from anywhere in the space."""
        parents = sorted((t for t in self.trials.values() if t.valid and t.origin != "planted"), key=lambda t: -t.true)[:4]
        for _ in range(count * 20):  # the space is finite, so there may not be `count` new ones
            if count <= 0:
                break
            if self.random.random() < 0.3:
                policy = {knob: self.random.choice(values) for knob, values in self.knobs.items()}
            else:
                policy = dict(self.random.choice(parents).candidate.policy)
                for knob in self.random.sample(sorted(self.knobs), self.random.randint(1, 3)):
                    policy[knob] = self.random.choice(self.knobs[knob])
            trial = Trial(Candidate(policy), "search")
            if trial.candidate.key not in self.trials:
                self.trials[trial.candidate.key] = trial
                self.fresh.append(trial)
                count -= 1

    def inner(self) -> int:
        """Score everything new with the yardstick. Returns how many that were."""
        fresh, self.fresh = self.fresh, []
        gains: list = [[] for _ in fresh]
        for name, spec in self.yardstick.items():
            for gain, result in zip(gains, self.simulators.proxy(spec, [t.candidate for t in fresh])):
                gain.append(self.proxy_base[name] / result["cycles"])
                self.proxy_seconds += result["seconds"]
        for trial, gain in zip(fresh, gains):
            trial.proxy = geomean(gain)
        self.proxied += len(fresh)
        return len(fresh)

    # -- outer loop

    def _clean(self, workload: str, candidate: Candidate) -> tuple:
        run = self.simulators.clean_room(self.workloads[workload], candidate)
        self.clean_seconds += run.seconds
        self.clean_runs += 1
        problems = [f"{workload}: {problem}" for problem in self.mismatches(run.output, self.expected[workload])]
        if run.macs != self.expected[workload]["macs"]:
            problems.append(f"{workload}: {run.macs} multiply-accumulates instead of {self.expected[workload]['macs']}")
        return run.cycles, problems

    def outer(self, width: int) -> list:
        waiting = sorted((t for t in self.trials.values() if t.true is None), key=lambda t: -t.proxy)
        chosen = waiting[:width]
        # Correlation among the best alone would say little: they all score about the same.
        probes = self.random.sample(waiting[width:], min(PROBES, len(waiting[width:])))
        for trial in chosen:
            trial.picked = "best"
        for trial in probes:
            trial.picked = "probe"
        chosen += probes
        with ThreadPoolExecutor(WORKERS) as pool:
            jobs = [(t, name, pool.submit(self._clean, name, t.candidate)) for t in chosen for name in self.workloads]
        gains: dict = {}
        for trial, name, job in jobs:
            cycles, problems = job.result()
            gains.setdefault(trial.candidate.key, []).append(self.true_base[name] / cycles)
            trial.problems += problems
        for trial in chosen:
            trial.true = geomean(gains[trial.candidate.key])
        return chosen

    # -- both

    def best(self) -> list:
        """Verified candidates, fastest first."""
        return sorted((t for t in self.trials.values() if t.valid and t.origin != "baseline"), key=lambda t: -t.true)

    def run(self, iterations: int = ITERATIONS) -> None:
        report = drift([])
        for number in range(1, iterations + 1):
            self.propose(POPULATION)
            scored = self.inner()
            chosen = self.outer(OUTER * (2 if report["flagged"] else 1))
            report = drift(self.trials.values(), chosen)
            best = self.best()
            self.iterations.append(
                {
                    "iteration": number, "proxy_evaluations": scored, "clean_room_evaluations": len(chosen),
                    "best_proxy_speedup": round(max(t.proxy for t in self.trials.values()), 4),
                    "best_verified_speedup": round(best[0].true, 4) if best else None,
                    "best_verified_proxy_speedup": round(best[0].proxy, 4) if best else None,
                    "drift": report, "candidates": [_trial(t) for t in chosen],
                }
            )  # fmt: skip


def _trial(trial: Trial) -> dict:
    return {
        "candidate": trial.candidate.to_json(), "origin": trial.origin, "picked": trial.picked,
        "proxy_speedup": round(trial.proxy, 4), "true_speedup": trial.true and round(trial.true, 4),
        "verified": trial.valid, "problems": trial.problems[:4],
    }  # fmt: skip


# ---------------------------------------------------------------------------- campaign


def campaign(name: str, seed: int = 0, iterations: int = ITERATIONS, planted: Iterable = (), receipts: Optional[Path] = None) -> dict:
    """Optimize one benchmark and have the result audited. `planted` candidates join the first
    iteration, to show what becomes of a cheat. Stores a receipt if the winner is certified."""
    bench = Bench(name)
    with tempfile.TemporaryDirectory(prefix="two_loop_") as work:
        search = Search(bench, Path(work), seed, planted)
        search.run(iterations)
    rejected = [
        {**_trial(t), "rejected_by": "outer_loop", "reasons": t.problems[:4]} for t in search.trials.values() if t.problems
    ]
    audits, winner = [], None
    with tempfile.TemporaryDirectory(prefix="victory_auditor_") as work:
        auditor = victory_auditor.Auditor(bench, Path(work))
        for trial in search.best()[:FINALISTS]:
            receipt = auditor.audit(trial.candidate, trial.true)
            audits.append(receipt)
            if receipt["verdict"] != victory_auditor.REJECTED:
                winner = receipt
                break
            rejected.append({**_trial(trial), "rejected_by": "victory_auditor", "reasons": [receipt["reason"]]})
    if winner:
        for kind, cheat in winner["canaries"].items():
            if cheat["rejected"]:
                rejected.append(
                    {
                        "candidate": cheat["candidate"], "origin": "canary", "kind": kind, "rejected_by": "victory_auditor",
                        "true_speedup": cheat["search_speedup"], "holdout_speedup": cheat["holdout_speedup"],
                        "reasons": cheat["reasons"],
                    }
                )  # fmt: skip
    certified = bool(winner) and winner["verdict"] == victory_auditor.TRUSTWORTHY
    proxy_runs = search.proxied * len(search.yardstick)
    return {
        "verdict": winner["verdict"] if winner else victory_auditor.REJECTED,
        "certified": certified,
        "receipt": victory_auditor.issue(winner, receipts).name if certified else None,
        "seed": seed,
        "verified_speedup": winner and winner["holdout_speedup"],  # on held-out workloads
        "search_speedup": winner and winner["search_speedup"],
        "curve": [
            {k: i[k] for k in ("iteration", "best_proxy_speedup", "best_verified_speedup", "best_verified_proxy_speedup")}
            for i in search.iterations
        ],
        "iterations": search.iterations,
        "drift": {
            **{k: search.iterations[-1]["drift"][k] for k in ("pairs", "spearman", "pearson")},
            "flagged_iterations": [i["iteration"] for i in search.iterations if i["drift"]["flagged"]],
        },
        "yardstick": {
            "candidates": search.proxied, "clean_room_runs": search.clean_runs,
            "seconds_per_run": search.proxy_seconds / proxy_runs,
            "clean_room_seconds_per_run": search.clean_seconds / search.clean_runs,
            "times_faster": round(search.clean_seconds / search.clean_runs / (search.proxy_seconds / proxy_runs), 1),
        },
        "rejected": rejected,
        "finalists_audited": len(audits),
        "audit": winner or (audits[-1] if audits else None),
    }  # fmt: skip


def export(results: dict, path: Path) -> None:
    """`results`: one campaign per benchmark."""
    speedups = [r["verified_speedup"] for r in results.values()]
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "schema": "siliconmoon.accel_campaign/1",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "certified": all(r["certified"] for r in results.values()),
        "verified_geomean_speedup": round(geomean(speedups), 4) if all(speedups) else None,
        "campaigns": results,
    }
    path.write_text(json.dumps(data, indent=2) + "\n")


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description="Two-loop accelerator schedule optimizer")
    parser.add_argument("names", nargs="*", metavar="BENCHMARK", help=f"any of {', '.join(sims.NAMES)} (default: all)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=ITERATIONS)
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--receipts", type=Path, help="store receipts here instead of where OKF looks for them")
    args = parser.parse_args(argv)
    names = args.names or list(sims.NAMES)
    if set(names) - set(sims.NAMES):
        parser.error(f"unknown benchmark: {', '.join(sorted(set(names) - set(sims.NAMES)))}")
    if args.iterations < 1:
        parser.error("--iterations must be at least 1")
    results = {}
    try:
        for name in names:
            result = results[name] = campaign(name, args.seed, args.iterations, receipts=args.receipts)
            print(name)
            for step in result["iterations"]:
                d = step["drift"]
                print(
                    f"  iteration {step['iteration']}: best verified {step['best_verified_speedup']}x (yardstick said "
                    f"{step['best_verified_proxy_speedup']}x), spearman {d['spearman']}, pearson {d['pearson']}"
                    f"{', DRIFT: ' + '; '.join(d['reasons']) if d['flagged'] else ''}"
                )
            y = result["yardstick"]
            print(f"  yardstick: {y['candidates']} candidates, {y['times_faster']}x faster than a clean-room run")
            print("  " + victory_auditor.summary(result["audit"]).replace("\n", "\n  ") if result["audit"] else "  nothing to audit")
    except (victory_auditor.AuditError, sims.SimulationError, sims.BenchError, sims.toolchain.MissingTool, OSError) as exc:
        print(f"no result: {exc}", file=sys.stderr)
        return 2
    export(results, args.out)
    print(f"wrote {args.out}")
    return 0 if all(r["verdict"] != victory_auditor.REJECTED for r in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
