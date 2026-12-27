"""Builds and runs the simulators of an accelerator benchmark.

Each benchmark has two programs: `clean_room` simulates every cycle and computes the real outputs,
and `proxy` estimates cycles from totals, much faster. Neither is trusted to say that an output is
right. That is up to the scoreboard and golden reference, which are referees (see benchmarks/bench.py).

Python standard library and a C++17 compiler only.
"""
from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "benchmarks"), str(ROOT / "engines" / "wave_rca")]
import toolchain  # noqa: E402
from bench import Bench, BenchError  # noqa: E402,F401 - BenchError is for our callers

NAMES = ("gpu_simt_kernel", "tpu_mxu_tiling")
CXX = ("-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off")  # no fused multiply-add
TIMEOUT = 120  # seconds per run


class SimulationError(Exception):
    pass


@dataclass(frozen=True)
class Candidate:
    """A schedule: one policy, and optionally other policies for workloads of a certain shape.

    Shape-specific kernels are common and legitimate. They are also how a candidate can do well on
    the shapes it was tuned on and nowhere else, which is for the auditor to find out."""

    policy: dict
    dispatch: tuple = ()  # of {"when": {parameter: value}, "policy": {...}}; the first match wins

    def resolve(self, spec: dict) -> dict:
        for rule in self.dispatch:
            if all(spec.get(key) == value for key, value in rule["when"].items()):
                return rule["policy"]
        return self.policy

    @property
    def key(self) -> str:
        return json.dumps(self.to_json(), sort_keys=True)

    def to_json(self) -> dict:
        return {"policy": self.policy, "dispatch": list(self.dispatch)}

    @staticmethod
    def from_json(data: dict) -> "Candidate":
        return Candidate(dict(data["policy"]), tuple(data.get("dispatch", ())))


@dataclass(frozen=True)
class Run:
    cycles: int
    macs: int
    seconds: float  # simulation only, without starting the process or creating the inputs
    utilization: float  # useful share of all MAC slots
    detail: dict
    output: bytes


def spell(fields: dict) -> str:
    return ",".join(f"{key}={value}" for key, value in fields.items())


def geomean(values: Iterable) -> float:
    values = list(values)
    return math.exp(sum(map(math.log, values)) / len(values))


def _execute(command: list, stdin: str = "") -> str:
    try:
        run = subprocess.run(command, input=stdin, capture_output=True, text=True, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        raise SimulationError(f"{Path(command[0]).name} ran for more than {TIMEOUT} s") from None
    if run.returncode:
        raise SimulationError(run.stderr.strip()[-800:] or f"{Path(command[0]).name} exited with {run.returncode}")
    return run.stdout


class Simulators:
    """Freshly compiled programs of one benchmark."""

    def __init__(self, bench: Bench, work: Path, programs: Iterable = ("clean_room", "proxy")):
        self.bench, self.work = bench, work
        for name in programs:
            _execute([toolchain.tool("clang++"), *CXX, str(bench.root / "sim" / f"{name}.cpp"), "-o", str(work / name)])

    def clean_room(self, spec: dict, candidate: Candidate) -> Run:
        with tempfile.NamedTemporaryFile(dir=self.work) as out:
            command = [str(self.work / "clean_room"), spell(spec), spell(candidate.resolve(spec)), out.name]
            result = json.loads(_execute(command))
            return Run(**result, output=Path(out.name).read_bytes())

    def proxy(self, spec: dict, candidates: Iterable) -> list:
        """One {"cycles", "seconds", "stages"} per candidate."""
        policies = "".join(spell(c.resolve(spec)) + "\n" for c in candidates)
        return [json.loads(line) for line in _execute([str(self.work / "proxy"), spell(spec)], policies).splitlines()]


def golden(bench: Bench) -> dict:
    return json.loads(bench.referee("golden_ref", "expected.json").read_text())


def scoreboard(bench: Bench):
    """The referee's comparison: mismatches(output, expected) -> list of what is wrong."""
    path = bench.referee("scoreboards", "scoreboard.py")
    spec = importlib.util.spec_from_file_location(f"scoreboard_{bench.name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.mismatches
