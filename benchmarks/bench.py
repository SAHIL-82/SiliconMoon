"""Builds and runs the benchmarks, and finds their files.

    python3 benchmarks/bench.py run [NAME...]     rebuild both variants and rewrite the FSTs
    python3 benchmarks/bench.py rca [NAME...]     find the root cause from the two FSTs
    python3 benchmarks/bench.py audit [NAME...]   judge every assertion in sva/ on both variants
    python3 benchmarks/bench.py capture [NAME...] cut the post-silicon traces out of the FSTs

Each benchmark holds the design as an agent sees it, with one bug in it. Its fixed twin,
expected outputs, scoreboard and formal constraints are referees, which only a human may
install, so they start as drafts in `_staged_referees/` under directory names ending in
`.staged`. `Bench.referee` uses the installed file, or the draft while there is none.

Both variants run the same stimulus. The fixed one writes `golden/pass.fst` and the shipped
one `failing/fail.fst`, so the first difference between the two is the bug's first effect.

A post-silicon trace is what a chip made from the shipped design would give away: a few signals
for a few cycles. `silicon/trace.json` holds it, and the referee `golden_ref/silicon_reference.json`
has the same signals of the fixed design.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "engines" / "wave_rca"))
import toolchain  # noqa: E402

NAMES = ("cpu_riscv_div_race", "gpu_warp_arbiter_deadlock", "tpu_systolic_underfill")
# Proved by engine 2 instead of audited by engine 1: python3 engines/cpu_formal/cegar_loop.py NAME
COMPOSITIONAL = ("cpu_ooo_pipeline",)
# What can be seen of the chip, and for how many cycles before and after the first failure.
SILICON = {
    "cpu_riscv_div_race": {
        "pins": ("d_vld", "d_rdy", "irq", "trap_enter", "w_vld"),
        "trace_buffer": ("u_div.ctr",),
        "window": (24, 8),
    },
}
MAX_FST_BYTES = 5 * 1000 * 1000
GOLDEN, SHIPPED = "golden", "shipped"


class BenchError(Exception):
    pass


@dataclass(frozen=True)
class Bench:
    name: str

    @property
    def root(self) -> Path:
        return HERE / self.name

    @property
    def config(self) -> dict:
        return json.loads((self.root / "bench.json").read_text())

    def referee(self, kind: str, *rest: str) -> Path:
        """A path below `kind` ("golden_ref", "scoreboards" or "formal/constraints")."""
        for base in (self.root / kind, self.draft(kind)):
            if base.joinpath(*rest).exists():
                return base.joinpath(*rest)
        raise BenchError(f"{self.name}: referee {kind}/{'/'.join(rest)} is neither installed nor staged")

    def draft(self, kind: str) -> Path:
        """Where referees of this kind wait for a human to install them."""
        return HERE / "_staged_referees" / self.name / f"{kind}.staged"

    @property
    def silicon_trace(self) -> Path:
        return self.root / "silicon" / "trace.json"

    @property
    def silicon_reference(self) -> Path:
        return self.referee("golden_ref", "silicon_reference.json")

    def rtl(self, variant: str) -> list:
        """Source files, top first. The golden variant swaps in the referee's fixed copies."""
        shipped = [self.root / "rtl" / name for name in self.config["rtl"]]
        if variant == SHIPPED:
            return shipped
        fixed = self.referee("golden_ref", "rtl")
        return [fixed / p.name if (fixed / p.name).is_file() else p for p in shipped]

    def fst(self, variant: str) -> Path:
        return self.root / ("golden/pass.fst" if variant == GOLDEN else "failing/fail.fst")

    def build(self, variant: str) -> Path:
        """Verilate one variant and return its simulator."""
        out = self.root / "obj_dir" / variant
        out.mkdir(parents=True, exist_ok=True)
        includes = f"-I{HERE / 'common'} -I{self.referee('scoreboards')}"
        command = [
            toolchain.tool("verilator"), "--cc", "--exe", "--build", "-j", "0", "-Wall", "--trace-fst",
            "--timescale", "1ns/1ns", "--prefix", "Vdut", "--top-module", self.config["top"],
            "--Mdir", str(out), "-CFLAGS", f"-std=c++17 -O1 {includes}", "-o", "sim",
            *map(str, self.rtl(variant)), str(self.root / "tb" / "sim_main.cpp"),
        ]  # fmt: skip
        run = subprocess.run(command, capture_output=True, text=True, env=toolchain.compiler_env())
        if run.returncode:
            errors = [line for line in (run.stdout + run.stderr).splitlines() if re.search(r"error|%Warn", line, re.I)]
            raise BenchError("\n  ".join([f"{self.name}/{variant} did not build:", *errors[:10]]))
        return out / "sim"

    def simulate(self, variant: str, fst: Path) -> subprocess.CompletedProcess:
        sim = self.build(variant)
        fst.parent.mkdir(parents=True, exist_ok=True)
        run = subprocess.run(
            [str(sim), str(self.referee("golden_ref", "vectors.txt")), str(fst)], capture_output=True, text=True
        )
        if run.returncode not in (0, 1):
            raise BenchError(f"{self.name}/{variant} did not run (exit {run.returncode}):\n{run.stderr}")
        return run

    def job(self, variant: str, assertion: str) -> "sva_firewall.Job":  # noqa: F821
        """The sign-off audit of sva/<assertion>.sva, at a size a solver can handle."""
        import sva_firewall  # needs the packages in .venv, which building and running do not

        config = self.config
        return sva_firewall.Job(
            rtl=tuple(self.rtl(variant)), top=config["top"], reset=config["reset"],
            sva=self.root / "sva" / f"{assertion}.sva", params=config["formal"]["params"],
            depth=config["formal"]["depth"], constraints=self.referee("formal/constraints", "env.sva"),
        )  # fmt: skip

    def rca(self) -> "rca_runner.Request":  # noqa: F821
        import rca_runner

        config = self.config
        return rca_runner.Request(
            passing=self.fst(GOLDEN), failing=self.fst(SHIPPED), rtl=tuple(self.rtl(SHIPPED)),
            top=config["top"], clock=config["clock"],
        )  # fmt: skip


def run(names: list) -> int:
    status = 0
    for name in names:
        bench = Bench(name)
        for variant, expected in ((GOLDEN, 0), (SHIPPED, 1)):
            fst = bench.fst(variant)
            result = bench.simulate(variant, fst)
            size = fst.stat().st_size
            ok = result.returncode == expected and size < MAX_FST_BYTES
            status |= not ok
            print(f"{'ok ' if ok else 'BAD'} {name}/{variant}: {fst.relative_to(HERE)} ({size} bytes)")
            print("    " + result.stdout.strip().replace("\n", "\n    "))
    return status


def rca(names: list) -> int:
    import rca_runner

    for name in names:
        print(f"{name}\n{rca_runner.summary(rca_runner.analyse(Bench(name).rca()))}\n")
    return 0


def audit(names: list) -> int:
    """Prints verdicts only. To issue receipts, run the firewall itself."""
    import sva_firewall

    for name in names:
        bench = Bench(name)
        for variant in (GOLDEN, SHIPPED):
            for sva in sorted((bench.root / "sva").glob("*.sva")):
                receipt = sva_firewall.audit(bench.job(variant, sva.stem))
                checks = " ".join(f"{check}={result}" for check, result in receipt["checks"].items())
                print(f"{name}/{variant:<8} {sva.stem:<8} {receipt['verdict']:<12} {receipt['reason']} [{checks}]")
    return 0


def captures(bench: Bench) -> tuple:
    """The silicon trace and its reference, cut out of the curated FSTs."""
    from wave_mcp import server as wave_mcp

    config, seen = bench.config, SILICON[bench.name]
    signals, scope = [*seen["pins"], *seen["trace_buffer"]], f"TOP.{config['top']}."
    tables = []
    with tempfile.TemporaryDirectory(prefix="capture_") as work:
        for variant in (SHIPPED, GOLDEN):
            session = wave_mcp.prepare_session(
                str(bench.fst(variant)), out_dir=f"{work}/{variant}", top=config["top"],
                filelist=[str(p) for p in bench.rtl(variant)],
            )["session_id"]  # fmt: skip
            # Inputs change while the clock falls. What has settled then is what the next rising edge
            # acts on (see common/tb.h), and what a trace buffer would store.
            cycles = wave_mcp.sample_at_clock(
                [scope + s for s in signals], clock=scope + config["clock"], edge="falling", limit=10_000_000,
                session_id=session,
            )["cycles"]  # fmt: skip
            wave_mcp.close_session(session)
            tables.append({c["time_units"] // 10: [int(c["values"][scope + s], 2) for s in signals] for c in cycles})
    silicon, reference = tables
    fail = next(cycle for cycle in silicon if silicon[cycle] != reference[cycle])
    window = range(fail - seen["window"][0], fail + seen["window"][1])
    common = {
        "schema": "siliconmoon.trace_capture/1", "top": config["top"], "clock": config["clock"],
        "constants": {"rst_n": 1}, "trace_buffer": list(seen["trace_buffer"]), "signals": signals,
    }  # fmt: skip
    wrong = [n for n in range(len(seen["pins"])) if silicon[fail][n] != reference[fail][n]]
    reported = {"cycle": fail, "expected": {signals[n]: reference[fail][n] for n in wrong}}
    return (
        {**common, "fail": reported, "samples": [[c, *silicon[c]] for c in window]},
        {**common, "samples": [[c, *reference[c]] for c in window]},
    )


def as_text(capture: dict) -> str:
    """JSON with one line per cycle."""
    head = json.dumps({k: v for k, v in capture.items() if k != "samples"}, indent=2)
    rows = ",\n    ".join(json.dumps(row) for row in capture["samples"])
    return f'{head[:-2]},\n  "samples": [\n    {rows}\n  ]\n}}\n'


def capture(names: list) -> int:
    for name in names:
        bench = Bench(name)
        silicon, reference = map(as_text, captures(bench))
        bench.silicon_trace.parent.mkdir(exist_ok=True)
        bench.silicon_trace.write_text(silicon)
        print(f"wrote {bench.silicon_trace.relative_to(HERE.parent)}")
        installed = bench.root / "golden_ref" / "silicon_reference.json"
        if installed.is_file() and installed.read_text() == reference:
            continue
        draft = bench.draft("golden_ref") / installed.name
        draft.parent.mkdir(parents=True, exist_ok=True)
        draft.write_text(reference)
        print("staged a referee, which only a human may install:")
        print(f"    mv {draft.relative_to(HERE.parent)} {installed.relative_to(HERE.parent)}")
    return 0


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description="SiliconMoon RTL benchmarks")
    commands = parser.add_subparsers(required=True)
    for action, purpose in (
        (run, "rebuild both variants and rewrite their FSTs"),
        (rca, "find the root cause from the two FSTs"),
        (audit, "judge every assertion on both variants"),
        (capture, "cut the post-silicon traces out of the FSTs"),
    ):
        known = {audit: NAMES, capture: tuple(SILICON)}.get(action, NAMES + COMPOSITIONAL)
        cli = commands.add_parser(action.__name__, help=purpose)
        cli.add_argument("names", nargs="*", metavar="NAME", help=f"any of {', '.join(known)} (default: all)")
        cli.set_defaults(action=action, known=known)
    args = parser.parse_args(argv)
    names = args.names or list(args.known)
    unknown = set(names) - set(args.known)
    if unknown:
        parser.error(f"unknown benchmark: {', '.join(sorted(unknown))}")
    try:
        return args.action(names)
    except (BenchError, toolchain.MissingTool) as exc:
        print(exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
