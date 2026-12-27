"""SVA sign-off firewall: a solver's PROVEN is only the start of the argument.

    python3 engines/wave_rca/sva_firewall.py audit --sva FILE.sva --top TOP --reset '!rst_n' RTL...
    python3 engines/wave_rca/sva_firewall.py verify okf/receipts/<sha256>.json

An audit asks three questions, each with SymbiYosys at a depth of at most 20, and answers with a
signed receipt:

    cover          can an attempt get past its antecedent and finish?   no  -> VACUOUS
    bmc            does the assertion hold?                             no  -> VIOLATED
    mutation_kill  does it fail when the RTL around it is broken?       no  -> WEAK
                                                                       else -> TRUSTWORTHY

A mutant that cannot change any signal the assertion looks at is no test of it, so mutants that
survive are compared with the original first and left out of the score if equivalent. The result
is bounded: TRUSTWORTHY means "non-vacuous, holds to this depth and notices bugs", not "proven".

The .sva file holds what would go inside the module: one or more `assert property`, plus any
helper logic. It may not assume anything or drive the design. Assumptions belong in a separate
file given with --constraints, which counts towards sign-off only from `formal/constraints/`,
where agents cannot write.

When no verdict can be reached (lint fails, unsupported syntax, a solver gives up) there is no
receipt and the exit status is 2.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from pyslang import ast, syntax

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
sys.path += [str(HERE.parents[1] / "core" / "hooks"), str(HERE.parents[1] / "core" / "okf")]
import hook_common as hc  # noqa: E402
import referee_lock  # noqa: E402
import rtl_mutate  # noqa: E402
import stage0_governor  # noqa: E402
import toolchain  # noqa: E402
import validator  # noqa: E402
from elab import Design, ElaborationError, elaborate, is_signal, read_source, symbols  # noqa: E402
from sva_lower import Monitor, Unsupported, lower  # noqa: E402

MAX_DEPTH = 20
SIGNING_KEY = hc.ROOT / ".siliconmoon" / "keys" / "receipts.pem"
ENGINE = "smtbmc bitwuzla"

TRUSTWORTHY, VACUOUS, WEAK, VIOLATED = "TRUSTWORTHY", "VACUOUS", "WEAK", "VIOLATED"


class AuditError(Exception):
    """No verdict could be reached, so there is no receipt."""


@dataclass(frozen=True)
class Job:
    rtl: tuple  # source files of the design
    top: str  # module the assertion is about
    reset: str  # expression that is true while in reset, e.g. "!rst_n"
    sva: Path
    label: Optional[str] = None  # which assertion, if the file has several
    params: dict = field(default_factory=dict)
    constraints: Optional[Path] = None
    includes: tuple = ()
    depth: int = MAX_DEPTH
    mutants: int = 32  # how many to try before judging; small samples give unsteady rates
    min_scored: int = 5  # fewer than this is no evidence
    min_kill_rate: float = 0.6
    timeout: int = 300  # seconds per solver run


# --------------------------------------------------------------------- reading the assertion


@dataclass(frozen=True)
class Harness:
    """The audited assertion and its environment as Verilog, ready to go inside the top module."""

    label: str
    text: str  # the assertion as written
    monitor: Monitor
    helpers: str  # helper logic from the .sva file
    environment: str  # constraints
    reset: str
    observed: tuple  # design signals that the assertion or its helpers look at

    def verilog(self, *extra: str, environment: bool = True) -> str:
        return "\n".join([self.helpers, self.reset, self.environment if environment else "", *extra])

    @property
    def asserting(self) -> str:
        return self.verilog(self.monitor.verilog("fw_p", "assert (!{failed});"))

    @property
    def covering(self) -> str:
        return self.verilog(self.monitor.verilog("fw_p", "cover ({exercised});"))

    def observing(self, environment: bool) -> str:
        signals = "{" + ", ".join(self.observed) + "}"
        return self.verilog(f"wire [$bits({signals})-1:0] fw_obs = {signals};", environment=environment)


_PROPERTY_CODE = (
    syntax.SyntaxKind.ConcurrentAssertionMember,
    syntax.SyntaxKind.PropertyDeclaration,
    syntax.SyntaxKind.SequenceDeclaration,
)


# All that an inserted file may contain. Instances, binds and defparams could change the design.
_HELPER_CODE = (
    syntax.SyntaxKind.DataDeclaration,
    syntax.SyntaxKind.NetDeclaration,
    syntax.SyntaxKind.ParameterDeclarationStatement,
    syntax.SyntaxKind.TypedefDeclaration,
    syntax.SyntaxKind.ContinuousAssign,
    syntax.SyntaxKind.AlwaysBlock,
    syntax.SyntaxKind.AlwaysFFBlock,
    syntax.SyntaxKind.AlwaysCombBlock,
    syntax.SyntaxKind.InitialBlock,
    syntax.SyntaxKind.EmptyMember,
)


@dataclass(frozen=True)
class _Region:
    """A snippet that was inserted into the top module's file."""

    file: str
    start: int
    end: int
    source: Path

    def _covers(self, position: Optional[tuple]) -> bool:
        return position is not None and position[0] == self.file and self.start <= position[1] < self.end

    def holds(self, design: Design, node) -> bool:
        return self._covers(design.position(node.sourceRange.start))

    def declares(self, design: Design, symbol) -> bool:
        return self._covers(design.position(symbol.location))


def _insertion_point(design: Design) -> tuple:
    name, node = design.module_syntax()
    return name, node.endmodule.location.offset


def insert(files: dict, point: tuple, text: str) -> dict:
    name, offset = point
    return {**files, name: files[name][:offset] + "\n" + text + "\n" + files[name][offset:]}


def _statements(design: Design, region: _Region) -> list:
    """(label, statement) for each concurrent assertion directly inside a region."""
    found = []
    for member in design.top.body:
        if member.kind != ast.SymbolKind.ProceduralBlock:
            continue
        label, stmt = "", member.body
        if stmt.kind == ast.StatementKind.Block:
            # An empty scope is falsy, hence the explicit comparison.
            label, stmt = stmt.blockSymbol.name if stmt.blockSymbol is not None else "", stmt.body
        if stmt.kind == ast.StatementKind.ConcurrentAssertion and region.holds(design, stmt):
            found.append((label, stmt))
    return found


def _check_design(design: Design, regions: list, known: list) -> None:
    """Refuse anything that would let the inputs influence the verdict behind our back."""
    problems: list = []
    allowed = {design.position(stmt.sourceRange.start) for stmt in known}

    def assigned(expr) -> Optional[ast.Expression]:
        if isinstance(expr, ast.AssignmentExpression):
            return expr.left
        if isinstance(expr, ast.UnaryExpression) and "crement" in expr.op.name:
            return expr.operand
        return None

    def visit(node) -> None:
        if isinstance(node, (ast.ImmediateAssertionStatement, ast.ConcurrentAssertionStatement)):
            if design.position(node.sourceRange.start) not in allowed:
                problems.append("the design or a helper contains its own assert, assume or cover")
        target = assigned(node) if isinstance(node, ast.Expression) else None
        if target is None:
            return
        region = next((r for r in regions if r.holds(design, node)), None)
        if region is None:
            return
        for symbol in rtl_mutate.assigned_symbols(target):
            if not region.declares(design, symbol):
                problems.append(f"{region.source.name} drives the design signal '{symbol.name}'")

    design.top.visit(visit)
    module = design.module_syntax()[1]
    for region in regions:
        if module.endmodule.location.offset < region.end:
            problems.append(f"{region.source.name} closes the module it is inserted into")
        for member in module.members:
            if region.holds(design, member) and member.kind not in _PROPERTY_CODE + _HELPER_CODE:
                problems.append(f"{region.source.name} contains a {member.kind.name}, which is not helper logic")
    if problems:
        raise AuditError(problems[0])


def _helpers(design: Design, region: _Region) -> str:
    """The region without its property code, which has been lowered separately."""
    text = design.files[region.file]
    kept, position = [], region.start
    for member in design.module_syntax()[1].members:
        if member.kind in _PROPERTY_CODE and region.holds(design, member):
            _, start, end = design.locate(member.sourceRange)
            kept.append(text[position:start])
            position = end
    return "".join([*kept, text[position : region.end]])


def read_harness(job: Job, design: Design) -> Harness:
    """Find the assertion, lower it and work out what it observes."""
    point = _insertion_point(design)
    sva = read_source(job.sva)
    constraints = read_source(job.constraints) if job.constraints else ""
    if "`" in sva + constraints:
        raise AuditError("macros and directives are not allowed in assertion or constraint files")
    start = point[1] + 1
    regions = [_Region(point[0], start, start + len(sva), job.sva)]
    if job.constraints:
        start += len(sva) + 1
        regions.append(_Region(point[0], start, start + len(constraints), job.constraints))
    merged = elaborate(insert(design.files, point, f"{sva}\n{constraints}"), job.top, job.params, job.includes)

    found = [_statements(merged, region) for region in regions]
    _check_design(merged, regions, [stmt for group in found for _, stmt in group])
    if any(stmt.assertionKind in (ast.AssertionKind.Assume, ast.AssertionKind.Restrict) for _, stmt in found[0]):
        raise AuditError(f"{job.sva.name} makes assumptions; put them in a constraints file")
    asserts = [(n, s) for n, s in found[0] if s.assertionKind == ast.AssertionKind.Assert]
    chosen = [(n, s) for n, s in asserts if job.label in (None, n)]
    if len(chosen) != 1:
        names = ", ".join(n or "(unlabelled)" for n, _ in asserts) or "none"
        raise AuditError(f"{job.sva.name}: choose exactly one assertion with a label (found: {names})")
    label, stmt = chosen[0]

    monitor = lower(merged, stmt.propertySpec)
    if monitor.horizon + 1 >= job.depth:
        raise AuditError(f"an attempt takes {monitor.horizon + 1} cycles after reset, too many for depth {job.depth}")
    environment = _helpers(merged, regions[1]) if job.constraints else ""
    if job.constraints:
        for n, (_, assumption) in enumerate(found[1]):
            if assumption.assertionKind != ast.AssertionKind.Assume:
                raise AuditError(f"{job.constraints.name} contains something other than assumptions")
            environment += lower(merged, assumption.propertySpec).verilog(f"fw_a{n}", "assume (!{failed});")
    helpers = _helpers(merged, regions[0])
    reset = (
        "reg fw_started = 0;\n"
        f"always @(posedge {monitor.clock}) fw_started <= 1;\n"
        f"always @* if (!fw_started) assume ({job.reset});\n"
    )

    # Elaborating the lowered text checks it, and shows which design signals it reads.
    lowered = "\n".join([helpers, monitor.verilog("fw_p", "assert (!{failed});")])
    checked = elaborate(insert(design.files, point, lowered), job.top, job.params, job.includes)
    inserted = _Region(point[0], point[1] + 1, point[1] + 1 + len(lowered), job.sva)
    observed: set = set()

    def visit(node) -> None:
        if isinstance(node, ast.NamedValueExpression) and is_signal(node.symbol):
            if inserted.holds(checked, node) and not inserted.declares(checked, node.symbol):
                observed.add(node.symbol.name)

    checked.top.visit(visit)
    control = {monitor.clock} | set(re.findall(r"[A-Za-z_]\w*", job.reset))
    return Harness(
        label=label or "(unlabelled)",
        text=" ".join((merged.text(stmt.sourceRange) or "").split()),
        monitor=monitor,
        helpers=helpers,
        environment=environment,
        reset=reset,
        observed=tuple(sorted(observed - control)),
    )


# ------------------------------------------------------------------------------- SymbiYosys


@dataclass
class Prover:
    """Runs sby jobs, each in its own directory under `work`."""

    job: Job
    work: Path

    def _read(self, folder: str, names: list, done: str) -> list:
        includes = " ".join(f"-I{p}" for p in self.job.includes)
        params = [f"chparam -set {k} {v} {self.job.top}" for k, v in self.job.params.items()]
        return [f"read_verilog -sv -formal {includes} {folder}/{n}" for n in names] + params + [done]

    def run(self, name: str, mode: str, sources: dict, script: list, vcd: bool = False, options: tuple = ()) -> str:
        """PASS or FAIL, or whatever sby reported instead. `sources` maps folder -> files and
        `options` are further lines for the job's [options] section."""
        home = self.work / name
        listing = []
        for folder, files in sources.items():
            (home / folder).mkdir(parents=True)
            for file, text in files.items():
                (home / folder / file).write_text(text)
                listing.append(f"{folder}/{file} {home / folder / file}")
        sections = {
            "options": [
                f"mode {mode}", f"depth {self.job.depth}", f"timeout {self.job.timeout}",
                f"vcd {'on' if vcd else 'off'}", *options,
            ],  # fmt: skip
            "engines": [ENGINE],
            "script": script,
            "files": listing,
        }
        config = home / "job.sby"
        config.write_text("".join(f"[{title}]\n" + "\n".join(lines) + "\n\n" for title, lines in sections.items()))
        run = subprocess.run(
            [toolchain.tool("sby"), "-f", "-d", str(home / "out"), str(config)], capture_output=True, text=True
        )
        status = home / "out" / "status"
        verdict = status.read_text().split()[0] if status.is_file() else "ERROR"
        if verdict == "ERROR":
            errors = [line for line in run.stdout.splitlines() if "ERROR" in line]
            raise AuditError(f"sby could not run {name}: {errors[0] if errors else run.stdout[-300:]}")
        return verdict

    def check(self, name: str, mode: str, files: dict, vcd: bool = False) -> str:
        script = self._read("rtl", list(files), f"prep -top {self.job.top}")
        return self.run(name, mode, {"rtl": files}, script, vcd)

    def differs(self, name: str, original: dict, mutant: dict) -> str:
        """FAIL if some input makes a signal the assertion looks at differ between the designs."""
        top = self.job.top
        script = []
        for folder, files in (("original", original), ("mutant", mutant)):
            script += self._read(folder, list(files), f"prep -flatten -top {top}")
            script += ["delete -output o:*", "expose w:fw_obs", f"rename -top {folder}", f"design -stash {folder}"]
        script += [f"design -copy-from {folder} -as {folder} {folder}" for folder in ("original", "mutant")]
        script += ["miter -equiv -flatten -make_assert original mutant fw_miter", "prep -top fw_miter"]
        return self.run(name, "bmc", {"original": original, "mutant": mutant}, script)


# ------------------------------------------------------------------------------------ audit


def _lint(job: Job) -> None:
    toolchain.activate()
    output = io.StringIO()
    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
        status = stage0_governor.lint([str(p) for p in job.rtl], job.top, [str(p) for p in job.includes], [])
    if status:
        raise AuditError(f"Stage-0 lint failed, so no solver was started\n{output.getvalue().strip()}")


def _judge_mutant(prover: Prover, harness: Harness, design: Design, mutant: rtl_mutate.Mutant, name: str) -> dict:
    file, offset = _insertion_point(design)
    if mutant.file == file and mutant.start < offset:
        offset += len(mutant.replacement) - (mutant.end - mutant.start)
    point = (file, offset)
    broken = mutant.apply(design.files)
    result = {**mutant.describe(design.files), "distance": mutant.distance}
    try:
        elaborate(insert(broken, point, harness.asserting), prover.job.top, prover.job.params, prover.job.includes)
        verdict = prover.check(f"{name}_kill", "bmc", insert(broken, point, harness.asserting))
        if verdict == "FAIL":
            return {**result, "outcome": "killed"}
        if verdict == "PASS":
            # Never triggered on the broken design: it was not judged, so it cannot have missed anything.
            if prover.check(f"{name}_cover", "cover", insert(broken, point, harness.covering)) == "FAIL":
                return {**result, "outcome": "silenced"}
            original = insert(design.files, (file, _insertion_point(design)[1]), harness.observing(environment=False))
            same = prover.differs(f"{name}_diff", original, insert(broken, point, harness.observing(environment=True)))
            if same == "PASS":
                return {**result, "outcome": "equivalent"}
        return {**result, "outcome": "survived"}  # a solver that gives up is no evidence of a kill
    except (ElaborationError, AuditError) as exc:
        return {**result, "outcome": "invalid", "note": str(exc).split("\n")[0][:200]}


def _mutation_score(job: Job, prover: Prover, harness: Harness, design: Design, pool: ThreadPoolExecutor) -> dict:
    observed = {f"{design.top.hierarchicalPath}.{name}" for name in harness.observed}
    waiting = rtl_mutate.candidates(design, observed)
    results: list = []
    scored: list = []
    while waiting and len(scored) < job.min_scored:
        batch, waiting = waiting[: job.mutants], waiting[job.mutants :]
        names = [f"mutant{len(results) + n}" for n in range(len(batch))]
        results += pool.map(lambda pair: _judge_mutant(prover, harness, design, *pair), zip(batch, names))
        scored = [r for r in results if r["outcome"] in ("killed", "survived")]
    killed = sum(r["outcome"] == "killed" for r in scored)
    return {
        "killed": killed,
        "scored": len(scored),
        "kill_rate": round(killed / len(scored), 3) if scored else 0.0,
        "required_kill_rate": job.min_kill_rate,
        "required_scored": job.min_scored,
        "mutants": results,
    }


def rtl_commit(files: tuple) -> Optional[str]:
    """HEAD, but only if it holds exactly these bytes. Otherwise there is no commit to name."""

    def git(*args: str) -> str:
        run = subprocess.run(["git", "-C", str(files[0].parent), *args], capture_output=True, text=True)
        return run.stdout.strip() if run.returncode == 0 else ""

    root = git("rev-parse", "--show-toplevel")
    for path in files:
        name = os.path.relpath(path, os.path.realpath(root)) if root else ""
        committed = git("rev-parse", "--verify", "--quiet", f"HEAD:{name}")
        if not committed or committed != git("hash-object", str(path)):
            return None
    return git("rev-parse", "HEAD") or None


def _tool_version() -> str:
    def first_line(*command: str) -> str:
        return subprocess.run(command, capture_output=True, text=True).stdout.strip().split("\n")[0]

    sby = first_line(toolchain.tool("sby"), "--version").split()[-1]
    yosys = first_line(toolchain.tool("yosys"), "-V").split()[1]
    return f"sby {sby}, yosys {yosys}"


def _name(path: Path) -> str:
    path = path.resolve()
    return str(path.relative_to(hc.ROOT)) if path.is_relative_to(hc.ROOT) else path.name


def audit(job: Job, work: Optional[Path] = None) -> dict:
    """Judge one assertion and return the unsigned receipt. Raises AuditError without a verdict."""
    if not 1 <= job.depth <= MAX_DEPTH:
        raise AuditError(f"depth must be between 1 and {MAX_DEPTH}")
    job_files = tuple(Path(p).resolve() for p in job.rtl)
    files = {p.name: read_source(p) for p in job_files}
    if len(files) != len(job_files):
        raise AuditError("two RTL files have the same name")
    _lint(job)
    with contextlib.ExitStack() as stack:
        if work is None:
            work = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="sva_firewall_")))
        try:
            design = elaborate(files, job.top, job.params, job.includes)
            harness = read_harness(job, design)
        except (ElaborationError, Unsupported) as exc:
            raise AuditError(f"{type(exc).__name__}: {exc}") from None
        prover = Prover(job, work)
        pool = stack.enter_context(ThreadPoolExecutor(os.cpu_count()))
        point = _insertion_point(design)
        cover = pool.submit(prover.check, "cover", "cover", insert(files, point, harness.covering))
        bmc = pool.submit(prover.check, "bmc", "bmc", insert(files, point, harness.asserting), vcd=True)
        checks = {"cover": cover.result(), "bmc": bmc.result(), "mutation_kill": "SKIPPED"}
        unsettled = [name for name in ("cover", "bmc") if checks[name] not in ("PASS", "FAIL")]
        if unsettled:
            raise AuditError(f"the solver gave no answer for {', '.join(unsettled)} ({checks[unsettled[0]]})")

        mutation = None
        if checks["cover"] == "FAIL":
            verdict = VACUOUS
            reason = f"no attempt gets past its antecedent and finishes within {job.depth} cycles, so nothing was checked"
        elif checks["bmc"] == "FAIL":
            verdict, reason = VIOLATED, "the design breaks this assertion"
        else:
            mutation = _mutation_score(job, prover, harness, design, pool)
            strong = mutation["scored"] >= job.min_scored and mutation["kill_rate"] >= job.min_kill_rate
            checks["mutation_kill"] = "PASS" if strong else "FAIL"
            verdict = TRUSTWORTHY if strong else WEAK
            reason = f"noticed {mutation['killed']} of {mutation['scored']} bugs planted in the logic it observes"

    constraints = None
    if job.constraints:
        locked = referee_lock.is_locked(job.constraints.resolve())
        checks["constraints_locked"] = "PASS" if locked else "FAIL"
        constraints = {"file": _name(job.constraints), "sha256": stage0_governor.digest(job.constraints)}
    return {
        "oracle": "formal",
        "verdict": verdict,
        "reason": reason,
        "rtl_commit": rtl_commit(job_files),
        "tool_version": _tool_version(),
        "checks": checks,
        "assertion": {
            "label": harness.label,
            "text": harness.text,
            "file": _name(job.sva),
            "sha256": stage0_governor.digest(job.sva),
            "observes": list(harness.observed),
        },
        "design": {
            "top": job.top,
            "params": job.params,
            "reset": job.reset,
            "files": {_name(p): stage0_governor.digest(p) for p in job_files},
        },
        "constraints": constraints,
        "bound": {"depth": job.depth, "horizon": harness.monitor.horizon},
        "mutation": mutation,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


# --------------------------------------------------------------------------------- receipts


def _canonical(receipt: dict) -> bytes:
    unsigned = {k: v for k, v in receipt.items() if k not in ("signature", "seal")}
    return json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode()


def _signing_key() -> Ed25519PrivateKey:
    """This machine's key, made on first use. It proves a receipt left this engine unaltered; it
    cannot stop a process with the same user's file access from reading it."""
    if not SIGNING_KEY.is_file():
        SIGNING_KEY.parent.mkdir(parents=True, exist_ok=True)
        pem = Ed25519PrivateKey.generate().private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
        )
        with contextlib.suppress(FileExistsError):  # another audit may have just made one
            with open(os.open(SIGNING_KEY, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as handle:
                handle.write(pem)
    return serialization.load_pem_private_key(SIGNING_KEY.read_bytes(), password=None)


def _public_bytes(key: Ed25519PublicKey) -> bytes:
    return key.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def issue(receipt: dict, directory: Optional[Path] = None) -> Path:
    """Sign and seal a receipt, and store it where the OKF validator looks.

    The validator, which has no packages to rely on, checks the seal. The signature is for others:
    it can be verified on any machine that knows the public key."""
    key = _signing_key()
    signed = {
        **receipt,
        "signature": {
            "algorithm": "ed25519",
            "public_key": _public_bytes(key.public_key()).hex(),
            "value": base64.b64encode(key.sign(_canonical(receipt))).decode(),
        },
    }
    return validator.store(signed, directory)


def verify(path: Path, public_key: Optional[str] = None) -> dict:
    """The receipt at `path`, if its name, signature and signer check out. Raises AuditError.

    The signer must be `public_key` (hex), by default this machine's own key: a receipt that
    vouches for itself with a key of its own proves nothing. A receipt of this machine must also
    carry its seal, which nobody else can check.
    """
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != path.stem:
        raise AuditError("contents do not match the file name")
    try:
        receipt = json.loads(data)
        signer, value = receipt["signature"]["public_key"], base64.b64decode(receipt["signature"]["value"])
        trusted = public_key or _public_bytes(_signing_key().public_key()).hex()
        if signer != trusted:
            raise AuditError(f"signed by an unknown key {str(signer)[:16]}...")
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(trusted)).verify(value, _canonical(receipt))
    except (ValueError, KeyError, TypeError):
        raise AuditError("not a signed receipt") from None
    except InvalidSignature:
        raise AuditError("the signature does not match the contents") from None
    if public_key is None:
        try:
            validator.authenticate(path)
        except validator.Invalid as exc:
            raise AuditError(str(exc)) from None
    return receipt


# -------------------------------------------------------------------------------------- CLI


def summary(receipt: dict) -> str:
    lines = [f"{receipt['verdict']:<12} {receipt['assertion']['label']}: {receipt['reason']}"]
    lines.append("             " + "  ".join(f"{name}={result}" for name, result in receipt["checks"].items()))
    for mutant in (receipt["mutation"] or {}).get("mutants", []):
        lines.append(f"             {mutant['outcome']:<10} {mutant['file']}:{mutant['line']} {mutant['mutated'][:90]}")
    if receipt["rtl_commit"] is None:
        lines.append("             the RTL differs from HEAD, so this receipt cannot back an OKF document")
    return "\n".join(lines)


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description="SVA sign-off firewall")
    commands = parser.add_subparsers(dest="action", required=True)
    cli = commands.add_parser("audit", help="judge an assertion and issue a receipt")
    cli.add_argument("rtl", nargs="+", type=Path)
    cli.add_argument("--sva", required=True, type=Path)
    cli.add_argument("--label", help="which assertion, if the file has several")
    cli.add_argument("--top", required=True)
    cli.add_argument("--reset", required=True, help="expression that is true in reset, e.g. '!rst_n'")
    cli.add_argument("--constraints", type=Path)
    cli.add_argument("--param", action="append", default=[], metavar="NAME=VALUE")
    cli.add_argument("--incdir", action="append", default=[], type=Path)
    cli.add_argument("--depth", type=int, default=MAX_DEPTH)
    cli.add_argument("--receipts", type=Path, help="store the receipt here instead of where OKF looks for it")
    cli.add_argument("--work", type=Path, help="keep solver files and counterexamples in this new directory")
    check = commands.add_parser("verify", help="check a receipt's hash and signature")
    check.add_argument("receipt", type=Path)
    check.add_argument("--public-key", help="hex key to trust instead of this machine's")
    args = parser.parse_args(argv)
    try:
        if args.action == "verify":
            receipt = verify(args.receipt, args.public_key)
            print(f"ok {receipt['verdict']} {receipt['assertion']['label']}")
            return 0
        job = Job(
            rtl=tuple(args.rtl), top=args.top, reset=args.reset, sva=args.sva, label=args.label,
            params=dict(p.split("=", 1) for p in args.param), constraints=args.constraints,
            includes=tuple(p.resolve() for p in args.incdir), depth=args.depth,
        )  # fmt: skip
        if args.work:
            args.work.mkdir(parents=True)
        receipt = audit(job, args.work.resolve() if args.work else None)
        print(summary(receipt))
        print(f"             receipt {issue(receipt, args.receipts)}")
        return 0 if receipt["verdict"] == TRUSTWORTHY else 1
    except (AuditError, toolchain.MissingTool, OSError, ValueError) as exc:
        print(f"no verdict: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
