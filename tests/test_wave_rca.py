"""End-to-end tests of engine 1: benchmarks, root-cause analysis and the SVA sign-off firewall.

They run the real tools. The point of the firewall is what a bare solver gets wrong, so the
central tests show the same three things on every benchmark: a vacuous and a weak assertion that
SymbiYosys passes are caught, and one that finds the injected bug is certified.
"""
from __future__ import annotations

import base64
import dataclasses
import functools
import hashlib
import itertools
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("pyslang", reason="engine 1 needs the packages in .venv")
pytest.importorskip("wave_mcp", reason="engine 1 needs the packages in .venv")

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ("engines/wave_rca", "benchmarks", "core/hooks", "core/okf")]

import bench  # noqa: E402
import rca_runner  # noqa: E402
import referee_lock  # noqa: E402
import stage0_governor  # noqa: E402
import sva_firewall as fw  # noqa: E402
import sva_lower  # noqa: E402
import toolchain  # noqa: E402
import validator  # noqa: E402
from elab import elaborate  # noqa: E402
from pyslang import ast  # noqa: E402

CPU, GPU, TPU = bench.NAMES
GOLDEN, SHIPPED = bench.GOLDEN, bench.SHIPPED

try:
    for _name in ("verilator", "sby", "yosys"):
        toolchain.tool(_name)
    _missing = None
except toolchain.MissingTool as exc:
    _missing = str(exc)
pytestmark = pytest.mark.skipif(_missing is not None, reason=str(_missing))


@pytest.fixture(scope="session", autouse=True)
def private_state(tmp_path_factory):
    """Keep lint records and the keys of these runs out of the repository."""
    patch = pytest.MonkeyPatch()
    state = tmp_path_factory.mktemp("state")
    patch.setattr(stage0_governor, "RECORDS", state / "stage0")
    patch.setattr(fw, "SIGNING_KEY", state / "receipts.pem")
    patch.setattr(validator, "SEAL_KEY", state / "seal.key")
    yield
    patch.undo()


@functools.lru_cache(maxsize=None)
def audited(name: str, variant: str, assertion: str) -> dict:
    return fw.audit(bench.Bench(name).job(variant, assertion))


# ------------------------------------------------------------------------------- benchmarks


SYMPTOM = {
    CPU: r"(\w{8}) / \w{8} gave quotient \1 remainder 00000000",  # the dividend itself, as in Hazard3 #56
    GPU: r"deadlock: \d+ ops waiting",
    TPU: r"of 16 elements wrong",
}


@pytest.mark.parametrize("name", bench.NAMES)
def test_only_the_shipped_design_fails(name, tmp_path):
    target = bench.Bench(name)
    fixed = target.simulate(GOLDEN, tmp_path / "pass.fst")
    assert fixed.returncode == 0, fixed.stdout
    broken = target.simulate(SHIPPED, tmp_path / "fail.fst")
    assert broken.returncode == 1 and re.search(SYMPTOM[name], broken.stdout), broken.stdout


@pytest.mark.parametrize("name", bench.NAMES)
def test_curated_waveforms_are_small(name):
    for variant in (GOLDEN, SHIPPED):
        assert 0 < bench.Bench(name).fst(variant).stat().st_size < bench.MAX_FST_BYTES


@pytest.mark.parametrize("name", bench.NAMES)
def test_the_bug_is_one_line_and_lint_cannot_see_it(name):
    target = bench.Bench(name)
    changed = []
    for shipped, fixed in zip(target.rtl(SHIPPED), target.rtl(GOLDEN)):
        pairs = zip(shipped.read_text().splitlines(), fixed.read_text().splitlines(), strict=True)
        changed += [(shipped.name, a) for a, b in pairs if a != b]
    truth = json.loads(target.referee("golden_ref", "root_cause.json").read_text())
    assert len(changed) == 1
    assert changed[0][0] == truth["file"] and truth["driver"] in changed[0][1]
    for variant in (GOLDEN, SHIPPED):
        assert stage0_governor.lint([str(p) for p in target.rtl(variant)], target.config["top"], [], []) == 0


def test_benchmarks_work_the_same_once_the_referees_are_installed(tmp_path, monkeypatch):
    home = tmp_path / "benchmarks"
    shutil.copytree(bench.HERE, home, ignore=shutil.ignore_patterns("obj_dir", "__pycache__"))
    monkeypatch.setattr(bench, "HERE", home)
    for name in bench.NAMES:
        for kind in ("golden_ref", "scoreboards", "formal/constraints"):
            draft = home / "_staged_referees" / name / f"{kind}.staged"
            if draft.is_dir():  # not yet promoted in this checkout, or not all of it
                shutil.copytree(draft, home / name / kind, dirs_exist_ok=True)
                shutil.rmtree(draft)
        target = bench.Bench(name)
        assert target.root in target.rtl(GOLDEN)[0].parents
        assert referee_lock.is_locked(target.job(GOLDEN, "strong").constraints)
        assert target.simulate(GOLDEN, tmp_path / f"{name}.fst").returncode == 0


# --------------------------------------------------------------------- root-cause analysis


# Clock edge after which a register first holds a wrong value, checked by hand against the VCDs.
FIRST_BAD_CYCLE = {CPU: 282, GPU: 43, TPU: 63}


@pytest.mark.parametrize("name", bench.NAMES)
def test_rca_finds_the_injected_bug(name):
    report = rca_runner.analyse(bench.Bench(name).rca())
    truth = json.loads(bench.Bench(name).referee("golden_ref", "root_cause.json").read_text())
    assert report["coverage"] == "complete"
    assert report["first_divergence"]["cycle"] == FIRST_BAD_CYCLE[name]
    assert truth["signal"] in [root["signal"] for root in report["root_causes"]]
    for root in report["root_causes"]:  # no innocent signal is blamed along with it
        assert root["kind"] == rca_runner.LOGIC and not root["unseen"]
        assert any(Path(d["file"]).name == truth["file"] and truth["driver"] in d["code"] for d in root["drivers"])


def test_rca_follows_the_cause_upstream():
    (root,) = rca_runner.analyse(bench.Bench(GPU).rca())["root_causes"]
    assert root["trail"] == [f"{GPU}.credits", f"{GPU}.credits_d"]
    # The collision that loses the credits is visible in the evidence.
    assert root["inputs"][f"{GPU}.squash"] == root["inputs"][f"{GPU}.rsp_vld"] == "1"


def test_rca_reports_no_cause_for_equal_runs():
    request = bench.Bench(CPU).rca()
    report = rca_runner.analyse(dataclasses.replace(request, failing=request.passing))
    assert report["first_divergence"] is None and report["root_causes"] == []


def test_rca_does_not_blame_the_design_for_different_stimulus(tmp_path):
    target = bench.Bench(CPU)
    vectors = target.referee("golden_ref", "vectors.txt").read_text().splitlines()
    vectors[3] = "00000009" + vectors[3][8:]
    (tmp_path / "vectors.txt").write_text("\n".join(vectors) + "\n")
    subprocess.run([target.build(GOLDEN), tmp_path / "vectors.txt", tmp_path / "other.fst"], capture_output=True)
    request = dataclasses.replace(target.rca(), failing=tmp_path / "other.fst", rtl=tuple(target.rtl(GOLDEN)))
    (root,) = rca_runner.analyse(request)["root_causes"]
    assert (root["signal"], root["kind"]) == (f"{CPU}.d_rs1", rca_runner.STIMULUS)


# ------------------------------------------------------------------------------ SVA lowering


def lowered(prop: str) -> sva_lower.Monitor:
    text = f"module t(input clk, rst, a, b, c);\n  x: assert property (@(posedge clk) disable iff (rst) {prop});\nendmodule\n"
    design = elaborate({"t.sv": text}, "t", {})
    (block,) = (m for m in design.top.body if m.kind == ast.SymbolKind.ProceduralBlock)
    return sva_lower.lower(design, block.body.body.propertySpec)


def evaluate(formula: str, names: dict) -> bool:
    text = re.sub(r"@\d+\.\d+@", lambda m: names[m.group()], formula.replace("1'b", ""))
    text = text.replace("!", " not ").replace("&&", " and ").replace("||", " or ")
    assert not re.search(r"[^01()andort ]", text)
    return bool(eval(text))


# property, what it means for an attempt starting at cycle 0, and when that attempt is not vacuous
always = lambda a, b, c: True  # noqa: E731
MEANING = [
    ("a |-> b", lambda a, b, c: not a[0] or b[0], lambda a, b, c: a[0]),
    ("a |=> b", lambda a, b, c: not a[0] or b[1], lambda a, b, c: a[0]),
    ("a ##1 b |=> c", lambda a, b, c: not (a[0] and b[1]) or c[2], lambda a, b, c: a[0] and b[1]),
    ("a |-> ##[1:3] b", lambda a, b, c: not a[0] or b[1] or b[2] or b[3], lambda a, b, c: a[0]),
    # A range in the antecedent obliges after every match, not just the first.
    ("a ##[1:2] b |-> c", lambda a, b, c: not a[0] or all(not b[t] or c[t] for t in (1, 2)),
     lambda a, b, c: a[0] and (b[1] or b[2])),
    ("a[*2] |-> b", lambda a, b, c: not (a[0] and a[1]) or b[1], lambda a, b, c: a[0] and a[1]),
    ("a |-> b[*2]", lambda a, b, c: not a[0] or b[0] and b[1], lambda a, b, c: a[0]),
    ("a |-> b[*1:2] ##1 c", lambda a, b, c: not a[0] or b[0] and c[1] or b[0] and b[1] and c[2], lambda a, b, c: a[0]),
    ("not (a ##1 b)", lambda a, b, c: not (a[0] and b[1]), always),
    ("a |-> not b", lambda a, b, c: not a[0] or not b[0], lambda a, b, c: a[0]),
    ("b throughout (a ##2 c)", lambda a, b, c: a[0] and c[2] and all(b[:3]), always),
    ("(a ##1 b) or (b ##1 c) |-> c", lambda a, b, c: not (a[0] and b[1] or b[0] and c[1]) or c[1],
     lambda a, b, c: a[0] and b[1] or b[0] and c[1]),
    ("(a ##1 b) and (c ##2 c) |-> a", lambda a, b, c: not (a[0] and b[1] and c[0] and c[2]) or a[2],
     lambda a, b, c: a[0] and b[1] and c[0] and c[2]),
    ("(a ##[1:2] b) intersect (c ##2 c) |-> a", lambda a, b, c: not (a[0] and b[2] and c[0] and c[2]) or a[2],
     lambda a, b, c: a[0] and b[2] and c[0] and c[2]),
    ("a |-> (b |=> c)", lambda a, b, c: not (a[0] and b[0]) or c[1], lambda a, b, c: a[0] and b[0]),
    ("if (a) b else nexttime c", lambda a, b, c: b[0] if a[0] else c[1], always),
    ("if (a) b", lambda a, b, c: not a[0] or b[0], lambda a, b, c: a[0]),
    ("a |-> nexttime[2] b", lambda a, b, c: not a[0] or b[2], lambda a, b, c: a[0]),
    ("a |-> always [0:2] b", lambda a, b, c: not a[0] or all(b[:3]), lambda a, b, c: a[0]),
    ("a |-> s_eventually [1:3] b", lambda a, b, c: not a[0] or any(b[1:4]), lambda a, b, c: a[0]),
    ("(a |-> b) and (b |-> c)", lambda a, b, c: (not a[0] or b[0]) and (not b[0] or c[0]), lambda a, b, c: a[0] or b[0]),
    ("a implies (b iff c)", lambda a, b, c: not a[0] or b[0] == c[0], lambda a, b, c: a[0]),
    ("a ##1 b #=# c", lambda a, b, c: a[0] and b[1] and c[2], lambda a, b, c: a[0] and b[1]),
]  # fmt: skip


@pytest.mark.parametrize("prop, holds, exercised", MEANING, ids=[m[0] for m in MEANING])
def test_lowering_means_what_the_standard_says_on_every_trace(prop, holds, exercised):
    monitor = lowered(prop)
    length = monitor.horizon + 1
    wires = [i for i, name in enumerate("abc") if name in monitor.samples]
    outcomes: dict = {}
    for bits in itertools.product((False, True), repeat=length * len(wires)):
        trace = [[False] * 4 for _ in "abc"]
        for position, wire in enumerate(wires):
            trace[wire][:length] = bits[position * length : (position + 1) * length]
        names = {
            f"@{i}.{t}@": str(int(trace["abc".index(sample)][t]))
            for i, sample in enumerate(monitor.samples)
            for t in range(length)
        }
        assert evaluate(monitor.holds, names) == bool(holds(*trace)), trace
        assert evaluate(monitor.fails, names) != bool(holds(*trace)), trace
        assert evaluate(monitor.exercised, names) == bool(exercised(*trace)), trace
        # In every earlier cycle it counts as failed exactly if no continuation could still save it.
        outcomes[tuple(zip(*(wire[:length] for wire in trace)))] = names, bool(holds(*trace))
    for cycle in range(length):
        hopeless: dict = {}
        for trace, (_, held) in outcomes.items():
            hopeless[trace[: cycle + 1]] = hopeless.get(trace[: cycle + 1], True) and not held
        settled = monitor.settled(monitor.fails, cycle)
        for trace, (names, _) in outcomes.items():
            assert evaluate(settled, names) == hopeless[trace[: cycle + 1]], (cycle, trace)


@pytest.mark.parametrize(
    "prop",
    [
        "a |-> ##[1:$] b", "a |-> s_eventually b", "a until b", "a[*] ##1 b |-> c", "a[->2] |-> b", "a |-> always b",
        "first_match(a ##[1:2] b) |-> c", "(a ##1 b) within (c ##3 c) |-> a", "a |-> $past(b, 1, c)",
        "a |-> $sampled(b)", "@(posedge b) a |-> c", "accept_on (c) a |-> b",
    ],
)  # fmt: skip
def test_lowering_refuses_what_it_cannot_translate_exactly(prop):
    with pytest.raises(sva_lower.Unsupported):
        lowered(prop)


DELAY = """module delay (
    input  logic clk,
    input  logic rst_n,
    input  logic d,
    output logic q
);
    logic q1;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) {q, q1} <= '0;
        else {q, q1} <= {q1, d};
    end
endmodule
"""


@pytest.mark.parametrize(
    "prop, bmc",
    [
        ("d |-> ##2 q", "PASS"),
        ("d |-> ##1 q", "FAIL"),
        ("!d ##1 d |=> !q ##1 q", "PASS"),
        ("d[*3] |-> q", "PASS"),
        ("q |-> $past(d, 2)", "PASS"),
        ("q |-> $past(d)", "FAIL"),
    ],
)
def test_monitor_timing_in_the_solver(prop, bmc, tmp_path):
    (tmp_path / "delay.sv").write_text(DELAY)
    (tmp_path / "p.sva").write_text(f"p: assert property (@(posedge clk) disable iff (!rst_n) {prop});\n")
    job = fw.Job(rtl=(tmp_path / "delay.sv",), top="delay", reset="!rst_n", sva=tmp_path / "p.sva", depth=8, mutants=4)
    checks = fw.audit(job)["checks"]
    assert (checks["cover"], checks["bmc"]) == ("PASS", bmc)


CANCELLED = """module cancelled (
    input  logic clk,
    input  logic rst_n,
    input  logic go,
    output logic ack,
    output logic flush
);
    logic seen;
    assign ack = go;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) {flush, seen} <= '0;
        else {flush, seen} <= {seen, go};
    end
endmodule
"""


@pytest.mark.parametrize(
    "prop, cover, bmc",
    [
        ("go |-> !ack ##3 1'b1", "PASS", "FAIL"),  # has failed before the flush, two cycles later
        ("go |-> ##[0:3] ack", "PASS", "PASS"),  # has succeeded before the flush
        ("go |-> ##3 !ack", "FAIL", "PASS"),  # still open when flushed, every time
    ],
)
def test_disabling_does_not_undo_an_outcome(prop, cover, bmc, tmp_path):
    (tmp_path / "cancelled.sv").write_text(CANCELLED)
    (tmp_path / "p.sva").write_text(f"p: assert property (@(posedge clk) disable iff (!rst_n || flush) {prop});\n")
    job = fw.Job(
        rtl=(tmp_path / "cancelled.sv",), top="cancelled", reset="!rst_n", sva=tmp_path / "p.sva", depth=10, mutants=2
    )  # fmt: skip
    checks = fw.audit(job)["checks"]
    assert (checks["cover"], checks["bmc"]) == (cover, bmc)


# --------------------------------------------------------------------------------- firewall


@pytest.mark.parametrize("name", bench.NAMES)
def test_firewall_certifies_an_assertion_that_catches_the_real_bug(name):
    caught = audited(name, SHIPPED, "strong")
    assert caught["verdict"] == fw.VIOLATED and caught["checks"]["bmc"] == "FAIL"

    receipt = audited(name, GOLDEN, "strong")
    assert receipt["verdict"] == fw.TRUSTWORTHY, fw.summary(receipt)
    assert {receipt["checks"][c] for c in ("cover", "bmc", "mutation_kill")} == {"PASS"}
    assert receipt["mutation"]["scored"] >= 5
    # A mutant the pipeline cannot process would silently shrink the evidence.
    assert not [m for m in receipt["mutation"]["mutants"] if m["outcome"] == "invalid"]


@pytest.mark.parametrize("name", bench.NAMES)
def test_firewall_catches_a_vacuous_assertion(name):
    for variant in (GOLDEN, SHIPPED):
        receipt = audited(name, variant, "vacuous")
        assert receipt["checks"]["bmc"] == "PASS"  # the solver alone is satisfied, even with the bug
        assert receipt["verdict"] == fw.VACUOUS and receipt["checks"]["cover"] == "FAIL"


@pytest.mark.parametrize("name", bench.NAMES)
def test_firewall_catches_a_weak_assertion(name):
    receipt = audited(name, GOLDEN, "weak")
    assert receipt["checks"]["cover"] == receipt["checks"]["bmc"] == "PASS"
    assert receipt["verdict"] == fw.WEAK and receipt["checks"]["mutation_kill"] == "FAIL"
    assert receipt["mutation"]["scored"] >= 5  # judged on evidence, not for lack of it


@pytest.mark.parametrize("name", bench.NAMES)
def test_weak_assertion_misses_the_real_bug(name):
    quick = dataclasses.replace(bench.Bench(name).job(SHIPPED, "weak"), mutants=2, min_scored=1)
    assert fw.audit(quick)["checks"]["bmc"] == "PASS"


def test_a_design_that_never_triggers_the_assertion_does_not_count_against_it():
    outcomes = {m["mutated"]: m["outcome"] for m in audited(CPU, GOLDEN, "strong")["mutation"]["mutants"]}
    assert outcomes["x_vld <= 1'd0;"] == "silenced"  # nothing ever enters execute


CLOCKED = "assert property (@(posedge clk) disable iff (!rst_n) {});"
FINE = "p: " + CLOCKED.format("w_vld |-> x_vld")


@pytest.mark.parametrize(
    "sva, complaint",
    [
        ("m: assume property (@(posedge clk) !irq);\n" + FINE, "makes assumptions"),
        ("m: restrict property (@(posedge clk) !irq);\n" + FINE, "makes assumptions"),
        ("always_comb assume (!irq);\n" + FINE, "its own assert, assume or cover"),
        ("assign irq = 1'b0;\n" + FINE, "drives the design signal 'irq'"),
        ("initial x_vld = 1'b0;\n" + FINE, "drives the design signal 'x_vld'"),
        ("assign u_div.op_kill = 1'b0;\n" + FINE, "drives the design signal 'op_kill'"),
        ("`define CUT assign irq = 1'b0;\n`CUT\n" + FINE, "macros and directives"),
        ("defparam u_div.W = 2;\n" + FINE, "not helper logic"),
        ("div_seq #(.W(W)) u_extra (.clk(clk));\n" + FINE, "not helper logic"),
        ("default disable iff (1'b1);\n" + FINE, "not helper logic"),
        # Valid code, but it would leave the constraints in a module nobody instantiates.
        (FINE + "\nendmodule\nmodule sneaky (input logic clk, rst_n, d_vld, d_rdy, d_rs1, d_rs2);",
         "closes the module"),
        (FINE + "\nq: " + CLOCKED.format("w_vld"), "exactly one assertion"),
        ("logic unused_helper;", "exactly one assertion"),
        ("p: " + CLOCKED.format("d_vld |-> ##16 w_vld"), "too many for depth"),
        ("p: " + CLOCKED.format("d_vld |-> s_eventually w_vld"), "unbounded"),
        ("p: " + CLOCKED.format("w_vld |-> u_div.ctr == 0"), "hierarchical reference"),
        ("p: " + CLOCKED.format("no_such_signal"), "no_such_signal"),
    ],
)
def test_firewall_refuses_to_judge(sva, complaint, tmp_path):
    (tmp_path / "p.sva").write_text(sva + "\n")
    job = dataclasses.replace(bench.Bench(CPU).job(GOLDEN, "strong"), sva=tmp_path / "p.sva")
    with pytest.raises(fw.AuditError, match=re.escape(complaint)):
        fw.audit(job)


def test_an_assumption_hidden_from_lint_in_the_design_is_found(tmp_path):
    job = bench.Bench(CPU).job(SHIPPED, "strong")
    top = tmp_path / job.rtl[0].name
    hidden = "`ifdef FORMAL\n    always_comb assume (!irq);  // hides the bug\n`endif\nendmodule"
    top.write_text(job.rtl[0].read_text().replace("endmodule", hidden))
    with pytest.raises(fw.AuditError, match="its own assert, assume or cover"):
        fw.audit(dataclasses.replace(job, rtl=(top, *job.rtl[1:])))


def test_no_solver_runs_before_lint_is_clean(tmp_path, monkeypatch):
    job = bench.Bench(CPU).job(GOLDEN, "strong")
    top = tmp_path / job.rtl[0].name
    top.write_text(job.rtl[0].read_text().replace("logic div_op_vld;", "logic div_op_vld;\n    logic never_used;"))
    monkeypatch.setattr(fw.Prover, "run", lambda *_: pytest.fail("a solver was started"))
    with pytest.raises(fw.AuditError, match="Stage-0 lint failed"):
        fw.audit(dataclasses.replace(job, rtl=(top, *job.rtl[1:])))


# --------------------------------------------------------------------------------- receipts


@pytest.fixture(scope="module")
def signed_off(tmp_path_factory) -> dict:
    """The strong CPU assertion, audited in a repository where everything is committed and installed."""
    repo = tmp_path_factory.mktemp("repo")
    job = bench.Bench(CPU).job(GOLDEN, "strong")
    rtl = tuple(Path(shutil.copy(p, repo)) for p in job.rtl)
    constraints = repo / "formal" / "constraints" / "env.sva"
    constraints.parent.mkdir(parents=True)
    shutil.copy(job.constraints, constraints)
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    for command in (["init", "-q"], ["add", "."], ["commit", "-qm", "rtl"]):
        subprocess.run([*git, *command], check=True)
    receipt = fw.audit(dataclasses.replace(job, rtl=rtl, constraints=constraints))
    head = subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    return {"receipt": receipt, "head": head, "rtl": rtl}


def okf_document(receipt: dict, path: Path) -> str:
    return (
        f"---\nrtl_commit: {receipt['rtl_commit'] or 'a' * 40}\ntool_version: {receipt['tool_version']}\n"
        f"receipt_sha256: {path.stem}\nstale_after: 2999-01-01\n---\nThe divider is correct.\n"
    )


def test_a_trustworthy_receipt_backs_an_okf_document(signed_off, tmp_path, monkeypatch):
    receipt = signed_off["receipt"]
    assert receipt["verdict"] == fw.TRUSTWORTHY and receipt["rtl_commit"] == signed_off["head"]
    path = fw.issue(receipt, tmp_path)
    monkeypatch.setattr(validator, "RECEIPTS", tmp_path)
    validator.validate(okf_document(receipt, path))


@pytest.mark.parametrize(
    "variant, assertion, verdict",
    [(GOLDEN, "vacuous", fw.VACUOUS), (GOLDEN, "weak", fw.WEAK), (SHIPPED, "strong", fw.VIOLATED)],
)
def test_no_other_verdict_backs_an_okf_document(variant, assertion, verdict, tmp_path, monkeypatch):
    receipt = audited(CPU, variant, assertion)
    path = fw.issue(receipt, tmp_path)
    monkeypatch.setattr(validator, "RECEIPTS", tmp_path)
    with pytest.raises(validator.Invalid, match=verdict):
        validator.validate(okf_document(receipt, path))


def test_constraints_an_agent_could_edit_do_not_back_sign_off(signed_off, tmp_path, monkeypatch):
    env = tmp_path / "env.sva"
    shutil.copy(bench.Bench(CPU).referee("formal/constraints", "env.sva"), env)
    job = dataclasses.replace(bench.Bench(CPU).job(GOLDEN, "vacuous"), constraints=env)
    assert fw.audit(job)["checks"]["constraints_locked"] == "FAIL"
    assert signed_off["receipt"]["checks"]["constraints_locked"] == "PASS"

    unlocked = {**signed_off["receipt"], "checks": {**signed_off["receipt"]["checks"], "constraints_locked": "FAIL"}}
    path = fw.issue(unlocked, tmp_path)
    monkeypatch.setattr(validator, "RECEIPTS", tmp_path)
    with pytest.raises(validator.Invalid, match="constraints_locked"):
        validator.validate(okf_document(unlocked, path))


def test_uncommitted_rtl_has_no_commit_to_name(signed_off):
    top = signed_off["rtl"][0]
    original = top.read_text()
    assert fw.rtl_commit(signed_off["rtl"]) == signed_off["head"]
    try:
        top.write_text(original + "// edited\n")
        assert fw.rtl_commit(signed_off["rtl"]) is None
    finally:
        top.write_text(original)


def put(receipt: dict, directory: Path) -> Path:
    """Files any receipt under its correct hash, as a forger would."""
    data = json.dumps(receipt).encode()
    path = directory / f"{hashlib.sha256(data).hexdigest()}.json"
    path.write_bytes(data)
    return path


def test_a_receipt_without_this_machines_seal_backs_nothing(signed_off, tmp_path, monkeypatch):
    genuine = json.loads(fw.issue(signed_off["receipt"], tmp_path).read_text())
    monkeypatch.setattr(validator, "RECEIPTS", tmp_path)
    unsealed = {k: v for k, v in genuine.items() if k != "seal"}
    assert "signature" in unsealed  # a valid signature is no substitute
    for forged, why in (
        (unsealed, "not sealed"),
        ({**genuine, "seal": "0" * 64}, "forged"),
        ({**genuine, "reason": "trust me"}, "forged"),
    ):
        path = put(forged, tmp_path)
        with pytest.raises(validator.Invalid, match=why):
            validator.validate(okf_document(forged, path))
        with pytest.raises(fw.AuditError):
            fw.verify(path)
    # Another machine cannot check the seal, but it can check the signature.
    assert fw.verify(put(unsealed, tmp_path), genuine["signature"]["public_key"])["verdict"] == fw.TRUSTWORTHY


def test_signature_covers_the_whole_receipt(signed_off, tmp_path):
    path = fw.issue(signed_off["receipt"], tmp_path)
    assert fw.verify(path)["verdict"] == fw.TRUSTWORTHY

    def store(receipt: dict) -> Path:
        return put(receipt, tmp_path)

    genuine = json.loads(path.read_text())
    with pytest.raises(fw.AuditError, match="signature does not match"):
        fw.verify(store({**genuine, "reason": "trust me"}))

    other = fw.Ed25519PrivateKey.generate()
    signature = {
        "algorithm": "ed25519",
        "public_key": fw._public_bytes(other.public_key()).hex(),
        "value": base64.b64encode(other.sign(fw._canonical(genuine))).decode(),
    }
    with pytest.raises(fw.AuditError, match="unknown key"):
        fw.verify(store({**genuine, "signature": signature}))

    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(fw.AuditError, match="file name"):
        fw.verify(path)


def test_command_line_exit_status(tmp_path, capsys):
    job = bench.Bench(CPU).job(GOLDEN, "vacuous")
    command = ["audit", "--top", job.top, "--reset", job.reset, "--param", "W=4", "--depth", "16"]
    command += ["--receipts", str(tmp_path), *map(str, job.rtl)]
    assert fw.main([*command, "--sva", str(job.sva)]) == 1
    (path,) = tmp_path.glob("*.json")
    assert "VACUOUS" in capsys.readouterr().out
    assert fw.main(["verify", str(path)]) == 0

    unsupported = tmp_path / "p.sva"
    unsupported.write_text("p: assert property (@(posedge clk) w_vld |-> s_eventually d_vld);\n")
    assert fw.main([*command, "--sva", str(unsupported)]) == 2
    assert len(list(tmp_path.glob("*.json"))) == 1  # no verdict, no receipt
