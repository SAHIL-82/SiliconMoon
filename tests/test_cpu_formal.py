"""End-to-end tests of engine 2: the proof graph, its trusted checker and the refinement loop.

They run the real tools. The proof of the fixed CPU takes most of the time, so it is made once.
Everything that only needs some design uses a small counter.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("pyslang", reason="engine 2 needs the packages in .venv")

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ("engines/cpu_formal", "engines/wave_rca", "benchmarks", "core/hooks", "core/okf")]

import bench  # noqa: E402
import cegar_loop  # noqa: E402
import proof_graph as pg  # noqa: E402
import stage0_governor  # noqa: E402
import sva_firewall as fw  # noqa: E402
import tcb  # noqa: E402
import toolchain  # noqa: E402
import validator  # noqa: E402
from proof_graph import BEFORE, BMC, LEMMA, NOW, TARGET, Assume, Graph, GraphError, Node, Source  # noqa: E402

CPU = "cpu_ooo_pipeline"
TOP = f"{CPU}.a_sequential"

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


def source(path: Path) -> Source:
    return Source(str(path), stage0_governor.digest(path))


# ------------------------------------------------------------------------------- the CPU


@pytest.fixture(scope="session")
def proof(tmp_path_factory) -> dict:
    """The fixed CPU, proved in a repository where every source is committed."""
    repo = tmp_path_factory.mktemp("repo")
    graph, pool, abstract = cegar_loop.load(CPU, bench.GOLDEN)
    for listed in (*graph.rtl, *graph.contracts.values()):
        original = tcb._path(listed.file)
        listed.file = str(shutil.copy(original, repo / f"{'c_' if original.suffix == '.sva' else ''}{original.name}"))
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    for command in (["init", "-q"], ["add", "."], ["commit", "-qm", "rtl"]):
        subprocess.run([*git, *command], check=True)
    head = subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    out = tmp_path_factory.mktemp("proof")
    return {"outcome": cegar_loop.Loop(graph, pool, abstract, out).run(), "out": out, "head": head}


def test_the_fixed_cpu_is_proved_and_certified(proof):
    outcome = proof["outcome"]
    assert outcome.verdict == cegar_loop.CERTIFIED, outcome.reason
    (receipt,) = outcome.receipts
    assert receipt["verdict"] == fw.TRUSTWORTHY and set(receipt["checks"].values()) == {"PASS"}
    assert receipt["proof"]["strength"] == "UNBOUNDED" and "every cycle" in receipt["reason"]
    assert {n["status"] for n in receipt["proof"]["nodes"].values()} == {pg.PROVED}


def test_the_proof_is_compositional(proof):
    graph = proof["outcome"].graph
    assert len(graph.nodes) >= 5
    guarantee = graph.nodes["div_unit.g_occupancy"]  # proved without the CPU, given one assumption ...
    assert guarantee.prove_in == "div_unit"
    assert guarantee.assumes == [Assume("div_unit.i_no_kill_at_start")]
    assert graph.nodes["div_unit.i_no_kill_at_start"].prove_in == CPU  # ... that the CPU has to meet
    # The CPU's proofs never look inside the divider.
    assert all("u_div.accum" in n.cuts for n in graph.nodes.values() if n.prove_in == CPU)
    # Some lemmas need each other, which is only sound one cycle apart.
    assert any(key in graph.relies_on(key) for key in graph.nodes)
    assert not any(key in graph.relies_on(key, (NOW,)) for key in graph.nodes)


def test_the_certificate_backs_an_okf_document(proof, tmp_path, monkeypatch):
    (receipt,) = proof["outcome"].receipts
    assert receipt["rtl_commit"] == proof["head"]
    monkeypatch.setattr(validator, "RECEIPTS", tmp_path)

    def document(content: dict) -> str:
        path = fw.issue(content, tmp_path)
        assert fw.verify(path)["oracle"] == "formal_graph"
        return (
            f"---\nrtl_commit: {proof['head']}\ntool_version: {receipt['tool_version']}\n"
            f"receipt_sha256: {path.stem}\nstale_after: 2999-01-01\n---\nThe pipeline is correct.\n"
        )

    validator.validate(document(receipt))
    for check in ("graph_sound", "proof", "cover", "mutation_kill"):
        missing = {k: v for k, v in receipt["checks"].items() if k != check}
        with pytest.raises(validator.Invalid, match=check):
            validator.validate(document({**receipt, "checks": missing}))


def test_a_certificate_without_the_seal_backs_nothing(proof, tmp_path, monkeypatch):
    (receipt,) = proof["outcome"].receipts
    genuine = json.loads(fw.issue(receipt, tmp_path).read_text())
    monkeypatch.setattr(validator, "RECEIPTS", tmp_path)
    for forged, why in (
        ({k: v for k, v in genuine.items() if k != "seal"}, "not sealed"),
        ({**genuine, "proof": {**genuine["proof"], "strength": "ABSOLUTE"}}, "forged"),
    ):
        data = json.dumps(forged).encode()
        sha = hashlib.sha256(data).hexdigest()
        (tmp_path / f"{sha}.json").write_bytes(data)
        with pytest.raises(validator.Invalid, match=why):
            validator.validate(
                f"---\nrtl_commit: {proof['head']}\ntool_version: {receipt['tool_version']}\n"
                f"receipt_sha256: {sha}\nstale_after: 2999-01-01\n---\nThe pipeline is correct.\n"
            )


def test_the_graph_is_exported_for_rendering(proof):
    data = json.loads((proof["out"] / "proof_graph.json").read_text())
    assert data["mermaid"] == (proof["out"] / "proof_graph.mmd").read_text()
    assert data["mermaid"].startswith("flowchart TD\n") and data["mermaid"].count(":::PROVED") == len(data["nodes"])
    assert data["mermaid"].count("-->") + data["mermaid"].count(".->") == sum(len(n["assumes"]) for n in data["nodes"])
    assert [e["step"] for e in data["history"]] == list(range(1, len(data["history"]) + 1))
    assert Graph.from_json(data).to_json() == data


def test_the_shipped_cpu_is_refuted_with_a_counterexample(tmp_path):
    outcome = cegar_loop.Loop(*cegar_loop.load(CPU, bench.SHIPPED), tmp_path).run()
    assert outcome.verdict == cegar_loop.REFUTED and not outcome.receipts
    target = outcome.graph.nodes[TOP]
    assert target.status == pg.REFUTED and ":::REFUTED" in outcome.graph.mermaid()

    # The trace shows the bug: a divide cancelled in its last iteration still posts a result ...
    trace, end = cegar_loop.Trace(tmp_path / target.evidence["trace"]), target.evidence["cycle"]
    (cancelled,) = [c for c in trace.steps("trap_cancel") if c < end]
    assert int(trace.value("u_div.ctr", cancelled), 2) == 1
    assert cancelled + 1 in trace.steps("u_div.done")
    # ... and a later instruction reads it.
    assert end in trace.steps("iss_vld") and end > cancelled + 1
    read = [trace.value(name, end) for name in ("iss_a", "iss_b", "m_a", "m_b")]
    assert read[:2] != read[2:]


def test_the_proof_of_the_fixed_cpu_does_not_transfer_to_the_shipped_one(proof):
    """Same graph and lemmas, every status forged as PROVED, but the RTL has the bug."""
    data = copy.deepcopy(proof["outcome"].graph.to_json())
    fixed = {Path(s["file"]).name: s for s in data["rtl"]}
    fixed["div_unit.sv"].update(vars(source(bench.Bench(CPU).root / "rtl" / "div_unit.sv")))
    graph = Graph.from_json(data)
    assert {n.status for n in graph.nodes.values()} == {pg.PROVED}
    (receipt,) = tcb.certify(graph)
    assert receipt["verdict"] == fw.VIOLATED and receipt["checks"]["proof"] == "FAIL"
    statuses = {key: n["status"] for key, n in receipt["proof"]["nodes"].items()}
    assert statuses[TOP] == pg.REFUTED
    # The bug is in the divider's own guarantee, and what relies on that is only conditional.
    assert statuses["div_unit.g_occupancy"] == pg.PENDING
    assert statuses["div_unit.g_result"] == pg.PROVED
    assert statuses[f"{CPU}.l_busy"] == pg.CONDITIONAL


def reject(data: dict, complaint: str) -> None:
    with pytest.raises((GraphError, tcb.Rejected), match=complaint):
        tcb.certify(Graph.from_json(data))


def test_the_tcb_rejects_a_tampered_graph(proof, tmp_path, monkeypatch):
    monkeypatch.setattr(fw.Prover, "run", lambda *_, **__: pytest.fail("a solver was started"))
    genuine = proof["outcome"].graph.to_json()

    def tampered(key: str = TOP, **changes) -> dict:
        data = copy.deepcopy(genuine)
        next(n for n in data["nodes"] if n["id"] == key).update(changes)
        return data

    # An induction over time turned into a plain circle.
    data = copy.deepcopy(genuine)
    for node in data["nodes"]:
        for assume in node["assumes"]:
            assume["when"] = NOW
    reject(data, "circular reasoning")
    text = next(n["text"] for n in genuine["nodes"] if n["id"] == TOP)
    reject(tampered(text=text.replace("iss_a == m_a", "iss_a == iss_a")), "does not read as the graph claims")
    reject(tampered(label="a_other"), "not named after")
    reject(tampered(assumes=[{"node": f"{CPU}.l_missing", "when": NOW}]), "not in the graph")
    reject(tampered("div_unit.g_result", prove_in="irq_ctl"), "'irq_ctl' is not one of")
    reject(tampered(status="CERTAIN"), "'CERTAIN' is not one of")
    reject({**genuine, "nodes": [n for n in genuine["nodes"] if n["id"] != TOP]}, "no target|not in the graph")

    weaker = tmp_path / "weaker.sva"
    weaker.write_text(Path(genuine["contracts"][CPU]["file"]).read_text().replace("iss_a == m_a", "1'b1"))
    data = copy.deepcopy(genuine)
    data["contracts"][CPU]["file"] = str(weaker)
    reject(data, "not the file this graph is about")
    data["contracts"][CPU]["sha256"] = stage0_governor.digest(weaker)
    reject(data, "does not read as the graph claims")


# ------------------------------------------------------------------------------- a small design


COUNTER = """module counter (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       jump,
    output logic [4:0] n
);
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) n <= '0;
        else if (jump) n <= n ^ 5'd1;
        else n <= n == 5'd9 ? '0 : n + 5'd1;
    end
endmodule
"""


def clocked(label: str, prop: str) -> str:
    return f"{label}: assert property (@(posedge clk) disable iff (!rst_n) {prop});\n"


def counter(home: Path, target: str, lemmas: dict = {}, rtl: str = COUNTER, environment: str = "", **more) -> tuple:  # noqa: B006
    """A graph with the target `t`, and the lemmas as candidates."""
    home.mkdir(parents=True, exist_ok=True)
    (home / "counter.sv").write_text(rtl)
    (home / "counter.sva").write_text(clocked("t", target) + "".join(clocked(k, v) for k, v in lemmas.items()))
    if environment:
        (home / "env.sva").write_text(environment)
    graph = Graph(
        top="counter", clock="clk", reset="!rst_n", params={}, rtl=[source(home / "counter.sv")],
        contracts={"counter": source(home / "counter.sva")}, bmc_depth=14,
        environment=source(home / "env.sva") if environment else None,
    )  # fmt: skip
    graph.add(Node("counter", "t", "", TARGET, "counter", **more))
    return graph, [Node("counter", label, "", LEMMA, "counter") for label in lemmas]


def completed(graph: Graph, nodes: list, work: Path) -> Graph:
    """Add the nodes and fill in what every property says, as the loop would."""
    for node in nodes:
        graph.add(node)
    checker = tcb.Checker(graph, work)
    for node in graph.nodes.values():
        node.text = checker.harness(node).text
    return graph


def test_why_circular_reasoning_is_rejected(tmp_path):
    """Two false claims, each of which the solver confirms if it may assume the other."""
    graph, nodes = counter(tmp_path / "c", "n != 5", {"q": "n < 5"})
    completed(graph, nodes, tmp_path)
    t, q = graph.nodes.values()
    checker = tcb.Checker(graph, tmp_path / "work")
    t.assumes, q.assumes = [Assume(q.id)], [Assume(t.id)]
    assert checker.prove(t).passed and checker.prove(q).passed
    with pytest.raises(GraphError, match=r"circular reasoning.*counter\.t -> counter\.q -> counter\.t"):
        tcb.certify(graph)
    # With one edge moved to earlier cycles the circle is allowed, and the solver finds the lie.
    q.assumes = [Assume(t.id, BEFORE)]
    graph.check()
    assert not checker.prove(q).passed


@pytest.mark.parametrize("method", [BMC, pg.INDUCTION])
@pytest.mark.parametrize(
    "when, value, excluded",
    [
        # The counter always counts here: n != 5 fails in cycle 6, and n is v in cycle v + 1.
        (NOW, 4, True), (NOW, 5, True), (NOW, 6, False),
        (BEFORE, 4, True), (BEFORE, 5, False), (BEFORE, 6, False),
    ],
)  # fmt: skip
def test_an_assumption_covers_exactly_the_cycles_its_edge_says(when, value, excluded, method, tmp_path):
    rtl = COUNTER.replace("n ^ 5'd1", "n + 5'd1")
    graph, nodes = counter(tmp_path / "c", "n != 5", {"l": f"n != {value}"}, rtl=rtl, method=method)
    completed(graph, nodes, tmp_path)
    t, lemma = graph.nodes.values()
    t.assumes = [Assume(lemma.id, when)]
    result = tcb.Checker(graph, tmp_path / "work").prove(t)
    if excluded:
        # Out of reach from reset, though the induction may still need more lemmas.
        assert result.passed or (method != BMC and result.verdict == "UNKNOWN")
    else:
        assert result.verdict == "FAIL"


@pytest.mark.parametrize(
    "edges, sound",
    [
        ("a>b b>c", True),
        ("a>b b>a", False),
        ("a>a", False),
        ("a~a", True),
        ("a>b b~a", True),
        ("a>b b>c c>b", False),  # not through the target
        ("a>b b~c c>b", True),
        ("a>b a>c b>c", True),  # two ways to the same lemma are no circle
        ("a~b b>c c>b", False),
    ],
)
def test_every_circle_needs_an_edge_to_earlier_cycles(edges, sound):
    graph = Graph("m", "clk", "!rst_n", {}, [], {"m": Source("m.sva", "")}, 10)
    for label in "abc":
        graph.add(Node("m", label, "", TARGET if label == "a" else LEMMA, "m"))
    for edge in edges.split():
        graph.nodes[f"m.{edge[0]}"].assumes.append(Assume(f"m.{edge[2]}", NOW if edge[1] == ">" else BEFORE))
    if sound:
        graph.check()
        graph.settle({"m.a", "m.b", "m.c"})
        assert {n.status for n in graph.nodes.values()} == {pg.PROVED}
        assert Graph.from_json(json.loads(json.dumps(graph.to_json()))).to_json() == graph.to_json()
    else:
        with pytest.raises(GraphError, match="circular"):
            graph.check()


def test_status_and_bound_follow_the_edges():
    graph = Graph("m", "clk", "!rst_n", {}, [], {"m": Source("m.sva", "")}, 10)
    for label, assumes in {"a": "b", "b": "c", "c": "", "d": ""}.items():
        graph.add(Node("m", label, "", TARGET if label == "a" else LEMMA, "m", assumes=[Assume(f"m.{x}") for x in assumes]))
    status = lambda: "".join(n.status[0] for n in graph.nodes.values())  # noqa: E731
    graph.settle({"m.a", "m.b", "m.d"})
    assert [n.status for n in graph.nodes.values()] == [pg.CONDITIONAL, pg.CONDITIONAL, pg.PENDING, pg.PROVED]
    graph.settle({"m.a", "m.b", "m.c"}, {"m.d"})
    assert status() == "PPPR"
    assert graph.bound("m.a") is None
    graph.nodes["m.c"].method, graph.nodes["m.c"].depth = BMC, 12
    assert graph.bound("m.a") == 11 and graph.bound("m.d") is None  # one bounded lemma bounds the target
    graph.nodes["m.c"].depth = 1
    with pytest.raises(GraphError, match="depth"):
        graph.check()


def test_a_bounded_run_covers_one_cycle_less_than_its_depth(tmp_path):
    """The counter is 5 for the first time in cycle 6, the seventh one."""
    graph, _ = counter(tmp_path / "c", "n != 5", method=BMC, environment=clocked("e", "!jump").replace("assert", "assume"))
    checker = tcb.Checker(graph, tmp_path / "work")
    (node,) = graph.targets
    node.depth = 7
    assert graph.bound(node.id) == 6 and checker.prove(node).passed
    node.depth = 8
    assert graph.bound(node.id) == 7 and checker.prove(node).verdict == "FAIL"


UNREACHABLE = "n != 5'd25"  # true, but induction starts in states such as 11 that never occur
IN_RANGE = "n < 5'd10"


def test_the_loop_drops_a_wrong_lemma_and_finds_a_right_one(tmp_path):
    lemmas = {"wrong": "n < 5'd7", "right": IN_RANGE}
    graph, pool = counter(tmp_path / "c", UNREACHABLE, lemmas)
    outcome = cegar_loop.Loop(graph, pool, [], tmp_path / "out").run()
    actions = [(e["node"], e["action"]) for e in graph.history]
    assert ("counter.wrong", "dropped a wrong lemma") in actions
    assert list(graph.nodes) == ["counter.t", "counter.right"]
    assert {n.status for n in graph.nodes.values()} == {pg.PROVED}
    assert outcome.receipts[0]["checks"]["proof"] == "PASS"
    # Proved is not signed off: this target hardly notices bugs in the counter.
    assert (outcome.verdict, outcome.receipts[0]["verdict"]) in (
        (cegar_loop.UNCERTIFIED, fw.WEAK), (cegar_loop.CERTIFIED, fw.TRUSTWORTHY),
    )  # fmt: skip


def test_the_loop_says_when_it_needs_a_new_lemma(tmp_path):
    graph, pool = counter(tmp_path / "c", UNREACHABLE)
    outcome = cegar_loop.Loop(graph, pool, [], tmp_path / "out").run()
    assert outcome.verdict == cegar_loop.INCONCLUSIVE and "needs a new one" in outcome.reason
    (target,) = graph.targets
    assert target.status == pg.PENDING and not outcome.receipts
    assert (tmp_path / "out" / target.evidence["trace"]).is_file()


def test_a_bounded_proof_is_tagged(tmp_path):
    graph, pool = counter(tmp_path / "c", UNREACHABLE)
    outcome = cegar_loop.Loop(graph, pool, [], tmp_path / "out", bounded=True).run()
    (receipt,) = outcome.receipts
    assert (receipt["proof"]["strength"], receipt["proof"]["cycles"]) == ("BOUNDED", 13)
    assert "PROVED for 13 cycles" in graph.mermaid()
    if receipt["verdict"] == fw.TRUSTWORTHY:
        assert "BOUNDED" in receipt["reason"]


def test_an_unproved_lemma_leaves_the_target_unproven(tmp_path):
    graph, nodes = counter(tmp_path / "c", UNREACHABLE, {"l": "n != 5'd24"})
    completed(graph, nodes, tmp_path)
    t, lemma = graph.nodes.values()
    t.assumes, t.status, lemma.status = [Assume(lemma.id)], pg.PROVED, pg.PROVED
    (receipt,) = tcb.certify(graph)
    assert receipt["checks"]["proof"] == "FAIL" and receipt["verdict"] == tcb.UNPROVEN
    assert pg.PROVED not in {n.status for n in graph.nodes.values()}


def test_an_antecedent_that_never_happens_is_vacuous(tmp_path):
    graph, nodes = counter(tmp_path / "c", IN_RANGE, {"l": "n == 5'd20 |-> n == 5'd21"})
    completed(graph, nodes, tmp_path)
    t, lemma = graph.nodes.values()
    lemma.assumes = [Assume(t.id)]
    (receipt,) = tcb.certify(graph)
    assert receipt["checks"]["proof"] == "PASS" and receipt["checks"]["cover"] == "FAIL"
    assert receipt["verdict"] != fw.TRUSTWORTHY


@pytest.mark.parametrize("folder, locked", [("drafts", "FAIL"), ("formal/constraints", "PASS")])
def test_the_environment_is_wired_and_must_be_locked(folder, locked, tmp_path):
    environment = clocked("e", "!jump").replace("assert", "assume")
    graph, _ = counter(tmp_path / "c", "n == 5'd3 |=> n == 5'd4", environment=environment)
    (tmp_path / folder).mkdir(parents=True)
    graph.environment = source(Path(shutil.copy(graph.environment.file, tmp_path / folder)))
    completed(graph, [], tmp_path)
    (receipt,) = tcb.certify(graph)
    assert receipt["checks"]["proof"] == "PASS"  # false if the counter may jump
    assert receipt["checks"]["constraints_locked"] == locked
    graph.environment = None
    assert not tcb.Checker(graph, tmp_path / "work").prove(graph.targets[0]).passed


# What a lemma proved once per module takes for granted about its instances.
PAIR = """module counter (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       jump,
    output logic [4:0] n
);
    logic [4:0] m;
    step #(.K(1)) u_a (.clk(clk), .rst_n(rst_n), .n(m));
    step #(.K(1)) u_b (.clk(clk), .rst_n(rst_n), .n(n));
    logic unused;
    assign unused = jump ^ (^m);
endmodule
"""
STEP = """module step #(parameter int unsigned K = 1) (input logic clk, input logic rst_n, output logic [4:0] n);
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) n <= '0;
        else n <= n + 5'(K);
    end
endmodule
"""


def pair(home: Path, rtl: str = PAIR) -> Graph:
    graph, _ = counter(home, "n == n", rtl=rtl)
    (home / "step.sv").write_text(STEP)
    graph.rtl.append(source(home / "step.sv"))
    return graph


@pytest.mark.parametrize(
    "old, new, complaint",
    [
        ("module", "module", None),
        ("#(.K(1)) u_b", "#(.K(2)) u_b", "different parameters"),
        (".rst_n(rst_n), .n(n)", ".rst_n(rst_n && !jump), .n(n)", "must be connected"),
        ("logic unused;", "logic unused, never_used;", "lint failed"),
    ],
)
def test_instances_must_match_what_was_proved(old, new, complaint, tmp_path):
    graph = pair(tmp_path / "c", PAIR.replace(old, new, 1))
    if complaint is None:
        assert tcb.Checker(graph, tmp_path).scopes["step"].paths == ("u_a", "u_b")
    else:
        with pytest.raises(tcb.Rejected, match=complaint):
            tcb.Checker(graph, tmp_path)


def test_an_assertion_cannot_silently_vanish(tmp_path):
    graph = pair(tmp_path / "c")
    (tmp_path / "c" / "step.sva").write_text(clocked("s", "n < 5'd31"))
    graph.contracts["step"] = source(tmp_path / "c" / "step.sva")
    lemma = graph.add(Node("step", "s", "", LEMMA, "step"))
    checker = tcb.Checker(graph, tmp_path / "work")
    with pytest.raises(tcb.Rejected, match="cannot be used in a proof about step"):
        checker.run("x", "bmc", "step", 5, [(graph.targets[0], "assert (!{failed});", "")])
    with pytest.raises(tcb.Rejected, match="sby could not run"):  # a cut that names nothing
        checker.run("x", "bmc", "step", 5, [(lemma, "assert (!{failed});", "")], ["no_such_signal"])


def test_command_lines(tmp_path, capsys):
    assert cegar_loop.main([CPU, "--out", str(tmp_path / "out")]) == 1
    assert "REFUTED" in capsys.readouterr().out
    assert tcb.main(["certify", str(tmp_path / "out" / "proof_graph.json"), "--receipts", str(tmp_path / "r")]) == 1
    (path,) = (tmp_path / "r").glob("*.json")
    assert fw.verify(path)["verdict"] == fw.VIOLATED
    (tmp_path / "bad.json").write_text("{}")
    assert tcb.main(["certify", str(tmp_path / "bad.json")]) == 2
    assert "REJECTED" in capsys.readouterr().err


# ------------------------------------------------------------------------------- the benchmark


def test_simulation_agrees(tmp_path):
    target = bench.Bench(CPU)
    fixed = target.simulate(bench.GOLDEN, tmp_path / "pass.fst")
    assert fixed.returncode == 0, fixed.stdout
    broken = target.simulate(bench.SHIPPED, tmp_path / "fail.fst")
    assert broken.returncode == 1 and re.search(r"read \w+ and \w+, expected", broken.stdout), broken.stdout


def test_the_injected_bug_is_one_line_and_lint_cannot_see_it():
    target = bench.Bench(CPU)
    changed = []
    for shipped, fixed in zip(target.rtl(bench.SHIPPED), target.rtl(bench.GOLDEN)):
        pairs = zip(shipped.read_text().splitlines(), fixed.read_text().splitlines(), strict=True)
        changed += [(shipped.name, a) for a, b in pairs if a != b]
    truth = json.loads(target.referee("golden_ref", "root_cause.json").read_text())
    assert len(changed) == 1
    assert changed[0][0] == truth["file"] and truth["driver"] in changed[0][1]
    for variant in (bench.GOLDEN, bench.SHIPPED):
        assert stage0_governor.lint([str(p) for p in target.rtl(variant)], target.config["top"], [], []) == 0
