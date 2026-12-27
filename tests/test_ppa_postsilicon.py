"""End-to-end tests of engine 4: PPA proxy, silicon trace correlation, fix audits and sealed receipts.

They run the real tools, on a copy of the CPU benchmark in which the referees are installed and
everything is committed, as in a checkout where a human has promoted them.
"""
from __future__ import annotations

import asyncio
import csv
import dataclasses
import hashlib
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("pyslang", reason="engine 4 needs the packages in .venv")
pytest.importorskip("wave_mcp", reason="engine 4 needs the packages in .venv")

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / p) for p in ("engines/ppa_postsilicon", "engines/wave_rca", "benchmarks", "core/hooks", "core/okf")
]

import bench  # noqa: E402
import fix_auditor as fa  # noqa: E402
import ppa_proxy  # noqa: E402
import rtl_mutate  # noqa: E402
import stage0_governor  # noqa: E402
import toolchain  # noqa: E402
import trace_correlator as tc  # noqa: E402
import validator  # noqa: E402
from elab import elaborate, read_source  # noqa: E402
from ppa_proxy import Ppa, PpaError  # noqa: E402

CPU = "cpu_riscv_div_race"
GOLDEN, SHIPPED = bench.GOLDEN, bench.SHIPPED

try:
    for _name in ("verilator", "yosys"):
        toolchain.tool(_name)
    _missing = None
except toolchain.MissingTool as exc:
    _missing = str(exc)
pytestmark = pytest.mark.skipif(_missing is not None, reason=str(_missing))


@pytest.fixture(scope="module", autouse=True)
def installed(tmp_path_factory):
    """Work in the copy, and keep keys, receipts and lint records of these runs out of the repository."""
    home = tmp_path_factory.mktemp("installed") / "benchmarks"
    ignore = shutil.ignore_patterns("obj_dir", "__pycache__")
    shutil.copytree(bench.HERE / CPU, home / CPU, ignore=ignore)
    draft = bench.Bench(CPU).draft("golden_ref")
    if draft.is_dir():  # not yet promoted in this checkout
        shutil.copytree(draft, home / CPU / "golden_ref", dirs_exist_ok=True)
    git = ["git", "-C", str(home), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    for command in (["init", "-q"], ["add", "."], ["commit", "-qm", "benchmarks"]):
        subprocess.run([*git, *command], check=True)
    head = subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    state = tmp_path_factory.mktemp("state")
    patch = pytest.MonkeyPatch()
    patch.setattr(bench, "HERE", home)
    patch.setattr(stage0_governor, "RECORDS", state / "stage0")
    patch.setattr(validator, "SEAL_KEY", state / "seal.key")
    patch.setattr(validator, "RECEIPTS", state / "receipts")
    yield head
    patch.undo()


@pytest.fixture(scope="module")
def cpu(installed) -> bench.Bench:
    return bench.Bench(CPU)


def edited(cpu: bench.Bench, folder: Path, variant: str, *changes: tuple) -> list:
    """A copy of the RTL with some text replaced."""
    folder.mkdir(exist_ok=True)
    files = [Path(shutil.copy(p, folder)) for p in cpu.rtl(variant)]
    for old, new in changes:
        text = files[0].read_text()
        assert text.count(old) == 1
        files[0].write_text(text.replace(old, new))
    return files


# Right, but wasteful: a second, combinational divider for a remainder that is already there.
BLOAT = (
    (".result_rem (w_rem)", ".result_rem (unused_rem)"),
    ("    logic div_op_vld;\n", "    logic div_op_vld;\n    logic [W-1:0] unused_rem;\n    assign w_rem = x_rs2 == '0 ? x_rs1 : x_rs1 % x_rs2;\n"),
)


# ------------------------------------------------------------------------------- PPA proxy


def test_a_bloated_edit_is_a_regression_and_a_clean_fix_is_not(cpu, tmp_path, capsys):
    fix = ppa_proxy.diff(cpu.rtl(SHIPPED), cpu.rtl(GOLDEN), CPU)
    assert fix["verdict"] == "OK" and abs(fix["change"]["area_ge"]) < 0.02

    bloated = edited(cpu, tmp_path / "bloat", GOLDEN, *BLOAT)
    cost = ppa_proxy.diff(cpu.rtl(SHIPPED), bloated, CPU)
    assert cost["verdict"] == "REGRESSION"
    assert [r.split()[0] for r in cost["regressions"]] == ["area", "depth"]
    assert cost["change"]["area_ge"] > 1 and cost["candidate"]["flops"] == cost["baseline"]["flops"]

    command = ["diff", "--top", CPU, "--baseline", *map(str, cpu.rtl(SHIPPED)), "--candidate"]
    assert ppa_proxy.main([*command, *map(str, bloated)]) == 1
    assert "REGRESSION area" in capsys.readouterr().out
    assert ppa_proxy.main([*command, *map(str, cpu.rtl(GOLDEN))]) == 0


def test_what_counts_as_a_regression():
    base = Ppa(cells=100, flops=10, latches=0, area_ge=100.0, depth=20)
    verdict = lambda **changes: ppa_proxy.compare(base, dataclasses.replace(base, **changes))["verdict"]  # noqa: E731
    assert verdict() == verdict(area_ge=110.0) == verdict(depth=22) == verdict(area_ge=50.0, depth=5) == "OK"
    assert verdict(area_ge=110.5) == verdict(depth=23) == verdict(latches=1) == "REGRESSION"
    nothing = Ppa(0, 0, 0, 0.0, 0)
    assert ppa_proxy.compare(nothing, nothing)["verdict"] == "OK"
    assert ppa_proxy.compare(nothing, base)["verdict"] == "REGRESSION"


def measured(folder: Path, text: str) -> Ppa:
    (folder / "t.sv").write_text(text)
    return ppa_proxy.measure([folder / "t.sv"], "t")


def test_measures_what_is_there(tmp_path):
    ports = "input logic clk, rst_n, en, a, b, output logic y"
    assert measured(tmp_path, f"module t({ports}); assign y = a; endmodule") == Ppa(0, 0, 0, 0.0, 0)
    assert measured(tmp_path, f"module t({ports}); assign y = ~(a & b); endmodule") == Ppa(1, 0, 0, 1.0, 1)
    flop = "always_ff @(posedge clk or negedge rst_n) if (!rst_n) y <= 0; else if (en) y <= a;"
    assert measured(tmp_path, f"module t({ports}); {flop} endmodule") == Ppa(1, 1, 0, 8.5, 0)
    latch = measured(tmp_path, f"module t({ports}); always_latch if (en) y = a; endmodule")
    assert (latch.flops, latch.latches) == (0, 1)


@pytest.mark.parametrize(
    "text, why",
    [
        ("module t(input a, output y); wire q; assign q = ~(q & a); assign y = q; endmodule", "combinational loop"),
        ("(* blackbox *) module b(input a, output y); endmodule\n"
         "module t(input a, output y); b u(.a(a), .y(y)); endmodule", "cost is unknown"),
        ("module t(input a, output y); assign y = ; endmodule", "yosys"),
    ],
)  # fmt: skip
def test_a_cost_that_cannot_be_seen_is_refused(tmp_path, text, why):
    with pytest.raises(PpaError, match=why):
        measured(tmp_path, text)


# ------------------------------------------------------------------------- trace correlation


@pytest.fixture(scope="module")
def located(cpu) -> dict:
    return fa.localize(cpu)


def test_six_signals_lead_to_the_faulty_driver(cpu, located):
    truth = json.loads(cpu.referee("golden_ref", "root_cause.json").read_text())
    driver = truth["signal"].removeprefix(f"{CPU}.")
    assert len(located["signals"]) == 6 and driver not in located["signals"]  # nobody saw it go wrong
    assert located["fault"] == tc.DESIGN and located["failure"]["cycle"] == 283
    first, *others = located["suspects"]
    assert first["signal"] == driver and first["wrong_once"]
    assert any(Path(d["file"]).name == truth["file"] and truth["driver"] in d["code"] for d in first["drivers"])
    # It is the only one that explains everything by going wrong once, and most others are ruled out.
    assert not any(s["wrong_once"] for s in others)
    assert len(located["exonerated"]) > 2 * len(located["suspects"]) and not located["untested"]


def test_the_curated_traces_are_what_the_waveforms_show(cpu):
    silicon, reference = map(bench.as_text, bench.captures(cpu))
    assert cpu.silicon_trace.read_text() == silicon and cpu.silicon_reference.read_text() == reference


def test_a_tester_log_alone_leaves_more_suspects(cpu, located):
    report = tc.correlate(tc.Capture.load(cpu.silicon_trace), cpu.rtl(SHIPPED), CPU)
    signals = [s["signal"] for s in report["suspects"] if s["wrong_once"]]
    assert report["fault"] == tc.DESIGN and "div_posted" in signals
    assert len(report["suspects"]) > len(located["suspects"])


def test_csv_says_the_same_as_json(cpu, located, tmp_path):
    captures = []
    for path in (cpu.silicon_trace, cpu.silicon_reference):
        data = json.loads(path.read_text())
        with open(tmp_path / f"{path.stem}.csv", "w", newline="") as handle:
            csv.writer(handle).writerows([["cycle", *data["signals"]], *([r[0], *map(hex, r[1:])] for r in data["samples"])])
        captures.append(tc.Capture.load(tmp_path / f"{path.stem}.csv", constants={"rst_n": 1}))
    assert tc.correlate(captures[0], cpu.rtl(SHIPPED), CPU, reference=captures[1]) == located


def test_a_chip_that_disobeys_its_netlist_is_not_a_design_fault(cpu):
    good = tc.Capture.load(cpu.silicon_reference)
    rows = {c: dict(row) for c, row in good.rows.items()}
    rows[270]["u_div.ctr"] ^= 0b100  # one bit of the counter flips, once
    report = tc.correlate(dataclasses.replace(good, rows=rows), cpu.rtl(GOLDEN), CPU, reference=good)
    assert report["fault"] == tc.SILICON and report["failure"]["cycle"] == 270
    assert "u_div.ctr" in [s["signal"] for s in report["suspects"]]


def test_too_little_visibility_is_admitted(cpu):
    def only(path: Path) -> tc.Capture:
        capture = tc.Capture.load(path)
        return dataclasses.replace(
            capture, signals=("w_vld",), rows={c: {"w_vld": r["w_vld"]} for c, r in capture.rows.items()}, fail=None
        )

    report = tc.correlate(only(cpu.silicon_trace), cpu.rtl(SHIPPED), CPU, reference=only(cpu.silicon_reference))
    assert report["fault"] == tc.INCONCLUSIVE and not report["exonerated"]
    assert not any(s["wrong_once"] for s in report["suspects"])
    assert "INCONCLUSIVE" in tc.summary(report)


def test_captures_that_make_no_sense_are_refused(cpu, tmp_path):
    good = json.loads(cpu.silicon_trace.read_text())

    def load(**changes) -> tc.Capture:
        (tmp_path / "t.json").write_text(json.dumps({**good, **changes}))
        return tc.Capture.load(tmp_path / "t.json")

    nine = [f"s{n}" for n in range(9)]
    for changes, why in (
        ({"signals": nine, "samples": [[0, *([0] * 9)]]}, "1 to 8"),
        ({"samples": good["samples"][::2]}, "consecutive"),
        ({"samples": [row[:-1] for row in good["samples"]]}, "one value per signal"),
        ({"samples": []}, "consecutive"),
        ({"signals": None}, "not a trace capture"),
    ):
        with pytest.raises(tc.CorrelationError, match=why):
            load(**changes)
    rtl = cpu.rtl(SHIPPED)
    for changes, why in (
        ({"signals": [*good["signals"][:-1], "no_such"]}, "no signal 'no_such'"),
        ({"samples": [[*row[:-1], 64] for row in good["samples"]]}, "has 6 bits"),
        ({"fail": {"cycle": 1, "expected": {"w_vld": 0}}}, "not in the capture"),
        ({"fail": {"cycle": 283, "expected": {"w_vld": 1}}}, "all its expected values"),
        ({"fail": None}, "nothing is wrong"),
    ):
        with pytest.raises(tc.CorrelationError, match=why):
            tc.correlate(load(**changes), rtl, CPU)


# -- is an exonerated signal really innocent? Ask with bugs all over a small version of the design.

SMALL = {"W": "4"}
SEEN = ("d_vld", "d_rdy", "irq", "f_jump_rdy", "w_vld", "u_div.ctr")


def simulate(netlist: tc.Netlist, cycles: int, seed: int) -> tc.Capture:
    """What a trace buffer would record of random stimulus, from reset."""
    rng = random.Random(seed)
    pins = {name: netlist.bits(name) for name in ("d_vld", "irq", "f_jump_rdy", "d_rs1", "d_rs2")}
    chance = {"d_vld": 0.8, "irq": 0.15}
    ordered, ready = [], {*netlist.inputs, *netlist.out_of, "0", "1", "x"}
    waiting = list(netlist.gates)
    while waiting:
        now = [g for g in waiting if ready.issuperset(g[1][:-1])]
        ordered += now
        ready.update(g[1][-1] for g in now)
        waiting = [g for g in waiting if g[1][-1] not in ready]
    state, rows = dict.fromkeys(netlist.out_of, 0), {}
    for cycle in range(cycles + 1):  # the first cycle is spent in reset
        values = {"0": 0, "1": 1, "x": 0, **dict.fromkeys(netlist.inputs, 0), **state}
        values[netlist.bits("rst_n")[0]] = int(cycle > 0)
        for name, bits in pins.items():
            values.update((bit, int(rng.random() < chance.get(name, 0.5))) for bit in bits)
        for kind, gate in ordered:
            values[gate[-1]] = int(tc._GATES[kind][1](*(values[b] for b in gate[:-1])))
        state = {q: values[d] for d, q in netlist.registers}
        if cycle:
            rows[cycle] = {s: sum(values[b] << n for n, b in enumerate(netlist.bits(s))) for s in SEEN}
    return tc.Capture(rows, SEEN, constants={"rst_n": 1})


def test_the_guilty_driver_is_never_exonerated(cpu, tmp_path):
    files = {p.name: read_source(p) for p in cpu.rtl(GOLDEN)}
    good = tc.Netlist(cpu.rtl(GOLDEN), CPU, SMALL)
    cone = rtl_mutate.Cone(elaborate(files, CPU, SMALL))
    edits = [(edit, next(iter(targets))) for edit, targets in cone.edits.items() if len(targets) == 1]
    random.Random(4).shuffle(edits)
    judged, first = 0, 0
    for number, (edit, target) in enumerate(edits):
        name, start, end = edit.where
        folder = tmp_path / str(number)
        folder.mkdir()
        for file, text in files.items():
            (folder / file).write_text(text[:start] + edit.replacement + text[end:] if file == name else text)
        broken_rtl = [folder / p.name for p in cpu.rtl(GOLDEN)]
        broken = tc.Netlist(broken_rtl, CPU, SMALL)
        silicon, reference = simulate(broken, 24, number), simulate(good, 24, number)
        if silicon.rows == reference.rows:
            continue  # this stimulus does not show the bug
        guilty = target.removeprefix(f"{CPU}.")
        # The bug may be in the design, or only in the chip. Either way one driver is to blame.
        for rtl in (broken_rtl, cpu.rtl(GOLDEN)):
            report = tc.correlate(silicon, rtl, CPU, SMALL, reference)
            assert report["fault"] in (tc.DESIGN if rtl is broken_rtl else tc.SILICON, tc.INCONCLUSIVE)
            names = [{s["signal"], *s["aliases"]} for s in report["suspects"]]
            assert any(guilty in group for group in names), (edit, guilty, tc.summary(report))
            first += guilty in names[0]
            judged += 1
        if judged >= 24:
            break
    assert judged >= 24 and first >= judged / 3, (judged, first)


# ------------------------------------------------------------------------------- fix audits


@pytest.fixture(scope="module")
def approved(cpu, located) -> dict:
    return fa.audit(cpu, located=located)


def test_the_real_fix_gets_a_receipt_that_backs_an_okf_document(cpu, approved, installed):
    assert approved["verdict"] == fa.TRUSTWORTHY, fa.summary(approved)
    assert approved["rtl_commit"] == installed
    assert tuple(approved["checks"]) == validator.ORACLE_CHECKS[fa.ORACLE]
    path = fa.issue(approved)
    assert validator.authenticate(path)["suspect"]["signal"] == "div_posted"
    validator.validate(document(approved, path.stem))
    assert fa.main(["verify", str(path)]) == 0


@pytest.mark.parametrize(
    "variant, changes, failed",
    [
        # The right fix, at too high a price.
        (GOLDEN, BLOAT, {"ppa_area", "ppa_depth"}),
        # No fix at all.
        (SHIPPED, (), {"fix_at_suspect", "reference_reproduced"}),
        # Hides the symptom somewhere else: an instruction that is interrupted never completes.
        (SHIPPED, (("&& div_result_vld && !irq", "&& div_result_vld && !irq && d_vld"),),
         {"fix_at_suspect", "reference_reproduced"}),
        # Changes the guilty driver, but does not repair it.
        (SHIPPED, ((")) && x_stall;", ")) && x_stall && !trap_enter;"),), {"reference_reproduced"}),
    ],
    ids=["bloated", "none", "elsewhere", "ineffective"],
)  # fmt: skip
def test_other_fixes_are_rejected(cpu, located, tmp_path, variant, changes, failed):
    receipt = fa.audit(cpu, edited(cpu, tmp_path / "rtl", variant, *changes), located)
    assert {name for name, result in receipt["checks"].items() if result != "PASS"} == failed, fa.summary(receipt)
    assert receipt["verdict"] == fa.REJECTED
    with pytest.raises(fa.AuditError, match="gets no receipt"):
        fa.issue(receipt)


def test_a_draft_reference_gives_no_receipt(cpu, located, tmp_path, monkeypatch):
    draft = tmp_path / "golden_ref.staged" / "silicon_reference.json"
    draft.parent.mkdir()
    shutil.copy(cpu.silicon_reference, draft)
    monkeypatch.setattr(bench.Bench, "silicon_reference", property(lambda _: draft))
    receipt = fa.audit(cpu, located=located)
    assert receipt["verdict"] == fa.PROVISIONAL and receipt["checks"]["referees_locked"] == "FAIL"


# --------------------------------------------------------------------------------- receipts


def document(receipt: dict, sha: str) -> str:
    return (
        f"---\nrtl_commit: {receipt['rtl_commit']}\ntool_version: {receipt['tool_version']}\n"
        f"receipt_sha256: {sha}\nstale_after: 2999-01-01\n---\nThis was verified.\n"
    )


def test_every_engine_has_a_receipt_type():
    assert set(validator.ORACLE_CHECKS) == {"formal", "formal_graph", "accel_campaign", "ppa_postsilicon"}


@pytest.mark.parametrize("oracle", validator.ORACLE_CHECKS)
def test_forged_and_unsealed_receipts_of_every_engine_are_rejected(oracle, tmp_path, monkeypatch):
    monkeypatch.setattr(validator, "RECEIPTS", tmp_path)
    claims = {
        "oracle": oracle, "verdict": "TRUSTWORTHY", "rtl_commit": "a" * 40, "tool_version": "tool 1",
        "checks": dict.fromkeys(validator.ORACLE_CHECKS[oracle], "PASS"),
    }  # fmt: skip

    def check(receipt: dict) -> None:
        data = json.dumps(receipt).encode()
        sha = hashlib.sha256(data).hexdigest()
        (tmp_path / f"{sha}.json").write_bytes(data)
        validator.validate(document(receipt, sha))

    genuine = validator.seal(claims)
    check(genuine)
    validator.validate(document(claims, validator.store(claims).stem))

    with monkeypatch.context() as elsewhere:
        elsewhere.setattr(validator, "SEAL_KEY", tmp_path / "other.key")
        foreign = validator.seal(claims)
    for forged, why in (
        (claims, "not sealed"),
        ({**claims, "seal": None}, "not sealed"),
        ({**claims, "seal": "0" * 64}, "forged"),
        ({**genuine, "tool_version": "tool 2"}, "forged"),
        ({**genuine, "note": "added later"}, "forged"),
        (foreign, "forged"),
    ):
        with pytest.raises(validator.Invalid, match=why):
            check(forged)
    # A seal does not make up for a check that did not pass, or for the seal of another engine.
    for name in validator.ORACLE_CHECKS[oracle]:
        with pytest.raises(validator.Invalid, match=name):
            check(validator.seal({**claims, "checks": {**claims["checks"], name: "FAIL"}}))
    for other in set(validator.ORACLE_CHECKS) - {oracle}:
        with pytest.raises(validator.Invalid, match="forged"):
            check({**genuine, "oracle": other})

    monkeypatch.setattr(validator, "SEAL_KEY", tmp_path / "missing.key")
    with pytest.raises(validator.Invalid, match="no key"):
        check(genuine)


# ------------------------------------------------------------------------- report and server


def test_report_covers_every_rtl_benchmark(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "HERE", ROOT / "benchmarks")  # all four, as they are in this checkout
    assert fa.main(["report", "--out", str(tmp_path / "out" / "report.json"), "--receipts", str(tmp_path)]) == 0
    data = json.loads((tmp_path / "out" / "report.json").read_text())
    assert set(data["ppa"]["benchmarks"]) == set(bench.NAMES + bench.COMPOSITIONAL) and len(data["ppa"]["benchmarks"]) == 4
    for costs in data["ppa"]["benchmarks"].values():
        assert costs["verdict"] == "OK" and set(costs["baseline"]) == {"cells", "flops", "latches", "area_ge", "depth"}
    found = data["post_silicon"][CPU]
    assert found["rank_of_injected_bug"] == 1 and found["injected_bug"] == found["suspects"][0]["signal"]
    assert not Path(found["suspects"][0]["drivers"][0]["file"]).is_absolute()
    certified = found["fix_audit"]["verdict"] == fa.TRUSTWORTHY  # once the reference is installed
    assert bool(found["receipt"]) == certified


def test_the_server_answers_over_stdio(cpu, tmp_path):
    from mcp import ClientSession, StdioServerParameters, stdio_client

    config = json.loads((ROOT / ".mcp.json").read_text())["mcpServers"]["postsilicon-mcp"]
    server = StdioServerParameters(command=sys.executable, args=config["args"], cwd=ROOT)
    trace, shipped = str(cpu.silicon_trace), [str(p) for p in cpu.rtl(SHIPPED)]
    bloated = [str(p) for p in edited(cpu, tmp_path / "bloat", GOLDEN, *BLOAT)]

    async def talk() -> tuple:
        async with stdio_client(server) as streams, ClientSession(*streams) as session:
            await session.initialize()
            tools = {tool.name for tool in (await session.list_tools()).tools}
            return (
                tools,
                await session.call_tool("correlate_benchmark", {"benchmark": CPU}),
                await session.call_tool("correlate_trace", {"trace": trace, "rtl": shipped, "top": CPU}),
                await session.call_tool("compare_ppa", {"baseline": shipped, "candidate": bloated, "top": CPU}),
                await session.call_tool("correlate_benchmark", {"benchmark": "../.."}),
            )

    tools, known, alone, costs, refused = asyncio.run(asyncio.wait_for(talk(), 120))
    assert tools == {"correlate_trace", "correlate_benchmark", "compare_ppa"}
    assert known.structured_content["suspects"][0]["signal"] == "div_posted"
    assert alone.structured_content["fault"] == tc.DESIGN
    assert costs.structured_content["verdict"] == "REGRESSION"
    assert refused.is_error and "no silicon trace" in refused.content[0].text
