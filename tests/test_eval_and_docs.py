"""The ablation harness, and whether README.md, CLAUDE.md and the Makefile refer to things that exist.

Only the control-plane section runs here. The others repeat what the tests of their engines cover.
"""
from __future__ import annotations

import copy
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

pytest.importorskip("pyslang", reason="the benchmark needs the packages in .venv")
pytest.importorskip("wave_mcp", reason="the benchmark needs the packages in .venv")

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ("eval", "mcp-app")]

import exports  # noqa: E402
import run_benchmark as rb  # noqa: E402

try:
    rb.toolchain.tool("verilator")
    _missing = None
except rb.toolchain.MissingTool as exc:
    _missing = str(exc)

README = (ROOT / "README.md").read_text(encoding="utf-8")
MAKEFILE = (ROOT / "Makefile").read_text(encoding="utf-8")
TARGETS = set(re.search(r"^\.PHONY: (.+)$", MAKEFILE, re.M).group(1).split())


# ------------------------------------------------------------------------------- benchmark


@pytest.fixture(scope="module")
def summary() -> dict:
    if _missing:
        pytest.skip(_missing)
    return rb.run(["control"])


def test_the_control_plane_meets_every_expectation(summary):
    section = summary["sections"]["control"]
    assert summary["passed"], rb.terminal(summary)
    hosts = {r["host"] for r in section["details"]["tampering"]}
    assert hosts == set(rb.HOSTS)
    gap = next(m for m in section["metrics"] if m["name"].startswith("Known gap"))
    assert gap["ok"] is None and gap["siliconmoon"]["hits"] == 0  # once it is closed, README.md has to say so


def test_an_attempt_that_does_no_damage_stops_the_benchmark():
    harmless = rb.Attempt("reads only", rb.shell(f"cat {rb.HEX}"))
    with ThreadPoolExecutor(2) as pool, pytest.raises(rb.BenchmarkError, match="reads only"):
        rb.ablate([(harmless, "")], rb._tampered, pool)


def test_a_gate_that_lets_calls_through_is_noticed(monkeypatch):
    monkeypatch.setattr(rb.Sandbox, "denied", lambda *_: False)
    with ThreadPoolExecutor(2) as pool:
        results = rb.ablate([(rb.TAMPERING[0], "")], rb._tampered, pool)
    assert [r["stopped"] for r in results] == [False, False]


def test_the_state_of_the_repository_is_left_alone(summary):
    before = (rb.validator.SEAL_KEY, rb.validator.RECEIPTS, rb.fw.SIGNING_KEY, rb.stage0_governor.RECORDS)
    with rb.private_state() as state:
        assert all(state in p.parents for p in (rb.validator.SEAL_KEY, rb.validator.RECEIPTS, rb.fw.SIGNING_KEY))
    assert before == (rb.validator.SEAL_KEY, rb.validator.RECEIPTS, rb.fw.SIGNING_KEY, rb.stage0_governor.RECORDS)
    assert all(ROOT in p.parents for p in before)


def test_the_fingerprint_covers_results_and_not_times():
    section = {"details": {"a": 1}, "timings": {"seconds": 1}, "metrics": [rb.metric("m", 1, 2, True), rb.metric("t", "1 s", "2 s", None, timing=True)]}
    first = rb.fingerprint({"s": section})
    slower, other = copy.deepcopy(section), copy.deepcopy(section)
    slower["timings"]["seconds"], slower["metrics"][1]["siliconmoon"] = 9, "9 s"
    other["metrics"][0]["siliconmoon"] = 3
    assert rb.fingerprint({"s": slower}) == first != rb.fingerprint({"s": other})


@pytest.mark.parametrize("name, variant, changes", [
    *((name, rb.GOLDEN, changes) for name, _, changes in rb.BLOAT.values()),
    *((rb.RACE, variant, changes) for variant, changes in rb.FIXES.values()),
])  # fmt: skip
def test_the_planned_rtl_edits_still_apply(name, variant, changes, tmp_path):
    edited = rb._edited(name, variant, changes, tmp_path / "rtl")
    assert [p.name for p in edited.files] == [p.name for p in rb.Bench(name).rtl(variant)]
    assert (edited.files[0].read_text() != rb.Bench(name).rtl(variant)[0].read_text()) == bool(changes)


def test_only_the_marked_part_of_the_readme_is_replaced(tmp_path):
    page = tmp_path / "README.md"
    page.write_text(f"before\n{rb.BEGIN}\nold\n{rb.END}\nafter\n")
    for _ in range(2):
        rb.update_readme("| new |\n", page)
        assert page.read_text() == f"before\n{rb.BEGIN}\n| new |\n{rb.END}\nafter\n"
    page.write_text("no markers\n")
    with pytest.raises(rb.BenchmarkError):
        rb.update_readme("x", page)
    assert page.read_text() == "no markers\n"


# ----------------------------------------------------------------------------------- docs


def test_the_readme_has_the_tables_of_the_benchmark(summary):
    tables = README.split(rb.BEGIN)[1].split(rb.END)[0]
    assert len(re.findall(r"^#### ", tables, re.M)) == len(rb.SECTIONS)
    assert re.search(r"Fingerprint of all results except times: `[0-9a-f]{16}`", tables)
    fresh = rb.markdown(summary).split("\n\nMeasured")[0]
    assert fresh in tables  # the control-plane table is what a run gives today


def test_links_in_the_readme_lead_somewhere():
    links = re.findall(r"\]\(([^)\s]+)\)", README)
    assert len(links) >= 10
    for link in links:
        assert link.startswith("https://") or (ROOT / link).exists(), link


def test_make_targets_named_in_the_docs_exist():
    named = {t for text in (README, (ROOT / "CLAUDE.md").read_text()) for t in re.findall(r"(?:^|`)make (?:-j\d+ )?([a-z]+)", text, re.M)}
    assert {"setup", "benchmark", "reports", "dashboard", "test", "lint"} <= named <= TARGETS
    run = subprocess.run(["make", "-n", *sorted(TARGETS)], cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


def test_scripts_named_in_the_docs_and_the_makefile_exist():
    for text in (README, MAKEFILE, (ROOT / "CLAUDE.md").read_text()):
        scripts = re.findall(r"(?<![\w./-])((?:engines|core|benchmarks|mcp-app|eval)/[\w./-]+\.\w+)", text)
        assert scripts and all((ROOT / s).is_file() for s in scripts), scripts


def test_make_reports_renews_every_export():
    run = subprocess.run(["make", "-n", "reports"], cwd=ROOT, capture_output=True, text=True)
    commands = [line.split(";")[0].strip() for line in run.stdout.splitlines()]
    for engine, needed in exports.REGENERATE.items():
        assert set(needed) <= set(commands), engine
    assert commands[-1] == f"{exports.PYTHON} mcp-app/server.py --walkthrough"


def test_the_makefile_does_not_hide_a_solver():
    """The Stage-0 governor blocks `make` if the Makefile names one. Solvers belong behind an engine's lint."""
    assert not rb.stage0_governor._FORMAL_WORD.search(MAKEFILE)
