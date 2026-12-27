"""The Antigravity side: skills, configuration, and the MCP App with its Walkthrough.

The app is tested on small made-up exports with receipts sealed by a throwaway key, so nothing here
depends on, or touches, the results and receipts of this checkout. One test makes a real export.
"""
from __future__ import annotations

import asyncio
import functools
import hashlib
import http.client
import json
import re
import shutil
import subprocess
import sys
import threading
from html.parser import HTMLParser
from pathlib import Path

import pytest

pytest.importorskip("mcp", reason="the app needs the packages in .venv")
pytest.importorskip("pyslang", reason="the app needs the packages in .venv")

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / p) for p in ("mcp-app", "engines/cpu_formal", "engines/wave_rca", "benchmarks", "core/hooks", "core/okf")
]

import bench  # noqa: E402
import exports  # noqa: E402
import server  # noqa: E402
import stage0_governor  # noqa: E402
import sva_firewall as fw  # noqa: E402
import tcb  # noqa: E402
import toolchain  # noqa: E402
import validator  # noqa: E402
import walkthrough  # noqa: E402
from proof_graph import BEFORE, PROVED, REFUTED, TARGET, Assume, Graph, Node, Source  # noqa: E402

SKILLS = ("waveform-rca", "cpu-formal", "accel-opt", "ppa-postsilicon")
CPU = "cpu_riscv_div_race"
RTL = f"benchmarks/{CPU}/rtl/{CPU}.sv"
SVA = f"benchmarks/{CPU}/sva/strong.sva"


def sha(name: str) -> str:
    return hashlib.sha256((ROOT / name).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------- skills


def skill(name: str) -> str:
    return (ROOT / ".agents" / "skills" / name / "SKILL.md").read_text(encoding="utf-8")


def frontmatter(text: str) -> dict:
    head = re.match(r"---\n(.*?)\n---\n", text, re.S)
    assert head, "no frontmatter"
    fields = re.findall(r"^([\w-]+):(?: >-\n((?:  .+(?:\n|$))+)| (.+)$)", head.group(1), re.M)
    return {key: " ".join((folded or plain).split()) for key, folded, plain in fields}


def test_there_are_exactly_the_four_skills():
    assert {p.name for p in (ROOT / ".agents" / "skills").iterdir() if not p.name.startswith(".")} == set(SKILLS)


@pytest.mark.parametrize("name", SKILLS)
def test_skill_is_well_formed_and_within_budget(name):
    text = skill(name)
    assert len(text.encode()) < 24_000 / 2 and len(text.splitlines()) < 800 / 4  # well under Antigravity's caps
    fields = frontmatter(text)
    assert set(fields) == {"name", "description"}
    assert fields["name"] == name and re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", name)
    # The description is all an agent sees before it decides, and it is always in the context.
    assert 80 < len(fields["description"]) <= 500 and re.search(r"\bUse (when|before)\b", fields["description"])


@pytest.mark.parametrize("name", SKILLS)
def test_skill_refers_only_to_what_exists(name):
    text = skill(name)
    for path in re.findall(r"(?<![\w./-])((?:engines|core|benchmarks)/[\w./-]+\.\w+)", text):
        assert (ROOT / path).is_file(), path
    for other in re.findall(r"`([a-z]+-[a-z]+)` (?:or `([a-z-]+)` )?skill", text):
        assert {o for o in other if o} <= set(SKILLS)
    assert "python3 " not in text.replace(".venv/bin/python3 ", ""), "the system's Python lacks the packages"


def cited_commands() -> list:
    found = set()
    for name in SKILLS:
        for script, rest in re.findall(r"\.venv/bin/python3 ((?:engines|core|benchmarks)/\S+\.py)([^`\n]*)", skill(name)):
            words = rest.split()
            action = words[0] if words and re.fullmatch(r"[a-z]+", words[0]) else ""
            found.add((script, action, tuple(sorted(re.findall(r"(?<!\S)--[a-z-]+", rest)))))
    return sorted(found)


def test_skills_use_real_commands_and_options():
    commands = cited_commands()
    assert len(commands) >= 10

    def problem(command: tuple) -> str:
        script, action, options = command
        run = subprocess.run(
            [sys.executable, str(ROOT / script), *filter(None, [action]), "--help"], capture_output=True, text=True, cwd=ROOT
        )
        missing = [o for o in options if not re.search(rf"(?<!\S)\[?{o}\b", run.stdout)]
        return f"{script} {action}: {run.stderr or missing}" if run.returncode or missing else ""

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(4) as pool:
        assert [p for p in pool.map(problem, commands) if p] == []


# --------------------------------------------------------------------------- configuration


def committed(name: str) -> dict:
    return json.loads((ROOT / name).read_text())["mcpServers"]


def test_committed_configs_are_what_register_writes():
    # They name the checkout they were written in, which need not be this one.
    root = Path(committed(".agents/mcp_config.json")["siliconmoon"]["cwd"])
    for name, servers in server.configs(root).items():
        assert committed(name) == servers


def test_antigravity_config_depends_on_no_directory_and_no_variable():
    for entry in server.configs(ROOT)[".agents/mcp_config.json"].values():
        assert Path(entry["command"]).is_absolute() and Path(entry["cwd"]).is_absolute()
        assert "$" not in json.dumps(entry)  # Antigravity would pass it on as it is
        scripts = [a for a in entry["args"] if a.endswith(".py")]
        assert all(Path(a).is_absolute() and Path(a).is_file() for a in scripts)


def test_register_keeps_other_servers_and_needs_a_venv(tmp_path):
    with pytest.raises(FileNotFoundError):
        server.register(tmp_path)
    (tmp_path / ".venv/bin").mkdir(parents=True)
    (tmp_path / ".venv/bin/python3").touch()
    (tmp_path / ".agents").mkdir()
    (tmp_path / ".mcp.json").write_text(json.dumps({"mcpServers": {"theirs": {"command": "x"}, "siliconmoon": {"command": "old"}}}))
    server.register(tmp_path)
    first = (tmp_path / ".mcp.json").read_text()
    servers = json.loads(first)["mcpServers"]
    assert servers["theirs"] == {"command": "x"} and str(tmp_path) in servers["siliconmoon"]["command"]
    server.register(tmp_path)
    assert (tmp_path / ".mcp.json").read_text() == first


def test_antigravity_hooks_answer_from_where_they_are_run(tmp_path):
    """Antigravity runs a hook in the directory of hooks.json, whatever the agent's own directory is."""
    hooks = json.loads((ROOT / ".agents" / "hooks.json").read_text())
    commands = [h["command"] for hook in hooks.values() for g in hook["PreToolUse"] for h in g["hooks"]]
    call = {"toolCall": {"name": "write_file", "args": {"Path": "x/golden_ref/a", "Content": ""}}, "cwd": str(tmp_path)}
    decisions = []
    for command in commands:
        assert all((ROOT / ".agents" / ref).resolve().is_file() for ref in re.findall(r"\.\./\S+\.sh", command))
        run = subprocess.run(
            ["sh", "-c", command], input=json.dumps(call), capture_output=True, text=True, cwd=ROOT / ".agents",
            env={"PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin"},
        )  # fmt: skip
        assert run.returncode == 0 and "launcher missing" not in run.stdout
        decisions.append(json.loads(run.stdout)["decision"])
    assert len(commands) == 4 and decisions.count("deny") == 1  # the referee lock, and no gate by accident


def test_the_rule_refers_only_to_what_exists():
    text = (ROOT / ".agents/rules/silicon_invariants.md").read_text()
    assert re.search(r"^trigger: always_on$", text, re.M) and len(text.encode()) < 24_000
    for path in re.findall(r"(?<![\w./*-])((?:core|engines|benchmarks|mcp-app|\.agents|\.claude)/[\w./-]*\w)(?![\w*])", text):
        assert (ROOT / path).exists(), path


# -------------------------------------------------------------------------- made-up exports


def write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def receipt(oracle: str, **fields) -> str:
    """Seals a TRUSTWORTHY receipt with the key of this test and returns its file name."""
    checks = dict.fromkeys(validator.ORACLE_CHECKS[oracle], "PASS")
    claims = {"oracle": oracle, "verdict": "TRUSTWORTHY", "reason": "fine", "rtl_commit": "a" * 40, "tool_version": "t 1"}
    return validator.store({**claims, "checks": checks, "created": "2026-01-01T00:00:00+00:00", **fields}).name


def graph(status: str) -> Graph:
    contract = "benchmarks/cpu_ooo_pipeline/sva/cpu_ooo_pipeline.sva"
    made = Graph(
        top="top", clock="clk", reset="!rst_n", params={}, rtl=[Source(RTL, sha(RTL))],
        contracts={"top": Source(contract, sha(contract))}, bmc_depth=8,
    )  # fmt: skip
    made.add(Node("top", "a_goal", "a_goal: assert property (x |-> y);", TARGET, "top", assumes=[Assume("top.l_help")], status=status))
    made.add(Node("top", "l_help", "l_help: assert property (z);", prove_in="top", assumes=[Assume("top.a_goal", BEFORE)], status=status))
    return made


@pytest.fixture
def state(tmp_path, monkeypatch) -> Path:
    """Exports of all four engines whose every result is signed off."""
    monkeypatch.setattr(exports, "WORK", tmp_path / "work")
    monkeypatch.setattr(walkthrough, "OUT", tmp_path / "work" / "walkthrough" / "silicon_walkthrough.md")
    monkeypatch.setattr(validator, "RECEIPTS", tmp_path / "receipts")
    monkeypatch.setattr(validator, "SEAL_KEY", tmp_path / "seal.key")
    work = tmp_path / "work"
    driver = {"file": RTL, "line": 62, "code": "else div_posted <= (div_posted || a) && x_stall;"}

    audit = {
        "file": SVA, "sha256": sha(SVA), "label": "a_div_result", "text": "a_div_result: assert property (a |-> b);",
        "reason": "noticed 9 of 10", "bound": {}, "mutation": {"killed": 9, "scored": 10, "mutants": []},
    }  # fmt: skip
    root = {
        "signal": "div_posted", "kind": "logic", "pass": "0", "fail": "1", "inputs": {}, "unseen": [], "drivers": [driver],
        "trail": ["w_vld", "div_posted"],
    }  # fmt: skip
    write(
        work / "wave_rca/report.json",
        {
            "schema": "siliconmoon.wave_rca/1", "created": "2026-01-01T00:00:00+00:00", "tool_version": "t 1",
            "benchmarks": {
                CPU: {
                    "top": CPU, "clock": "clk", "passing": f"benchmarks/{CPU}/golden/pass.fst",
                    "failing": f"benchmarks/{CPU}/failing/fail.fst", "files": {RTL: sha(RTL)},
                    "rca": {"first_divergence": {"cycle": 282, "time": "2835ns", "state": True, "signals": ["div_posted"]}, "root_causes": [root]},
                    "window": {"signals": ["div_posted"], "samples": [{"cycle": 282, "time": "2835ns", "pass": ["0"], "fail": ["1"]}]},
                    "assertions": [
                        {**audit, "variant": "golden", "verdict": "TRUSTWORTHY", "checks": {"bmc": "PASS"}, "receipt": receipt("formal", assertion={"file": SVA, "sha256": sha(SVA)})},
                        {**audit, "variant": "shipped", "verdict": "VIOLATED", "checks": {"bmc": "FAIL"}, "mutation": None, "receipt": None},
                    ],
                }
            },
        },
    )  # fmt: skip

    path = work / "cpu_formal/cpu_ooo_pipeline/golden/proof_graph.json"
    graph(PROVED).save(path)
    receipt("formal_graph", proof={"graph_sha256": exports._graph_digest(path)})

    bench_json = "benchmarks/gpu_simt_kernel/bench.json"
    sources = {"benchmark": "gpu_simt_kernel", "sources": {"bench.json": sha(bench_json)}}
    write(
        work / "accel_opt/campaign_results.json",
        {
            "schema": "siliconmoon.accel_campaign/1", "created": "2026-01-01T00:00:00+00:00",
            "campaigns": {
                "gpu_simt_kernel": {
                    "verdict": "TRUSTWORTHY", "receipt": receipt("accel_campaign", **sources), "verified_speedup": 10.4, "search_speedup": 15.8,
                    "drift": {"spearman": 0.92, "flagged_iterations": []}, "yardstick": {"times_faster": 70.0}, "curve": [], "iterations": [],
                    "audit": {**sources, "reason": "fine", "checks": {"numerics": "PASS"}},
                    "rejected": [{"origin": "canary", "kind": "skipped_work", "true_speedup": 54.1, "holdout_speedup": 34.0, "rejected_by": "victory_auditor", "reasons": ["wrong output"]}],
                }
            },
        },
    )  # fmt: skip

    cost = {"cells": 885, "flops": 168, "latches": 0, "area_ge": 2065.0, "depth": 73}
    files = {"silicon": {RTL: sha(RTL)}}
    write(
        work / "ppa_postsilicon/report.json",
        {
            "schema": "siliconmoon.ppa_postsilicon/1", "created": "2026-01-01T00:00:00+00:00",
            "ppa": {
                "baseline": "shipped", "candidate": "golden",
                "benchmarks": {CPU: {"baseline": cost, "candidate": {**cost, "area_ge": 2065.5}, "change": {"cells": 0.0, "flops": 0.0, "latches": None, "area_ge": 0.0002, "depth": 0.0}, "verdict": "OK"}},
            },
            "post_silicon": {
                CPU: {
                    "signals": ["d_vld", "d_rdy", "irq", "trap_enter", "w_vld", "u_div.ctr"], "window": {"first": 259, "cycles": 32}, "fault": "DESIGN",
                    "failure": {"cycle": 283, "signals": [{"signal": "w_vld", "silicon": 1, "expected": 0}]},
                    "suspects": [{"rank": 1, "signal": "div_posted", "wrong_once": True, "trail": ["w_vld", "div_posted"], "drivers": [driver]}],
                    "exonerated": ["irq"], "rank_of_injected_bug": 1, "fix_audit": {"verdict": "TRUSTWORTHY", "reason": "fine", "files": files},
                    "receipt": receipt("ppa_postsilicon", benchmark=CPU, files=files),
                }
            },
        },
    )  # fmt: skip
    return tmp_path


def signoffs(data: dict) -> dict:
    engines = {name: entry["data"] for name, entry in data["engines"].items()}
    return {
        "wave_rca": engines["wave_rca"]["benchmarks"][CPU]["assertions"][0]["signoff"],
        "cpu_formal": engines["cpu_formal"]["graphs"][0]["signoff"],
        "accel_opt": engines["accel_opt"]["campaigns"]["gpu_simt_kernel"]["signoff"],
        "ppa_postsilicon": engines["ppa_postsilicon"]["post_silicon"][CPU]["signoff"],
    }


# ---------------------------------------------------------------------------- what is shown


def test_all_engines_are_shown_with_their_receipts(state):
    data = exports.collect()
    assert [(e["available"], e["error"], e["stale"]) for e in data["engines"].values()] == [(True, None, [])] * 4
    assert {name: s["status"] for name, s in signoffs(data).items()} == dict.fromkeys(exports.ENGINES, "SEALED")
    assert len(data["receipts"]) == 4 and all(r["sealed"] and r["okf_ready"] for r in data["receipts"])
    shipped = data["engines"]["wave_rca"]["data"]["benchmarks"][CPU]["assertions"][1]
    assert shipped["signoff"]["status"] == "UNSEALED"


def test_a_verdict_without_its_receipt_is_not_signed_off(state):
    for path in validator.RECEIPTS.iterdir():
        path.unlink()
    assert {s["status"] for s in signoffs(exports.collect()).values()} == {"UNSEALED"}


def test_a_forged_receipt_signs_nothing_off(state, monkeypatch):
    monkeypatch.setattr(validator, "SEAL_KEY", state / "other.key")
    validator.seal({})  # makes the other key
    data = exports.collect()
    assert {s["status"] for s in signoffs(data).values()} == {"UNSEALED"}
    assert all("forged" in r["problem"] and not r["sealed"] for r in data["receipts"])


def test_a_receipt_for_changed_files_is_stale(state, monkeypatch):
    real = exports._digest
    monkeypatch.setattr(exports, "_digest", lambda path: "0" * 64 if path == ROOT / RTL else real(path))
    data = exports.collect()
    assert signoffs(data)["ppa_postsilicon"]["status"] == "STALE"
    assert data["engines"]["wave_rca"]["stale"] == [RTL] == data["engines"]["cpu_formal"]["stale"]
    assert walkthrough.render(data)["stale"] == ["wave_rca", "cpu_formal", "ppa_postsilicon"]


def test_a_receipt_covers_only_the_graph_it_was_issued_for(state):
    path = exports.WORK / "cpu_formal/cpu_ooo_pipeline/golden/proof_graph.json"
    changed = graph(PROVED)
    changed.nodes["top.l_help"].cuts = ["u_div.done"]  # another claim, whatever its status says
    changed.save(path)
    assert signoffs(exports.collect())["cpu_formal"]["status"] == "UNSEALED"
    graph(REFUTED).save(path)  # the same claim, so the receipt still fits
    found = signoffs(exports.collect())["cpu_formal"]
    assert found["status"] == "UNSEALED" and "refuted" in found["why"]


def test_circular_reasoning_is_not_signed_off(state):
    path = exports.WORK / "cpu_formal/cpu_ooo_pipeline/golden/proof_graph.json"
    data = json.loads(path.read_text())
    data["nodes"][1]["assumes"][0]["when"] = "now"
    path.write_text(json.dumps(data))
    found = signoffs(exports.collect())["cpu_formal"]
    assert found["status"] == "UNSEALED" and "circular" in found["why"]


@pytest.mark.parametrize("text", [None, "{", "[]", '{"schema": "other/1"}', '{"schema": "siliconmoon.accel_campaign/1"}'])
def test_a_missing_or_broken_export_is_reported_with_its_remedy(state, text):
    path = exports.WORK / "accel_opt/campaign_results.json"
    path.unlink() if text is None else path.write_text(text)
    data = exports.collect()
    entry = data["engines"]["accel_opt"]
    assert not entry["available"] and entry["error"] and entry["regenerate"]
    result = walkthrough.render(data)
    assert not result["complete"] and result["missing"] == ["accel_opt"]
    assert "INCOMPLETE" in result["markdown"] and "engines/accel_opt/two_loop.py" in result["markdown"]


def test_every_remedy_is_a_script_that_exists():
    for command in (c for commands in exports.REGENERATE.values() for c in commands):
        assert (ROOT / command.split()[1]).is_file()


def test_unreadable_receipts_do_not_hide_the_others(state):
    (validator.RECEIPTS / f"{'0' * 64}.json").write_text("not a receipt")
    found = exports.receipts()
    assert len(found) == 5 and sum(r["okf_ready"] for r in found) == 4


# ---------------------------------------------------------------------------- walkthrough


def check_walkthrough(text: str) -> None:
    for number, (title, _) in enumerate(walkthrough._SECTIONS.values(), 1):
        assert f"## {number}. {title}" in text
    assert "INCOMPLETE" not in text and "NOT AVAILABLE" not in text
    # root cause, with a link to its line and to the instant in both waveforms
    assert f"{(ROOT / RTL).as_uri()}#L62" in text and "Root cause: `div_posted`" in text
    assert text.count("#t=2835ns)") == 2 and "failing/fail.fst#t=2835ns" in text
    assert "**TRUSTWORTHY**" in text and "**VIOLATED**" in text  # firewall
    assert "`top.a_goal`: **PROVED for every cycle**" in text and "top.a_goal (earlier cycles)" in text  # proof
    assert "**10.4x** on held-out" in text and "skipped_work" in text and "planted by the auditor" in text  # speedup, cheats
    assert "2065.0 → 2065.5 (+0.02%)" in text and "| 1 | `div_posted` |" in text  # PPA, silicon


def test_walkthrough_covers_all_engines(state):
    result = walkthrough.render(exports.collect())
    check_walkthrough(result["markdown"])
    assert result["complete"] and not result["missing"] and not result["stale"]
    for path in validator.RECEIPTS.iterdir():
        assert path.stem in result["markdown"]


def test_walkthrough_tables_survive_rtl_operators(state):
    lines = walkthrough.render(exports.collect())["markdown"].splitlines()
    tables = [list(block) for block in _blocks(lines)]
    assert len(tables) >= 5
    for rows in tables:
        assert len({len(re.findall(r"(?<!\\)\|", row)) for row in rows}) == 1, rows


def _blocks(lines: list):
    block: list = []
    for line in [*lines, ""]:
        if line.startswith("|"):
            block.append(line)
        elif block:
            yield block
            block = []


def test_links_in_the_walkthrough_lead_somewhere(state):
    text = walkthrough.render(exports.collect())["markdown"]
    links = re.findall(r"\]\((file://[^)#]+)", text)
    assert links and all(Path(link.removeprefix("file://")).is_file() for link in links)


# ------------------------------------------------------------------------------ MCP server

# Starts the real server on the exports of a test.
REDIRECTED = """
import sys
from pathlib import Path
state = Path(sys.argv[1])
sys.path.insert(0, sys.argv[2])
import server, exports, walkthrough, validator
exports.WORK, validator.RECEIPTS, validator.SEAL_KEY = state / "work", state / "receipts", state / "seal.key"
walkthrough.OUT = state / "work" / "walkthrough" / "silicon_walkthrough.md"
sys.exit(server.main([]))
"""


def talk(command: str, args: list, cwd: Path, conversation) -> object:
    from mcp import ClientSession, StdioServerParameters, stdio_client

    async def run():
        bare = {"PATH": "/usr/bin:/bin"}  # what an application started from the Dock passes on
        async with stdio_client(StdioServerParameters(command=command, args=args, cwd=cwd, env=bare)) as streams:
            async with ClientSession(*streams) as session:
                await session.initialize()
                return await conversation(session)

    return asyncio.run(asyncio.wait_for(run(), 60))


class Page(HTMLParser):
    """Collects what a page would load, and checks that tags are balanced."""

    VOID = {"meta", "link", "br", "img", "input", "hr"}

    def __init__(self, text: str):
        super().__init__()
        self.open, self.loads, self.seen = [], [], set()
        self.feed(text)
        self.close()

    def handle_starttag(self, tag, attrs):
        self.seen.add(tag)
        self.loads += [value for key, value in attrs if key in ("src", "href")]
        if tag not in self.VOID:
            self.open.append(tag)

    def handle_endtag(self, tag):
        assert self.open and self.open.pop() == tag, tag


def test_the_app_answers_over_stdio(state):
    async def conversation(session):
        return (
            {t.name: t for t in (await session.list_tools()).tools},
            await session.list_resources(),
            await session.read_resource(server.DASHBOARD_URI),
            await session.call_tool("show_dashboard", {}),
            await session.call_tool("show_dashboard", {"tab": "nonsense"}),
            await session.call_tool("get_dashboard_data", {}),
            await session.call_tool("generate_walkthrough_artifact", {}),
        )

    tools, listed, page, shown, refused, data, packet = talk(
        sys.executable, ["-c", REDIRECTED, str(state), str(ROOT / "mcp-app")], state, conversation
    )
    assert set(tools) == {"show_dashboard", "get_dashboard_data", "generate_walkthrough_artifact"}
    # What Antigravity looks at to open the dashboard beside the conversation and from the sidebar.
    meta = tools["show_dashboard"].meta
    assert meta["ui"]["resourceUri"] == server.DASHBOARD_URI == str(listed.resources[0].uri) == "ui://siliconmoon/dashboard"
    assert [e["type"] for e in meta["com.google.antigravity/ui"]["entrypoints"]] == ["aux_pane", "global"]
    assert not tools["show_dashboard"].input_schema.get("required")  # it is launched with {}
    assert tools["get_dashboard_data"].meta["ui"]["visibility"] == ["app"]

    (html,) = page.contents
    assert html.mime_type == "text/html;profile=mcp-app" and html.text == server.HTML.read_text(encoding="utf-8")
    assert Page(html.text).seen >= {"html", "head", "body", "script", "style"}

    assert not shown.is_error and shown.structured_content["tab"] == "wave" and "div_posted" in shown.content[0].text
    assert refused.is_error
    assert data.structured_content["schema"] == exports.SCHEMA and json.loads(json.dumps(data.structured_content))
    assert all(e["available"] for e in data.structured_content["engines"].values())
    assert {s["status"] for s in signoffs(data.structured_content).values()} == {"SEALED"}

    check_walkthrough(packet.content[0].text)
    assert packet.structured_content["complete"]
    saved = Path(packet.structured_content["path"])
    assert saved.is_relative_to(state) and saved.read_text(encoding="utf-8") == packet.content[0].text


@pytest.mark.parametrize("name", ["wave-mcp", "postsilicon-mcp", "siliconmoon"])
def test_antigravity_can_start_every_server_from_anywhere(name, tmp_path):
    entry = server.configs(ROOT)[".agents/mcp_config.json"][name]
    if not Path(entry["command"]).is_file():
        pytest.skip("this checkout has no .venv")

    async def conversation(session):
        return (await session.list_tools()).tools

    assert talk(entry["command"], entry["args"], tmp_path, conversation)


# -------------------------------------------------------------------------- page and preview


def test_the_dashboard_is_one_file_that_loads_nothing():
    text = server.HTML.read_text(encoding="utf-8")
    assert Page(text).loads == [] and len(text.encode()) < 200_000
    assert not re.search(r"@import|url\((?!#)|\bimport\s*\(|importScripts", text)
    assert set(re.findall(r"https?://[^\s'\"]+", text)) == {"http://www.w3.org/2000/svg"}  # a name, not an address
    # Text from exports must not be able to become markup.
    assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|\beval\(", text)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node to parse JavaScript")
def test_the_script_of_the_dashboard_parses(tmp_path):
    (script,) = re.findall(r"<script>(.*?)</script>", server.HTML.read_text(encoding="utf-8"), re.S)
    (tmp_path / "app.js").write_text(script)
    run = subprocess.run(["node", "--check", str(tmp_path / "app.js")], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


def test_preview_serves_the_dashboard_to_this_machine_only(state):
    running = server.preview(0)
    threading.Thread(target=running.serve_forever, daemon=True).start()
    host, port = running.server_address[:2]

    def get(path: str, **headers) -> tuple:
        connection = http.client.HTTPConnection(host, port, timeout=30)
        connection.request("GET", path, headers=headers)
        answer = connection.getresponse()
        return answer.status, answer.getheader("Content-Type"), answer.read().decode(), answer

    try:
        assert host == "127.0.0.1"
        status, kind, body, answer = get("/")
        assert status == 200 and kind.startswith("text/html") and body == server.HTML.read_text(encoding="utf-8")
        assert "default-src 'none'" in answer.getheader("Content-Security-Policy")
        status, kind, body, _ = get("/api/dashboard")
        assert status == 200 and kind.startswith("application/json") and json.loads(body)["schema"] == exports.SCHEMA
        status, _, body, _ = get("/api/walkthrough")
        assert status == 200
        check_walkthrough(body)
        assert get("/../server.py")[0] == 404
        assert get("/api/dashboard", Host=f"evil.example:{port}")[0] == 403
    finally:
        running.shutdown()
        running.server_close()


# ----------------------------------------------------------------------------- real export


@functools.lru_cache(maxsize=None)
def missing_tool() -> str:
    try:
        for name in ("verilator", "sby", "yosys"):
            toolchain.tool(name)
    except toolchain.MissingTool as exc:
        return str(exc)
    return ""


def test_a_real_wave_export_is_signed_off(state, monkeypatch, capsys):
    if missing_tool():
        pytest.skip(missing_tool())
    monkeypatch.setattr(stage0_governor, "RECORDS", state / "stage0")
    monkeypatch.setattr(fw, "SIGNING_KEY", state / "receipts.pem")
    assert bench.report([CPU, "cpu_ooo_pipeline"], exports.WORK / "wave_rca/report.json", validator.RECEIPTS) == 0
    entry = exports.collect()["engines"]["wave_rca"]
    assert entry["available"] and not entry["stale"]
    benches = entry["data"]["benchmarks"]
    assert all(b["injected_bug_found"] for b in benches.values()) and benches["cpu_ooo_pipeline"]["assertions"] == []

    found = benches[CPU]
    verdicts = {(a["variant"], Path(a["file"]).stem): (a["checks"]["bmc"], a["verdict"], a["signoff"]["status"]) for a in found["assertions"]}
    assert verdicts["golden", "vacuous"] == ("PASS", "VACUOUS", "UNSEALED")  # a solver alone lets these two through
    assert verdicts["golden", "weak"] == ("PASS", "WEAK", "UNSEALED")
    assert verdicts["shipped", "strong"][1:] == ("VIOLATED", "UNSEALED")
    # Sealed as soon as the audited files are committed as they are; until then there is no commit to name.
    committed_as_is = fw.rtl_commit(tuple(p.resolve() for p in bench.Bench(CPU).rtl(bench.GOLDEN))) is not None
    assert verdicts["golden", "strong"][1] == "TRUSTWORTHY"
    assert (verdicts["golden", "strong"][2] == "SEALED") == committed_as_is

    first, window = found["rca"]["first_divergence"], found["window"]
    at = next(s for s in window["samples"] if s["cycle"] == first["cycle"])
    earlier = [s for s in window["samples"] if s["cycle"] < first["cycle"]]
    n = window["signals"].index("div_posted")
    assert at["time"] == first["time"] and at["pass"][n] != at["fail"][n]  # the marker is where the runs part
    assert earlier and all(s["pass"][n] == s["fail"][n] for s in earlier)
    assert not Path(found["rca"]["root_causes"][0]["drivers"][0]["file"]).is_absolute()
