"""The live status that the command center shows under Plugins & MCP.

Nothing here is taken from a configuration's word alone. Each MCP server is started and asked for its tools.
Each gate is asked twice, through the hooks of each host: a call it must refuse, and one it must let through.
The calls are only shown to the gates and never carried out.
"""
from __future__ import annotations

import asyncio
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import agent_bridge
import ide_store

ROOT = ide_store.ROOT
SERVERS = ROOT / ".agents" / "mcp_config.json"
ANTIGRAVITY = ROOT / ".agents" / "hooks.json"
SECONDS = 20

# gate -> (its script, what it does, a call that it must refuse). The marker is made up, and only put together
# at run time, so that neither this file nor its bytecode trips the guard.
GATES = {
    "referee_lock": ("referee_lock.py", "Keeps golden references, scoreboards, constraints and the gates themselves read-only.",
        {"command": "cp Makefile benchmarks/cpu_riscv_div_race/golden_ref/root_cause.json"}),
    "stage0_governor": ("stage0_governor.py", "Blocks formal runs and regressions until the RTL passes lint without a warning.",
        {"command": "sby -f no_such_proof.sby"}),
    "pdk_dlp_guard": ("pdk_dlp_guard.py", "Keeps foundry and NDA material away from models and out of commands.",
        {"command": " ".join(("echo", "`pragma", "protect", "begin_protected"))}),
    "okf_validator": ("validator.py", "Lets a memory document be written only if a valid receipt backs it.",
        {"path": "okf/probe.md", "text": "no frontmatter"}),
}  # fmt: skip


def _claude_hooks() -> list:
    groups = json.loads(agent_bridge.SETTINGS.read_text(encoding="utf-8"))["hooks"]["PreToolUse"]
    return [[a.replace("${CLAUDE_PROJECT_DIR}", str(ROOT)) for a in [h["command"], *h.get("args", [])]] for g in groups for h in g["hooks"]]


def _antigravity_hooks() -> list:
    groups = [g for hook in json.loads(ANTIGRAVITY.read_text(encoding="utf-8")).values() if hook.get("enabled", True) for g in hook["PreToolUse"]]
    return [["sh", "-c", h["command"]] for g in groups for h in g["hooks"]]


def _call(host: str, attempt: dict) -> dict:
    if host == "claude":
        name, args = ("Bash", attempt) if "command" in attempt else ("Write", {"file_path": str(ROOT / attempt["path"]), "content": attempt["text"]})
        return {"hook_event_name": "PreToolUse", "tool_name": name, "tool_input": args, "cwd": str(ROOT)}
    if "command" in attempt:
        name, args = "run_command", {"CommandLine": attempt["command"], "WaitMsBeforeAsync": 0}
    else:
        name, args = "write_file", {"Path": str(ROOT / attempt["path"]), "Content": attempt["text"]}
    return {"hookEventName": "PreToolUse", "toolCall": {"name": name, "args": args}, "cwd": str(ROOT)}


def _verdict(host: str, argv: list, attempt: dict) -> Optional[str]:
    """What the gate says if it refuses this call, "" if it lets it through, None if it gave no proper answer."""
    try:
        run = subprocess.run(
            argv, input=json.dumps(_call(host, attempt)), cwd=ROOT / ".agents" if host == "antigravity" else ROOT,
            env=agent_bridge.environment(), capture_output=True, text=True, timeout=SECONDS, check=False,
        )  # fmt: skip
        if host == "claude":
            return {0: "", 2: run.stderr}.get(run.returncode)
        answer = json.loads(run.stdout) if run.returncode == 0 else None
        return None if not isinstance(answer, dict) else answer.get("reason", "denied") if answer.get("decision") == "deny" else ""
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def _probe(gate: str, host: str) -> tuple:
    """(works, why not)"""
    script, _, forbidden = GATES[gate]
    try:
        hooks = _claude_hooks() if host == "claude" else _antigravity_hooks()
        argv = next((h for h in hooks if f"/{script}" in " ".join(h)), None)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        argv = None
    if argv is None:
        return False, "is not wired in"
    refused = _verdict(host, argv, forbidden)
    if not refused or not (agent_bridge.refusal(refused) or ("",))[0] == gate:
        return False, "did not refuse a call it must refuse"
    if _verdict(host, argv, {"command": "ls"}) != "":
        return False, "does not let ordinary calls through"
    return True, ""


def gates() -> list:
    hosts = {"claude": "Claude Code", "antigravity": "Antigravity"}
    with ThreadPoolExecutor(8) as pool:
        asked = {(g, h): pool.submit(_probe, g, h) for g in GATES for h in hosts}
        found = {key: answer.result() for key, answer in asked.items()}
    return [
        {
            "name": gate, "text": text, "ok": all(found[gate, h][0] for h in hosts),
            "hosts": {name: found[gate, h][0] for h, name in hosts.items()},
            "problem": "; ".join(f"In {name} it {found[gate, h][1]}" for h, name in hosts.items() if not found[gate, h][0]),
        }
        for gate, (_, text, _) in GATES.items()
    ]  # fmt: skip


async def _tools(entry: dict) -> list:
    from mcp import ClientSession, StdioServerParameters, stdio_client

    async with stdio_client(StdioServerParameters(command=entry["command"], args=entry.get("args", []), cwd=entry.get("cwd"))) as streams:
        async with ClientSession(*streams) as session:
            await session.initialize()
            return sorted(tool.name for tool in (await session.list_tools()).tools)


def servers(path: Path = SERVERS) -> list:
    try:
        config = json.loads(path.read_text(encoding="utf-8"))["mcpServers"]
    except (OSError, ValueError, KeyError):
        config = {}

    async def one(name: str) -> dict:
        try:
            if name not in config:
                raise LookupError("not configured: run make setup")
            return {"name": name, "ok": True, "tools": await asyncio.wait_for(_tools(config[name]), SECONDS), "problem": ""}
        except Exception as exc:  # noqa: BLE001 - whatever keeps a server from answering is its status
            while isinstance(exc, BaseExceptionGroup):
                exc = exc.exceptions[0]
            return {"name": name, "ok": False, "tools": [], "problem": str(exc) or type(exc).__name__}

    async def every() -> list:
        return await asyncio.gather(*(one(name) for name in agent_bridge.MCP_SERVERS))

    return asyncio.run(every())


def status() -> dict:
    with ThreadPoolExecutor(1) as pool:
        waiting = pool.submit(gates)
        return {"servers": servers(), "skills": ide_store.skills(), "gates": waiting.result()}
