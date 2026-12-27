"""Runs an agent for the command center of `server.py --preview`, and streams what it does.

Five backends report the same events. Only `claude` needs a paid subscription:

    agy      The Antigravity CLI, in this repository. Its hooks (.agents/hooks.json) and MCP servers
             (.agents/mcp_config.json) are active; a run for which it loaded no hooks is stopped.
    gemini   The Gemini API with a key: through the google-antigravity SDK if it is installed, else over HTTPS.
    local    Ollama, or any other OpenAI-compatible server. Needs no package, so it works behind an air gap.
    claude   The `claude` CLI, in this repository, with its hooks (.claude/settings.json) and MCP servers
             (.mcp.json); a run in which no hook answers is stopped.
    engine   No model at all: runs the engines for a skill or a job, and reports what they found.

`gemini`, `local` and `engine` have only the Toolbox below. It asks the gates of .claude/settings.json before
every call, starts only the engines' own scripts, and never uses a shell.

Events are dictionaries with a `type` and `t`, the seconds since the run began:

    start       prompt, backend, label, edits,       tool_output  id, text (while it runs)
                scope (the selection)
    session     model, servers                       tool_result  id, status, output
    thinking    id, text (a piece)                   gate         id, gate, reason: a hook refused the call
    text        id, text (a piece)                   artifacts    engines whose results in work/ changed, cards
    tool        id, name, label, detail              notice       text, for example why it waits
    error       message
    done        status (ok, error or stopped), seconds, cost, turns

The status of a tool_result is ok, error, blocked (by a gate) or denied (not among the approved tools).
"""
from __future__ import annotations

import asyncio
import fnmatch
import importlib.util
import json
import os
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import exports
import ide_store
from ide_store import Refused

ROOT = exports.ROOT
SETTINGS = ROOT / ".claude" / "settings.json"
PYTHON = exports.PYTHON
SCRIPTS = (
    "benchmarks/bench.py", "core/hooks/stage0_governor.py",
    "engines/wave_rca/rca_runner.py", "engines/wave_rca/sva_firewall.py",
    "engines/cpu_formal/cegar_loop.py", "engines/cpu_formal/tcb.py",
    "engines/accel_opt/two_loop.py", "engines/accel_opt/victory_auditor.py",
    "engines/ppa_postsilicon/ppa_proxy.py", "engines/ppa_postsilicon/trace_correlator.py",
    "engines/ppa_postsilicon/fix_auditor.py",
)  # fmt: skip
MAKE = ("make lint", "make -j3 reports", "make test")
MCP_SERVERS = ("wave-mcp", "postsilicon-mcp", "siliconmoon")

SHOWN = 20_000  # characters of one tool's output that reach the page
GIVEN = 12_000  # and that reach a model through the Toolbox
MAX_PROMPT = 20_000
MAX_ROUNDS = 30  # model calls for one prompt, where the loop is ours
COMMAND_SECONDS = 900
KEPT_RUNS = 20
SAVE_SECONDS = 2  # a run that goes on is saved at most this often

STARTERS = (
    {
        "title": "Debug CPU divider waveform", "tab": "wave", "skill": "waveform-rca",
        "prompt": "Find the root cause of the cpu_riscv_div_race failure. Compare the passing and the failing waveform, "
        "check the driver in the RTL, and explain the bug and the cycle in which it first shows. Then renew the results "
        "of the waveform engine.",
    },
    {
        "title": "Prove OOO pipeline with TCB", "tab": "formal", "skill": "cpu-formal",
        "prompt": "Prove a_sequential on cpu_ooo_pipeline. Show that the shipped RTL is refuted, prove the golden RTL "
        "with the CEGAR loop, and have the trusted checker certify the proof graph. Say what the proof covers and what not.",
    },
    {
        "title": "Optimize GPU/TPU kernels", "tab": "accel", "skill": "accel-opt",
        "prompt": "Run the two-loop optimizer on the GPU and the TPU kernel. Report the held-out speedups, how well the "
        "yardstick agreed with the clean room, and which cheats the Victory Auditor rejected.",
    },
    {
        "title": "Run PPA + 6-signal post-silicon audit", "tab": "ppa", "skill": "ppa-postsilicon",
        "prompt": "Run the PPA comparison and the post-silicon audit of cpu_riscv_div_race. Report the cost of each fix, "
        "how the suspects rank from the six observed signals, and whether the fix earned a sealed receipt.",
    },
)  # fmt: skip


def guide(edits: bool = False) -> str:
    renew = "\n".join(f"  {exports.TITLES[e]}: {'; then '.join(c)}" for e, c in exports.REGENERATE.items())
    return (
        "You are working in the SiliconMoon command center. The user sees your text and tool calls in a conversation and the "
        "results in work/ beside it; that side reloads by itself.\n"
        "- Before the first tool call, state your plan in two to four short lines, without a heading.\n"
        f"- Run the engines from the repository root as `{PYTHON} SCRIPT ...`, one command per call, in the foreground and "
        "without pipes or redirections. Some take minutes. Approved scripts: " + ", ".join(SCRIPTS) + ". "
        "Also approved: " + ", ".join(MAKE) + ".\n"
        f"- These commands renew what the user sees:\n{renew}\n"
        "  The shipped CPU pipeline has a bug, so there exit status 1 (refuted) is the right outcome.\n"
        + ("" if edits else "- Do not change any file of the repository in this run. The engines write to work/ by themselves.\n")
        + "- Never read .env or anything under .siliconmoon/.\n"
        "- A blocked or denied call is a verdict, not an obstacle. Report it, and never look for another route to the same action.\n"
        "- Finish with a short answer: what was found, the evidence, and what remains unproven. Only what has a receipt is signed off."
    )


# --------------------------------------------------------------------------------- helpers


Emit = Callable[..., None]


@dataclass
class Turn:
    prompt: str
    session: Any = None  # what the backend returned for the previous prompt of this conversation
    model: Optional[str] = None
    edits: bool = False
    job: Optional[str] = None  # one of ide_store.JOBS, for the engine runner
    context: str = ""  # for a model: the selection, what the shorthands in the prompt mean, and what others said before
    focus: ide_store.Focus = ide_store.Focus()  # target, engine and variant

    @property
    def asked(self) -> str:
        return f"{self.context}\n\n{self.prompt}" if self.context else self.prompt


# Set by a Claude Code session for its own children. A new session must not take itself for one of them.
SESSION_VARIABLES = frozenset(
    "CLAUDECODE CLAUDE_PID CLAUDE_EFFORT CLAUDE_CODE_ENTRYPOINT CLAUDE_CODE_EXECPATH CLAUDE_CODE_SESSION_ID "
    "CLAUDE_CODE_CHILD_SESSION CLAUDE_CODE_SESSION_ATTENDED CLAUDE_CODE_MESSAGING_SOCKET CLAUDE_CODE_MESSAGING_TOKEN "
    "CLAUDE_CODE_CHILD_NOTES_DIR CLAUDE_CODE_STARTER_READS_FOLDER_SETTINGS".split()
)


def environment() -> dict:
    return {k: v for k, v in os.environ.items() if k not in SESSION_VARIABLES}


class Recent:
    """The answer to a question that takes time, asked again only after some seconds."""

    def __init__(self, ask: Callable[[], Any], seconds: float):
        self._ask, self._seconds, self._lock = ask, seconds, threading.Lock()
        self._at, self._answer = float("-inf"), None

    def __call__(self) -> Any:
        with self._lock:
            if time.monotonic() - self._at > self._seconds:
                self._answer, self._at = self._ask(), time.monotonic()
            return self._answer


def clip(text: str, limit: int) -> str:
    """Start and end of a long output: the end usually has the verdict."""
    if len(text) <= limit:
        return text
    head = limit // 4
    return f"{text[:head]}\n[... {len(text) - limit} characters left out ...]\n{text[head - limit:]}"


def label(name: str, args: dict) -> str:
    """What the user would call this tool: the engine's script, or the MCP server and its tool."""
    if name.startswith("mcp__"):
        return " · ".join(name.split("__", 2)[1:])
    if name == "call_mcp_tool":
        return f"{args.get('ServerName')} · {args.get('ToolName')}"
    command = args.get("command") or args.get("CommandLine")
    if isinstance(command, str):
        script = re.search(r"([\w-]+\.py)\b", command)
        made = re.search(r"\bmake\s+(?:-\S+\s+)*[a-z]+", command)
        found = script.group(1) if script else made.group(0) if made else None
        return found or (command.split() or ["shell"])[0].rsplit("/", 1)[-1]
    return name


def detail(args: dict) -> str:
    for key in ("command", "CommandLine", "file_path", "path", "Path", "pattern", "skill"):
        if isinstance(args.get(key), str):
            return clip(args[key].removeprefix(f"{ROOT}/"), SHOWN)
    return clip(json.dumps(args, indent=1), SHOWN) if args else ""


_GATE = re.compile(r"\[(referee_lock|stage0_governor|pdk_dlp_guard|okf_validator)\] BLOCKED: (.*)", re.S)
_LAUNCHER = re.compile(r"(referee_lock|stage0_governor|pdk_dlp_guard|validator)\.py\b.*?(SiliconMoon: .*)", re.S)


def refusal(text: str) -> Optional[tuple]:
    """(gate, reason) if this is what one of our hooks says when it blocks a call."""
    found = _GATE.search(text) or _LAUNCHER.search(text)
    if not found:
        return None
    return {"validator": "okf_validator"}.get(found.group(1), found.group(1)), found.group(2).strip()


async def end(process: asyncio.subprocess.Process, patience: float = 5) -> None:
    """Stop a process that leads a group of its own, and everything it started."""
    for sign in (signal.SIGTERM, signal.SIGKILL):  # the second is for members of the group that ignored the first
        try:
            os.killpg(process.pid, sign)
        except (ProcessLookupError, PermissionError):
            pass  # nobody is left in the group
        try:
            await asyncio.wait_for(process.wait(), patience)
        except asyncio.TimeoutError:
            pass


# ---------------------------------------------------------------------------- Antigravity CLI


class AgyEvents:
    """Translates the lines of `agy --print --output-format stream-json` into events."""

    # Its tools that change files, also under their older names.
    EDITS = frozenset("write_file edit_file write_to_file replace_file_content multi_replace_file_content".split())

    def __init__(self, emit: Emit, model: str, edits: bool, hooks_loaded: Callable[[], bool]):
        self.emit, self.model, self.edits, self.hooks_loaded = emit, model, edits, hooks_loaded
        self.session: Optional[str] = None
        self.result: Optional[dict] = None
        self._seen: set = set()
        self._checked = False

    def feed(self, line: dict) -> None:
        kind = line.get("event")
        self.session = line.get("conversation_id") or self.session
        if kind == "init":
            self.emit("session", model=self.model, servers={})  # it does not say which servers it reached
        elif kind == "step_update":
            step = line.get("step_update") or {}
            call = f"{step.get('conversation_id')}:{step.get('step_index')}"
            if step.get("step_type") == "agent_response" and step.get("text_delta"):
                self.emit("text", id=call, text=step["text_delta"])
            elif step.get("step_type") == "tool":
                self._tool(call, step.get("state"), step.get("tool_info") or {}, step.get("tool_name") or "")
        elif kind == "result":
            self.result = line.get("result") or {}
            self.session = self.result.get("conversation_id") or self.session

    def _tool(self, call: str, state: Any, info: dict, name: str) -> None:
        args = info.get("parameters") or {}
        if call not in self._seen:
            self._seen.add(call)
            self.emit("tool", id=call, name=name, label=label(name, args), detail=detail(args))
        if state == "ACTIVE":
            return
        output, trouble = str(info.get("output") or "").replace("\r\n", "\n"), info.get("error")
        said = str(trouble.get("message") if isinstance(trouble, dict) else trouble or "")
        blocked = (refusal(said) or ("hooks", said)) if "pre-tool hook" in said.split("\n", 1)[0] else None
        if blocked:
            self.emit("gate", id=call, gate=blocked[0], reason=blocked[1])
        exited = re.match(r"Command exited with code (\d+)", output)
        failed = state != "DONE" or bool(said) or bool(exited and exited[1] != "0")
        status = "blocked" if blocked else "error" if failed else "ok"
        self.emit("tool_result", id=call, status=status, output="" if blocked else clip(said or output, SHOWN))
        if state != "DONE":
            return
        if not self._checked and not self.hooks_loaded():
            raise Refused("agy did not report that it loaded the hooks of .agents/hooks.json, so the run was stopped.")
        self._checked = True
        target = str(args.get("Path") or args.get("TargetFile") or "")
        if name in self.EDITS and not self.edits and (ROOT / target).resolve().is_relative_to(ROOT):
            raise Refused(f"The agent changed {target.removeprefix(f'{ROOT}/')} although editing is off, so the run was stopped. See git diff.")


class AntigravityCLI:
    id, label = "agy", "Antigravity CLI (agy)"
    MODEL = "gemini-4-hydrogen-medium"
    GATES = 4  # hooks in .agents/hooks.json

    def __init__(self, command: str = "agy"):
        self.command = command
        self._listed: list = []
        self._listing: Optional[threading.Thread] = None

    def status(self) -> tuple:
        if not shutil.which(self.command):
            return False, "Free. The agy command is not on PATH: install the Antigravity CLI from antigravity.google."
        return True, "Free tier of your Google account, with this repository’s hooks and MCP servers. Prompts and what it reads go to Google."

    def models(self) -> list:
        """agy needs some seconds to list them, so the first answer may be only the default."""
        if self._listing is None and shutil.which(self.command):
            self._listing = threading.Thread(target=self._list, daemon=True)
            self._listing.start()
        return self._listed or [{"id": self.MODEL, "label": "Gemini Hydrogen (Medium)"}]

    def _list(self) -> None:
        try:
            said = subprocess.run(
                [self.command, "models"], cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60, env=environment(), check=False
            ).stdout
        except (OSError, subprocess.TimeoutExpired):
            said = ""
        found = [{"id": m[1], "label": m[2]} for m in re.finditer(r"^([a-z][\w.-]+)\t(.+?)\s*$", said, re.M)]
        self._listed = sorted(found, key=lambda m: m["id"] != self.MODEL)
        if not found:
            self._listing = None  # asked again the next time

    def arguments(self, turn: Turn, log: str) -> list:
        # Its sandbox starts no programs from outside the workspace, and the EDA tools are such.
        places = (os.environ.get("OSS_CAD_SUITE"), Path.home() / "oss-cad-suite", "/opt/oss-cad-suite")
        suite = next((str(p) for p in places if p and (Path(p) / "bin").is_dir()), None)
        asked = turn.asked if turn.session else f"{guide(turn.edits)}\n\n---\n\n{turn.asked}"
        return [
            self.command, f"--print={asked}", "--output-format", "stream-json", "--print-timeout", "60m", "--log-file", log,
            "--model", turn.model or self.MODEL, "--sandbox", "--disable-slash-commands",
            *(["--add-dir", suite] if suite else []), *(["--conversation", turn.session] if turn.session else []),
        ]  # fmt: skip

    async def run(self, turn: Turn, emit: Emit) -> dict:
        with tempfile.TemporaryDirectory(prefix="siliconmoon_agy_") as home:  # not kept: the log names the account
            log = Path(home) / "log"

            def hooks_loaded() -> bool:
                counts = re.findall(r"loaded (\d+) named hooks", log.read_text(encoding="utf-8", errors="replace") if log.is_file() else "")
                return bool(counts) and int(counts[-1]) >= self.GATES

            process = await asyncio.create_subprocess_exec(
                *self.arguments(turn, str(log)), cwd=ROOT, start_new_session=True, limit=64 * 1024 * 1024, env=environment(),
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )  # fmt: skip
            events = AgyEvents(emit, turn.model or self.MODEL, turn.edits, hooks_loaded)
            complaints = asyncio.create_task(process.stderr.read())
            try:
                async for message in json_lines(process.stdout):
                    events.feed(message)
                status = await process.wait()
            finally:
                turn.session = events.session or turn.session
                await end(process)
            if events.result is None:
                said = (await complaints).decode(errors="replace").strip()
                raise Refused(f"agy ended without a result (exit status {status}). {clip(said, 2000)}".strip())
            if events.result.get("status") != "SUCCESS":
                why = events.result.get("error") or events.result.get("status")
                raise Refused(f"agy reported an error: {why} If it is not signed in, run agy in a terminal once.")
            return {"turns": events.result.get("num_turns")}


async def json_lines(stream: asyncio.StreamReader):
    async for line in stream:
        try:
            message = json.loads(line)
        except ValueError:
            continue
        if isinstance(message, dict):
            yield message


# -------------------------------------------------------------------------------- Claude Code


class ClaudeEvents:
    """Translates the lines of `claude -p --output-format stream-json` into events."""

    def __init__(self, emit: Emit):
        self.emit = emit
        self.session: Optional[str] = None
        self.result: Optional[dict] = None
        self._message = ""
        self._hooks_seen = False
        self._quiet: set = set()

    def feed(self, line: dict) -> None:
        kind = line.get("type")
        if kind == "system":
            self._system(line)
        elif kind == "stream_event" and not line.get("parent_tool_use_id"):
            self._delta(line.get("event") or {})
        elif kind == "assistant":
            for block in self._blocks(line):
                if block.get("type") == "tool_use":
                    self._tool(block)
        elif kind == "user":
            for block in self._blocks(line):
                if block.get("type") == "tool_result":
                    self._tool_result(block)
        elif kind == "result":
            self.session, self.result = line.get("session_id") or self.session, line

    @staticmethod
    def _blocks(line: dict) -> list:
        content = (line.get("message") or {}).get("content")
        return [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []

    def _system(self, line: dict) -> None:
        if line.get("subtype") == "init":
            self.session = line.get("session_id")
            servers = {s.get("name"): s.get("status") for s in line.get("mcp_servers") or []}
            self.emit("session", model=line.get("model"), servers=servers)
        elif line.get("subtype") == "hook_response" and line.get("hook_event") == "PreToolUse":
            self._hooks_seen = True

    def _delta(self, event: dict) -> None:
        if event.get("type") == "message_start":
            self._message = (event.get("message") or {}).get("id", "")
        elif event.get("type") == "content_block_delta":
            delta, block = event.get("delta") or {}, f"{self._message}:{event.get('index')}"
            if delta.get("type") == "text_delta" and delta.get("text"):
                self.emit("text", id=block, text=delta["text"])
            elif delta.get("type") == "thinking_delta" and delta.get("thinking"):
                self.emit("thinking", id=block, text=delta["thinking"])

    def _tool(self, block: dict) -> None:
        name, args = block.get("name", ""), block.get("input") or {}
        if name == "ToolSearch":  # only loads the descriptions of other tools
            self._quiet.add(block["id"])
            return
        self.emit("tool", id=block["id"], name=name, label=label(name, args), detail=detail(args))

    def _tool_result(self, block: dict) -> None:
        content, call = block.get("content"), block.get("tool_use_id")
        if isinstance(content, list):
            content = "\n".join(b.get("text", f"[{b.get('type')}]") for b in content if isinstance(b, dict))
        text, failed = str(content or ""), bool(block.get("is_error"))
        blocked = refusal(text) if failed and "hook" in text.split("\n", 1)[0].lower() else None
        if call not in self._quiet:
            if blocked:
                self.emit("gate", id=call, gate=blocked[0], reason=blocked[1])
            denied = failed and not blocked and re.match(r"(?:Claude requested permissions|Permission to use)", text)
            status = "blocked" if blocked else "denied" if denied else "error" if failed else "ok"
            self.emit("tool_result", id=call, status=status, output="" if blocked else clip(text, SHOWN))
        if not failed and not self._hooks_seen:
            raise Refused("A tool ran without an answer from the PreToolUse hooks, so the run was stopped. Check .claude/settings.json.")


class ClaudeCode:
    id, label = "claude", "Claude Code CLI"

    def __init__(self, command: str = "claude"):
        self.command = command
        self._signed_in = Recent(self._ask_account, 30)

    def _ask_account(self) -> bool:
        try:
            said = subprocess.run([self.command, "auth", "status"], stdin=subprocess.DEVNULL, capture_output=True, timeout=10, env=environment(), check=False)
            return json.loads(said.stdout).get("loggedIn") is not False
        except (OSError, ValueError, AttributeError, subprocess.TimeoutExpired):
            return True  # an older version cannot say; the run itself will

    def status(self) -> tuple:
        if not shutil.which(self.command):
            return False, "Optional. The claude command is not on PATH."
        if not self._signed_in():
            return False, "Optional. Not signed in: run claude in a terminal and sign in."
        return True, "Optional. Uses your Claude plan, with this repository’s hooks and MCP servers."

    def models(self) -> list:
        return [{"id": "", "label": "Default model"}, *({"id": m, "label": m.title()} for m in ("opus", "sonnet", "haiku"))]

    def arguments(self, turn: Turn) -> list:
        tools = ["Bash", "Read", "Glob", "Grep", "Skill", "ToolSearch"] + (["Edit", "Write"] if turn.edits else [])
        allowed = [f"Bash({PYTHON} {script}{rest})" for script in SCRIPTS for rest in ("", " *")]
        allowed += [f"Bash({command})" for command in MAKE] + [t for t in tools if t != "Bash"]
        allowed += [f"mcp__{server}" for server in MCP_SERVERS]
        return [
            self.command, "-p", "--output-format", "stream-json", "--verbose", "--include-partial-messages",
            "--include-hook-events", "--no-chrome",
            # Whatever is not approved is refused, since nobody is there to be asked.
            "--permission-mode", "dontAsk", "--tools", ",".join(tools), "--allowedTools", ",".join(allowed),
            "--disallowedTools", "Read(./.env),Read(./.siliconmoon/**)",
            "--mcp-config", str(ROOT / ".mcp.json"), "--strict-mcp-config",
            "--settings", json.dumps({"showThinkingSummaries": True}), "--append-system-prompt", guide(turn.edits),
            *(["--model", turn.model] if turn.model else []), *(["--resume", turn.session] if turn.session else []),
        ]  # fmt: skip

    async def run(self, turn: Turn, emit: Emit) -> dict:
        process = await asyncio.create_subprocess_exec(
            *self.arguments(turn), cwd=ROOT, start_new_session=True, limit=64 * 1024 * 1024,
            env={"BASH_DEFAULT_TIMEOUT_MS": str(COMMAND_SECONDS * 1000), "BASH_MAX_TIMEOUT_MS": str(COMMAND_SECONDS * 1000), **environment()},
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )  # fmt: skip
        events, complaints = ClaudeEvents(emit), asyncio.create_task(process.stderr.read())
        try:
            process.stdin.write(turn.asked.encode())  # not an argument: it may begin with a dash
            try:
                await process.stdin.drain()
                process.stdin.close()
            except ConnectionError:
                pass  # it gave up already; its exit status and stderr say why
            async for message in json_lines(process.stdout):
                events.feed(message)
            status = await process.wait()
        finally:
            turn.session = events.session or turn.session
            await end(process)
        result = events.result
        if result is None:
            said = (await complaints).decode(errors="replace").strip()
            raise Refused(f"claude ended without a result (exit status {status}). {clip(said, 2000)}".strip())
        if result.get("is_error"):
            why = result.get("result") or "; ".join(map(str, result.get("errors") or [])) or result.get("subtype")
            raise Refused(f"claude reported an error: {why}")
        return {"cost": result.get("total_cost_usd"), "turns": result.get("num_turns")}


# ------------------------------------------------------------------------- tools of the others


async def ask_gates(name: str, args: dict) -> Optional[tuple]:
    """(gate, reason) if a PreToolUse hook of .claude/settings.json refuses this call. No answer is a refusal."""
    try:
        groups = json.loads(SETTINGS.read_text(encoding="utf-8"))["hooks"]["PreToolUse"]
        hooks = [h for g in groups if g["matcher"] == "*" or re.fullmatch(g["matcher"], name) for h in g["hooks"]]
        commands = [([h["command"], *h.get("args", [])], h.get("timeout", 30)) for h in hooks]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return "hooks", f"the hooks in {SETTINGS.name} cannot be read ({type(exc).__name__}); failing closed"
    if not commands:
        return "hooks", f"{SETTINGS.name} has no hook for {name}; failing closed"
    call = {"hook_event_name": "PreToolUse", "tool_name": name, "tool_input": args, "cwd": str(ROOT)}

    async def ask(command: list, seconds: float) -> Optional[tuple]:
        argv = [part.replace("${CLAUDE_PROJECT_DIR}", str(ROOT)) for part in command]
        gate = Path(argv[-1]).stem
        process = await asyncio.create_subprocess_exec(
            *argv, cwd=ROOT, env=environment(), start_new_session=True,
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )  # fmt: skip
        try:
            _, said = await asyncio.wait_for(process.communicate(json.dumps(call).encode()), seconds)
        except asyncio.TimeoutError:
            return gate, "no answer in time; failing closed"
        finally:
            if process.returncode is None:
                await end(process, 1)
        if process.returncode == 0:
            return None
        text = said.decode(errors="replace").strip()
        return refusal(text) or (gate, text or f"exit status {process.returncode}; failing closed")

    answers = await asyncio.gather(*(ask(*c) for c in commands))
    return next((a for a in answers if a), None)


class Denied(Exception):
    """Not among the approved actions."""


class Toolbox:
    """The only tools of a model that does not bring a harness of its own."""

    SPECS = {
        "run_engine": (
            "Run one approved command from the repository root and return its output. No shell: no pipes, "
            "redirections, variables or wildcards.",
            {"command": "for example: .venv/bin/python3 benchmarks/bench.py rca cpu_riscv_div_race"},
        ),
        "read_file": ("Read a text file of the repository.", {"path": "relative to the repository root"}),
        "list_files": ("List files of the repository.", {"pattern": "for example: benchmarks/*/rtl/*.sv"}),
    }
    # What the gates know these actions as.
    KNOWN_AS = {"run_engine": ("Bash", "command"), "read_file": ("Read", "file_path"), "list_files": ("Glob", "pattern")}

    def __init__(self, emit: Emit, given: int = GIVEN):
        self.emit, self.given = emit, given
        self.status = ""  # of the last call

    def schemas(self) -> list:
        return [
            {
                "type": "function",
                "function": {
                    "name": name, "description": text,
                    "parameters": {
                        "type": "object", "required": list(fields),
                        "properties": {f: {"type": "string", "description": d} for f, d in fields.items()},
                    },
                },
            }
            for name, (text, fields) in self.SPECS.items()
        ]  # fmt: skip

    async def call(self, name: str, args: Any, call_id: Optional[str] = None, right: tuple = (0,)) -> str:
        """Carries out one call, reports it, and returns what the model gets to see.

        right: the exit statuses that count as success.
        """
        call_id = call_id or uuid.uuid4().hex
        args = args if isinstance(args, dict) else {}
        self.emit("tool", id=call_id, name=name, label=label(name, args), detail=detail(args))
        self.status, output = "ok", ""
        try:
            if name not in self.SPECS:
                raise Denied(f"There is no tool named {name}. Available: {', '.join(self.SPECS)}.")
            (field,) = self.SPECS[name][1]
            value = args.get(field)
            if not isinstance(value, str) or not value.strip():
                raise Denied(f"{name} needs {field}, a string.")
            known_as, key = self.KNOWN_AS[name]
            blocked = await ask_gates(known_as, {key: str(ROOT / value) if name == "read_file" else value})
            if blocked:
                self.status = "blocked"
                self.emit("gate", id=call_id, gate=blocked[0], reason=blocked[1])
                self.emit("tool_result", id=call_id, status="blocked", output="")
                return f"[{blocked[0]}] BLOCKED: {blocked[1]}\nThis is final. Do not look for another route to the same action."
            code, output = await getattr(self, f"_{name}")(call_id, value)
            self.status = "ok" if code in right else "error"
            if code:
                output += f"\n[exit status {code}]"
        except Denied as exc:
            self.status, output = "denied", str(exc)
        except (OSError, ValueError) as exc:
            self.status, output = "error", f"{type(exc).__name__}: {exc}"
        self.emit("tool_result", id=call_id, status=self.status, output=clip(output, SHOWN))
        return clip(output, self.given) or "(no output)"

    async def _run_engine(self, call_id: str, command: str) -> tuple:
        argv = shlex.split(command)
        approved = argv[:1] == [PYTHON] and argv[1:2] and argv[1] in SCRIPTS
        if not approved and " ".join(argv) not in MAKE:
            raise Denied(f"Not approved. Approved are {', '.join(MAKE)}, and `{PYTHON}` with one of: {', '.join(SCRIPTS)}.")
        program = str(ROOT / argv[0]) if "/" in argv[0] else argv[0]
        process = await asyncio.create_subprocess_exec(
            program, *argv[1:], cwd=ROOT, env={"PYTHONUNBUFFERED": "1", **environment()}, start_new_session=True,
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )  # fmt: skip
        output = ""

        async def read() -> int:
            nonlocal output
            while piece := (await process.stdout.read(65536)).decode(errors="replace"):
                if len(output) < SHOWN:
                    self.emit("tool_output", id=call_id, text=piece[: SHOWN - len(output)])
                output += piece
            return await process.wait()

        try:
            return await asyncio.wait_for(read(), COMMAND_SECONDS), output
        except asyncio.TimeoutError:
            return 124, f"{output}\nstopped after {COMMAND_SECONDS} s"
        finally:
            await end(process, 2)

    async def _read_file(self, _: str, name: str) -> tuple:
        path = (ROOT / name).resolve()
        inside = path.relative_to(ROOT).parts if path.is_relative_to(ROOT) else ("..",)
        # .siliconmoon holds the key that seals receipts, and .env may hold others.
        if any(part.startswith(".") and part != ".agents" for part in inside):
            raise Denied(f"{name} is outside the repository or private to it.")
        return 0, path.read_text(encoding="utf-8")

    async def _list_files(self, _: str, pattern: str) -> tuple:
        run = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-co", "--exclude-standard"], capture_output=True, text=True, check=False)
        names = [n for n in run.stdout.splitlines() if fnmatch.fnmatch(n, pattern) or n.startswith(pattern.rstrip("/") + "/")]
        more = f"\n[... {len(names) - 200} more ...]" if len(names) > 200 else ""
        return run.returncode, "\n".join(names[:200]) + more


def instructions() -> str:
    """The system prompt of a backend that does not read the rules of this repository by itself."""
    rules = [re.sub(r"\A---\n.*?\n---\n", "", p.read_text(encoding="utf-8"), flags=re.S).strip() for p in sorted((ROOT / ".agents/rules").glob("*.md"))]
    return "\n\n".join([guide(), *rules])


# ------------------------------------------------------------------------- chat completions


class Busy(Refused):
    """The server has no capacity left for now."""

    def __init__(self, message: str, seconds: Optional[float]):
        super().__init__(message)
        self.seconds = seconds


def spoken_calls(text: str) -> list:
    """Small models often write a tool call as text instead of making it. [] unless that is all the text has."""
    rest, calls = re.sub(r"</?tool_call>|```(?:json)?", " ", text).strip(), []
    while rest:
        try:
            found, used = json.JSONDecoder().raw_decode(rest)
            args = found.get("arguments", found.get("parameters"))
        except (ValueError, AttributeError):
            return []
        if found.get("name") not in Toolbox.SPECS or not isinstance(args, dict):
            return []
        calls.append({"id": "", "name": found["name"], "arguments": json.dumps(args)})
        rest = rest[used:].strip()
    return calls


def may_be_spoken(text: str) -> bool:
    """Whether a text that begins like this could still turn out to be a call."""
    start = text.lstrip()
    return any(start.startswith(mark[: len(start)]) for mark in ("{", "```json", "```\n{", "<tool_call>"))


class ChatCompletions:
    """The agent loop over the OpenAI-compatible API, with the Toolbox. Only the standard library."""

    WAITS: tuple = ()  # seconds to wait before each further attempt if the server is busy
    EXTRA: dict = {}  # further fields of a request
    given = GIVEN

    def __init__(self, settings: Optional[ide_store.Settings] = None):
        self.settings = settings or ide_store.Settings()

    url = key = ""

    @property
    def on_this_machine(self) -> bool:
        return urllib.parse.urlsplit(self.url).hostname in ("localhost", "127.0.0.1", "::1")

    def _open(self, path: str, body: Optional[dict], seconds: float):
        headers = {"Content-Type": "application/json", "User-Agent": "siliconmoon"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        request = urllib.request.Request(self.url + path, json.dumps(body).encode() if body else None, headers)
        # A proxy of the system must not get what is meant for this machine.
        opener = urllib.request.build_opener(*([urllib.request.ProxyHandler({})] if self.on_this_machine else []))
        return opener.open(request, timeout=seconds)

    async def _lines(self, path: str, body: Optional[dict] = None):
        """The answer line by line. It is read in a thread that nobody waits for, so that a run can be stopped at once."""
        loop, queue, stopped = asyncio.get_running_loop(), asyncio.Queue(), threading.Event()

        def put(item: Any) -> None:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, item)
            except RuntimeError:
                stopped.set()  # the loop is closed

        def read() -> None:
            try:
                with self._open(path, body, 600) as answer:
                    for line in answer:
                        put(line)
                        if stopped.is_set():
                            return
                put(None)
            except urllib.error.HTTPError as exc:
                said = exc.read().decode(errors="replace")
                message = f"{self.url} answered {exc.code}: {clip(said, 1000)}"
                delay = re.search(r'"retryDelay":\s*"([\d.]+)s"', said) or re.fullmatch(r"\s*(\d+)\s*", exc.headers.get("Retry-After") or "")
                put(Busy(message, float(delay[1]) if delay else None) if exc.code in (429, 503) else Refused(message))
            except (OSError, ValueError) as exc:
                put(Refused(f"{self.url} cannot be used: {getattr(exc, 'reason', exc)}"))

        threading.Thread(target=read, daemon=True).start()
        try:
            while (item := await queue.get()) is not None:
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            stopped.set()

    async def _answer(self, model: str, messages: list, box: Toolbox, emit: Emit) -> dict:
        for wait in (*self.WAITS, None):
            try:
                return await self._once(model, messages, box, emit)
            except Busy as busy:
                if wait is None:
                    raise
                pause = min(busy.seconds + 1 if busy.seconds else wait, 60)
                emit("notice", text=f"The rate limit is reached. Trying again in {pause:.0f} s.")
                await asyncio.sleep(pause)
        raise AssertionError("unreachable")

    async def _once(self, model: str, messages: list, box: Toolbox, emit: Emit) -> dict:
        """One model call, streamed. Returns the assistant message."""
        body = {"model": model, "messages": messages, "tools": box.schemas(), "stream": True, **self.EXTRA}
        block, text, calls, reasoned, held = uuid.uuid4().hex, "", {}, False, True

        def think(thought: str) -> None:
            nonlocal reasoned
            reasoned = True
            emit("thinking", id=f"{block}:r", text=thought)

        async for line in self._lines("/chat/completions", body):
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            try:
                piece = json.loads(line[5:])
            except ValueError:
                raise Refused(f"{self.url} sent a line that is not JSON.") from None
            if piece.get("error"):
                raise Refused(f"{self.url} reported an error: {piece['error']}")
            for choice in piece.get("choices") or []:
                delta = choice.get("delta") or {}
                content = delta.get("content") or ""
                if ((delta.get("extra_content") or {}).get("google") or {}).get("thought"):  # how Gemini marks a thought
                    delta, content = {**delta, "reasoning": re.sub(r"</?thought>", "", content)}, ""
                if thought := delta.get("reasoning_content") or delta.get("reasoning"):
                    think(thought)
                if content:
                    text += content
                    if not held:
                        emit("text", id=f"{block}:t", text=content)
                    elif not may_be_spoken(text):
                        held = False
                        emit("text", id=f"{block}:t", text=text)
                for part in delta.get("tool_calls") or []:
                    call = calls.setdefault(part.get("index", len(calls)), {"id": "", "name": "", "arguments": ""})
                    function = part.get("function") or {}
                    call["id"] = part.get("id") or call["id"]
                    call["name"] = function.get("name") or call["name"]
                    call["arguments"] += function.get("arguments") or ""
                    if part.get("extra_content"):  # Gemini's signature of a thought. It wants it back
                        call["extra_content"] = part["extra_content"]
        if held and text:
            spoken = [] if calls else spoken_calls(text)
            if spoken:
                calls, text = dict(enumerate(spoken)), ""
            elif text.strip():
                emit("text", id=f"{block}:t", text=text)
        if not (text.strip() or calls):
            raise Refused(f"{model} {'only reasoned and gave no answer' if reasoned else 'gave an empty answer'}.")
        message: dict = {"role": "assistant", "content": text or None}
        if calls:
            message["tool_calls"] = [
                {
                    "id": c["id"] or uuid.uuid4().hex, "type": "function", "function": {"name": c["name"], "arguments": c["arguments"] or "{}"},
                    **({"extra_content": c["extra_content"]} if "extra_content" in c else {}),
                }
                for _, c in sorted(calls.items())
            ]  # fmt: skip
        return message

    def _model(self) -> str:
        raise NotImplementedError

    async def run(self, turn: Turn, emit: Emit) -> dict:
        model, box = turn.model or self._model(), Toolbox(emit, self.given)
        emit("session", model=model, servers={})
        before = turn.session if isinstance(turn.session, list) else [{"role": "system", "content": instructions()}]
        messages = [*before, {"role": "user", "content": turn.asked}]
        for rounds in range(1, MAX_ROUNDS + 1):
            answer = await self._answer(model, messages, box, emit)
            messages.append(answer)
            for call in answer.get("tool_calls", ()):
                try:
                    args = json.loads(call["function"]["arguments"])
                except ValueError:
                    args = {}
                output = await box.call(call["function"]["name"], args, uuid.uuid4().hex)  # servers reuse their ids
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": output})
            turn.session = list(messages)  # only complete rounds, so a stopped run leaves a valid conversation
            if not answer.get("tool_calls"):
                return {"turns": rounds}
        raise Refused(f"Stopped after {MAX_ROUNDS} model calls without a final answer.")


class LocalOpenAI(ChatCompletions):
    id, label = "local", "Ollama (local, offline)"
    given = 6000  # small models have a small context
    PULL = "ollama pull qwen2.5-coder:7b"

    def __init__(self, settings: Optional[ide_store.Settings] = None):
        super().__init__(settings)
        self._probes: dict = {}

    @property
    def url(self) -> str:
        return (self.settings.get("OPENAI_BASE_URL") or ide_store.OLLAMA).rstrip("/")

    @property
    def key(self) -> str:
        return self.settings.get("OPENAI_API_KEY")

    def _ask_models(self) -> Optional[list]:
        try:
            with self._open("/models", None, 2) as answer:
                return [m["id"] for m in json.loads(answer.read())["data"] or []]
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _installed(self) -> Optional[list]:
        """The models of the server, or None if it does not answer."""
        return self._probes.setdefault((self.url, self.key), Recent(self._ask_models, 5))()

    def status(self) -> tuple:
        address = urllib.parse.urlsplit(self.url)
        if address.scheme not in ("http", "https") or not address.hostname:
            return False, "OPENAI_BASE_URL is not an address such as http://127.0.0.1:11434/v1."
        if not self.on_this_machine:
            return True, f"Not on this machine: prompts and file contents go to {address.netloc}."
        found = self._installed()
        if found is None:
            advice = f" Install Ollama, start it, and run: {self.PULL}" if self.url == ide_store.OLLAMA else ""
            return False, f"Free, offline. Nothing answers at {address.netloc}.{advice}"
        if not found and not self.settings.get("OPENAI_MODEL"):
            return False, f"Free, offline. No model is installed yet. Run: {self.PULL}"
        return True, f"Free. Runs on this machine, at {address.netloc}. Nothing leaves it."

    def models(self) -> list:
        chosen, found = self.settings.get("OPENAI_MODEL"), (self._installed() if self.on_this_machine else None) or []
        return [{"id": m, "label": m} for m in dict.fromkeys(([chosen] if chosen else []) + found)]

    def _model(self) -> str:
        known = self.settings.get("OPENAI_MODEL") or next(iter(self._installed() or []), None)
        if not known:
            raise Refused(f"{self.url} lists no models. Name one in Settings.")
        return known


class Gemini(ChatCompletions):
    id, label = "gemini", "Gemini API key"
    MODEL = "gemini-helium"  # has a free tier
    WAITS = (5, 20, 40)  # the free tier allows only so many requests a minute
    EXTRA = {"extra_body": {"google": {"thinking_config": {"include_thoughts": True}}}}
    url = "https://generativelanguage.googleapis.com/v1beta/openai"

    def __init__(self, settings: Optional[ide_store.Settings] = None):
        super().__init__(settings)
        self.sdk = AntigravitySDK(self.settings)

    @property
    def key(self) -> str:
        return self.settings.get("GEMINI_API_KEY") or self.settings.get("GOOGLE_API_KEY")

    def status(self) -> tuple:
        if not self.key:
            return False, "Free with a key from aistudio.google.com. Add it in Settings."
        way = " Runs through the Antigravity SDK." if self.sdk.installed() else ""
        return True, f"Prompts and what it reads go to Google, which may use them to improve its products if the key is on the free tier.{way}"

    def models(self) -> list:
        return [{"id": self.MODEL, "label": "Gemini Helium"}, {"id": "gemini-4-neon", "label": "Gemini Neon (paid)"}]

    def _model(self) -> str:
        return self.MODEL

    async def run(self, turn: Turn, emit: Emit) -> dict:
        return await (self.sdk.run(turn, emit) if self.sdk.installed() else super().run(turn, emit))


# ---------------------------------------------------------------------------- Antigravity SDK


class AntigravitySDK:
    """The google-antigravity package, if it is installed. Its agent gets no tools but the Toolbox."""

    id, label = "sdk", "Antigravity SDK"

    def __init__(self, settings: Optional[ide_store.Settings] = None):
        self.settings = settings or ide_store.Settings()
        self.folder = exports.WORK / "ide_sessions" / "antigravity_sdk"

    @staticmethod
    def installed() -> bool:
        try:
            return importlib.util.find_spec("google.antigravity") is not None
        except ImportError:
            return False

    def config(self, turn: Turn, **common: Any) -> Any:
        from google.antigravity import LocalAgentConfig

        return LocalAgentConfig(model=turn.model, api_key=self.settings.get("GEMINI_API_KEY") or self.settings.get("GOOGLE_API_KEY"), **common)

    async def run(self, turn: Turn, emit: Emit) -> dict:
        from google.antigravity import Agent, CapabilitiesConfig, types
        from google.antigravity.hooks import hooks, policy

        box = Toolbox(emit)

        async def run_engine(command: str) -> str:
            return await box.call("run_engine", {"command": command})

        async def read_file(path: str) -> str:
            return await box.call("read_file", {"path": path})

        async def list_files(pattern: str) -> str:
            return await box.call("list_files", {"pattern": pattern})

        tools = [run_engine, read_file, list_files]
        for tool in tools:
            text, fields = Toolbox.SPECS[tool.__name__]
            tool.__doc__ = text + "\n\nArgs:\n" + "\n".join(f"  {name}: {what}" for name, what in fields.items())

        @hooks.pre_tool_call_decide
        async def only_these(call: types.ToolCall) -> types.HookResult:
            # The SDK's own tools would act without our gates. Ours ask them before they do anything.
            known = str(call.name) in (*Toolbox.SPECS, types.BuiltinTools.FINISH.value) and not call.server_name
            return types.HookResult(allow=known, message="" if known else f"{call.name} is not available here.")

        self.folder.mkdir(parents=True, exist_ok=True)
        before = turn.session if isinstance(turn.session, str) else None
        conversation = before or str(uuid.uuid4())
        mode = types.SessionContinuationMode
        config = self.config(
            turn, system_instructions=instructions(), tools=tools, hooks=[only_these], policies=[policy.allow_all()],
            capabilities=CapabilitiesConfig(enabled_tools=[], enable_subagents=False), workspaces=[str(ROOT)],
            conversation_id=conversation, save_dir=str(self.folder),
            session_continuation_mode=mode.RESUME if before else mode.CREATE_ONLY,
        )  # fmt: skip
        emit("session", model=str(config.model or "the SDK’s default"), servers={})
        async with Agent(config) as agent:
            turn.session = conversation
            response = await agent.chat(turn.asked)
            async for chunk in response.chunks:
                if isinstance(chunk, types.Thought) and chunk.text:
                    emit("thinking", id=f"{conversation}:{chunk.step_index}:r", text=chunk.text)
                elif isinstance(chunk, types.Text) and chunk.text:
                    emit("text", id=f"{conversation}:{chunk.step_index}:t", text=chunk.text)
        return {}


# ----------------------------------------------------------------------------------- no model


class EngineRunner:
    id, label = "engine", "Engine runner (no model)"

    def status(self) -> tuple:
        return True, "Free, offline. Runs the engines for a skill such as /waveform-rca. It has no model, so it cannot chat."

    def models(self) -> list:
        return []

    @staticmethod
    def plan(turn: Turn) -> Optional[ide_store.Job]:
        if turn.job:
            return ide_store.JOBS[turn.job]
        return turn.focus.job()

    async def run(self, turn: Turn, emit: Emit) -> dict:
        job = self.plan(turn)
        if job is None:
            skills = "\n".join(f"- `/{s['name']}` {s['short']}" for s in ide_store.skills())
            emit("text", id="help", text=(
                "No model is selected, so I can only run the engines. Select a target or an engine mode below, or name a skill, for example "
                f"`/waveform-rca @cpu_riscv_div_race`:\n\n{skills}\n\nTo ask questions in your own words, choose another backend."
            ))  # fmt: skip
            return {}
        focus, plan = turn.focus, [f"{n}. `{command}`" for n, (command, _) in enumerate(job.steps, 1)]
        if focus.variant and job.tab in ("wave", "ppa"):
            plan.append("\nThis engine compares the shipped and the golden RTL, so it runs both whichever variant is selected.")
        if job.tab == "accel" and focus.benches:
            plan.append("\nThe campaign always covers both kernels, because it exports them together.")
        emit("text", id="plan", text="\n".join(plan))
        box, outputs = Toolbox(emit), []
        for command, right in job.steps:
            outputs.append(await box.call("run_engine", {"command": command}, right=right))
            if box.status != "ok":
                raise Refused(f"`{command}` {'was blocked by a gate' if box.status == 'blocked' else 'failed'}, so the job ended here.")
        emit("text", id="found", text=self._findings(job, outputs, focus))
        return {}

    @staticmethod
    def _findings(job: ide_store.Job, outputs: list, focus: ide_store.Focus) -> str:
        if " rca" in job.steps[-1][0]:  # it prints what it finds, and exports nothing
            told = re.findall(r"^(?:(\w+)$|(cycle \d+ .*|root cause: .*)$)", outputs[-1], re.M)
            lines = [f"**{name}**\n" if name else f"- {what}" for name, what in told]
            judged = re.findall(r"^(\w+)/(\w+) +(\w+) +([A-Z]+) +(.+?) \[", "\n".join(outputs[:-1]), re.M)
            judged = [j for j in judged if focus.variant in (None, j[1])]
            if judged:
                lines += [f"\n**SVA firewall, {focus.variant or 'both variants'}**\n", *(f"- {v} {sva}: {verdict}, {why}" for _, v, sva, verdict, why in judged)]
                lines.append(f"\nThis issued no receipts. The automation {ide_store.JOBS['sva-audit'].title} does.")
        else:
            engine = ide_store.TAB_ENGINES[job.tab]
            (line,) = exports.headline({"engines": {engine: exports.collect()["engines"][engine]}})
            title, _, found = line.partition(": ")
            others = {*ide_store.VARIANTS} - {focus.variant} if job.tab == "formal" and focus.variant else set()
            if job.tab == "accel" and focus.benches:
                others = {*ide_store.MODES["accel"][1]} - {*focus.benches}
            lines = [f"**{title}**\n", *(f"- {part}" for part in found.split("; ") if part.split(" ")[0] not in others)]
        return "\n".join([*lines, "\nThe engines computed this; no language model was involved."])


# -------------------------------------------------------------------------------------- runs


def results() -> dict:
    """What the dashboard draws, as engine -> state of its files. A renewed file has a new state."""

    def state(paths) -> frozenset:
        found = set()
        for path in paths:
            try:
                stat = path.stat()
            except OSError:
                continue
            found.add((str(path), stat.st_mtime_ns, stat.st_size))
        return frozenset(found)

    seen = {engine: state([exports.WORK / engine / name]) for engine, name in exports.FILES.items()}
    seen[exports.FORMAL] = state((exports.WORK / exports.FORMAL).glob("*/*/proof_graph.json"))
    seen["receipts"] = state(exports.validator.RECEIPTS.glob("*.json"))
    return seen


class Run:
    """One prompt. Its events are kept, so that a page that connects late or again misses none."""

    def __init__(self, backend: Any, turn: Turn, session: Optional[ide_store.Session] = None, keep: Callable[[Run], None] = lambda run: None):
        self.id, self.backend, self.turn, self.session = secrets.token_urlsafe(16), backend, turn, session
        self.events: list = []
        self.over = False
        self._keep, self._kept = keep, time.monotonic()
        self._began, self._changed, self._seen = time.monotonic(), threading.Condition(), results()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._task: Optional[asyncio.Task] = None
        self._stop = False
        self._thread = threading.Thread(target=lambda: asyncio.run(self._main()), daemon=True)

    def start(self) -> None:
        self._thread.start()

    def emit(self, type: str, **data: Any) -> None:  # noqa: A002 - the name of the field
        with self._changed:
            self.events.append({"type": type, "t": round(time.monotonic() - self._began, 2), **data})
            self._changed.notify_all()
        if type == "tool_result":
            self._look_for_results()
            if time.monotonic() - self._kept > SAVE_SECONDS:
                self._keep(self)
                self._kept = time.monotonic()

    def _look_for_results(self) -> None:
        now = results()
        renewed = [engine for engine in now if now[engine] != self._seen[engine]]
        self._seen = now
        if renewed:
            self.emit("artifacts", engines=renewed, cards=ide_store.cards(renewed, self.turn.focus.benches, self.turn.focus.variant))

    def _point_to_results(self) -> None:
        """Nothing was renewed, but the prompt was about results that are there."""
        focus = self.turn.focus
        tabs = [ide_store.JOBS[self.turn.job].tab] if self.turn.job else focus.tabs
        found = ide_store.cards([ide_store.TAB_ENGINES[t] for t in tabs], focus.benches, focus.variant)
        if found:
            self.emit("artifacts", engines=[], cards=found)

    async def _main(self) -> None:
        with self._changed:
            self._loop, self._task = asyncio.get_running_loop(), asyncio.current_task()
            stopped = self._stop
        status, summary = "ok", {}
        self.emit("start", prompt=self.turn.prompt, backend=self.backend.id, label=self.backend.label, edits=self.turn.edits,
                  scope=self.turn.focus.selected())  # fmt: skip
        try:
            if stopped:
                raise asyncio.CancelledError
            summary = await self.backend.run(self.turn, self.emit)
        except asyncio.CancelledError:
            status = "stopped"
        except Refused as exc:
            status = "error"
            self.emit("error", message=str(exc))
        except Exception as exc:  # noqa: BLE001 - whatever goes wrong in a backend, the page has to hear of it
            status = "error"
            self.emit("error", message=f"{type(exc).__name__}: {exc}")
        self._look_for_results()  # what a command in the background wrote
        if status == "ok" and not any(e["type"] == "artifacts" for e in self.events):
            self._point_to_results()
        with self._changed:
            self.over = True
            self.emit("done", status=status, seconds=round(time.monotonic() - self._began, 1), **{"cost": None, "turns": None, **summary})
        self._keep(self)

    def stop(self) -> None:
        with self._changed:
            self._stop = True
            if self._task and not self.over:
                self._loop.call_soon_threadsafe(self._task.cancel)

    def join(self, seconds: float) -> None:
        self._thread.join(seconds)

    def follow(self, after: int = 0, patience: float = 15) -> Iterator[Optional[tuple]]:
        """(number, event) from number `after` + 1 to the last, as they happen. None if nothing did for a while."""
        while True:
            with self._changed:
                if len(self.events) <= after and not self.over:
                    self._changed.wait(patience)
                fresh, over = self.events[after:], self.over
            if not fresh:
                if over:
                    return
                yield None
            for event in fresh:
                after += 1
                yield after, event


class Bridge:
    """Many conversations, one run at a time: the engines share work/ and need the whole machine."""

    EDITORS = ("agy", "claude")  # the backends that can change files

    def __init__(self, backends: Optional[list] = None, settings: Optional[ide_store.Settings] = None):
        self.settings = settings or ide_store.Settings()
        if backends is None:  # in the order in which they are preferred
            backends = [AntigravityCLI(), Gemini(self.settings), LocalOpenAI(self.settings), ClaudeCode(), EngineRunner()]
        self.backends = {b.id: b for b in backends}
        self.sessions, self.log = ide_store.Sessions(), ide_store.JobLog()
        # Another site can send requests to this machine, but it cannot read this, so it cannot start an agent.
        self.token = secrets.token_urlsafe(24)
        self.runs: list = []
        self._lock = threading.Lock()

    def default(self, available: Optional[dict] = None) -> str:
        available = available or {b.id: b.status()[0] for b in self.backends.values()}
        wanted = self.settings.get("SILICONMOON_BACKEND")
        return wanted if available.get(wanted) else next((b for b, ready in available.items() if ready), next(iter(self.backends)))

    def _running(self) -> Optional[Run]:
        return next((r for r in self.runs[-1:] if not r.over), None)

    def status(self) -> dict:
        backends = []
        for backend in self.backends.values():
            available, note = backend.status()
            models = backend.models() if available else []
            backends.append({"id": backend.id, "label": backend.label, "available": available, "note": note, "models": models, "edits": backend.id in self.EDITORS})
        run = self._running()
        return {
            "token": self.token, "backends": backends, "default": self.default({b["id"]: b["available"] for b in backends}), "starters": STARTERS, "selectors": ide_store.selectors(),
            "workspace": ide_store.workspace(), "sessions": self.sessions.list(),
            "running": {"run": run.id, "session": run.session.id, "job": run.turn.job} if run else None,
        }  # fmt: skip

    def automations(self) -> list:
        run, last = self._running(), self.log.all()
        return [{**job.describe(), "last": last.get(name), "running": bool(run and run.turn.job == name)} for name, job in ide_store.JOBS.items()]

    def conversation(self, session_id: Any) -> dict:
        """A conversation with the events of its runs, except those of one that is still going on: they are streamed."""
        session, recent = self.sessions.open(session_id), {r.id: r for r in self.runs}
        runs = []
        for held in session.runs:
            run = recent.get(held["id"])
            over = run is None or run.over
            events = held["events"] if run is None else ide_store.merged(list(run.events))
            runs.append({"id": held["id"], "over": over, "events": events if over else []})
        return {**session.summary(), "runs": runs}

    def start(
        self, prompt: Any = None, backend: Any = None, model: Any = None, edits: Any = False, session: Any = None, job: Any = None, scope: Any = None
    ) -> Run:  # fmt: skip
        """session: the conversation to go on with; without one a new one begins. job: instead of a prompt.
        scope: the selected target, engine mode and variant, see ide_store.Focus."""
        if job is not None:
            if scope is not None:
                raise Refused("An automation always runs in full.")
            if not isinstance(job, str) or job not in ide_store.JOBS or "engine" not in self.backends:
                raise Refused("Unknown job.")
            prompt, backend, model = ide_store.JOBS[job].title, "engine", None
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > MAX_PROMPT:
            raise Refused(f"A prompt has 1 to {MAX_PROMPT} characters.")
        backend = self.default() if backend is None else backend
        if not isinstance(backend, str) or backend not in self.backends:
            raise Refused("Unknown backend.")
        if model and not (isinstance(model, str) and re.fullmatch(r"[\w.:/@\[\]][\w.:/@\[\]-]{0,99}", model)):
            raise Refused("This is not the name of a model.")
        chosen, prompt = self.backends[backend], prompt.strip()
        focus = ide_store.Focus() if job else ide_store.Focus.of(prompt, scope, next((s["skill"] for s in STARTERS if s["prompt"] == prompt), None))
        available, note = chosen.status()
        if not available:
            raise Refused(note)
        with self._lock:
            if self._running():
                raise Refused("A run is in progress. Stop it first.")
            for last in self.runs[-1:]:
                last.join(10)  # it is over, but may still be saving
            held = self.sessions.open(session) if session is not None else self.sessions.new(prompt)
            state, known = held.memory.get(backend) or (None, 0)
            missed = held.recap(known)
            before = f"Earlier in this conversation, answered by another agent:\n\n{missed}\n\nNow:" if missed else ""
            context = "\n\n".join(filter(None, (before, focus.explained(), ide_store.explained(prompt))))
            run = Run(chosen, Turn(prompt, state, model or None, edits is True and backend in self.EDITORS, job, context, focus), held, self._keep)
            held.runs.append({"id": run.id, "events": run.events})
            held.backend = backend
            self.sessions.save(held)
            self.runs = [*self.runs[1 - KEPT_RUNS :], run]
            run.start()
        return run

    def delete(self, session_id: Any) -> None:
        with self._lock:  # no run can begin in it meanwhile
            run = self._running()
            if run and run.session.id == session_id:
                raise Refused("This conversation has a run in progress. Stop it first.")
            for last in self.runs[-1:]:
                if last.session.id == session_id:
                    last.join(10)  # it is over, but may still be saving, which would bring the file back
            self.sessions.delete(session_id)

    def _keep(self, run: Run) -> None:
        if run.turn.session is not None:
            run.session.memory[run.backend.id] = [run.turn.session, len(run.session.runs)]
        if run.over and run.turn.job:
            done = run.events[-1]
            self.log.record(run.turn.job, done["status"], done["seconds"], run.session.id)
        self.sessions.save(run.session)

    def run(self, run_id: str) -> Optional[Run]:
        return next((r for r in self.runs if r.id == run_id), None)

    def stop(self) -> None:
        for run in self.runs[-1:]:
            run.stop()

    def close(self) -> None:
        self.stop()
        for run in self.runs[-1:]:
            run.join(15)


def sse(run: Run, after: int = 0) -> Iterator[bytes]:
    """The run as Server-Sent Events. Comments in between keep the connection open."""
    for item in run.follow(after):
        yield b": waiting\n\n" if item is None else f"id: {item[0]}\ndata: {json.dumps(item[1])}\n\n".encode()
