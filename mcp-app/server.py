"""SiliconMoon MCP App: the evidence of all four engines as a dashboard and as a Walkthrough.

    .venv/bin/python3 mcp-app/server.py                       serve MCP on stdio
    .venv/bin/python3 mcp-app/server.py --preview [--port N]  the command center on http://127.0.0.1:8765
    .venv/bin/python3 mcp-app/server.py --walkthrough         write work/walkthrough/silicon_walkthrough.md
    .venv/bin/python3 mcp-app/server.py --register            write this checkout's paths into the MCP configs

The dashboard is dashboard.html, one file without external resources. In Antigravity it opens beside
the conversation or from the sidebar, and gets its data by calling get_dashboard_data. Hosts that
cannot show it get the same facts as text.

The command center is the same page as a workspace: conversations with an agent in the middle, and the
dashboard as a drawer beside them. agent_bridge.py runs the agents, ide_store.py keeps settings and
conversations, and ide_plugins.py asks the MCP servers and the gates for their status. Whoever can open
the page can start an agent. So it is served to this machine only, and whatever changes something takes a
token that other sites cannot read.

Antigravity neither expands variables in mcp_config.json nor says in which directory it starts a
server. The configurations therefore hold absolute paths, and --register must be run again in
every new checkout or worktree.
"""
import argparse
import json
import secrets
import signal
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, Literal, Optional
from urllib.parse import parse_qs, urlsplit

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import agent_bridge  # noqa: E402
import exports  # noqa: E402
import ide_plugins  # noqa: E402
import ide_store  # noqa: E402
import walkthrough  # noqa: E402

ROOT = exports.ROOT
HTML = Path(__file__).resolve().parent / "dashboard.html"
DASHBOARD_URI = "ui://siliconmoon/dashboard"
PORT = 8765
Tab = Literal["wave", "formal", "accel", "ppa"]


# ------------------------------------------------------------------------------------- MCP


def build():
    """The MCP server. Imported here, so that the preview works without the mcp package."""
    from mcp.server.apps import APP_MIME_TYPE, Apps
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.resources import FileResource
    from mcp.types import CallToolResult, TextContent, ToolAnnotations

    def reply(text: str, structured: dict) -> CallToolResult:
        return CallToolResult(content=[TextContent(type="text", text=text)], structured_content=structured)

    apps = Apps()
    entrypoints = [{"type": kind, "title": "SiliconMoon"} for kind in ("aux_pane", "global")]
    reads = ToolAnnotations(read_only_hint=True, open_world_hint=False)

    @apps.tool(
        resource_uri=DASHBOARD_URI, title="Silicon Control Dashboard", annotations=reads,
        meta={"com.google.antigravity/ui": {"entrypoints": entrypoints}},
    )  # fmt: skip
    def show_dashboard(tab: Tab = "wave", benchmark: Optional[str] = None, time: Optional[str] = None) -> CallToolResult:
        """Open the Silicon Control Dashboard, and summarize the current results of all four engines.

        tab: wave (root causes and SVA firewall), formal (CPU proof graph), accel (GPU/TPU speedups and rejected
            cheats) or ppa (PPA deltas, post-silicon suspects and receipts).
        benchmark: which one to show, e.g. cpu_riscv_div_race.
        time: where to put the waveform cursor, e.g. 2835ns.
        """
        lines = exports.headline(exports.collect())
        return reply("\n".join(lines), {"tab": tab, "benchmark": benchmark, "time": time, "summary": lines})

    @apps.tool(resource_uri=DASHBOARD_URI, visibility=["app"], title="Dashboard data", annotations=reads)
    def get_dashboard_data() -> CallToolResult:
        """Everything the dashboard draws. For the dashboard itself; agents should use show_dashboard."""
        data = exports.collect()
        return reply("\n".join(exports.headline(data)), data)

    apps.add_resource(
        FileResource(
            uri=DASHBOARD_URI, name="dashboard", title="Silicon Control Dashboard", mime_type=APP_MIME_TYPE,
            path=HTML, encoding="utf-8", meta={"ui": {"prefersBorder": False}},
        )  # fmt: skip
    )
    server = MCPServer(
        "siliconmoon", extensions=[apps],
        instructions=(
            "Shows what the four SiliconMoon engines have found. It never runs them: a missing or stale result comes "
            "with the command that renews it. Only results marked SEALED are signed off."
        ),
    )  # fmt: skip

    @server.tool(
        title="Generate Walkthrough",
        annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False),
    )
    def generate_walkthrough_artifact(save: bool = True) -> CallToolResult:
        """The Walkthrough as Markdown: root-cause lines, clickable #t=... waveform markers, firewall and proof
        verdicts, speedups with rejected cheats, PPA deltas, silicon suspects and receipt hashes.

        save: also write it to work/walkthrough/silicon_walkthrough.md.
        """
        result = walkthrough.render(exports.collect())
        path = str(walkthrough.save(result["markdown"])) if save else None
        return reply(result["markdown"], {**{k: result[k] for k in ("complete", "missing", "stale")}, "path": path})

    return server


# --------------------------------------------------------------------------------- preview

# What a host allows an app by default, plus requests to this server in place of the MCP bridge.
CSP = (
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; connect-src 'self'; "
    "frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
)
MAX_BODY = 100_000


class Preview(BaseHTTPRequestHandler):
    server: "PreviewServer"

    def _is_ours(self) -> bool:
        """Whether the page that asks is our own. Another site's name may resolve to this machine."""
        port = self.server.server_address[1]
        names = (f"127.0.0.1:{port}", f"localhost:{port}")
        origin = self.headers.get("Origin")
        if self.path.startswith("/api/") and self.headers.get("Sec-Fetch-Site", "none") not in ("same-origin", "none"):
            return False  # a request without an Origin, such as for an image
        return self.headers.get("Host") in names and (origin is None or origin in [f"http://{n}" for n in names])

    def _start(self, status: int, kind: str, length: Optional[int] = None) -> None:
        self.send_response(status)
        for name, value in (
            ("Content-Type", f"{kind}; charset=utf-8"), ("Content-Length", length and str(length)),
            ("Content-Security-Policy", CSP), ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff"),
        ):  # fmt: skip
            if value:
                self.send_header(name, value)
        self.end_headers()

    def _send(self, body: bytes, kind: str = "application/json", status: int = 200) -> None:
        self._start(status, kind, len(body))
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - named by the base class
        if not self._is_ours():
            return self.send_error(403, "wrong Host or Origin")
        address, bridge = urlsplit(self.path), self.server.bridge
        asked = {name: values[0] for name, values in parse_qs(address.query).items()}
        ask = {
            "/api/agent": bridge.status, "/api/agent/complete": ide_store.catalogue, "/api/agent/plugins": ide_plugins.status,
            "/api/agent/automations": bridge.automations, "/api/agent/settings": bridge.settings.describe,
            "/api/agent/conversation": lambda: bridge.conversation(asked.get("id")),
        }.get(address.path)  # fmt: skip
        if ask:
            self._answer(ask)
        elif address.path == "/":
            self._send(HTML.read_bytes(), "text/html")
        elif address.path == "/api/dashboard":
            self._send(json.dumps(exports.collect()).encode())
        elif address.path == "/api/walkthrough":
            self._send(walkthrough.render(exports.collect())["markdown"].encode(), "text/markdown")
        elif address.path == "/api/agent/events":
            self._stream(asked.get("run", ""))
        else:
            self.send_error(404)

    def _answer(self, ask: Callable[[], object]) -> None:
        try:
            body, status = ask(), 200
        except ide_store.Refused as exc:
            body, status = {"error": str(exc)}, 409
        self._send(json.dumps(body).encode(), status=status)

    def _stream(self, run_id: str) -> None:
        run = self.server.bridge.run(run_id)
        if run is None:
            return self.send_error(404, "no such run")
        after = self.headers.get("Last-Event-ID", "0")  # a browser sends it when it connects again
        self._start(200, "text/event-stream")
        try:
            for chunk in agent_bridge.sse(run, int(after) if after.isdecimal() else 0):
                self.wfile.write(chunk)
        except ConnectionError:
            pass  # the page was closed; the run goes on, and can be followed again

    def do_POST(self) -> None:  # noqa: N802 - named by the base class
        bridge, length = self.server.bridge, self.headers.get("Content-Length", "")
        if not length.isdecimal() or int(length) > MAX_BODY:
            return self.send_error(413)
        body = self.rfile.read(int(length))  # also if it is refused, or the answer may be lost with the connection
        token = self.headers.get("X-SiliconMoon-Token", "")
        if not self._is_ours() or not secrets.compare_digest(token.encode(), bridge.token.encode()):
            return self.send_error(403, "only the command center may do this")
        try:
            asked = json.loads(body)
        except ValueError:
            asked = None
        if not isinstance(asked, dict):
            return self._send(b'{"error": "not a JSON object"}', status=400)

        def run() -> dict:
            started = bridge.start(**{k: asked.get(k) for k in ("prompt", "backend", "model", "edits", "session", "job", "scope")})
            return {"run": started.id, "session": started.session.id}

        ask = {
            "/api/agent/run": run,
            "/api/agent/stop": lambda: {"stopping": bridge.stop() is None},
            "/api/agent/delete": lambda: {"deleted": bridge.delete(asked.get("session")) is None},
            "/api/agent/settings": lambda: bridge.settings.change(asked.get("values"), asked.get("remember")) or bridge.settings.describe(),
        }.get(self.path)
        return self._answer(ask) if ask else self.send_error(404)

    def log_message(self, *_) -> None:
        pass


class PreviewServer(ThreadingHTTPServer):
    def __init__(self, port: int, bridge: Optional[agent_bridge.Bridge] = None):
        super().__init__(("127.0.0.1", port), Preview)
        self.bridge = bridge or agent_bridge.Bridge()

    def server_close(self) -> None:
        super().server_close()
        if hasattr(self, "bridge"):  # not if the port was taken
            self.bridge.close()


def preview(port: int, bridge: Optional[agent_bridge.Bridge] = None) -> PreviewServer:
    return PreviewServer(port, bridge)


# --------------------------------------------------------------------------- configuration


def configs(root: Path) -> dict:
    """File -> the servers it must hold, for a checkout at `root`."""
    python = str(root / ".venv" / "bin" / "python3")
    args = {
        "wave-mcp": ["-m", "wave_mcp.server"],
        "postsilicon-mcp": [str(root / "engines" / "ppa_postsilicon" / "postsilicon_mcp.py")],
        "siliconmoon": [str(root / "mcp-app" / "server.py")],
    }
    return {
        ".agents/mcp_config.json": {n: {"command": python, "args": a, "cwd": str(root)} for n, a in args.items()},
        # Claude Code does expand variables, so another interpreter can be chosen there.
        ".mcp.json": {n: {"command": f"${{SILICONMOON_PYTHON:-{python}}}", "args": a} for n, a in args.items()},
    }


def register(root: Path = ROOT) -> list:
    """Write the configurations. Servers that are not ours stay as they are."""
    if not (root / ".venv" / "bin" / "python3").is_file():
        raise FileNotFoundError(f"{root}/.venv/bin/python3 is missing: create the virtual environment first")
    written = []
    for name, servers in configs(root).items():
        path = root / name
        config = json.loads(path.read_text()) if path.is_file() else {}
        config["mcpServers"] = {**config.get("mcpServers", {}), **servers}
        path.write_text(json.dumps(config, indent=2) + "\n")
        written.append(path)
    return written


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description="SiliconMoon MCP App")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preview", action="store_true", help="serve the dashboard and the agent to a browser on this machine")
    mode.add_argument("--walkthrough", action="store_true", help="write the Walkthrough and exit")
    mode.add_argument("--register", action="store_true", help="write this checkout's paths into the MCP configs and exit")
    parser.add_argument("--port", type=int, default=PORT, help="for --preview (default: %(default)s, 0 for any)")
    args = parser.parse_args(argv)
    if args.preview:
        try:
            server = preview(args.port)
        except OSError as exc:
            print(f"cannot serve on port {args.port}: {exc}", file=sys.stderr)
            return 2
        # Ending the server must end the agent it started, however it is ended.
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        print(f"SiliconMoon command center: http://127.0.0.1:{server.server_address[1]}/  (Ctrl-C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0
    if args.walkthrough:
        result = walkthrough.render(exports.collect())
        print(f"wrote {walkthrough.save(result['markdown'])}" + ("" if result["complete"] else f", INCOMPLETE: no {', '.join(result['missing'])}"))
        return 0 if result["complete"] else 1
    if args.register:
        try:
            print("\n".join(f"wrote {path}" for path in register()))
        except (OSError, ValueError) as exc:
            print(f"not registered: {exc}", file=sys.stderr)
            return 2
        return 0
    build().run(transport="stdio")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
