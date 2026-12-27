"""SiliconMoon MCP App: the evidence of all four engines as a dashboard and as a Walkthrough.

    .venv/bin/python3 mcp-app/server.py                       serve MCP on stdio
    .venv/bin/python3 mcp-app/server.py --preview [--port N]  the same dashboard on http://127.0.0.1:8765
    .venv/bin/python3 mcp-app/server.py --walkthrough         write work/walkthrough/silicon_walkthrough.md
    .venv/bin/python3 mcp-app/server.py --register            write this checkout's paths into the MCP configs

The dashboard is dashboard.html, one file without external resources. In Antigravity it opens beside
the conversation or from the sidebar, and gets its data by calling get_dashboard_data. Hosts that
cannot show it get the same facts as text.

Antigravity neither expands variables in mcp_config.json nor says in which directory it starts a
server. The configurations therefore hold absolute paths, and --register must be run again in
every new checkout or worktree.
"""
import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Literal, Optional

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import exports  # noqa: E402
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
CSP = "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; connect-src 'self'"


class Preview(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 - named by the base class
        port = self.server.server_address[1]
        if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return self.send_error(403, "wrong Host")  # another site's name that resolves to this machine
        route = self.path.split("?")[0]
        if route == "/":
            body, kind = HTML.read_bytes(), "text/html"
        elif route == "/api/dashboard":
            body, kind = json.dumps(exports.collect()).encode(), "application/json"
        elif route == "/api/walkthrough":
            body, kind = walkthrough.render(exports.collect())["markdown"].encode(), "text/markdown"
        else:
            return self.send_error(404)
        self.send_response(200)
        for name, value in (
            ("Content-Type", f"{kind}; charset=utf-8"), ("Content-Length", str(len(body))),
            ("Content-Security-Policy", CSP), ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff"),
        ):  # fmt: skip
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_) -> None:
        pass


def preview(port: int) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), Preview)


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
    mode.add_argument("--preview", action="store_true", help="serve the dashboard to a browser on this machine")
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
        print(f"SiliconMoon dashboard: http://127.0.0.1:{server.server_address[1]}/  (Ctrl-C to stop)", flush=True)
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
