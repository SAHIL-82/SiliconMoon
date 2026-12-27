"""MCP server for post-silicon bring-up: from a narrow trace of a failing chip to its RTL, and the
cost of fixing it there. It only reads and computes; nothing it does changes a file.

    python3 engines/ppa_postsilicon/postsilicon_mcp.py     serve on stdio

The analysis is in trace_correlator.py and ppa_proxy.py. The tools for benchmarks take a name rather
than paths, because the referee lock rightly refuses any MCP call that names a referee file.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional

sys.path[:0] = [str(Path(__file__).resolve().parent)]
from mcp.server.mcpserver import MCPServer  # noqa: E402
from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402

import fix_auditor  # noqa: E402
import ppa_proxy  # noqa: E402
import trace_correlator as tc  # noqa: E402
from bench import SILICON, Bench, BenchError  # noqa: E402
from toolchain import MissingTool  # noqa: E402

ERRORS = (
    fix_auditor.AuditError, ppa_proxy.PpaError, tc.CorrelationError, BenchError, MissingTool, OSError, ValueError,
)  # fmt: skip

mcp = MCPServer(
    "postsilicon-mcp",
    instructions=(
        "Debugs real chips, of which only up to 8 signals can be seen. Start with correlate_trace, then look at the "
        "drivers of the first suspects. Exonerated signals are ruled out if there is a single faulty driver; suspects "
        "are not proven guilty. Before proposing a fix, check its cost with compare_ppa."
    ),
)


@mcp.tool()
def correlate_trace(
    trace: str, rtl: list[str], top: str, reference: Optional[str] = None, params: Optional[dict[str, str]] = None,
) -> dict[str, Any]:  # fmt: skip
    """Rank the RTL drivers that can explain a failure of silicon.

    trace: JSON or CSV capture of the failing chip, with at most 8 signals.
    rtl: the source files that the chip was made from, with `top` as their top module.
    reference: capture of the same cycles in a run that is right. Without it, `trace` must report
        the failing cycle in its `fail` field, and more suspects remain.
    """
    try:
        silicon, right = (p and tc.Capture.load(Path(p)) for p in (trace, reference))
        return tc.correlate(silicon, rtl, top, params, right)
    except ERRORS as exc:
        raise ToolError(str(exc)) from None


@mcp.tool()
def correlate_benchmark(benchmark: str) -> dict[str, Any]:
    """Like correlate_trace, for the silicon trace and reference of a benchmark, e.g. cpu_riscv_div_race."""
    try:
        if benchmark not in SILICON:
            raise ValueError(f"no silicon trace for {benchmark!r}; there is one for {', '.join(SILICON)}")
        return fix_auditor.localize(Bench(benchmark))
    except ERRORS as exc:
        raise ToolError(str(exc)) from None


@mcp.tool()
def compare_ppa(
    baseline: list[str], candidate: list[str], top: str, params: Optional[dict[str, str]] = None
) -> dict[str, Any]:
    """Pre-layout cost of an RTL edit: cells, flip-flops, area and logic depth of both versions.

    The verdict is REGRESSION if area or depth grows by more than 10 percent, or a latch is new.
    """
    try:
        return ppa_proxy.diff(baseline, candidate, top, params)
    except ERRORS as exc:
        raise ToolError(str(exc)) from None


if __name__ == "__main__":
    mcp.run(transport="stdio")
