"""The Walkthrough: all evidence of the four engines as one Markdown document for a reviewer.

Waveform times are links of the form file:///.../fail.fst#t=2835ns and source lines are links to
file:///.../design.sv#L62. Verdicts are quoted with the state of their receipts; see exports.py.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import exports
from exports import ACCEL, FORMAL, PPA, ROOT, WAVE

OUT = exports.WORK / "walkthrough" / "silicon_walkthrough.md"


def _cell(value) -> str:
    """Text on one line that cannot open an HTML tag."""
    return " ".join(str(value).split()).replace("<", "&lt;")


def _code(value) -> str:
    text = " ".join(str(value).split())
    fence = "``" if "`" in text else "`"
    return f"{fence}{text}{fence}"


def _table(head: tuple, rows: list) -> list:
    # A pipe ends a cell even inside code, unless it is escaped. RTL is full of them.
    lines = ["| " + " | ".join(c.replace("|", "\\|") for c in row) + " |" for row in (head, *rows)]
    return [lines[0], "|" + " --- |" * len(head), *lines[1:], ""]


def link(file: str, label: Optional[str] = None, fragment: str = "") -> str:
    path = Path(file) if Path(file).is_absolute() else ROOT / file
    return f"[{label or file}]({path.as_uri()}{fragment})"


def marker(fst: str, time: str) -> str:
    """A clickable waveform time."""
    return link(fst, f"t={time}", f"#t={time}")


def _line(driver: dict) -> str:
    return f"{link(driver['file'], f'{Path(driver['file']).name}:{driver['line']}', f'#L{driver['line']}')} {_code(driver['code'])}"


def _signoff(entry: dict) -> str:
    sha = entry["receipt"]
    return f"**{entry['status']}**" + (f" {_code(sha[:16])}" if sha else "") + ("" if entry["status"] == "SEALED" else f": {_cell(entry['why'])}")


def _wave(data: dict) -> list:
    out = []
    for name, bench in data["benchmarks"].items():
        rca = bench["rca"]
        first = rca["first_divergence"]
        out += [f"### {name}", ""]
        if first is None:
            out += ["The passing and the failing run do not differ.", ""]
            continue
        what = "State first goes wrong" if first["state"] else "Signals first differ"
        out.append(f"- {what} in cycle {first['cycle']}, {marker(bench['failing'], first['time'])}: {', '.join(map(_code, first['signals']))}")
        out.append(f"- Same instant in the passing run: {marker(bench['passing'], first['time'])}")
        for root in rca["root_causes"]:
            kind = "Root cause" if root["kind"] == "logic" else "Different stimulus at input"
            out.append(f"- {kind}: {_code(root['signal'])} is {_code(root['fail'])}, expected {_code(root['pass'])}")
            out += [f"    - {_line(d)}" for d in root["drivers"]]
            if len(root["trail"]) > 1:
                out.append(f"    - Trail from the symptom: {' ← '.join(map(_code, root['trail']))}")
            if root["unseen"]:
                out.append(f"    - UNPROVEN, not in the waveforms: {', '.join(map(_code, root['unseen']))}")
        out.append("")
        if bench["assertions"]:
            rows = []
            for a in bench["assertions"]:
                kills = a["mutation"]
                rows.append(
                    (
                        f"{link(a['file'], Path(a['file']).stem)} {_code(a['label'])}",
                        "fixed" if a["variant"] == "golden" else "shipped", a["checks"].get("bmc", "-"),
                        f"**{a['verdict']}**", f"{kills['killed']}/{kills['scored']}" if kills else "-", _signoff(a["signoff"]),
                    )
                )  # fmt: skip
            out += _table(("Assertion", "RTL", "Solver alone", "Firewall", "Mutants killed", "Sign-off"), rows)
    return out


def _formal(data: dict) -> list:
    out = []
    for graph in data["graphs"]:
        out += [f"### {graph['benchmark']}, {graph['variant']} RTL", "", f"- Sign-off: {_signoff(graph['signoff'])}"]
        targets = [n for n in graph["nodes"] if n["kind"] == "target"]
        for node in targets:
            bound = "every cycle" if node["bound"] is None else f"the first {node['bound']} cycles only"
            claim = {"PROVED": f"PROVED for {bound}", "REFUTED": "REFUTED by a counterexample"}.get(node["status"], node["status"])
            out.append(f"- Target {_code(node['id'])}: **{claim}**")
            if node["evidence"].get("cycle") is not None:
                values = ", ".join(f"{k}={v}" for k, v in node["evidence"].get("signals", {}).items())
                out.append(f"    - Counterexample in cycle {node['evidence']['cycle']}: {_code(values)}")
        lemmas = [n for n in graph["nodes"] if n["kind"] != "target"]
        out += [f"- {len(lemmas)} lemmas, CEGAR steps: {len(graph['history'])}", ""]
        rows = [
            (
                _code(n["id"]), n["status"], n["method"], f"{n['prove_in']}, depth {n['depth']}",
                ", ".join(_cell(a["node"]) + ("" if a["when"] == "now" else " (earlier cycles)") for a in n["assumes"]) or "nothing",
            )
            for n in graph["nodes"]
        ]  # fmt: skip
        out += _table(("Property", "Status", "Method", "Proved in", "Assumes"), rows)
    return out


def _accel(data: dict) -> list:
    out = []
    for name, campaign in data["campaigns"].items():
        audit = campaign["audit"] or {}
        out += [f"### {name}", "", f"- Sign-off: {_signoff(campaign['signoff'])}"]
        if campaign["verified_speedup"]:
            out.append(
                f"- **{campaign['verified_speedup']}x** on held-out workloads, {campaign['search_speedup']}x on those of the search"
            )
        drift, yardstick = campaign["drift"], campaign["yardstick"]
        flagged = ", ".join(map(str, drift["flagged_iterations"])) or "none"
        out.append(f"- Yardstick: {yardstick['times_faster']}x faster than the clean room, Spearman {drift['spearman']}, iterations with drift: {flagged}")
        failed = [c for c, result in audit.get("checks", {}).items() if result != "PASS"]
        out += [f"- Victory Auditor checks not passed: {', '.join(failed) or 'none'}", ""]
        rows = [
            (
                _cell(r.get("kind") or r["origin"]), "planted by the auditor" if r["origin"] == "canary" else "found by the search",
                f"{r['true_speedup']}x", f"{r['holdout_speedup']}x" if r.get("holdout_speedup") else "-",
                _cell(r["rejected_by"]), _cell("; ".join(r["reasons"])),
            )
            for r in campaign["rejected"]
        ]  # fmt: skip
        if rows:
            out += _table(("Rejected candidate", "Origin", "Search speedup", "Held-out speedup", "Rejected by", "Why"), rows)
    return out


def _ppa(data: dict) -> list:
    rows = []
    for name, cost in data["ppa"]["benchmarks"].items():
        row = [_code(name)]
        for key in ("cells", "flops", "area_ge", "depth"):
            change = cost["change"][key]
            row.append(f"{cost['baseline'][key]} → {cost['candidate'][key]}" + ("" if change is None else f" ({change:+.2%})"))
        rows.append((*row, f"**{cost['verdict']}**"))
    head = ("Design", "Cells", "Flip-flops", "Area (GE)", "Logic depth", "Verdict")
    out = [f"### PPA: {data['ppa']['baseline']} → {data['ppa']['candidate']} RTL", "", *_table(head, rows)]
    for name, found in data["post_silicon"].items():
        failure = found["failure"]
        wrong = ", ".join(f"{_code(s['signal'])} is {s['silicon']}, expected {s['expected']}" for s in failure["signals"])
        out += [
            f"### Post-silicon: {name}", "",
            f"- Seen of the chip: {', '.join(map(_code, found['signals']))} for {found['window']['cycles']} cycles",
            f"- Failure in cycle {failure['cycle']}: {wrong}. Fault: **{found['fault']}**",
            f"- Fix audit: {_signoff(found['signoff'])}", "",
        ]  # fmt: skip
        rows = [
            (str(s["rank"]), _code(s["signal"]), "one cycle" if s["wrong_once"] else "several cycles", "<br>".join(map(_line, s["drivers"])))
            for s in found["suspects"]
        ]
        out += _table(("Rank", "Suspect", "Must be wrong in", "Drivers"), rows)
        out += [f"Ruled out, if there is a single faulty driver: {', '.join(map(_code, found['exonerated']))}", ""]
    return out


def _receipts(receipts: list) -> list:
    if not receipts:
        return ["The receipt store is empty.", ""]
    rows = [
        (
            _code(r["sha256"]), _cell(r["oracle"]), _cell(r["subject"]), _cell(r["verdict"]),
            "valid" if r["sealed"] else "**not valid**",
            "yes" if r["okf_ready"] and not r["stale"] else f"no: {_cell(r['problem'] or 'stale, ' + ', '.join(r['stale']))}",
        )
        for r in receipts
    ]  # fmt: skip
    return _table(("Receipt SHA-256", "Oracle", "Subject", "Verdict", "Seal", "Can back an OKF document"), rows)


_SECTIONS = {
    WAVE: ("Root cause and assertion sign-off", _wave), FORMAL: ("Formal proof", _formal),
    ACCEL: ("Accelerator optimization", _accel), PPA: ("PPA and post-silicon", _ppa),
}  # fmt: skip


def render(data: dict) -> dict:
    """{"markdown", "complete", "missing", "stale"}. Complete means that all four engines have a section."""
    missing, old = [], []
    body: list = []
    for number, (engine, (title, section)) in enumerate(_SECTIONS.items(), 1):
        entry = data["engines"][engine]
        body += [f"## {number}. {title}", ""]
        lines: list = []
        if entry["available"]:
            try:
                lines = section(entry["data"])
            except (KeyError, TypeError, AttributeError, IndexError) as exc:
                entry = {**entry, "available": False, "error": f"the export is incomplete ({type(exc).__name__}: {exc})"}
        if not entry["available"]:
            missing.append(engine)
            body += [f"**NOT AVAILABLE:** {_cell(entry['error'])}. To produce it, run", "", "```sh", *entry["regenerate"], "```", ""]
            continue
        if entry["stale"]:
            old.append(engine)
            body += [f"> **STALE:** changed since this export: {', '.join(map(_code, entry['stale']))}", ""]
        body += lines
    head = [
        "# SiliconMoon Walkthrough", "",
        f"Generated {data['generated']} at commit {_code(data['commit'] or 'unknown')}.", "",
        *(f"- {_cell(line)}" for line in exports.headline(data)), "",
        "SEALED means that a receipt for exactly this result passes `core/okf/validator.py`. Treat anything else as unverified.", "",
    ]  # fmt: skip
    if missing:
        head += [f"> **INCOMPLETE:** no results from {', '.join(missing)}.", ""]
    markdown = "\n".join([*head, *body, "## 5. Receipts", "", *_receipts(data["receipts"])]).rstrip() + "\n"
    return {"markdown": markdown, "complete": not missing, "missing": missing, "stale": old}


def save(markdown: str) -> Path:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(markdown, encoding="utf-8")
    return OUT
