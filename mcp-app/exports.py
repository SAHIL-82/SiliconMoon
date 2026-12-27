"""What the four engines exported, put together for the dashboard and the walkthrough.

This reads and judges nothing new, and it does not take an export at its word either:

    sign-off   A verdict counts as SEALED only if a receipt for exactly this result passes
               core/okf/validator.py. A TRUSTWORTHY or PROVED without one is shown as UNSEALED.
    freshness  Exports and receipts record the SHA-256 of the files they are about. Any that has
               changed since is listed as stale.

An export that is missing or unreadable is reported with the command that makes it.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path += [str(ROOT / p) for p in ("core/okf", "core/hooks", "engines/cpu_formal")]
import validator  # noqa: E402

SCHEMA = "siliconmoon.dashboard/1"
WORK = ROOT / "work"
PYTHON = ".venv/bin/python3"
WAVE, FORMAL, ACCEL, PPA = ENGINES = ("wave_rca", "cpu_formal", "accel_opt", "ppa_postsilicon")
TITLES = {
    WAVE: "Waveform RCA and SVA firewall",
    FORMAL: "CPU compositional formal proof",
    ACCEL: "GPU/TPU two-loop optimization",
    PPA: "Shift-left PPA and post-silicon",
}
REGENERATE = {
    WAVE: (f"{PYTHON} benchmarks/bench.py report",),
    FORMAL: tuple(
        f"{PYTHON} engines/cpu_formal/cegar_loop.py cpu_ooo_pipeline --variant {v}" for v in ("shipped", "golden")
    ) + (f"{PYTHON} engines/cpu_formal/tcb.py certify work/cpu_formal/cpu_ooo_pipeline/golden/proof_graph.json",),
    ACCEL: (f"{PYTHON} engines/accel_opt/two_loop.py",),
    PPA: (f"{PYTHON} engines/ppa_postsilicon/fix_auditor.py report",),
}  # fmt: skip
FILES = {WAVE: "report.json", ACCEL: "campaign_results.json", PPA: "report.json"}
SCHEMAS = {
    WAVE: "siliconmoon.wave_rca/1", FORMAL: "siliconmoon.proof_graph/1", ACCEL: "siliconmoon.accel_campaign/1",
    PPA: "siliconmoon.ppa_postsilicon/1",
}  # fmt: skip


class ExportError(Exception):
    pass


# --------------------------------------------------------------------------------- receipts


def _digest(path: Path) -> Optional[str]:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def stale(files: Iterable) -> list:
    """Those of the (path, sha256) pairs that no longer describe the file on disk."""
    return sorted({name for name, sha in files if _digest(ROOT / name) != sha})


def _source(entry: Optional[dict]) -> list:
    return [(entry["file"], entry["sha256"])] if entry and entry.get("file") else []


def _receipt_files(receipt: dict) -> list:
    """Every (path, sha256) a receipt of any oracle names."""
    found = _source(receipt.get("assertion")) + _source(receipt.get("constraints"))
    found += receipt.get("design", {}).get("files", {}).items()
    for contract in receipt.get("proof", {}).get("contracts", {}).values():
        found += _source(contract)
    for group in receipt.get("files", {}).values():
        found += group.items()
    return found + _campaign_files(receipt)


def _campaign_files(audit: dict) -> list:
    base = f"benchmarks/{audit.get('benchmark')}"
    folder = {"scoreboard.py": "scoreboards"}
    return [(f"{base}/{name}", sha) for name, sha in audit.get("sources", {}).items()] + [
        (f"{base}/{folder.get(name, 'golden_ref')}/{name}", sha) for name, sha in audit.get("referees", {}).items()
    ]


def _refusal(receipt: dict, sha: str) -> Optional[str]:
    """Why no OKF document could rest on this receipt, in the validator's own words."""
    fields = {
        "rtl_commit": receipt.get("rtl_commit") or "", "tool_version": receipt.get("tool_version") or "",
        "receipt_sha256": sha, "stale_after": (datetime.now(timezone.utc) + timedelta(days=1)).date().isoformat(),
    }  # fmt: skip
    head = "\n".join(f"{name}: {value}" for name, value in fields.items())
    try:
        validator.validate(f"---\n{head}\n---\nprobe\n")
    except (validator.Invalid, OSError) as exc:
        return str(exc)
    return None


def receipts() -> list:
    """Everything in the receipt store, newest first, including what is not worth its name."""
    found = []
    for path in validator.RECEIPTS.glob("*.json"):
        entry = {
            "sha256": path.stem, "oracle": None, "verdict": None, "subject": "", "created": None, "rtl_commit": None,
            "tool_version": None, "reason": "", "checks": {}, "sealed": False, "okf_ready": False, "problem": None,
            "stale": [], "graph_sha256": None,
        }  # fmt: skip
        try:
            receipt = validator._read_receipt(path, path.stem)
            entry.update({k: receipt.get(k) for k in ("oracle", "verdict", "created", "rtl_commit", "tool_version", "reason")})
            entry["checks"] = receipt.get("checks") or {}
            assertion = receipt.get("assertion") or {}
            entry["subject"] = receipt.get("benchmark") or f"{assertion.get('file', '?')} {assertion.get('label', '')}".strip()
            entry["graph_sha256"] = (receipt.get("proof") or {}).get("graph_sha256")
            entry["stale"] = stale(_receipt_files(receipt))
            entry["problem"] = _refusal(receipt, path.stem)
            entry["okf_ready"] = entry["problem"] is None
            validator.authenticate(path)
            entry["sealed"] = True
        except (validator.Invalid, OSError, KeyError, TypeError, AttributeError, ValueError) as exc:
            entry["problem"] = entry["problem"] or str(exc) or type(exc).__name__
        found.append(entry)
    return sorted(found, key=lambda e: (e["created"] or "", e["sha256"]), reverse=True)


def _signoff(sha: Optional[str], store: dict, why: str) -> dict:
    """SEALED if the validator accepts the receipt and what it is about has not changed."""
    receipt = store.get(sha)
    if receipt is None:
        return {"status": "UNSEALED", "receipt": None, "why": why if sha is None else f"receipt {sha[:12]} is not in the store"}
    if not receipt["okf_ready"]:
        return {"status": "UNSEALED", "receipt": sha, "why": receipt["problem"]}
    if receipt["stale"]:
        return {"status": "STALE", "receipt": sha, "why": "changed since: " + ", ".join(receipt["stale"])}
    return {"status": "SEALED", "receipt": sha, "why": receipt["reason"]}


def _stem(name: Optional[str]) -> Optional[str]:
    return name.removesuffix(".json") if name else None


# --------------------------------------------------------------------------------- engines


def _read(path: Path, engine: str) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ExportError(f"{_name(path)} does not exist") from None
    except (OSError, ValueError) as exc:
        raise ExportError(f"{_name(path)} cannot be read: {exc}") from None
    if not isinstance(data, dict) or data.get("schema") != SCHEMAS[engine]:
        raise ExportError(f"{_name(path)} is not a {SCHEMAS[engine]} export")
    return data


def _name(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def _wave(store: dict) -> tuple:
    data = _read(WORK / WAVE / FILES[WAVE], WAVE)
    files = []
    for bench in data["benchmarks"].values():
        files += bench["files"].items()
        for audit in bench["assertions"]:
            files.append((audit["file"], audit["sha256"]))
            audit["signoff"] = _signoff(_stem(audit["receipt"]), store, f"{audit['verdict']}: only TRUSTWORTHY is sealed")
    return data, files, data["created"]


def _formal(store: dict) -> tuple:
    paths = sorted((WORK / FORMAL).glob("*/*/proof_graph.json"))
    if not paths:
        raise ExportError(f"no proof_graph.json below {_name(WORK / FORMAL)}")
    graphs, files = [], []
    for path in paths:
        graph = _read(path, FORMAL)
        try:
            digest, why = _graph_digest(path), "the trusted checker has issued no receipt for this graph"
        except Exception as exc:  # noqa: BLE001 - malformed graph, or the packages in .venv are missing
            digest, why = None, f"the graph could not be checked: {exc}"
        sha = next((s for s, r in store.items() if digest and r["graph_sha256"] == digest), None)
        targets = [n["status"] for n in graph["nodes"] if n["kind"] == "target"]
        if "REFUTED" in targets:
            sha, why = None, "a target is refuted by a counterexample"
        for source in (*graph["rtl"], *graph["contracts"].values(), graph["environment"]):
            files += _source(source)
        graphs.append(
            {
                "benchmark": path.parts[-3], "variant": path.parts[-2], "source": _name(path), "graph_sha256": digest,
                "signoff": _signoff(sha, store, why),
                **{k: graph[k] for k in ("top", "params", "bmc_depth", "nodes", "history", "rtl")},
            }
        )  # fmt: skip
    newest = max(p.stat().st_mtime for p in paths)
    return {"graphs": graphs}, files, datetime.fromtimestamp(newest, timezone.utc).isoformat(timespec="seconds")


def _graph_digest(path: Path) -> str:
    """The name under which tcb.py certifies a graph. Loading it also rejects circular reasoning."""
    import tcb  # needs the packages in .venv

    return hashlib.sha256(json.dumps(tcb._claims(tcb.Graph.load(path)), sort_keys=True).encode()).hexdigest()


def _accel(store: dict) -> tuple:
    data = _read(WORK / ACCEL / FILES[ACCEL], ACCEL)
    files = []
    for campaign in data["campaigns"].values():
        audit = campaign["audit"] or {}
        files += _campaign_files(audit)
        campaign["signoff"] = _signoff(
            _stem(campaign["receipt"]), store, f"{campaign['verdict']}: {audit.get('reason', 'no finalist was audited')}"
        )
    return data, files, data["created"]


def _ppa(store: dict) -> tuple:
    data = _read(WORK / PPA / FILES[PPA], PPA)
    files = []
    for found in data["post_silicon"].values():
        audit = found["fix_audit"]
        for group in audit["files"].values():
            files += group.items()
        found["signoff"] = _signoff(_stem(found["receipt"]), store, f"{audit['verdict']}: {audit['reason']}")
    return data, files, data["created"]


_READERS = {WAVE: _wave, FORMAL: _formal, ACCEL: _accel, PPA: _ppa}


def collect() -> dict:
    """Everything the dashboard shows."""
    found = receipts()
    store = {r["sha256"]: r for r in found}
    engines = {}
    for engine, reader in _READERS.items():
        entry = {
            "title": TITLES[engine], "regenerate": list(REGENERATE[engine]), "available": False, "error": None,
            "created": None, "stale": [], "data": None,
        }  # fmt: skip
        try:
            data, files, created = reader(store)
            entry.update(available=True, data=data, stale=stale(files), created=created)
        except ExportError as exc:
            entry["error"] = str(exc)
        except (KeyError, TypeError, AttributeError, IndexError) as exc:
            entry["error"] = f"the export is incomplete ({type(exc).__name__}: {exc})"
        engines[engine] = entry
    run = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    return {
        "schema": SCHEMA,
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "root": str(ROOT),
        "commit": run.stdout.strip() or None,
        "engines": engines,
        "receipts": found,
    }


def headline(data: dict) -> list:
    """One line per engine, for whoever cannot see the dashboard."""
    lines = []
    for engine, entry in data["engines"].items():
        if not entry["available"]:
            lines.append(f"{entry['title']}: NOT AVAILABLE, {entry['error']}. Run: {'; '.join(entry['regenerate'])}")
            continue
        content, parts = entry["data"], []
        if engine == WAVE:
            for name, bench in content["benchmarks"].items():
                roots = ", ".join(r["signal"] for r in bench["rca"]["root_causes"]) or "no divergence"
                first = bench["rca"]["first_divergence"]
                parts.append(f"{name} root cause {roots}" + (f" at {first['time']}" if first else ""))
            audits = [a for b in content["benchmarks"].values() for a in b["assertions"] if a["variant"] == "golden"]
            sealed = sum(a["signoff"]["status"] == "SEALED" for a in audits)
            parts.append(f"{sealed} of {len(audits)} assertions on the fixed RTL have a sealed sign-off")
        elif engine == FORMAL:
            for graph in content["graphs"]:
                targets = ", ".join(f"{n['id']} {n['status']}" for n in graph["nodes"] if n["kind"] == "target")
                parts.append(f"{graph['variant']} {targets} [{graph['signoff']['status']}]")
        elif engine == ACCEL:
            for name, campaign in content["campaigns"].items():
                gain = campaign["verified_speedup"]
                parts.append(f"{name} {f'{gain}x held-out' if gain else 'no winner'} [{campaign['signoff']['status']}]")
        else:
            bad = [n for n, c in content["ppa"]["benchmarks"].items() if c["verdict"] != "OK"]
            parts.append(f"PPA regressions: {', '.join(bad) or 'none'}")
            for name, found in content["post_silicon"].items():
                first = found["suspects"][0]["signal"] if found["suspects"] else "none"
                parts.append(f"{name} first suspect {first} [{found['signoff']['status']}]")
        if entry["stale"]:
            parts.append(f"STALE, {len(entry['stale'])} source file(s) changed since the export")
        lines.append(f"{entry['title']}: {'; '.join(parts)}")
    return lines
