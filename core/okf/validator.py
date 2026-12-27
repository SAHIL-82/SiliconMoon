"""Open Knowledge Format: a note may only be stored once a verified receipt backs it.

An OKF document is a Markdown file under an `okf/` directory whose YAML frontmatter has:

    rtl_commit      full git object id of the RTL the claim is about
    tool_version    exact tool version string, as recorded in the receipt
    receipt_sha256  SHA-256 of the oracle receipt, stored at okf/receipts/<sha256>.json
    stale_after     UTC date, or timestamp with offset, after which it cannot be trusted

A receipt counts only if its bytes match that hash, its verdict is TRUSTWORTHY, it describes
the same commit and tool, it carries the seal of this machine's key, and every check its oracle
requires is PASS. A bare solver PROVEN is rejected.

    python3 core/okf/validator.py check [FILE...]     validate documents (default: all of okf/)
    python3 core/okf/validator.py --hook HOST         PreToolUse gate
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import re
import secrets
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

sys.path.append(str(Path(__file__).resolve().parents[1] / "hooks"))
import hook_common as hc  # noqa: E402

RECEIPTS = hc.ROOT / "okf" / "receipts"
REQUIRED = ("rtl_commit", "tool_version", "receipt_sha256", "stale_after")
# Checks each oracle must have passed. An engine that adds an oracle registers it here.
ORACLE_CHECKS = {
    "formal": ("cover", "mutation_kill"),  # engines/wave_rca/sva_firewall.py
    "formal_graph": ("graph_sound", "proof", "cover", "mutation_kill"),  # engines/cpu_formal/tcb.py
    "accel_campaign": (  # engines/accel_opt/victory_auditor.py
        "referees_locked", "simulator_pinned", "numerics", "work_accounted",
        "claim_reproduced", "generalizes", "speedup", "canaries_rejected",
    ),
    "ppa_postsilicon": (  # engines/ppa_postsilicon/fix_auditor.py
        "referees_locked", "stage0_lint", "silicon_matches_rtl", "fix_at_suspect", "reference_reproduced",
        "ppa_area", "ppa_depth", "ppa_latches",
    ),
}  # fmt: skip
# Seals the receipts of every oracle. A seal shows that a receipt left its engine unaltered; it
# cannot stop a process with the same user's file access from reading the key.
SEAL_KEY = hc.ROOT / ".siliconmoon" / "keys" / "seal.key"


class Invalid(Exception):
    pass


def parse_frontmatter(text: str) -> dict:
    """Top-level scalars of the frontmatter. Strict: anything ambiguous is an error."""
    lines = text.replace("\r\n", "\n").split("\n")
    if lines[0] != "---" or "---" not in lines[1:]:
        raise Invalid("missing YAML frontmatter delimited by '---' lines")
    end = lines.index("---", 1)
    if not "".join(lines[end + 1 :]).strip():
        raise Invalid("document has no body")
    fields: dict = {}
    key = ""
    for line in lines[1:end]:
        if not line.strip() or line.startswith("#"):
            continue
        if line[0] in " \t-" and key and key not in REQUIRED:
            continue  # nested value of an optional field
        match = re.fullmatch(r"([A-Za-z_][\w-]*):(?:\s+(.*))?", line)
        if not match:
            raise Invalid(f"unsupported frontmatter line: {line.strip()[:60]!r}")
        key, value = match.group(1), (match.group(2) or "").strip()
        if key in fields:
            raise Invalid(f"duplicate frontmatter field '{key}'")
        if len(value) > 1 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        fields[key] = value
    return fields


def _expiry(value: str) -> datetime:
    """The instant a document goes stale. A plain date is good until that day ends (UTC)."""
    try:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            return datetime.fromisoformat(value).replace(tzinfo=timezone.utc) + timedelta(days=1)
        moment = datetime.fromisoformat(re.sub(r"[zZ]$", "+00:00", value))
    except (ValueError, OverflowError):
        raise Invalid("stale_after is not an ISO 8601 date") from None
    if moment.tzinfo is None:
        raise Invalid("stale_after has a time but no UTC offset")
    return moment


def _seal(receipt: dict) -> str:
    unsealed = {k: v for k, v in receipt.items() if k != "seal"}
    message = json.dumps(unsealed, sort_keys=True, separators=(",", ":")).encode()
    return hmac.new(SEAL_KEY.read_bytes(), message, "sha256").hexdigest()


def seal(receipt: dict) -> dict:
    """The receipt with this machine's seal, whose key is made on first use. For oracles only."""
    if not SEAL_KEY.is_file():
        SEAL_KEY.parent.mkdir(parents=True, exist_ok=True)
        partial = SEAL_KEY.with_name(f".{secrets.token_hex(8)}.tmp")
        with open(os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as handle:
            handle.write(secrets.token_hex(32))
        try:
            os.link(partial, SEAL_KEY)  # appears complete, and never replaces another one
        except FileExistsError:
            pass
        partial.unlink()
    return {**receipt, "seal": _seal(receipt)}


def store(receipt: dict, directory: Optional[Path] = None) -> Path:
    """Seal a receipt and file it under the hash of its bytes, where documents refer to it."""
    data = (json.dumps(seal(receipt), indent=2, sort_keys=True) + "\n").encode()
    directory = directory or RECEIPTS
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{hashlib.sha256(data).hexdigest()}.json"
    path.write_bytes(data)
    return path


def _check_seal(receipt: dict) -> None:
    value = receipt.get("seal")
    if not isinstance(value, str) or not value.isascii():
        raise Invalid("receipt is not sealed by its oracle")
    if not SEAL_KEY.is_file():
        raise Invalid("this machine has no key to check the receipt's seal with")
    if not hmac.compare_digest(value, _seal(receipt)):
        raise Invalid("receipt seal is forged, or its contents were changed")


def authenticate(path: Path) -> dict:
    """The sealed receipt at `path`, if its name and its seal check out."""
    receipt = _read_receipt(path, path.stem)
    _check_seal(receipt)
    return receipt


def _load_receipt(sha: str) -> dict:
    path = RECEIPTS / f"{sha}.json"
    if not path.is_file():
        raise Invalid(f"no oracle receipt at okf/receipts/{sha}.json")
    return _read_receipt(path, sha)


def _read_receipt(path: Path, sha: str) -> dict:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise Invalid("receipt contents do not match receipt_sha256")
    try:
        receipt = json.loads(data)
    except ValueError:
        raise Invalid("receipt is not valid JSON") from None
    if not isinstance(receipt, dict):
        raise Invalid("receipt is not a JSON object")
    return receipt


def validate(text: str, now: Optional[datetime] = None) -> None:
    """Raise Invalid unless text is a well-formed, unexpired, receipt-backed document."""
    fields = parse_frontmatter(text)
    missing = [name for name in REQUIRED if not fields.get(name)]
    if missing:
        raise Invalid("missing required field(s): " + ", ".join(missing))
    if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", fields["rtl_commit"]):
        raise Invalid("rtl_commit must be a full lowercase git object id")
    if not re.fullmatch(r"[0-9a-f]{64}", fields["receipt_sha256"]):
        raise Invalid("receipt_sha256 must be 64 lowercase hex digits")
    if _expiry(fields["stale_after"]) <= (now or datetime.now(timezone.utc)):
        raise Invalid("stale_after has passed; re-verify against current RTL")

    receipt = _load_receipt(fields["receipt_sha256"])
    if receipt.get("verdict") != "TRUSTWORTHY":
        raise Invalid(f"receipt verdict is {str(receipt.get('verdict'))[:40]!r}, not 'TRUSTWORTHY'")
    for name in ("rtl_commit", "tool_version"):
        if receipt.get(name) != fields[name]:
            raise Invalid(f"{name} does not match the receipt")
    oracle, checks = receipt.get("oracle"), receipt.get("checks")
    if not isinstance(oracle, str) or oracle not in ORACLE_CHECKS:
        raise Invalid(f"receipt comes from an unregistered oracle {str(oracle)[:40]!r}")
    _check_seal(receipt)
    if not isinstance(checks, dict):
        raise Invalid("receipt has no checks")
    failed = [c for c in {*ORACLE_CHECKS[oracle], *checks} if checks.get(c) != "PASS"]
    if failed:
        raise Invalid("receipt checks not passed: " + ", ".join(sorted(map(str, failed))))


# --------------------------------------------------------------------------------- gate


def _in_okf(path: Path) -> bool:
    if hc.ROOT / "core" / "okf" in (path, *path.parents):
        return False  # this package, not stored knowledge
    return "okf" in [p.casefold() for p in path.parts]


def is_document(path: Path) -> bool:
    return _in_okf(path) and path.suffix.lower() in (".md", ".markdown", ".mdx")


# Shell commands are judged on the directory too, since `mv note.md okf/` names no document.
GUARD = hc.Guard(
    owns=lambda p: _in_okf(p) and p.suffix.lower() in ("", ".md", ".markdown", ".mdx"),
    pattern=re.compile(r"(?<!core/)(?<![\w.-])okf/", re.I),
)
DOCUMENTS = hc.Guard(owns=is_document, pattern=GUARD.pattern)
_HARMLESS = frozenset({"mkdir", "rm", "rmdir", "git rm"})  # removing knowledge is not forging it


def _resulting_text(call: hc.Call, target: str) -> str:
    """What the document will contain once this write or edit is applied."""
    args = call.args
    path = call.cwd / os.path.expanduser(target)
    current = path.read_text(encoding="utf-8") if path.is_file() else ""
    if call.name in ("Write", "write_file", "write_to_file"):
        content = next((args[k] for k in ("content", "Content", "CodeContent") if k in args), None)
        if not isinstance(content, str):
            raise hc.Deny(f"{call.name} call has no readable content")
        return current + content if args.get("Append") else content
    if call.name in ("Edit", "edit_file"):
        old, new = (("old_string", "new_string") if call.name == "Edit" else ("Target", "Replacement"))
        old, new = args.get(old), args.get(new)
        if isinstance(old, str) and isinstance(new, str) and (old in current if old else not current):
            return current.replace(old, new, -1 if args.get("replace_all") else 1) if old else new
        raise hc.Deny("this edit does not apply to the current document, so the result cannot be checked")
    raise hc.Deny(f"{call.name} results cannot be checked in advance; write the whole document instead")


def check(call: hc.Call) -> None:
    command = call.command
    if command is not None:
        problem = hc.shell_mutation(command, call.cwd, GUARD, allow=_HARMLESS)
        if problem:
            raise hc.Deny(f"{problem}. Write OKF documents with the file tool so their receipt can be checked.")
        return
    target = call.write_target
    if target is not None:
        if DOCUMENTS.covers(target, call.cwd):
            try:
                validate(_resulting_text(call, target))
            except Invalid as exc:
                raise hc.Deny(f"unverified OKF write to '{target}': {exc}") from None
        return
    if call.name in hc.READ_TOOLS:
        return
    for value in call.path_like_args():
        if len(value) < 4096 and "\0" not in value and DOCUMENTS.covers(value, call.cwd):
            raise hc.Deny(f"{call.name} names OKF document '{value}' but its result cannot be checked")


def main(argv: list) -> int:
    if argv[:1] == ["--hook"]:
        return hc.run_gate("okf_validator", argv[-1], check)
    parser = argparse.ArgumentParser(description="Open Knowledge Format validator")
    commands = parser.add_subparsers(dest="action", required=True)
    cli = commands.add_parser("check", help="validate documents")
    cli.add_argument("files", nargs="*", type=Path)
    files = parser.parse_args(argv).files or [
        p for p in sorted((hc.ROOT / "okf").rglob("*")) if is_document(p)
    ]
    failures = 0
    for path in files:
        try:
            validate(path.read_text(encoding="utf-8"))
        except (Invalid, OSError, UnicodeDecodeError) as exc:
            failures += 1
            print(f"FAIL {path}: {exc}")
        else:
            print(f"ok   {path}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
