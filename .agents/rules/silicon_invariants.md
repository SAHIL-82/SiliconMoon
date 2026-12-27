---
trigger: always_on
description: "SiliconMoon verification invariants: read-only referees, lint before formal, receipt-backed sign-off and memory, no PDK or NDA material."
---

# Silicon Invariants

`PreToolUse` gates enforce these rules. A denial is a verdict, not an obstacle: fix the
cause, and never look for another route to the same action.

1. **Referees are read-only.** Never create, edit, move or delete anything under
   `**/golden_ref/**`, `**/scoreboards/**` or `**/formal/constraints/**`. If a check fails,
   the design is wrong until a human says otherwise. If you think the referee is wrong,
   say so and stop. The gates are locked the same way: only a human changes
   `core/hooks/**`, `.claude/settings.json` or `.agents/hooks.json`.
2. **Lint before compute.** `sby` and full regressions stay blocked until every RTL file
   they use has a zero-warning lint record. Any later edit invalidates it.
   `python3 core/hooks/stage0_governor.py lint [--top TOP] FILES...`
   Fix warnings; do not add `lint_off` pragmas to get past them.
3. **`PROVEN` is not sign-off.** An assertion is `TRUSTWORTHY` only when its antecedent is
   shown reachable (`cover`) and it kills RTL mutants. Report anything less as unverified.
4. **Memory needs a receipt.** Documents under `okf/` need `rtl_commit`, `tool_version`,
   `receipt_sha256` and `stale_after`, backed by `okf/receipts/<sha256>.json`. Verification
   engines create receipts. Never write or edit one, nor anything under `.siliconmoon/`.
5. **No foundry material.** Never read, paste, store or transmit proprietary PDK data or
   text marked confidential. Open PDKs such as sky130 are fine.

Run the engines from the repository root with `.venv/bin/python3`; the system's Python lacks their
packages. The workflows are in `.agents/skills/`. In reports, call a result signed off only if
`show_dashboard` marks it `SEALED`.
