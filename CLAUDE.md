Build a vendor-neutral, air-gap-ready agentic harness compatible with both **Claude Code** and **Google Antigravity** that closes the semiconductor AI trust chasm across 4 engines:
1. `engines/wave_rca/`: License-free FST waveform RCA (`Tencent/wave-mcp` + Verilator) & SVA Formal Sign-Off Firewall (`SymbiYosys` reachability + RTL mutation-kill auditor).
2. `engines/cpu_formal/`: Compositional assume-guarantee formal proof graph + CEGAR loop + deterministic Python Trusted Computing Base (TCB) verifier over pipelined RISC-V RTL.
3. `engines/accel_opt/`: Two-loop autonomous GPU/TPU kernel & microarchitecture optimizer (fast local yardsticks + clean-room drift detector + Victory Auditor).
4. `engines/ppa_postsilicon/`: Shift-left Yosys PPA proxy (area and logic depth, before placement) + Post-Silicon JTAG/trace-buffer to RTL driver correlator.

## Non-Negotiable Engineering Invariants
- **Read-Only Referees:** Agents must NEVER modify files under `**/golden_ref/**`, `**/scoreboards/**`, or `**/formal/constraints/**`. Enforced via fail-closed `PreToolUse` hooks that deny in each host's own dialect: exit code 2 on Claude Code; exit code 0 with `{"decision": "deny"}` on stdout on Antigravity, which ignores a non-zero exit and lets the call through.
- **Zero-Trust Formal Sign-Off:** A bare solver `PROVEN` result is never accepted. Every SVA must pass antecedent reachability (`cover`) and RTL mutation-kill checks to earn a `TRUSTWORTHY` JSON receipt.
- **Stage-0 Compute Governor:** Heavy formal (`sby`) or full regression runs are blocked until `verilator --lint-only` passes with zero warnings.
- **Verifier-Gated Memory (`okf/`):** Open Knowledge Format Markdown files require YAML frontmatter (`rtl_commit`, `tool_version`, `receipt_sha256`, `stale_after`) and may only be written after a verified oracle receipt passes.
- **Antigravity Compatibility:** All `.agents/rules/*.md` files must sit flat at the top level of `.agents/rules/` and use strict `snake_case` YAML triggers (`always_on`, `model_decision`, `glob`, `manual`).

## Repository Layout
- `core/hooks/` — Shared Python fail-closed hooks wired into `.claude/settings.json` and `.agents/hooks.json`
- `core/okf/` — Open Knowledge Format schema validator & provenance tracker
- `engines/` — The 4 pluggable silicon engines (`wave_rca`, `cpu_formal`, `accel_opt`, `ppa_postsilicon`)
- `benchmarks/` — Reproducible CPU, GPU, and TPU RTL/kernel targets with injected silicon bugs
- `mcp-app/` — MCP App: one dashboard with 4 tabs (waveform RCA & SVA firewall, CPU formal proof, GPU/TPU optimization, PPA & post-silicon & receipts). Waveforms are inspected in its first tab. `--preview` serves it to a browser as the drawer of a workspace with agent conversations, automations and settings (`agent_bridge.py`: Antigravity CLI, Gemini API, Ollama, Claude Code CLI or the engines without a model, all behind the same gates; `ide_store.py`: settings and conversations; `ide_plugins.py`: live status of servers and gates). Also `--walkthrough` and `--register`
- `eval/` — Automated A/B ablation harness: the same inputs without and with the harness; it runs no language model

## Commands
Run `make setup` once in every clone; it writes this checkout's paths into the MCP configs.
- Stage-0 lint of all benchmark RTL: `make lint` (agents need it before the benchmark suite)
- Unit tests: `make test`
- Benchmark suite: `make benchmark`, or `.venv/bin/python3 eval/run_benchmark.py --only SECTION...`. The tables in `README.md` are generated: `make benchmark ARGS=--readme`
- Dashboard: `make -j3 reports`, then `make dashboard`
