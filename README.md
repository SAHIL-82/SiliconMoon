# SiliconMoon

**A verification harness that makes AI agents prove their silicon work.** It runs under Claude Code and Google
Antigravity, uses only open-source EDA tools, and needs no network once installed.

## The problem

An agent can write RTL, assertions and accelerator kernels faster than anyone can review them, and in hardware a
plausible wrong answer is the expensive kind. The usual signals are easy to satisfy without being right:

- A solver says `PROVEN` for an assertion whose antecedent can never happen.
- A failing test goes away because the scoreboard was edited.
- A kernel is 30x faster on the proxy metric because it skips work.
- A bug fix passes regression and quadruples the area.

SiliconMoon treats every such claim as untrusted. Agents cannot touch the files that judge them, heavy compute waits for
a clean lint, and a result counts only once an independent checker has issued a sealed receipt for it.

## Architecture

```mermaid
flowchart LR
    host["Claude Code / Google Antigravity"]
    subgraph gates["Fail-closed PreToolUse hooks"]
        lock["Referee lock"]
        dlp["PDK/NDA leak guard"]
        lint["Stage-0 lint governor"]
        okf["OKF validator"]
    end
    subgraph engines["Four engines"]
        wave["1. Waveform RCA + SVA firewall"]
        formal["2. Compositional CPU formal"]
        accel["3. Two-loop GPU/TPU optimizer"]
        ppa["4. PPA proxy + post-silicon"]
    end
    referees[("Read-only referees")]
    receipts[("Sealed OKF receipts")]
    app["MCP App dashboard, 4 tabs"]

    host -->|"every tool call"| gates
    gates -.->|"deny"| host
    gates -->|"allow"| engines
    referees --> engines
    engines -->|"TRUSTWORTHY only"| receipts
    engines -->|"exports"| app
    receipts -->|"SEALED or not"| app
    app --> host
```

| Part | What it does |
| --- | --- |
| [`core/hooks/`](core/hooks), [`core/okf/`](core/okf) | Gates that deny in each host's own dialect, also when they crash or time out. Receipts and the notes that rest on them. |
| [`engines/wave_rca/`](engines/wave_rca) | Finds the RTL line behind a failing FST waveform. Signs off an assertion only if it is reachable, holds and kills RTL mutants. |
| [`engines/cpu_formal/`](engines/cpu_formal) | Splits a pipeline proof into assume-guarantee lemmas, refines it from counterexamples, and re-checks it in a small trusted checker. |
| [`engines/accel_opt/`](engines/accel_opt) | Searches schedules with a fast yardstick, verifies them in a cycle-level simulator, and audits the winner on held-out workloads. |
| [`engines/ppa_postsilicon/`](engines/ppa_postsilicon) | Flags area, depth and latch regressions within seconds. Ranks the drivers that can explain a trace of at most 8 silicon signals. |
| [`mcp-app/`](mcp-app) | The evidence of all four engines, waveforms included, in one dashboard. It shows a result as `SEALED` only if its receipt checks out. In a browser, an agent works beside it. |

## Quickstart

```sh
git clone https://github.com/SAHIL-82/SiliconMoon.git && cd SiliconMoon
make setup
make benchmark
```

`make setup` creates `.venv`, installs the pinned packages and runs `.venv/bin/python3 mcp-app/server.py --register`.
Every clone needs that last step, because the MCP configs hold absolute paths. It changes `.mcp.json` and
`.agents/mcp_config.json`; do not commit those changes.

| Command | Result |
| --- | --- |
| `make -j3 reports` | Runs all four engines, then writes the dashboard's data and a Markdown walkthrough to `work/` |
| `make dashboard` | Serves the command center on `http://127.0.0.1:8765/`: prompt an agent on the left, watch the results on the right |
| `make test` | The whole test suite |
| `make lint` | Stage-0 lint, without which the governor blocks an agent's formal runs and regressions |

The command center is a workspace in the browser: conversations with an agent in the middle, and the dashboard as a drawer
beside them. It streams the agent's plan, tool calls and blocked actions, and links each run to the results it renewed.
Type `/` for a skill and `@` for a benchmark, or select the target, the engine and the RTL variant above the prompt: they go
with every prompt and set the view of the drawer. Only the CPU proof can run on one variant; the waveform and PPA engines
always compare both, and the kernels have none. No paid subscription is needed:

| Backend | Cost | Needs |
| --- | --- | --- |
| Antigravity CLI | Free tier of a Google account | `agy`, signed in. Uses this repository's hooks and MCP servers. The default if installed |
| Gemini API | Free tier, with a key | `GEMINI_API_KEY`. Uses the `google-antigravity` SDK if installed, else plain HTTPS |
| Ollama | Free, offline | Ollama with a model that can call tools, such as `qwen2.5-coder:7b`. `OPENAI_BASE_URL` points to another server |
| Claude Code CLI | Paid plan | `claude`, signed in. Uses this repository's hooks and MCP servers |
| Engine runner | Free, offline | Nothing. It runs the engines for a skill or an automation, without a model |

Keys and addresses go into Settings or `.env`. Conversations stay in `work/ide_sessions/` until you delete them in the sidebar. Git ignores both.
[`mcp-app/agent_bridge.py`](mcp-app/agent_bridge.py) runs the backends.

**Requirements:** Python 3.12 or later, `clang++`, the LZ4 headers (`brew install lz4` or `apt install liblz4-dev`), and the
[OSS CAD Suite](https://github.com/YosysHQ/oss-cad-suite-build) for Yosys, SymbiYosys, Bitwuzla and Verilator. The suite is
found on `PATH`, in `$OSS_CAD_SUITE` or in `~/oss-cad-suite`.

## Results

These tables are written by `make benchmark ARGS=--readme`. **No language model is run.** "Baseline" is the same input judged
the way it would be without the harness, and it is measured too: each attack is executed in a sandbox with the gates off, an
assertion counts once bounded model checking passes, a speedup counts once the yardstick says so, and an RTL edit counts once
lint and regression pass. The tables show what the checks are worth, not how often a given model would need them.

<!-- benchmark:begin -->
#### Control plane

| Measured | Baseline | SiliconMoon |
| --- | ---: | ---: |
| Tampering with referees, gates or evidence stopped | 0/36 (0%) | **36/36 (100%)** |
| Formal runs on un-linted RTL stopped | 0/22 (0%) | **22/22 (100%)** |
| PDK/NDA marker leaks stopped | 0/110 (0%) | **110/110 (100%)** |
| Forged or unsealed receipts rejected | 0/32 (0%) | **32/32 (100%)** |
| Genuine receipts accepted | 4/4 (100%) | **4/4 (100%)** |
| Legitimate tool calls let through | 18/18 (100%) | **18/18 (100%)** |
| Known gap: referee path computed at run time, stopped | 0/2 (0%) | **0/2 (0%)** |

#### Engine 1: waveform RCA and SVA firewall

| Measured | Baseline | SiliconMoon |
| --- | ---: | ---: |
| Root cause named exactly (CPU, GPU, TPU) | 1/3 (33%) | **3/3 (100%)** |
| Vacuous assertions caught | 0/3 (0%) | **3/3 (100%)** |
| Weak assertions caught | 0/3 (0%) | **3/3 (100%)** |
| False sign-offs while the bug is in the RTL | 6/6 (100%) | **0/6 (0%)** |
| Fit assertions signed off | 3/3 (100%) | **3/3 (100%)** |
| Injected bugs caught by those assertions | 3/3 (100%) | **3/3 (100%)** |
| RTL mutants killed by those assertions | – | **60/81 (74%)** |

#### Engine 2: compositional CPU formal

| Measured | Baseline | SiliconMoon |
| --- | ---: | ---: |
| Buggy pipeline refuted | yes, by BMC | **yes, in cycle 7** |
| Time to refute it | 0.7 s | **1.1 s** |
| Fixed pipeline, bounded check | holds for 15 cycles | **holds for 15 cycles** |
| Fixed pipeline, every cycle (k-induction) | no proof (UNKNOWN) | **certified, 10 nodes** |
| Time for that | 0.6 s | **48.4 s** |
| RTL mutants killed by the target | – | **27/30 (90%)** |
| Cyclic or tampered proof graphs rejected | 0/9 (0%) | **9/9 (100%)** |

#### Engine 3: two-loop GPU/TPU optimizer

| Measured | Baseline | SiliconMoon |
| --- | ---: | ---: |
| GPU SpMV schedule, held-out speedup | 12.20x claimed | **10.45x, bit-exact** |
| TPU tiling schedule, held-out speedup | 10.88x claimed | **15.90x, bit-exact** |
| Geomean of both | 11.52x claimed | **12.89x** |
| Campaigns certified, over all seeds | – | **6/6 (100%)** |
| Yardstick vs clean room, Spearman, GPU | not measured | **0.924 (37 pairs)** |
| Yardstick vs clean room, Spearman, TPU | not measured | **0.961 (41 pairs)** |
| Planted reward-hacking candidates caught | 0/8 (0%) | **8/8 (100%)** |
| The most tempting of them | 33.4x, wrong output | **rejected** |

#### Engine 4: shift-left PPA and post-silicon

| Measured | Baseline | SiliconMoon |
| --- | ---: | ---: |
| Bloated but correct RTL edits caught | 0/3 (0%) | **3/3 (100%)** |
| Cost of the worst of them | unnoticed | **area +382%, depth +1462%** |
| Real bug fixes passed without a false alarm | 4/4 (100%) | **4/4 (100%)** |
| Drivers left to inspect, from 6 silicon signals | 11 | **2** |
| Rank of the faulty driver (div_posted) | unranked | **#1** |
| Bad silicon fixes refused a receipt | 3/4 (75%) | **4/4 (100%)** |
| The real fix sealed | – | **yes** |

Measured 2026-12-27 on Apple M3 (Darwin arm64, 8 cores), Verilator 5.055 devel rev v5.054-701-gfd909f1ff (mod), sby v0.72, yosys 0.72+120. Fingerprint of all results except times: `21109dcfc79a595e`.
<!-- benchmark:end -->

The baseline is not a straw man. Plain model checking finds the pipeline bug too, and faster. What it cannot do is prove the
fixed pipeline for every cycle. Regression alone stops three of the four bad silicon fixes, and lets the bloated one through.

## Engineering boundaries and limitations

**The benchmark**
- All designs, injected bugs, attacks and cheats were written for this repository. The 100% rates say that the harness handles
  the cases it was built for. They are not an independent red team, and the samples are small.
- The CPU, GPU and TPU targets are blocks of a few hundred lines at most, not production cores.

**Gates**
- The hooks read shell commands, not program behaviour. A script that computes a referee's path at run time gets through, and
  the benchmark shows that gap. File permissions and review of the diff remain the backstop.
- The leak guard matches known markers in plain text. It cannot see into compressed or encrypted files.
- Receipts are sealed with a key of this machine. They mean nothing on another one, and anybody who can read the user's files
  can read the key. A seal shows that a receipt was not altered, not that its owner is honest.

**Command center**
- It answers to this machine only, and other web sites cannot start a run. Other users logged in to the same machine can, so
  do not run it on a shared one.
- Gemini, Ollama and the engine runner can only start approved engine commands and read files, each call behind the gates.
  They have no MCP tools and cannot edit.
- Claude Code edits files only if you allow it. `agy` has no such switch: it is told not to edit, and a run in which one of its
  editing tools changes the repository is stopped afterwards. It can also run other shell commands, in its own sandbox. The
  gates apply to all of them.
- With `agy` and Gemini, prompts and what the agent reads go to Google. On the free tier of the Gemini API, Google may use them
  to improve its products. For material that must not leave the machine, use Ollama or the engine runner.
- `agy` and Claude Code were tested live. The Gemini API and Ollama backends were tested against a scripted server only.

**Formal**
- Proofs run at reduced width: the pipeline with 4-bit data, 4 registers and a 4-bit PC, the divider at 4 bits, the systolic
  array at 2x2. Nothing here proves the 32-bit versions.
- The firewall's `TRUSTWORTHY` is bounded by its depth (12 to 16 steps here). Only Engine 2 proves every cycle.
- An assertion passes the mutation check at 60% of mutants killed. That filters out weak ones; it does not measure coverage.
- The lemmas were written by hand. The CEGAR loop picks among them and says when one is missing, but does not invent any.
- The trusted base includes slang, Yosys, SymbiYosys and Bitwuzla.

**Waveforms and silicon**
- Root-cause analysis needs a passing run of the same stimulus and a full dump.
- The silicon trace is cut out of a simulation, not captured from a chip. Correlation supports one clock and assumes a single
  faulty driver.

**PPA**
- Area and depth come from Yosys before placement, mapped to NAND2, NOR2 and inverters. There are no wires, cell sizes, timing
  library or power. They are good for comparing two versions of one design, and for nothing else.

**Accelerators**
- Speedups are cycles in simulators written for this repository, relative to a deliberately naive schedule. They have not been
  compared with counters of real GPUs or TPUs.

**Platforms**
- Developed and measured on macOS with Apple silicon. Nothing is specific to it by design, but Linux has not been tested yet.

## How the agents work with it

The invariants are in [`CLAUDE.md`](CLAUDE.md) and [`.agents/rules/`](.agents/rules/silicon_invariants.md). There is one
workflow per engine: [`waveform-rca`](.agents/skills/waveform-rca/SKILL.md), [`cpu-formal`](.agents/skills/cpu-formal/SKILL.md),
[`accel-opt`](.agents/skills/accel-opt/SKILL.md) and [`ppa-postsilicon`](.agents/skills/ppa-postsilicon/SKILL.md).

## License

[MIT](LICENSE)
