---
name: waveform-rca
description: >-
  Finds the RTL line behind a failing simulation by comparing a passing and a failing FST waveform, and
  decides whether an SVA assertion is fit for sign-off (reachability plus RTL mutation-kill). Use when a
  test fails and FST dumps exist, when asked for a root cause, or when an assertion is reported PROVEN.
---

# Waveform RCA and SVA firewall

Run everything from the repository root with `.venv/bin/python3`. The EDA tools are found by themselves.

## 1. Find the root cause

You need a passing and a failing FST of the **same stimulus**, and the RTL of the failing design.

```sh
.venv/bin/python3 engines/wave_rca/rca_runner.py --pass PASS.fst --fail FAIL.fst --top TOP RTL...
```

`--json` gives the full report. For the repository's benchmarks:
`.venv/bin/python3 benchmarks/bench.py rca [NAME...]`.

- `root cause: X is 1, expected 0`: just before the first divergence, the logic driving X had the same
  inputs in both runs. The bug is in the lines listed below it.
- `an input of the design`: the runs had different stimulus. This says nothing about the RTL. Stop and say so.
- `UNPROVEN`: some inputs were not dumped. Get a full dump before blaming a line.

Look closer with the `wave-mcp` tools (`prepare_session`, then `sample_at_clock` or `signal_fanin`). Never
pass `after` to `diff_waveforms`: version 1.1.1 then misses signals that are wrong because they did not change.

## 2. Fix, then lint

Edit files under `rtl/` only. Formal runs stay blocked until the lint is clean:

```sh
.venv/bin/python3 core/hooks/stage0_governor.py lint --top TOP RTL...
```

## 3. Put the assertion through the firewall

Write an assertion that would have caught the bug, in an `.sva` file next to the design. No assumptions in it.

```sh
.venv/bin/python3 engines/wave_rca/sva_firewall.py audit --sva FILE.sva --top TOP --reset '!rst_n' RTL...
```

| Verdict | Meaning | What to do |
| --- | --- | --- |
| `TRUSTWORTHY` | reachable, holds to the depth, kills mutants | report it with its receipt hash |
| `VACUOUS` | the antecedent never happens, nothing was checked | rewrite the antecedent |
| `WEAK` | holds, but survives planted bugs | check data, not only control |
| `VIOLATED` | the design breaks it | on the buggy RTL this is the goal; on the fix, go back to 1 |

Exit status 2 means no verdict. It is not a pass. `TRUSTWORTHY` is bounded by the depth: do not call it proven.

## 4. Verify and hand over

1. The assertion must be `VIOLATED` on the old RTL and `TRUSTWORTHY` on the fix.
2. `.venv/bin/python3 engines/wave_rca/sva_firewall.py verify okf/receipts/SHA256.json` must print `ok`.
3. `.venv/bin/python3 benchmarks/bench.py report` renews the dashboard's data (about 90 s).
4. Call `show_dashboard` with `tab: "wave"`, the `benchmark` and the divergence `time`.
