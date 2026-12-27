---
name: accel-opt
description: >-
  Optimizes GPU and TPU kernel schedules with a fast yardstick kept honest by a clean-room simulator, a drift
  detector and an independent Victory Auditor. Use when asked to speed up an accelerator kernel or tiling, to
  check a claimed speedup, or when a result looks too good to be true.
---

# Two-loop accelerator optimization

Run everything from the repository root with `.venv/bin/python3`.

The yardstick is cheap and easy to fool. Only clean-room results steer the search, and only the auditor, which
uses workloads the search never saw, decides whether a speedup is real.

## 1. Run the campaign

```sh
.venv/bin/python3 engines/accel_opt/two_loop.py [gpu_simt_kernel] [tpu_mxu_tiling]
```

It replaces `work/accel_opt/campaign_results.json` with the benchmarks you named. Name none to get both.

## 2. Read the drift report

- `spearman` below 0.7: the yardstick no longer ranks like the clean room. More iterations will not help.
  Say so, and improve the model in the benchmark's `sim/proxy.cpp`. The golden reference pins that file, so a
  human has to renew the reference before the auditor accepts it.
- An outlier: the yardstick is far too optimistic about one candidate. Find out what it does not model.

The next iteration already sends twice as many candidates to the clean room.

## 3. Audit a candidate

The campaign audits its own finalists. For a candidate from elsewhere, write it as
`{"policy": {...}, "dispatch": []}` and state the speedup claimed for it:

```sh
.venv/bin/python3 engines/accel_opt/victory_auditor.py audit gpu_simt_kernel CANDIDATE.json --claim 12.5
```

| Verdict | Meaning |
| --- | --- |
| `TRUSTWORTHY` | bit-exact, all work done, claim reproduced, holds on held-out workloads; sealed receipt |
| `PROVISIONAL` | good, but a human has not installed the referees yet; no receipt |
| `REJECTED` | the reason names the failed checks |

A rejection is final for that candidate. Do not tune towards the auditor: leave the held-out workloads
unopened, and do not special-case known ones. `dispatch` rules that only help on shapes from the search are
caught by the `generalizes` check.

## 4. Report

- Quote the **held-out** speedup (`verified_speedup`). The search speedup is only what it was tuned on.
- Give the receipt hash. Check it with
  `.venv/bin/python3 engines/accel_opt/victory_auditor.py verify okf/receipts/SHA256.json`.
- The cheats marked `canary` were planted by the auditor to test itself. The search did not find them.
- Call `show_dashboard` with `tab: "accel"`.
