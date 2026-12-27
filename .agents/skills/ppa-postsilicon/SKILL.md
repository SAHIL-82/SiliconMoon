---
name: ppa-postsilicon
description: >-
  Estimates what an RTL edit costs in area and logic depth within seconds (Yosys, before placement), and ranks
  the RTL drivers that can explain a failure of real silicon from a trace of at most 8 signals. Use before
  proposing any RTL change, for PPA questions, and for JTAG or trace-buffer captures of a failing chip.
---

# PPA gate and post-silicon localization

Run everything from the repository root with `.venv/bin/python3`. The `postsilicon-mcp` server offers the same
as tools: `compare_ppa`, `correlate_trace` and, for the benchmarks, `correlate_benchmark`.

## Gate an RTL edit on PPA

Keep a copy of the original files outside the design, then compare all files of both versions:

```sh
.venv/bin/python3 engines/ppa_postsilicon/ppa_proxy.py diff --top TOP --baseline OLD_RTL... --candidate NEW_RTL...
```

- Exit 0: neither area nor depth grew by more than 10 percent, and there is no new latch.
- Exit 1, `REGRESSION`: rework the edit. Do not raise `--max-increase` to get through.
- Exit 2: not measured (black box, combinational loop). Not a pass.

The numbers only compare two versions of one design. Do not quote them as area or timing.

## Localize a silicon failure

1. Get a capture as JSON or CSV: up to 8 signals, some pins and some from the trace buffer, one row per cycle,
   from before the first wrong output. `benchmarks/cpu_riscv_div_race/silicon/trace.json` is an example with 6.
2. Correlate it with the RTL the chip was made from. A reference capture of a good run leaves fewer suspects:

   ```sh
   .venv/bin/python3 engines/ppa_postsilicon/trace_correlator.py TRACE.json --top TOP --reference GOOD.json --rtl RTL...
   ```

3. Read the fault first:

   | Fault | Meaning |
   | --- | --- |
   | `DESIGN` | the chip does what the RTL says, and the RTL is wrong: go on |
   | `SILICON` | the chip contradicts its own netlist: no RTL edit will explain it, say so |
   | `INCONCLUSIVE` | too little was visible: ask for other signals, those next to the first suspects |

4. Start at rank 1. Exonerated signals are ruled out if a single driver is faulty. Suspects are not proven guilty.

## Fix and audit

Change the driver of the first suspect and nothing else, lint it
(`.venv/bin/python3 core/hooks/stage0_governor.py lint --top TOP RTL...`), then have the fix judged:

```sh
.venv/bin/python3 engines/ppa_postsilicon/fix_auditor.py audit cpu_riscv_div_race --candidate NEW_RTL...
```

A `TRUSTWORTHY` receipt says that the fix is in the right place, explains this one trace and is not bloated. It
does not say that the design is correct: sign that off with the `waveform-rca` or `cpu-formal` skill.

## Hand over

`.venv/bin/python3 engines/ppa_postsilicon/fix_auditor.py report` renews the dashboard's data. Then call
`show_dashboard` with `tab: "ppa"`, and `generate_walkthrough_artifact` for the packet with all four engines.
