---
name: cpu-formal
description: >-
  Proves properties of pipelined CPU RTL by splitting them into an assume-guarantee proof graph, refining it
  from counterexamples (CEGAR), and certifying it with a trusted checker. Use when a proof is too large for one
  solver run, when a processor property needs an unbounded proof, or to read or repair a proof_graph.json.
---

# Compositional CPU proofs

Run everything from the repository root with `.venv/bin/python3`.

The search is free to be wrong, because it is not believed. Only `tcb.py`, which starts over from the
sources, turns a graph into a result.

## 1. Search for a graph

```sh
.venv/bin/python3 engines/cpu_formal/cegar_loop.py cpu_ooo_pipeline --variant shipped
```

`--variant golden` takes the fixed RTL. The graph goes to `work/cpu_formal/BENCHMARK/VARIANT/proof_graph.json`,
with a Mermaid drawing beside it.

| Exit | Outcome | What to do |
| --- | --- | --- |
| 0 | `CERTIFIED` | continue with 3 |
| 1 | `REFUTED`: the full design has a counterexample | a real bug: read the VCD named in the graph, fix the RTL |
| 2 | `INCONCLUSIVE` or `UNCERTIFIED` | continue with 2 |

## 2. Add the missing lemma

The loop picks lemmas from the contract files and never invents one. When it is inconclusive:

1. Open the trace it names. It starts in a state that the real design cannot reach.
2. Say in one sentence why that state is impossible. That is the lemma.
3. Add it as a labelled `assert property` to the contract of the module it is about, in the benchmark's
   `sva/` directory. Prefer the smallest module that can prove it on its own.
4. Search again. A lemma that is false on the full design is dropped, with a counterexample.

Never add an `assume` to a contract, and never edit `proof_graph.json` by hand.

Two lemmas may rely on each other only if one edge of the circle is `before` (assumed in earlier cycles).
A circle of `now` edges can prove anything, and is rejected.

## 3. Certify

```sh
.venv/bin/python3 engines/cpu_formal/tcb.py certify work/cpu_formal/cpu_ooo_pipeline/golden/proof_graph.json
```

This re-proves every node, checks that every antecedent can happen, and runs the mutation audit on the full
design. Exit status 0 with `TRUSTWORTHY` and a receipt is the only outcome to report as proven.

- `BOUNDED` in the reason: say for how many cycles.
- `REJECTED`: a source changed or the reasoning is circular. Search again.
- `PROVED` in the graph without a receipt is a claim of the search. Report it as unverified.

## 4. Hand over

Call `show_dashboard` with `tab: "formal"`. The graph must be shown as `SEALED`.
