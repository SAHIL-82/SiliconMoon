"""Counterexample-guided search for a proof graph.

    python3 engines/cpu_formal/cegar_loop.py BENCHMARK [--variant shipped|golden] [--out DIR]

The loop starts with the target alone, on a design whose abstracted signals may take any value, and
tries to prove every open node. When that fails, SymbiYosys leaves a trace. The question is then
whether it shows a bug or only says that the proof knows too little:

  1. The property is checked on the full design, with nothing abstracted or assumed: a target to
     the full depth, a lemma as far as the trace goes. A counterexample there is real. A target is then REFUTED and the search ends; a lemma was simply
     wrong and is dropped.
  2. Otherwise the trace cannot happen, as far as that check can see, and some invariant must rule
     it out. The candidates are the properties in the contract files. Each was watched during
     the failed run, so the trace itself says which ones it breaks. Those already proved
     are assumed, or if there are none, the first of the others, which has to be proved in turn.

If no candidate is broken by the trace, the search stops as INCONCLUSIVE and reports the trace: that
is the point where an engineer or a model has to write a new lemma into a contract file. The loop
never invents one, and nobody has to trust it: the resulting graph is judged by tcb.py.

Exit status: 0 certified, 1 refuted, 2 no conclusion.
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "benchmarks")]
import tcb  # noqa: E402
from bench import GOLDEN, SHIPPED, Bench, BenchError  # noqa: E402
from proof_graph import (  # noqa: E402
    BEFORE, BMC, LEMMA, NOW, REFUTED, TARGET, Assume, Graph, GraphError, Node, Source,
)  # fmt: skip

CERTIFIED, INCONCLUSIVE, UNCERTIFIED = "CERTIFIED", "INCONCLUSIVE", "UNCERTIFIED"
_PROPERTY = re.compile(r"^\s*(\w+)\s*:\s*assert\s+property\b", re.M)


@dataclass
class Outcome:
    verdict: str  # CERTIFIED, REFUTED, INCONCLUSIVE or UNCERTIFIED (the TCB disagreed)
    reason: str
    graph: Graph
    receipts: list = field(default_factory=list)


# ------------------------------------------------------------------------------------ traces


class Trace:
    """Signal values per solver step, from the VCD that yosys-smtbmc writes."""

    def __init__(self, path: Path):
        self._changes: dict = {}  # hierarchical name -> [(time, value)]
        codes: dict = {}
        scope: list = []
        time, marks = 0, []
        for line in path.read_text().splitlines():
            words = line.split()
            if not words:
                continue
            if words[0] == "$scope":
                scope.append(words[2])
            elif words[0] == "$upscope":
                scope.pop()
            elif words[0] == "$var":
                # The outermost scope is the module under proof.
                name = ".".join([*scope[1:], words[4].lstrip("\\")])
                codes.setdefault(words[3], []).append(name)
                self._changes.setdefault(name, [])
            elif line[0] == "#":
                time = int(line[1:])
                marks.append(time)
            elif line[0] in "01xz":
                self._record(codes, line[1:], time, line[0])
            elif line[0] in "bB" and len(words) == 2:
                self._record(codes, words[1], time, words[0][1:])
        steps = self._changes.get("smt_step") or [(t, "") for t in marks]
        self._starts = sorted({t for t, _ in steps})

    def _record(self, codes: dict, code: str, time: int, value: str) -> None:
        for name in codes.get(code, ()):
            self._changes[name].append((time, value))

    @property
    def length(self) -> int:
        return len(self._starts)

    def value(self, name: str, step: int) -> Optional[str]:
        """The value in binary, or None if the trace does not have the signal."""
        found = None
        for time, value in self._changes.get(name, ()):
            if time > self._starts[step]:
                break
            found = value
        return found

    def steps(self, name: str) -> list:
        """The steps in which a one-bit signal is 1."""
        return [s for s in range(self.length) if (self.value(name, s) or "").lstrip("0b") == "1"]


# -------------------------------------------------------------------------------------- loop


class Loop:
    def __init__(self, graph: Graph, pool: list, abstract: list, out: Path, bounded: bool = False):
        self.graph, self.out, self.bounded = graph, out, bounded
        self.abstract = abstract
        self._temporary = tempfile.TemporaryDirectory(prefix="cegar_")
        self.checker = tcb.Checker(graph, Path(self._temporary.name))
        self.passed: set = set()
        self.refuted: set = set()
        self.pool = {node.id: node for node in map(self._candidate, pool)}
        for node in graph.targets:
            node.text, node.cuts = self.checker.harness(node).text, list(abstract)

    def _candidate(self, node: Node) -> Node:
        """A lemma about a submodule is proved on that module alone, unless it only speaks about
        inputs. Then it is an assumption about the environment, which the full design must meet."""
        node.text = self.checker.harness(node).text
        spoken = set(re.findall(r"[A-Za-z_]\w*", " ".join(self.checker.harness(node).monitor.samples)))
        inputs = self.checker.scopes[node.module].inputs
        alone = node.module != self.graph.top and not spoken <= inputs
        node.prove_in = node.module if alone else self.graph.top
        node.cuts = [] if alone else list(self.abstract)
        return node

    # -- one iteration

    def _log(self, node: Node, result: tcb.Result, action: str, **more) -> None:
        self.graph.history.append(
            {"step": len(self.graph.history) + 1, "node": node.id, "result": result.verdict,
             "seconds": result.seconds, "action": action, **more}
        )  # fmt: skip

    def _probes(self, nodes: list) -> list:
        """Watch properties during a run: a probe is 1 in exactly the cycles in which its property
        fails. After the cycle that ends the run it is arbitrary."""
        return [
            (n, f"assume (cegar_{n.label} == {{failed}});", f"(* keep *) wire cegar_{n.label} = $anyseq;")
            for n in nodes
        ]

    def _watched(self, node: Node) -> list:
        """The node itself and every candidate that could be stated in its proof."""
        inside = self.checker.scopes[node.prove_in].contains
        known = [n for n in (*self.pool.values(), *self.graph.targets) if n.id not in self.refuted]
        return [node, *(n for n in known if n.module in inside and n.id != node.id)]

    def _failures(self, trace: Trace, node: Node, top: str) -> set:
        """The cycles in which a watched property fails in some instance of its module."""
        base = self.checker.scopes[top].paths[0]
        cycles: set = set()
        for path in self.checker.scopes[node.module].paths:
            if path == base or not base or path.startswith(f"{base}."):
                inner = path[len(base) :].lstrip(".")
                cycles.update(trace.steps(f"{inner}.cegar_{node.label}" if inner else f"cegar_{node.label}"))
        return cycles

    def _end(self, trace: Trace, node: Node, top: str) -> int:
        """The cycle in which the property under proof fails, which ends the run."""
        cycles = self._failures(trace, node, top)
        if not cycles:
            raise tcb.Rejected(f"the trace for {node.id} does not show it failing")
        return min(cycles)

    def _choose(self, node: Node, trace: Trace) -> list:
        """Candidates that rule the trace out, as edges that keep the graph sound: all that have
        passed already, as they cost nothing, or else the first of the others."""
        have = {a.node for a in node.assumes}
        passed, others = [], []
        end = self._end(trace, node, node.prove_in)
        for other in self._watched(node)[1:]:
            if other.id in have:
                continue
            circular = other.id in self.graph.nodes and node.id in self.graph.relies_on(other.id, (NOW,))
            if any(c < end or (c == end and not circular) for c in self._failures(trace, other, node.prove_in)):
                edge = Assume(other.id, BEFORE if circular else NOW)
                (passed if other.id in self.passed else others).append(edge)
        return passed or others[:1]

    def _keep(self, trace: Path, node: Node, kind: str) -> str:
        kept = self.out / f"{node.id}.{kind}.vcd"
        kept.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(trace, kept)
        return kept.name

    def _evidence(self, node: Node, trace: Path) -> dict:
        """What the property looks at, at the end of a real counterexample."""
        parsed = Trace(trace)
        cycle = self._end(parsed, node, self.graph.top)
        path = self.checker.scopes[node.module].paths[0]
        values = {
            name: parsed.value(f"{path}.{name}" if path else name, cycle)
            for name in self.checker.harness(node).observed
        }
        return {"trace": self._keep(trace, node, "counterexample"), "cycle": cycle,
                "signals": {k: v for k, v in values.items() if v is not None}}  # fmt: skip

    def _drop(self, node: Node) -> None:
        """Forget a wrong lemma, every proof that used it, and lemmas that nothing else needs."""
        graph = self.graph
        self.refuted.add(node.id)
        for user in graph.nodes.values():
            if any(a.node == node.id for a in user.assumes):
                user.assumes = [a for a in user.assumes if a.node != node.id]
                self.passed.discard(user.id)
        needed = set().union(*({t.id, *graph.relies_on(t.id)} for t in graph.targets))
        for key in set(graph.nodes) - needed:  # these may be proposed again later
            unused = graph.nodes.pop(key)
            unused.assumes, unused.evidence = [], {}
            self.passed.discard(key)

    def _attempt(self, node: Node) -> tuple:
        """Try to prove a node, and if that fails for the first time, to refute it. Runs in a
        thread, so it changes nothing."""
        result = self.checker.prove(node, self._probes(self._watched(node)))
        depth = 0
        if result.trace is not None and node.kind == TARGET:
            depth = self.graph.bmc_depth
        elif result.trace is not None and result.verdict == "FAIL":
            # The trace starts in reset: can the full design do this too? If instead only the
            # induction failed, it cannot fail this early, since the abstraction allows more (as long
            # as the lemmas it uses are true, and if one is not, this proof will be repeated).
            depth = min(self._end(Trace(result.trace), node, node.prove_in) + 2, self.graph.bmc_depth)
        if depth <= node.evidence.get("survived", 0) + 1:
            return result, None
        return result, self._refute(node, depth)

    def _refute(self, node: Node, depth: int) -> tcb.Result:
        return self.checker.refute(node, depth, self._probes([node]))

    def search(self, limit: int) -> tuple:
        """Returns (verdict, reason), the verdict being None if every node passed."""
        with ThreadPoolExecutor(tcb.WORKERS) as pool:
            for _ in range(limit):
                waiting = [n for n in self.graph.nodes.values() if n.id not in self.passed]
                if not waiting:
                    return None, "every node passed"
                given = [list(n.assumes) for n in waiting]
                # Outcomes are applied in order, so timing does not influence the graph.
                for node, assumed, attempt in zip(waiting, given, list(pool.map(self._attempt, waiting))):
                    if node.id not in self.graph.nodes or node.assumes != assumed:
                        continue  # a lemma it used has just been dropped
                    conclusion = self._learn(node, *attempt)
                    if conclusion:
                        return conclusion
        return INCONCLUSIVE, f"no proof after {limit} rounds"

    def _learn(self, node: Node, result: tcb.Result, real: Optional[tcb.Result]) -> Optional[tuple]:
        """Update the graph after an attempt. Returns (verdict, reason) if the search is over."""
        graph = self.graph
        full = graph.bmc_depth
        if result.passed:
            self.passed.add(node.id)
            self._log(node, result, "passed")
            return None
        if result.trace is None:
            self._log(node, result, "gave up")
            return INCONCLUSIVE, f"the solver gave no answer for {node.id} ({result.verdict})"
        choices = self._choose(node, Trace(result.trace))
        if not choices and real is None and node.evidence.get("survived", 0) < full - 1:
            real = self._refute(node, full)  # before asking for a new lemma: is this one even true?
        if real is not None and real.verdict == "FAIL":
            evidence = self._evidence(node, real.trace)
            if node.kind == TARGET:
                node.evidence = evidence
                self.refuted.add(node.id)
                self._log(node, real, "refuted", trace=evidence["trace"])
                return REFUTED, f"{node.id} fails in cycle {evidence['cycle']} on the full design"
            self._log(node, real, "dropped a wrong lemma", trace=evidence["trace"])
            self._drop(node)
            return None
        if real is not None:
            if not real.passed:
                return INCONCLUSIVE, f"the solver gave no answer for {node.id} on the full design ({real.verdict})"
            node.evidence["survived"] = real.depth - 1  # cycles

        if choices:
            for choice in choices:
                if choice.node not in graph.nodes:
                    graph.add(self.pool[choice.node])
                node.assumes.append(choice)
            self._log(node, result, "assumed", lemmas=[vars(c) for c in choices])
        elif self.bounded and node.method != BMC and result.verdict == "UNKNOWN":
            node.method, node.depth = BMC, full
            self._log(node, result, "settled for a bounded check")
        else:
            kept = self._keep(result.trace, node, "unexplained")
            node.evidence["trace"] = kept
            self._log(node, result, "no candidate explains the trace", trace=kept)
            return INCONCLUSIVE, f"no candidate lemma rules out {kept}; {node.id} needs a new one"
        return None

    def run(self, limit: int = 100) -> Outcome:
        with self._temporary:
            verdict, reason = self.search(limit)
        self.graph.settle(self.passed, self.refuted & set(self.graph.nodes))
        receipts: list = []
        if verdict is None:
            receipts = tcb.certify(self.graph)  # from scratch; also sets the final statuses
            bad = [r for r in receipts if r["verdict"] != tcb.fw.TRUSTWORTHY]
            verdict = UNCERTIFIED if bad else CERTIFIED
            reason = (bad or receipts)[0]["reason"]
        self.graph.save(self.out / "proof_graph.json")
        (self.out / "proof_graph.mmd").write_text(self.graph.mermaid())
        return Outcome(verdict, reason, self.graph, receipts)


# ------------------------------------------------------------------------------------- setup


def load(name: str, variant: str) -> tuple:
    """(graph with only the targets, candidate lemmas, signals to abstract) for a benchmark."""
    bench = Bench(name)
    config = bench.config
    formal = config["formal"]
    contracts = {module: bench.root / "sva" / f"{module}.sva" for module in formal["contracts"]}

    def source(path: Path) -> Source:
        return Source(tcb.fw._name(path), tcb.stage0_governor.digest(path))

    graph = Graph(
        top=config["top"], clock=config["clock"], reset=config["reset"],
        params={k: str(v) for k, v in formal["params"].items()}, rtl=[source(p) for p in bench.rtl(variant)],
        contracts={m: source(p) for m, p in contracts.items()}, bmc_depth=formal["depth"],
        environment=source(bench.referee("formal/constraints", "env.sva")) if formal.get("environment") else None,
    )  # fmt: skip
    pool = []
    for module, path in contracts.items():
        for label in _PROPERTY.findall(path.read_text()):
            kind = TARGET if f"{module}.{label}" in formal["targets"] else LEMMA
            node = Node(module, label, "", kind, prove_in=config["top"])
            graph.add(node) if kind == TARGET else pool.append(node)
    return graph, pool, formal["abstract"]


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description="Search for a compositional proof")
    parser.add_argument("benchmark")
    parser.add_argument("--variant", choices=(SHIPPED, GOLDEN), default=SHIPPED)
    parser.add_argument("--out", type=Path, help="default: work/cpu_formal/BENCHMARK/VARIANT")
    parser.add_argument("--receipts", type=Path, help="also sign and store the receipts in this directory")
    parser.add_argument("--allow-bounded", action="store_true", help="fall back to bounded checks, tagged as such")
    args = parser.parse_args(argv)
    out = args.out or tcb.hc.ROOT / "work" / "cpu_formal" / args.benchmark / args.variant
    try:
        outcome = Loop(*load(args.benchmark, args.variant), out, args.allow_bounded).run()
        for event in outcome.graph.history:
            lemmas = ", ".join(f"{a['node']} ({a['when']})" for a in event.get("lemmas", ()))
            print(f"{event['step']:>3} {event['result']:<8}{event['seconds']:>6}s  {event['node']}: {event['action']} {lemmas}")
        print(f"{outcome.verdict}: {outcome.reason}\n    {out / 'proof_graph.json'}")
        for receipt in outcome.receipts:
            print(tcb.summary(receipt))
            if args.receipts:
                print(f"    receipt {tcb.fw.issue(receipt, args.receipts)}")
    except (tcb.Rejected, GraphError, tcb.fw.AuditError, tcb.toolchain.MissingTool, BenchError, OSError) as exc:
        print(f"no conclusion: {exc}", file=sys.stderr)
        return 2
    return {CERTIFIED: 0, REFUTED: 1}.get(outcome.verdict, 2)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
