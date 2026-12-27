"""Trusted checker for proof graphs. No heuristics, no model: it believes nothing it is given.

    python3 engines/cpu_formal/tcb.py certify PROOF_GRAPH.json     exit 0 only if every check passes

However a graph was found, this decides whether it is a proof. It ignores every status in the file
and starts over:

    graph_sound    sources match their hashes, no reasoning in a circle, and every property reads
                   exactly as the graph says
    proof          each node holds in SymbiYosys, assuming only what it declares: by k-induction
                   (every cycle), or by bounded model checking (and then the receipt says how far)
    cover          each node's antecedent can happen in the full design
    bmc, mutation_kill   the sign-off audit of engine 1, on the full design without any lemma

Each target gets a signed and sealed receipt that core/okf/validator.py accepts if all of these pass.

Two things make a node cheaper to prove, and both only ever allow more behaviour than the real
design has. Proving a module on its own leaves its inputs unconstrained. A cut replaces a signal
by arbitrary values. So a proof carries over to the full design, but a counterexample may not.

What has to be trusted: this file, proof_graph.py, engine 1's elab.py, sva_lower.py and
sva_firewall.py, and the tools they call (slang, Yosys, SymbiYosys, Bitwuzla).
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import itertools
import json
import re
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from pyslang import ast

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "wave_rca")]
sys.path.append(str(HERE.parents[1] / "core" / "hooks"))
import hook_common as hc  # noqa: E402
import stage0_governor  # noqa: E402
import sva_firewall as fw  # noqa: E402
import toolchain  # noqa: E402
from elab import ElaborationError, elaborate, read_source  # noqa: E402
from proof_graph import BMC, NOW, PROVED, Graph, GraphError, Node  # noqa: E402
from sva_lower import Unsupported  # noqa: E402

WORKERS = 3  # solver runs at a time; each may need several hundred MB
TIMEOUT = 300  # seconds per run
# By default sby bypasses registers in front of an assumption. That would undo the delay which makes
# a `before` edge what it is, and let a `now` edge restrict the cycle after the one being proved:
# reasoning in a circle would then prove false claims.
OPTIONS = ("assume_early off",)

VIOLATED, UNPROVEN = fw.VIOLATED, "UNPROVEN"


class Rejected(Exception):
    """The graph is not something that could be checked, so there is no receipt."""


@dataclass(frozen=True)
class Result:
    verdict: str  # PASS, or FAIL, UNKNOWN, TIMEOUT, ... as sby reported it
    seconds: float
    depth: int
    trace: Optional[Path] = None  # counterexample, or the start of a failed induction

    @property
    def passed(self) -> bool:
        return self.verdict == "PASS"


@dataclass(frozen=True)
class Scope:
    """What the full design makes of one module."""

    params: dict
    paths: tuple  # hierarchical names of its instances
    contains: frozenset  # modules at or below it
    inputs: frozenset  # names of its input ports


def _path(source_file: str) -> Path:
    return (hc.ROOT / source_file).resolve()


class Checker:
    """Runs single checks for the nodes of one graph. Reads all sources once, when created."""

    def __init__(self, graph: Graph, work: Path):
        self.graph, self.work = graph, work
        self._runs = itertools.count(1)
        listed = [*graph.rtl, *graph.contracts.values(), *([graph.environment] if graph.environment else [])]
        for source in listed:
            path = _path(source.file)
            if not path.is_file() or stage0_governor.digest(path) != source.sha256:
                raise Rejected(f"{source.file} is not the file this graph is about")
        self.rtl = tuple(_path(s.file) for s in graph.rtl)
        self.files = {p.name: read_source(p) for p in self.rtl}
        if len(self.files) != len(self.rtl):
            raise Rejected("two RTL files have the same name")
        self._lint()
        try:
            self.scopes = self._scopes()
        except ElaborationError as exc:
            raise Rejected(f"the design does not elaborate: {exc}") from None
        self._harnesses: dict = {}
        self._points: dict = {}

    def _lint(self) -> None:
        toolchain.activate()
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            status = stage0_governor.lint([str(p) for p in self.rtl], self.graph.top, [], [])
        if status:
            raise Rejected(f"Stage-0 lint failed, so no solver was started\n{output.getvalue().strip()}")

    # -- the design

    def _scopes(self) -> dict:
        """Module name -> Scope. A lemma is proved once per module, so all instances must agree on
        parameters, and must get the clock and reset that its proof takes for granted."""
        graph = self.graph
        control = {graph.clock, *re.findall(r"[A-Za-z_]\w*", graph.reset)}
        found: dict = {}

        def walk(instance, path: str) -> set:
            name = instance.definition.name
            params = {p.name: str(int(p.value.value)) for p in instance.body.parameters if not p.isLocalParam}
            ports = {}
            for connection in instance.portConnections:
                expr = connection.expression
                named = isinstance(expr, ast.NamedValueExpression)
                ports[connection.port.name] = expr.symbol.name if named else None
            if path and any(ports.get(signal) != signal for signal in control):
                raise Rejected(f"{path}: {', '.join(sorted(control))} must be connected to ports of the same name")
            known, paths, below, inputs = found.get(name, (params, (), set(), set()))
            if known != params:
                raise Rejected(f"module {name} is used with different parameters, so one proof cannot cover it")
            inputs |= {p.name for p in instance.body.portList if p.direction == ast.ArgumentDirection.In}
            found[name] = (params, (*paths, path), below, inputs)

            def visit(scope, prefix: str) -> None:
                for member in scope:
                    if member.kind == ast.SymbolKind.Instance:
                        below.update(walk(member, f"{prefix}{member.name}"))
                    elif member.kind in (ast.SymbolKind.GenerateBlock, ast.SymbolKind.GenerateBlockArray):
                        raise Rejected("generate blocks are not supported by the compositional checker")
                    elif member.kind == ast.SymbolKind.InstanceArray:
                        raise Rejected("instance arrays are not supported by the compositional checker")

            visit(instance.body, f"{path}." if path else "")
            below.add(name)
            return below

        design = elaborate(self.files, graph.top, graph.params)
        try:
            walk(design.top, "")
        except (TypeError, ValueError):
            raise Rejected("a module has a parameter that is not an integer") from None
        return {m: Scope(params, paths, frozenset(below), frozenset(i)) for m, (params, paths, below, i) in found.items()}

    def job(self, node: Node) -> fw.Job:
        """Engine 1's description of the property, with its module as the top."""
        graph, at_top = self.graph, node.module == self.graph.top
        return fw.Job(
            rtl=self.rtl, top=node.module, reset=graph.reset, sva=_path(graph.contracts[node.module].file),
            label=node.label, params=self.scopes[node.module].params, depth=graph.bmc_depth, timeout=TIMEOUT,
            constraints=_path(graph.environment.file) if graph.environment and at_top else None,
        )  # fmt: skip

    def harness(self, node: Node) -> fw.Harness:
        """The lowered property. Engine 1 refuses contract files that assume or drive anything."""
        if node.id not in self._harnesses:
            if node.module not in self.scopes:
                raise Rejected(f"{node.id}: the design has no module {node.module}")
            job = self.job(node)
            try:
                design = elaborate(self.files, job.top, job.params)
                harness = fw.read_harness(job, design)
            except (ElaborationError, Unsupported, fw.AuditError) as exc:
                raise Rejected(f"{node.id}: {exc}") from None
            if harness.monitor.clock != self.graph.clock:
                raise Rejected(f"{node.id} is not clocked by {self.graph.clock}")
            file, syntax_node = design.module_syntax()
            self._points[node.module] = (file, syntax_node.endmodule.location.offset)
            self._harnesses[node.id] = harness
        return self._harnesses[node.id]

    # -- wiring

    def sources(self, top: str, use: list) -> dict:
        """The RTL with monitors added. `use` lists (node, statement), where the statement refers to
        {failed} and {exercised} and to a prefix {p} of its own. The first node is what the run is about."""
        added: dict = {}
        for n, (node, statement, declarations) in enumerate(use):
            harness, prefix = self.harness(node), f"tcb{n}"
            block = added.setdefault(node.module, [harness.helpers])
            block.append(declarations.replace("{p}", prefix))
            block.append(harness.monitor.verilog(prefix, statement.replace("{p}", prefix)))
        start = [self.harness(use[0][0]).reset]  # every run starts in reset, as the full design does
        if top == self.graph.top and self.graph.environment:
            start.append(self.harness(self.graph.targets[0]).environment)
        added.setdefault(top, []).extend(start)
        files = dict(self.files)
        for module in sorted(added, key=lambda m: self._points[m], reverse=True):  # keeps offsets valid
            files = fw.insert(files, self._points[module], "\n".join(added[module]))
        return files

    def run(self, name: str, mode: str, top: str, depth: int, use: list, cuts: Iterable = ()) -> Result:
        for node, *_ in use:
            # A statement in a module that is not part of the run would silently disappear.
            if node.module not in self.scopes[top].contains:
                raise Rejected(f"{node.id} cannot be used in a proof about {top}, which has no {node.module} in it")
        files = self.sources(top, use)
        script = [f"read_verilog -sv -formal rtl/{n}" for n in files]
        script += [f"chparam -set {k} {v} {top}" for k, v in self.scopes[top].params.items()]
        script += [f"hierarchy -check -top {top}", "proc", "flatten"]
        for cut in cuts:
            script += [f"select -assert-count 1 w:{cut}", f"cutpoint w:{cut}"]
        kind = "cover" if mode == "cover" else "assert"
        script += [f"select -assert-min 1 t:$check r:FLAVOR={kind} %i t:${kind} %u", f"prep -top {top}"]
        name = f"{next(self._runs):03d}_{name}"
        job = fw.Job(rtl=self.rtl, top=top, reset=self.graph.reset, sva=Path(), depth=depth, timeout=TIMEOUT)
        started = time.monotonic()
        try:
            verdict = fw.Prover(job, self.work).run(name, mode, {"rtl": files}, script, vcd=True, options=OPTIONS)
        except fw.AuditError as exc:
            raise Rejected(str(exc)) from None
        engine = self.work / name / "out" / "engine_0"
        traces = [engine / "trace.vcd", engine / "trace_induct.vcd"] if verdict != "PASS" else []
        trace = next((t for t in traces if t.is_file()), None)
        return Result(verdict, round(time.monotonic() - started, 1), depth, trace)

    # -- the three kinds of check

    def prove(self, node: Node, probes: Iterable = ()) -> Result:
        """Does the node hold, given what it assumes? `probes` are further (node, statement,
        declarations) for whoever wants to learn from a failure; `certify` has none."""
        use = [(node, "assert (!{failed});", "")]
        for assume in node.assumes:
            other = self.graph.nodes[assume.node]
            if assume.when == NOW:
                use.append((other, "assume (!{failed});", ""))
            else:
                use.append((other, "assume (!{p}_was); {p}_was = {failed};", "reg {p}_was = 0;"))
        mode = "bmc" if node.method == BMC else "prove"
        return self.run(f"prove_{node.label}", mode, node.prove_in, node.depth, [*use, *probes], node.cuts)

    def refute(self, node: Node, depth: int, probes: Iterable = ()) -> Result:
        """FAIL if the full design itself, with nothing cut or assumed, breaks the property."""
        use = [(node, "assert (!{failed});", ""), *probes]
        return self.run(f"refute_{node.label}", "bmc", self.graph.top, depth, use)

    def cover(self, nodes: Iterable) -> Result:
        """PASS if the antecedent of every node can be met in the full design."""
        use = [(node, "cover ({exercised});", "") for node in nodes]
        return self.run("cover", "cover", self.graph.top, self.graph.bmc_depth, use)


# ---------------------------------------------------------------------------------- certify


def certify(graph: Graph, work: Optional[Path] = None) -> list:
    """Check the whole graph and return one unsigned receipt per target, whatever the outcome.
    Updates the graph's statuses. Raises Rejected or GraphError if there is nothing to check."""
    graph.check()
    with contextlib.ExitStack() as stack:
        if work is None:
            work = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="tcb_")))
        checker = Checker(graph, work)
        for node in graph.nodes.values():
            if checker.harness(node).text != node.text:
                raise Rejected(f"{node.id} does not read as the graph claims: {checker.harness(node).text}")
        nodes = list(graph.nodes.values())
        pool = stack.enter_context(ThreadPoolExecutor(WORKERS))
        cover = checker.cover(nodes)
        results = dict(zip(graph.nodes, pool.map(checker.prove, nodes)))
        audits = [fw.audit(checker.job(target)) for target in graph.targets]

    refuted = {t.id for t, audit in zip(graph.targets, audits) if audit["checks"]["bmc"] == "FAIL"}
    graph.settle({key for key, result in results.items() if result.passed}, refuted)
    digest = hashlib.sha256(json.dumps(_claims(graph), sort_keys=True).encode()).hexdigest()
    receipts = []
    for target, audit in zip(graph.targets, audits):
        proved, bound = target.status == PROVED, graph.bound(target.id)
        checks = {
            **audit["checks"],
            "graph_sound": "PASS",
            "proof": "PASS" if proved else "FAIL",
            "cover": "PASS" if cover.passed and audit["checks"]["cover"] == "PASS" else "FAIL",
        }
        strength = "every cycle, by k-induction" if bound is None else f"the first {bound} cycles only (BOUNDED)"
        verdict, reason = audit["verdict"], audit["reason"]
        if verdict != VIOLATED and not proved:
            open_ = sorted(k for k, r in results.items() if not r.passed)
            verdict, reason = UNPROVEN, f"not established: {', '.join(open_)}"
        elif verdict == fw.TRUSTWORTHY and checks["cover"] == "FAIL":
            verdict, reason = fw.VACUOUS, "the antecedent of some lemma never happens in the full design"
        elif verdict == fw.TRUSTWORTHY:
            reason = f"proved for {strength}; {reason}"
        receipts.append(
            {
                **audit, "oracle": "formal_graph", "verdict": verdict, "reason": reason, "checks": checks,
                "proof": {
                    "strength": "UNBOUNDED" if bound is None else "BOUNDED", "cycles": bound, "graph_sha256": digest,
                    "contracts": {m: vars(s) for m, s in graph.contracts.items()},
                    "nodes": {
                        key: {
                            "status": graph.nodes[key].status, "result": result.verdict,
                            "method": graph.nodes[key].method, "depth": graph.nodes[key].depth,
                            "prove_in": graph.nodes[key].prove_in, "cuts": graph.nodes[key].cuts,
                            "assumes": [vars(a) for a in graph.nodes[key].assumes], "text": graph.nodes[key].text,
                        }
                        for key, result in results.items()
                    },
                },
            }
        )  # fmt: skip
    return receipts


def _claims(graph: Graph) -> dict:
    """The part of a graph that says what is proved and how, without outcomes or presentation."""
    data = graph.to_json()
    nodes = [{k: v for k, v in n.items() if k not in ("status", "evidence")} for n in data["nodes"]]
    return {**{k: v for k, v in data.items() if k not in ("mermaid", "history")}, "nodes": nodes}


def summary(receipt: dict) -> str:
    lines = [f"{receipt['verdict']:<12} {receipt['assertion']['label']}: {receipt['reason']}"]
    lines.append("             " + "  ".join(f"{name}={result}" for name, result in receipt["checks"].items()))
    for key, node in receipt["proof"]["nodes"].items():
        lines.append(f"             {node['status']:<12} {key} ({node['method']}, in {node['prove_in']})")
    if receipt["rtl_commit"] is None:
        lines.append("             the RTL differs from HEAD, so this receipt cannot back an OKF document")
    return "\n".join(lines)


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description="Trusted proof graph checker")
    commands = parser.add_subparsers(dest="action", required=True)
    cli = commands.add_parser("certify", help="re-check every node and issue receipts")
    cli.add_argument("graph", type=Path)
    cli.add_argument("--receipts", type=Path, help="store receipts here instead of where OKF looks for them")
    cli.add_argument("--work", type=Path, help="keep solver files in this new directory")
    args = parser.parse_args(argv)
    try:
        if args.work:
            args.work.mkdir(parents=True)
        receipts = certify(Graph.load(args.graph), args.work.resolve() if args.work else None)
        for receipt in receipts:
            print(summary(receipt))
            print(f"             receipt {fw.issue(receipt, args.receipts)}")
        return 0 if all(set(r["checks"].values()) == {"PASS"} for r in receipts) else 1
    except (Rejected, GraphError, fw.AuditError, toolchain.MissingTool, OSError) as exc:
        print(f"REJECTED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
