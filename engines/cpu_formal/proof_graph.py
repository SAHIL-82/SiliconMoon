"""The proof graph: which properties are claimed, and which of them each proof may assume.

A node is one SVA property of one module, meaning "in the full design, every instance of that
module satisfies it in every cycle". It is a `target`, which is what the graph is for, or a
`lemma`, which only helps. An edge says that a node's proof assumes another node:

    now      assumed up to and including the cycle being proved
    before   assumed in earlier cycles only

Lemmas about a pipeline often need each other, and assuming them in a circle can prove anything.
It is sound when every circle contains a `before` edge: a violation in the earliest cycle would
then have to be caused by one in an even earlier cycle. So the `now` edges must form no cycle.

Status is never an input to a proof. `settle` derives it from the results of the checks:

    PROVED       its own check passed, and everything it rests on is PROVED
    CONDITIONAL  its own check passed, but something it rests on is not PROVED
    REFUTED      the full design, with no lemma assumed, has a counterexample
    PENDING      not settled
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Iterable, Optional

SCHEMA = "siliconmoon.proof_graph/1"
# Solver steps. Yosys samples clocked checks, so step n judges cycle n - 1 and a bounded run of depth
# d covers d - 1 cycles, the first of them in reset. A depth of 1 would check nothing.
MIN_DEPTH, MAX_DEPTH = 2, 20

PROVED, REFUTED, CONDITIONAL, PENDING = "PROVED", "REFUTED", "CONDITIONAL", "PENDING"
STATUSES = (PROVED, REFUTED, CONDITIONAL, PENDING)
TARGET, LEMMA = "target", "lemma"
NOW, BEFORE = "now", "before"
INDUCTION, BMC = "k_induction", "bmc"

_NAME = re.compile(r"[A-Za-z_]\w*")
_PATH = re.compile(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)*")


class GraphError(Exception):
    """The graph is malformed or its reasoning is unsound, whatever a solver might say."""


@dataclass(frozen=True)
class Assume:
    node: str
    when: str = NOW


@dataclass
class Node:
    module: str
    label: str
    text: str  # the property as written in the module's contract file
    kind: str = LEMMA
    prove_in: str = ""  # module proved on its own, inputs unconstrained; the design top or `module`
    method: str = INDUCTION
    depth: int = 10
    cuts: list = field(default_factory=list)  # signals of `prove_in` replaced by arbitrary values
    assumes: list = field(default_factory=list)  # of Assume
    status: str = PENDING
    evidence: dict = field(default_factory=dict)

    @property
    def id(self) -> str:
        return f"{self.module}.{self.label}"


@dataclass
class Source:
    file: str  # relative to the repository if inside it
    sha256: str


@dataclass
class Graph:
    top: str
    clock: str
    reset: str  # expression that is true in reset
    params: dict
    rtl: list  # of Source
    contracts: dict  # module -> Source of its properties and their helper logic
    bmc_depth: int  # for checks on the full design
    environment: Optional[Source] = None  # assumptions about the inputs of the full design
    nodes: dict = field(default_factory=dict)  # id -> Node
    history: list = field(default_factory=list)  # how the graph was found; informative only

    def add(self, node: Node) -> Node:
        if node.id in self.nodes:
            raise GraphError(f"duplicate node {node.id}")
        self.nodes[node.id] = node
        return node

    @property
    def targets(self) -> list:
        return [n for n in self.nodes.values() if n.kind == TARGET]

    # -- soundness

    def check(self) -> None:
        """Raise GraphError unless the graph is well formed and its reasoning is not circular."""
        if not self.targets:
            raise GraphError("the graph has no target")
        if type(self.bmc_depth) is not int or not MIN_DEPTH <= self.bmc_depth <= MAX_DEPTH:
            raise GraphError(f"bmc_depth must be between {MIN_DEPTH} and {MAX_DEPTH}")
        for key, node in self.nodes.items():
            if key != node.id or not _NAME.fullmatch(node.module) or not _NAME.fullmatch(node.label):
                raise GraphError(f"node {key!r} is not named after its module and label")
            for value, allowed in (
                (node.kind, (TARGET, LEMMA)), (node.method, (INDUCTION, BMC)), (node.status, STATUSES),
                (node.prove_in, (self.top, node.module)),
            ):  # fmt: skip
                if value not in allowed:
                    raise GraphError(f"{key}: {value!r} is not one of {', '.join(allowed)}")
            if node.kind == TARGET and node.module != self.top:
                raise GraphError(f"{key}: a target must be about the design top, {self.top}")
            if node.module not in self.contracts:
                raise GraphError(f"{key}: module {node.module} has no contract file")
            if type(node.depth) is not int or not MIN_DEPTH <= node.depth <= MAX_DEPTH:
                raise GraphError(f"{key}: depth must be between {MIN_DEPTH} and {MAX_DEPTH}")
            if not all(isinstance(c, str) and _PATH.fullmatch(c) for c in node.cuts):
                raise GraphError(f"{key}: a cut must be the hierarchical name of a signal")
            names = [a.node for a in node.assumes]
            for assume in node.assumes:
                if assume.node not in self.nodes:
                    raise GraphError(f"{key} assumes {assume.node}, which is not in the graph")
                if assume.when not in (NOW, BEFORE):
                    raise GraphError(f"{key}: an assumption holds {NOW!r} or {BEFORE!r}, not {assume.when!r}")
            if len(set(names)) != len(names):
                raise GraphError(f"{key} assumes the same node twice")
        cycle = self.unsound_cycle()
        if cycle:
            raise GraphError("circular reasoning without an induction step: " + " -> ".join(cycle))

    def unsound_cycle(self) -> Optional[list]:
        """A cycle of `now` edges, if there is one."""
        done: set = set()
        for start in self.nodes:
            path, stack = [], [(start, False)]
            while stack:
                key, leaving = stack.pop()
                if leaving:
                    done.add(path.pop())
                elif key in path:
                    return path[path.index(key) :] + [key]
                elif key not in done:
                    path.append(key)
                    stack.append((key, True))
                    stack += [(a.node, False) for a in self.nodes[key].assumes if a.when == NOW]
        return None

    def relies_on(self, key: str, when: Iterable = (NOW, BEFORE)) -> set:
        """Everything the proof of a node rests on, directly or not. Itself only if in a cycle."""
        found: set = set()
        waiting = [key]
        while waiting:
            fresh = {a.node for a in self.nodes[waiting.pop()].assumes if a.when in when} - found
            found |= fresh
            waiting += fresh
        return found

    # -- conclusions

    def settle(self, passed: set, refuted: set = frozenset()) -> None:
        """Set every status from the nodes whose own check passed and those with a counterexample.

        What remains after repeatedly dropping nodes that rest on something dropped is proved
        together: `check` has made sure that this is a valid induction over time.
        """
        self.check()
        proved = set(passed) - set(refuted)
        while True:
            broken = {k for k in proved if any(a.node not in proved for a in self.nodes[k].assumes)}
            if not broken:
                break
            proved -= broken
        for key, node in self.nodes.items():
            node.status = (
                REFUTED if key in refuted else PROVED if key in proved else CONDITIONAL if key in passed else PENDING
            )

    def bound(self, key: str) -> Optional[int]:
        """The number of cycles a proof covers, or None if unlimited. One bounded lemma bounds
        everything that rests on it."""
        nodes = [self.nodes[k] for k in {key, *self.relies_on(key)}]
        return min((n.depth - 1 for n in nodes if n.method == BMC), default=None)

    # -- storage

    def to_json(self) -> dict:
        data = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "nodes"}
        data["rtl"] = [asdict(s) for s in self.rtl]
        data["contracts"] = {m: asdict(s) for m, s in self.contracts.items()}
        data["environment"] = asdict(self.environment) if self.environment else None
        nodes = [{"id": n.id, **asdict(n), "bound": self.bound(n.id)} for n in self.nodes.values()]
        return {"schema": SCHEMA, **data, "nodes": nodes, "mermaid": self.mermaid()}

    @classmethod
    def from_json(cls, data: dict) -> "Graph":
        """Read a graph and check it. Derived fields are recomputed, never believed."""
        try:
            if data["schema"] != SCHEMA:
                raise GraphError(f"unknown schema {data['schema']!r}")
            graph = cls(
                **{f.name: data[f.name] for f in fields(cls) if f.name not in _NESTED},
                rtl=[Source(**s) for s in data["rtl"]],
                contracts={m: Source(**s) for m, s in data["contracts"].items()},
                environment=Source(**data["environment"]) if data["environment"] else None,
            )
            for item in data["nodes"]:
                item = {k: v for k, v in item.items() if k != "bound"}
                name = item.pop("id")
                node = graph.add(Node(**{**item, "assumes": [Assume(**a) for a in item["assumes"]]}))
                if name != node.id:
                    raise GraphError(f"node {name!r} is not named after its module and label")
        except (KeyError, TypeError, AttributeError) as exc:
            raise GraphError(f"not a proof graph: {type(exc).__name__}: {exc}") from None
        graph.check()
        return graph

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> "Graph":
        try:
            return cls.from_json(json.loads(path.read_text()))
        except ValueError:
            raise GraphError(f"{path.name} is not JSON") from None

    def mermaid(self) -> str:
        """The graph as a Mermaid flowchart, an arrow leading from each proof to what it assumes."""
        names = {key: f"n{i}" for i, key in enumerate(self.nodes)}
        lines = ["flowchart TD"]
        for module in dict.fromkeys(n.module for n in self.nodes.values()):
            lines.append(f'  subgraph {module}["{module}"]')
            for key, node in self.nodes.items():
                if node.module == module:
                    left, right = ("([", "])") if node.kind == TARGET else ("[", "]")
                    bound = self.bound(key)
                    status = node.status + (f" for {bound} cycles" if bound and node.status == PROVED else "")
                    lines.append(f'    {names[key]}{left}"{node.label}<br/>{status}"{right}:::{node.status}')
            lines.append("  end")
        for key, node in self.nodes.items():
            for assume in node.assumes:
                arrow = "-->" if assume.when == NOW else "-. earlier cycles .->"
                lines.append(f"  {names[key]} {arrow} {names[assume.node]}")
        lines += [
            "  classDef PROVED fill:#d3f2dc,stroke:#1a7f37,color:#0b3d1a",
            "  classDef REFUTED fill:#ffd9d6,stroke:#cf222e,color:#5c0a10",
            "  classDef CONDITIONAL fill:#fff1c2,stroke:#9a6700,color:#4a3200",
            "  classDef PENDING fill:#eaeef2,stroke:#6e7781,color:#24292f",
        ]
        return "\n".join(lines) + "\n"


_NESTED = ("rtl", "contracts", "environment", "nodes")
