"""Lowers concurrent SVA to a plain clocked monitor.

Open-source Yosys reads immediate assertions only, so a property is rewritten as a boolean
formula over sampled expressions at fixed distances from the start of an attempt. Any bounded
property can be written that way. The monitor remembers the last H + 1 samples, where H is the
property's horizon, and judges each attempt once all its cycles have been seen:

    assert property (@(posedge clk) disable iff (!rst_n) a ##1 b |=> c);
      attempt at t:  a[t] && b[t+1] -> c[t+2]        horizon 2

`disable iff` cancels an attempt only while its outcome is open (IEEE 1800-2017, 16.12). One that
fails in its first cycle has failed, even if it is disabled in the next. Formulas are therefore kept
in negation normal form, where reading every sample not taken yet as 0 answers "is this settled
already?". Like any other signal here, the disable condition is sampled at the clock edge.

The same walk yields the attempt's non-vacuity (IEEE 1800-2017, 16.14.8): whether every
antecedent on the way to an obligation matched. Covering that is the reachability check.

Unbounded operators, local variables, arguments, other clocks and anything else without an exact
translation raise Unsupported. Nothing is approximated.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from pyslang import ast

from elab import Design

MAX_ALTERNATIVES = 256
# System functions that Yosys implements with the meaning the standard gives them.
FUNCTIONS = frozenset(
    "$past $rose $fell $stable $changed $onehot $onehot0 $countones $signed $unsigned $clog2 $bits".split()
)

_Kind = ast.AssertionExprKind
_Binary = ast.BinaryAssertionOperator
_Unary = ast.UnaryAssertionOperator


class Unsupported(Exception):
    pass


@dataclass(frozen=True)
class Monitor:
    """One lowered property.

    `holds`, its negation `fails`, and `exercised` refer to samples as @index.offset@. Negation is
    applied to samples only.
    """

    clock: str
    disable: str
    samples: tuple
    holds: str
    fails: str
    exercised: str
    horizon: int

    @staticmethod
    def settled(formula: str, cycle: int) -> str:
        """The formula as far as it is known to be true from the samples up to `cycle`."""
        return re.sub(r"!?@\d+\.(\d+)@", lambda m: m.group() if int(m.group(1)) <= cycle else "1'b0", formula)

    def verilog(self, prefix: str, statement: str) -> str:
        """The monitor as Verilog. `statement` uses {failed} and {exercised}, which refer to the
        attempt that started `horizon` cycles ago."""
        top = self.horizon

        def history(match: re.Match) -> str:
            return f"{prefix}_s{match.group(1)}[{top - int(match.group(2))}]"

        def before_disable(*formulas: str) -> str:
            """All formulas are settled in some cycle up to which nothing was disabled."""
            cycles = sorted({int(t) for t in re.findall(r"\.(\d+)@", self.holds + self.exercised)})
            return _any(
                [_all([f"(&{prefix}_run[{top}:{top - t}])", *(self.settled(f, t) for f in formulas)]) for t in cycles]
            )

        names = {f"{prefix}_s{i}": f"|({expr}\n)" for i, expr in enumerate(self.samples)}
        names[f"{prefix}_run"] = f"!(|({self.disable}\n))"
        lines = [f"reg [{top}:0] {name} = 0;" for name in names]
        lines.append(f"always @(posedge {self.clock}) begin")
        lines += [f"  {name} = {{{name}, {expr}}};" for name, expr in names.items()]
        body = statement.format(
            failed=before_disable(self.fails),
            exercised=before_disable(self.exercised, _any([self.holds, self.fails])),
        )
        lines += ["  " + re.sub(r"@(\d+)\.(\d+)@", history, body), "end"]
        return "\n".join(lines) + "\n"


def _any(terms: list) -> str:
    return "(" + " || ".join(terms) + ")"


def _all(terms: list) -> str:
    return "(" + " && ".join(terms) + ")"


@dataclass(frozen=True)
class _Formula:
    """A formula and its negation, both with `!` in front of samples only."""

    yes: str
    no: str

    def __invert__(self) -> "_Formula":
        return _Formula(self.no, self.yes)


def _either(formulas: list) -> _Formula:
    return _Formula(_any([f.yes for f in formulas]), _all([f.no for f in formulas]))


def _both(formulas: list) -> _Formula:
    return ~_either([~f for f in formulas])


def _sampled(token: str) -> _Formula:
    return _Formula(token, f"!{token}")


def _matched(terms: tuple) -> _Formula:
    return _both([_sampled(token) for token in terms])


class _Lowering:
    def __init__(self, design: Design):
        self.design = design
        self.samples: dict = {}  # expression text -> index
        self.horizon = 0

    # -- boolean layer

    def expression(self, expr: ast.Expression) -> str:
        """Source text of a boolean expression that Yosys is known to read the same way."""

        def check(node) -> None:
            if isinstance(node, ast.CallExpression) and node.isSystemCall:
                if node.subroutineName not in FUNCTIONS:
                    raise Unsupported(f"{node.subroutineName} in a property")
                if node.subroutineName == "$past" and len(node.arguments) > 2:
                    raise Unsupported("$past with a gating or clocking argument")
            elif isinstance(node, ast.HierarchicalValueExpression):
                raise Unsupported("hierarchical reference; audit the property with that module as the top")
            elif isinstance(node, ast.AssertionInstanceExpression):
                raise Unsupported("a sequence or property used as a value")

        problem: list = []

        def visit(node) -> None:  # an exception must not unwind through slang's C++ visitor
            try:
                check(node)
            except Unsupported as exc:
                problem.append(exc)

        expr.visit(visit)
        if problem:
            raise problem[0]
        text = self.design.text(expr.sourceRange)
        if text is None:
            raise Unsupported("macro inside a property")
        return text

    def sample(self, expr: ast.Expression, at: int) -> str:
        index = self.samples.setdefault(self.expression(expr), len(self.samples))
        self.horizon = max(self.horizon, at)
        return f"@{index}.{at}@"

    # -- sequence layer: the ways to match, each as (samples that must hold, last cycle)

    def sequence(self, seq: ast.AssertionExpr, at: int) -> list:
        matches = self._sequence(seq, at)
        if len(matches) > MAX_ALTERNATIVES:
            raise Unsupported(f"a sequence with more than {MAX_ALTERNATIVES} ways to match")
        return matches

    def _sequence(self, seq: ast.AssertionExpr, at: int) -> list:
        if seq.kind == _Kind.Simple:
            if isinstance(seq.expr, ast.AssertionInstanceExpression):
                body = _instance_body(seq.expr)
                once = lambda start: self.sequence(body, start)  # noqa: E731
            else:
                once = lambda start: [((self.sample(seq.expr, start),), start)]  # noqa: E731
            return self._repeat(once, seq.repetition, at)
        if seq.kind == _Kind.SequenceConcat:
            matches = [((), at)]
            for position, element in enumerate(seq.elements):
                low, high = _bounds(element.delay)
                matches = [
                    (terms + more, end)
                    for terms, previous in matches
                    for delay in range(low, high + 1)
                    for more, end in self.sequence(element.sequence, previous + delay)
                ]
                if len(matches) > MAX_ALTERNATIVES:
                    raise Unsupported(f"a sequence with more than {MAX_ALTERNATIVES} ways to match")
            return matches
        if seq.kind == _Kind.StrongWeak:
            return self.sequence(seq.expr, at)
        if seq.kind == _Kind.Binary:
            if seq.op == _Binary.Throughout:
                return [
                    (terms + tuple(self.sample(seq.left.expr, t) for t in range(at, end + 1)), end)
                    for terms, end in self.sequence(seq.right, at)
                ]
            if seq.op == _Binary.Or:
                return self.sequence(seq.left, at) + self.sequence(seq.right, at)
            if seq.op in (_Binary.And, _Binary.Intersect):
                return [
                    (left + right, max(left_end, right_end))
                    for left, left_end in self.sequence(seq.left, at)
                    for right, right_end in self.sequence(seq.right, at)
                    if seq.op == _Binary.And or left_end == right_end
                ]
        raise Unsupported(f"{_describe(seq)} in a sequence")

    def _repeat(self, once, repetition: Optional[ast.SequenceRepetition], at: int) -> list:
        if repetition is None:
            return once(at)
        if repetition.kind != ast.SequenceRepetition.Kind.Consecutive:
            raise Unsupported("goto or non-consecutive repetition")
        low, high = _bounds(repetition.range)
        if low == 0:
            raise Unsupported("a repetition that can match nothing ([*0])")
        matches: list = []
        partial = [((), at - 1)]
        for count in range(1, high + 1):
            partial = [(terms + more, end) for terms, last in partial for more, end in once(last + 1)]
            if len(partial) + len(matches) > MAX_ALTERNATIVES:
                raise Unsupported(f"a sequence with more than {MAX_ALTERNATIVES} ways to match")
            if count >= low:
                matches += partial
        return matches

    # -- property layer: (formula, when it is exercised)

    def property(self, prop: ast.AssertionExpr, at: int) -> tuple:
        if prop.kind == _Kind.Simple and isinstance(prop.expr, ast.AssertionInstanceExpression):
            if prop.repetition is None:
                return self.property(_instance_body(prop.expr), at)
        elif prop.kind == _Kind.Conditional:
            condition = _sampled(self.sample(prop.condition, at))
            then, exercised = self.property(prop.ifExpr, at)
            holds, exercised = _either([~condition, then]), _all([condition.yes, exercised])
            if prop.elseExpr is not None:
                other, other_exercised = self.property(prop.elseExpr, at)
                holds = _both([holds, _either([condition, other])])
                exercised = _any([exercised, _all([condition.no, other_exercised])])
            return holds, exercised
        elif prop.kind == _Kind.Unary:
            return self._unary(prop, at)
        elif prop.kind == _Kind.Binary and prop.op not in (_Binary.Throughout, _Binary.Intersect):
            return self._binary(prop, at)
        # A sequence used as a property: some way of matching must succeed.
        matches = self.sequence(prop, at)
        if not matches:
            raise Unsupported("a sequence that can never match")
        return _either([_matched(terms) for terms, _ in matches]), "1'b1"

    def _unary(self, prop: ast.UnaryAssertionExpr, at: int) -> tuple:
        if prop.op == _Unary.Not:
            holds, exercised = self.property(prop.expr, at)
            return ~holds, exercised
        if prop.op in (_Unary.NextTime, _Unary.SNextTime):
            return self.property(prop.expr, at + (_bounds(prop.range)[0] if prop.range else 1))
        if prop.range is None:
            raise Unsupported(f"unbounded {_describe(prop)}")
        low, high = _bounds(prop.range)
        steps = [self.property(prop.expr, at + n) for n in range(low, high + 1)]
        join = _both if prop.op in (_Unary.Always, _Unary.SAlways) else _either
        return join([holds for holds, _ in steps]), _any([exercised for _, exercised in steps])

    def _binary(self, prop: ast.BinaryAssertionExpr, at: int) -> tuple:
        op = prop.op
        gap = {
            _Binary.OverlappedImplication: 0, _Binary.OverlappedFollowedBy: 0,
            _Binary.NonOverlappedImplication: 1, _Binary.NonOverlappedFollowedBy: 1,
        }.get(op)  # fmt: skip
        if gap is not None:
            holds, exercised = [], []
            for terms, end in self.sequence(prop.left, at):
                after, after_exercised = self.property(prop.right, end + gap)
                matched = _matched(terms)
                implication = op in (_Binary.OverlappedImplication, _Binary.NonOverlappedImplication)
                holds.append(_either([~matched, after]) if implication else _both([matched, after]))
                exercised.append(_all([matched.yes, after_exercised]))
            if not holds:
                raise Unsupported("an antecedent that can never match")
            return (_both if implication else _either)(holds), _any(exercised)
        if op not in (_Binary.And, _Binary.Or, _Binary.Iff, _Binary.Implies):
            raise Unsupported(f"{_describe(prop)}")
        left, left_exercised = self.property(prop.left, at)
        right, right_exercised = self.property(prop.right, at)
        if op == _Binary.Implies:
            return _either([~left, right]), _all([left.yes, left_exercised, right_exercised])
        if op == _Binary.Iff:
            holds = _either([_both([left, right]), _both([~left, ~right])])
        else:
            holds = (_both if op == _Binary.And else _either)([left, right])
        return holds, _any([left_exercised, right_exercised])


def _describe(expr: ast.AssertionExpr) -> str:
    return f"{expr.op.name}" if hasattr(expr, "op") else f"{expr.kind.name}"


def _bounds(span: ast.SequenceRange) -> tuple:
    if span.max is None:
        raise Unsupported("an unbounded range ($), which no bounded check can settle")
    return span.min, span.max


def _instance_body(instance: ast.AssertionInstanceExpression) -> ast.AssertionExpr:
    if instance.arguments or instance.localVars or instance.isRecursiveProperty:
        raise Unsupported("a property or sequence with arguments, local variables or recursion")
    return instance.body


def lower(design: Design, spec: ast.AssertionExpr) -> Monitor:
    clock, disable = None, "1'b0"
    lowering = _Lowering(design)
    while True:
        if spec.kind == _Kind.Clocking:
            event = spec.clocking
            if (
                clock is not None
                or not isinstance(event, ast.SignalEventControl)
                or event.edge != ast.EdgeKind.PosEdge
                or event.iffCondition is not None
                or not isinstance(event.expr, ast.NamedValueExpression)
            ):
                raise Unsupported("any clocking other than a single @(posedge signal)")
            clock, spec = event.expr.symbol.name, spec.expr
        elif spec.kind == _Kind.DisableIff:
            disable, spec = lowering.expression(spec.condition), spec.expr
        elif spec.kind == _Kind.Simple and isinstance(spec.expr, ast.AssertionInstanceExpression) and not spec.repetition:
            spec = _instance_body(spec.expr)
        else:
            break
    if clock is None:
        raise Unsupported("a property without its own @(posedge ...) clock")
    holds, exercised = lowering.property(spec, 0)
    return Monitor(clock, disable, tuple(lowering.samples), holds.yes, holds.no, exercised, lowering.horizon)
