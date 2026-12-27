"""Generates small, plausible RTL bugs inside an assertion's cone of influence.

A signal's distance is the number of assignments between it and the nearest signal that the
assertion observes. Mutants come nearest first, and at equal distance one per source line before
any line gets a second. Nearness matters: far upstream, a bug mostly changes when things happen,
which a property about what happens is right not to notice. Selection is deterministic.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Iterator

from pyslang import ast

from elab import Design, is_signal, symbols

_Op = ast.BinaryOperator
_SWAP = {
    _Op.LogicalAnd: "||", _Op.LogicalOr: "&&", _Op.BinaryAnd: "|", _Op.BinaryOr: "&", _Op.BinaryXor: "|",
    _Op.Equality: "!=", _Op.Inequality: "==", _Op.LessThan: "<=", _Op.LessThanEqual: "<",
    _Op.GreaterThan: ">=", _Op.GreaterThanEqual: ">", _Op.Add: "-", _Op.Subtract: "+", _Op.Multiply: "+",
    _Op.LogicalShiftLeft: ">>", _Op.LogicalShiftRight: "<<",
}  # fmt: skip
_JOINS = (_Op.LogicalAnd, _Op.LogicalOr, _Op.BinaryAnd, _Op.BinaryOr)
_NEGATIONS = (ast.UnaryOperator.LogicalNot, ast.UnaryOperator.BitwiseNot)


@dataclass(frozen=True)
class Mutant:
    file: str
    start: int
    end: int
    replacement: str
    operator: str
    line: int
    distance: int

    def apply(self, files: dict) -> dict:
        text = files[self.file]
        return {**files, self.file: text[: self.start] + self.replacement + text[self.end :]}

    def describe(self, files: dict) -> dict:
        """The change as a reader of the RTL would see it."""

        def excerpt(text: str, end: int) -> str:
            first = text.rfind("\n", 0, self.start) + 1
            last = text.find("\n", end)
            return " ".join(text[first:last].split())

        mutated = self.apply(files)[self.file]
        return {
            "file": self.file,
            "line": self.line,
            "operator": self.operator,
            "original": excerpt(files[self.file], self.end),
            "mutated": excerpt(mutated, self.start + len(self.replacement)),
        }


@dataclass(frozen=True)
class _Edit:
    where: tuple  # file, start, end
    replacement: str
    operator: str


class Cone:
    """Walks the elaborated design, recording who drives whom and where code could be broken."""

    def __init__(self, design: Design):
        self.design = design
        self.sources: dict = {}  # signal -> signals it is computed from
        self.lines: dict = {}  # signal -> {(file, line)} that drive it
        self.registers: set = set()
        self.edits: dict = {}  # _Edit -> signals it affects
        self._scope(design.top.body)

    # -- structure

    def _scope(self, scope) -> None:
        for member in scope:
            kind = member.kind
            if kind == ast.SymbolKind.Instance:
                self._instance(member)
            elif kind == ast.SymbolKind.GenerateBlock:
                if not member.isUninstantiated:
                    self._scope(member)
            elif kind == ast.SymbolKind.GenerateBlockArray:
                for entry in member.entries:
                    self._scope(entry)
            elif kind == ast.SymbolKind.ContinuousAssign:
                self._assignment(member.assignment, [])
            elif kind == ast.SymbolKind.ProceduralBlock:
                triggers = _triggers(member.body)
                self._statement(member.body, [], triggers)
            elif is_signal(member) and member.initializer is not None:
                self._drive({_key(member)}, [member.initializer], member.initializer)
                self._collect(member.initializer, {_key(member)})

    def _instance(self, instance) -> None:
        for connection in instance.portConnections:
            inner = getattr(connection.port, "internalSymbol", None)
            expr = connection.expression
            if inner is None or expr is None:
                continue
            if isinstance(expr, ast.AssignmentExpression):  # how slang represents an output connection
                outer = {_key(s) for s in assigned_symbols(expr.left)}
                self._drive(outer, [], expr.left)
                for target in outer:
                    self.sources[target].add(_key(inner))
            else:
                self._drive({_key(inner)}, [expr], expr)
                self._collect(expr, {_key(inner)})
        self._scope(instance.body)

    def _drive(self, targets: set, expressions: list, code) -> None:
        """`targets` are computed from `expressions` by the source text of `code`."""
        where = self.design.locate(code.sourceRange)
        for target in targets:
            self.sources.setdefault(target, set()).update(*map(_signals, expressions))
            if where is not None:
                line = self.design.files[where[0]].count("\n", 0, where[1]) + 1
                self.lines.setdefault(target, set()).add((where[0], line))

    # -- statements: each returns the signals assigned somewhere below it

    def _statement(self, stmt, conditions: list, triggers: set) -> set:
        kind = stmt.kind
        if kind == ast.StatementKind.Timed:
            return self._statement(stmt.stmt, conditions, triggers)
        if kind == ast.StatementKind.Block:
            return self._statement(stmt.body, conditions, triggers)
        if kind == ast.StatementKind.List:
            return set().union(*(self._statement(s, conditions, triggers) for s in stmt.list))
        if kind == ast.StatementKind.ForLoop:
            return self._statement(stmt.body, conditions, triggers)
        if kind == ast.StatementKind.Conditional:
            tests = [c.expr for c in stmt.conditions]
            resetting = set().union(*map(_signals, tests)) <= triggers
            # Reset values are a question of initialisation, not of the logic under audit.
            kept = dict(self.edits)
            targets = self._statement(stmt.ifTrue, conditions + tests, triggers)
            if resetting:
                self.edits = kept
            if stmt.ifFalse is not None:
                targets |= self._statement(stmt.ifFalse, conditions + tests, triggers)
            for test in tests if not resetting else ():
                self._edit(test, targets, "negate-condition", lambda text: f"!({text})")
                self._collect(test, targets)
            return targets
        if kind == ast.StatementKind.Case:
            branches = [item.stmt for item in stmt.items] + ([stmt.defaultCase] if stmt.defaultCase else [])
            targets = set().union(*(self._statement(b, conditions + [stmt.expr], triggers) for b in branches))
            self._collect(stmt.expr, targets)
            return targets
        if kind == ast.StatementKind.ExpressionStatement and isinstance(stmt.expr, ast.AssignmentExpression):
            return self._assignment(stmt.expr, conditions)
        return set()

    def _assignment(self, assign: ast.AssignmentExpression, conditions: list) -> set:
        targets = {_key(s) for s in assigned_symbols(assign.left)}
        self._drive(targets, [assign.right, *_indices(assign.left), *conditions], assign)
        if assign.isNonBlocking:
            self.registers |= targets
        self._collect(assign.right, targets)
        # An update that never happens. A blocking assignment can only be skipped this way if it
        # builds on the target's current value; otherwise the result would be a latch.
        held = self.design.text(assign.left.sourceRange)
        if held is not None and (assign.isNonBlocking or targets <= _signals(assign.right)):
            self._edit(assign.right, targets, "lost-update", lambda _: held)
        return targets

    # -- places to break an expression

    def _edit(self, expr, targets: set, operator: str, rewrite) -> None:
        where = self.design.locate(expr.sourceRange)
        if where is None:
            return
        old = self.design.files[where[0]][where[1] : where[2]]
        new = rewrite(old)
        if new != old:
            self.edits.setdefault(_Edit(where, new, operator), set()).update(targets)

    def _collect(self, expr, targets: set) -> None:
        """Record edits for `expr` and everything below it."""
        text = lambda e: self.design.text(e.sourceRange)  # noqa: E731
        if isinstance(expr, ast.ConversionExpression):
            self._collect(expr.operand, targets)
        elif isinstance(expr, ast.BinaryExpression):
            left, right = text(expr.left), text(expr.right)
            if left is None or right is None:
                return
            if expr.op in _SWAP:
                self._edit(expr, targets, "swap-operator", lambda _: f"({left} {_SWAP[expr.op]} {right})")
            if expr.op in _JOINS:
                self._edit(expr, targets, "drop-operand", lambda _: f"({left})")
                self._edit(expr, targets, "drop-operand", lambda _: f"({right})")
            self._collect(expr.left, targets)
            self._collect(expr.right, targets)
        elif isinstance(expr, ast.UnaryExpression):
            operand = text(expr.operand)
            if expr.op in _NEGATIONS and operand is not None:
                self._edit(expr, targets, "drop-negation", lambda _: f"({operand})")
            self._collect(expr.operand, targets)
        elif isinstance(expr, ast.ConditionalExpression):
            tests = [text(c.expr) for c in expr.conditions]
            left, right = text(expr.left), text(expr.right)
            if len(tests) == 1 and None not in (tests[0], left, right):
                self._edit(expr, targets, "swap-arms", lambda _: f"({tests[0]} ? {right} : {left})")
            for part in [*(c.expr for c in expr.conditions), expr.left, expr.right]:
                self._collect(part, targets)
        elif isinstance(expr, ast.UnbasedUnsizedIntegerLiteral):
            self._edit(expr, targets, "change-constant", lambda old: {"'0": "'1", "'1": "'0"}.get(old, old))
        elif isinstance(expr, ast.IntegerLiteral):
            self._edit(expr, targets, "change-constant", _nudge)
        elif isinstance(expr, (ast.ElementSelectExpression, ast.RangeSelectExpression)):
            self._collect(expr.value, targets)
        elif isinstance(expr, ast.ConcatenationExpression):
            for operand in expr.operands:
                self._collect(operand, targets)
        elif isinstance(expr, ast.CallExpression):
            for argument in expr.arguments:
                self._collect(argument, targets)


def _nudge(literal: str) -> str:
    """The integer literal one off, staying in range: 0 becomes 1, anything else goes down by one."""
    width, quote, rest = literal.partition("'")
    try:
        if not quote:
            value = int(literal.replace("_", ""))
            return str(value - 1 if value else 1)
        value = int(rest[1:].replace("_", ""), {"b": 2, "o": 8, "d": 10, "h": 16}[rest[0].lower()])
        return f"{width}'d{value - 1 if value else 1}"
    except (ValueError, KeyError):  # x and z digits, signed bases
        return literal


def _triggers(stmt) -> set:
    """Signals in an always_ff sensitivity list: the clock and any asynchronous reset."""
    if stmt.kind != ast.StatementKind.Timed:
        return set()
    timing = stmt.timing
    events = timing.events if isinstance(timing, ast.EventListControl) else [timing]
    return set().union(*(_signals(e.expr) for e in events if isinstance(e, ast.SignalEventControl)))


def _key(symbol) -> str:
    return symbol.hierarchicalPath


def _signals(expr) -> set:
    return {_key(s) for s in symbols(expr) if is_signal(s)}


def assigned_symbols(target) -> Iterator:
    """The variables an assignment target writes, not the ones that index it."""
    if isinstance(target, ast.ConcatenationExpression):
        for operand in target.operands:
            yield from assigned_symbols(operand)
    elif isinstance(target, (ast.ElementSelectExpression, ast.RangeSelectExpression, ast.MemberAccessExpression)):
        yield from assigned_symbols(target.value)
    elif isinstance(target, ast.ConversionExpression):
        yield from assigned_symbols(target.operand)
    elif isinstance(target, (ast.NamedValueExpression, ast.HierarchicalValueExpression)):
        yield target.symbol


def _indices(target) -> Iterator:
    """The expressions that select which part of its variables an assignment target writes."""
    if isinstance(target, ast.ConcatenationExpression):
        for operand in target.operands:
            yield from _indices(operand)
    elif isinstance(target, ast.ElementSelectExpression):
        yield target.selector
        yield from _indices(target.value)
    elif isinstance(target, ast.RangeSelectExpression):
        yield from (target.left, target.right)
        yield from _indices(target.value)
    elif isinstance(target, ast.MemberAccessExpression):
        yield from _indices(target.value)


def _distances(sources: dict, observed: set) -> dict:
    found = {name: 0 for name in observed}
    queue = deque(observed)
    while queue:
        name = queue.popleft()
        for source in sources.get(name, ()):
            if source not in found:
                found[source] = found[name] + 1
                queue.append(source)
    return found


def candidates(design: Design, observed: set) -> list:
    """Every mutant in the cone of `observed` (hierarchical names), best first."""
    cone = Cone(design)
    distances = _distances(cone.sources, observed)
    by_line: dict = {}
    for edit, targets in cone.edits.items():
        reached = [distances[t] for t in targets if t in distances]
        if not reached:
            continue
        name, start, end = edit.where
        line = design.files[name].count("\n", 0, start) + 1
        mutant = Mutant(name, start, end, edit.replacement, edit.operator, line, min(reached))
        by_line.setdefault((name, line), []).append(mutant)
    ranked = []
    for group in by_line.values():
        group.sort(key=lambda m: (m.distance, m.start, m.end, m.operator, m.replacement))
        ranked += enumerate(group)
    ranked.sort(key=lambda pair: (pair[1].distance, pair[0], pair[1].file, pair[1].line))
    return [mutant for _, mutant in ranked]
