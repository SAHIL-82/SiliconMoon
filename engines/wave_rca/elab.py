"""Elaborates in-memory SystemVerilog with slang, keeping byte offsets back into each file."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import pyslang
from pyslang import ast, parsing, syntax

# What Yosys predefines when it reads formal code. Both front ends must see the same text:
# otherwise an `ifdef FORMAL` block could hide an assumption from every check made here.
FORMAL_DEFINES = ("FORMAL=1", "YOSYS=1")


class ElaborationError(Exception):
    pass


def read_source(path: Path) -> str:
    """Source text in which one character is one byte, so that slang's offsets index it."""
    return path.read_bytes().decode("utf-8", "replace").encode("ascii", "replace").decode("ascii")


@dataclass
class Design:
    files: dict  # name -> text
    top: ast.InstanceSymbol
    trees: dict  # name -> SyntaxTree
    _compilation: ast.Compilation  # owns the memory behind `top`
    _sources: pyslang.SourceManager

    def position(self, location: pyslang.SourceLocation) -> Optional[tuple]:
        """(file, offset), or None if a macro or an include produced the text there."""
        if not self._sources.isFileLoc(location):
            return None
        name = self._sources.getRawFileName(location.buffer)
        return (name, location.offset) if name in self.files else None

    def locate(self, node_range: pyslang.SourceRange) -> Optional[tuple]:
        """(file, start, end) of a range, or None as for `position`."""
        start, end = self.position(node_range.start), self.position(node_range.end)
        return (*start, end[1]) if start and end and start[0] == end[0] else None

    def text(self, node_range: pyslang.SourceRange) -> Optional[str]:
        where = self.locate(node_range)
        return self.files[where[0]][where[1] : where[2]] if where else None

    def module_syntax(self) -> tuple:
        """(file, syntax node) of the top module's declaration."""
        node = self.top.definition.syntax
        return self.locate(node.sourceRange)[0], node


def elaborate(files: dict, top: str, params: dict, includes: tuple = ()) -> Design:
    sources = pyslang.SourceManager()
    preprocessor = parsing.PreprocessorOptions()
    preprocessor.predefines = list(FORMAL_DEFINES)
    preprocessor.additionalIncludePaths = [str(p) for p in includes]
    options = ast.CompilationOptions()
    options.topModules = {top}
    options.paramOverrides = [f"{name}={value}" for name, value in params.items()]
    bag = pyslang.Bag([preprocessor, options])

    compilation = ast.Compilation(bag)
    trees = {}
    for name, text in files.items():
        trees[name] = syntax.SyntaxTree.fromText(text, sources, name, name, bag)
        compilation.addSyntaxTree(trees[name])
    errors = [d for d in compilation.getAllDiagnostics() if d.isError()]
    if errors:
        raise ElaborationError(pyslang.DiagnosticEngine.reportAll(sources, errors[:5]).strip())
    instances = [i for i in compilation.getRoot().topInstances if i.name == top]
    if not instances:
        raise ElaborationError(f"no module named '{top}'")
    return Design(files, instances[0], trees, compilation, sources)


def symbols(expression: ast.Expression) -> Iterator[ast.ValueSymbol]:
    """Every variable, net or parameter an expression names."""
    found = []

    def visit(node) -> None:
        if isinstance(node, (ast.NamedValueExpression, ast.HierarchicalValueExpression)):
            found.append(node.symbol)

    expression.visit(visit)
    return iter(found)


def is_signal(symbol) -> bool:
    return symbol.kind in (ast.SymbolKind.Net, ast.SymbolKind.Variable)
