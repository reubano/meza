"""Check meza's structural rules.

Rules:
- Defined before use: module-level functions and classes must be defined before any
  module-level statement refers to them (mutual recursion between functions is allowed
  since no definition order can satisfy it).

  Ruff has no equivalent rule.

Usage:
    python helpers/astcheck.py PATH...

A PATH may be a file or a folder). Each violation is printed as ``path:line: message``.
The exit code is 1 if any.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from typing import Union
from collections.abc import Iterable, Iterator

DefNode = Union[ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef]
DEF_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def iter_py_files(paths: Iterable[str]) -> Iterator[Path]:
    """Walks the given paths for ``.py`` files.

    Args:
        paths: File or folder paths; folders are searched recursively.

    Yields:
        The python file paths, folders' contents in sorted order.
    """
    for name in paths:
        path = Path(name)

        if path.is_dir():
            yield from sorted(path.rglob("*.py"))
        else:
            yield path


def _loaded_names(node: ast.AST) -> Iterator[ast.Name]:
    """Every ``Name`` read anywhere inside ``node``."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
            yield sub


def _reaches(graph: dict[str, set[str]], start: str, goal: str) -> bool:
    """Whether ``goal`` is reachable from ``start`` in the reference graph."""
    seen: set[str] = set()
    todo = [start]
    found = False

    while todo and not found:
        name = todo.pop()
        found = name == goal

        if name not in seen:
            seen.add(name)
            todo.extend(graph.get(name, set()))

    return found


def check_order(tree: ast.Module) -> list[tuple[int, str]]:
    """Finds module-level references to functions or classes defined later.

    A function or class may refer to a later definition only when that definition refers
    back to it (mutual recursion).

    Args:
        tree: The parsed module.

    Returns:
        ``(line, message)`` pairs, one per offending reference.
    """
    defs: dict[str, int] = {}

    for node in tree.body:
        if isinstance(node, DEF_TYPES):
            defs.setdefault(node.name, node.lineno)

    graph: dict[str, set[str]] = {}

    for node in tree.body:
        if isinstance(node, DEF_TYPES):
            refs = {sub.id for sub in _loaded_names(node) if sub.id in defs}
            graph.setdefault(node.name, set()).update(refs)

    found: list[tuple[int, str]] = []

    for node in tree.body:
        owner = node.name if isinstance(node, DEF_TYPES) else ""

        for sub in _loaded_names(node):
            later = defs.get(sub.id, 0) > node.lineno
            cyclic = bool(owner) and _reaches(graph, sub.id, owner)

            if later and not cyclic:
                where = owner or "module statement"
                message = f"{where} uses {sub.id} before its definition"
                found.append((sub.lineno, f"{message} (line {defs[sub.id]})"))

    return found


def check_file(path: Path) -> list[str]:
    """Runs the check on one file.

    Args:
        path: The python file to check.

    Returns:
        ``path:line: message`` strings sorted by line.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found = sorted(check_order(tree))
    return [f"{path}:{line}: {message}" for line, message in found]


def main(argv: list[str]) -> int:
    """Checks every python file under the given paths.

    Args:
        argv: The command line arguments (file or folder paths).

    Returns:
        The exit code: 1 if any violation was found, else 0.
    """
    violations: list[str] = []

    for path in iter_py_files(argv):
        violations.extend(check_file(path))

    for line in violations:
        print(line)

    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
