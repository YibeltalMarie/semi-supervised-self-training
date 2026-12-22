"""Automated ground-truth quarantine check (R-QUA-1, Section 3.2).

Works on the source code, so it also covers branches that a given run never executes:

1. No training-path module may reach ``measurement``, ``controls``, ``experiments`` or
   ``reporting`` through any chain of imports.
2. Only ``measurement`` and ``controls`` may import the Oracle.
3. Only ``data.splits`` and ``measurement.oracle`` may use ``read_labels``.

``tests/test_quarantine.py`` adds a behavioural check: scrambling the withheld labels must
leave every training decision unchanged.
"""

from __future__ import annotations

import ast
from pathlib import Path

PACKAGE = "selftrain"
TRAINING_PATH = ("data", "models", "training", "filters", "loop", "experiments.tuning")
FORBIDDEN = ("measurement", "controls", "experiments.runner", "reporting", "cli")
ORACLE = "measurement.oracle"
ORACLE_USERS = ("measurement", "controls")
LABEL_READERS = ("data.raw", "data.splits", ORACLE)


def _within(module: str, prefixes: tuple[str, ...]) -> bool:
    return any(module == p or module.startswith(p + ".") for p in prefixes)


def _module_name(path: Path, root: Path) -> str:
    parts = path.relative_to(root).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _imports(tree: ast.AST, modules: set[str]) -> set[str]:
    """Package-internal modules imported anywhere in ``tree``, including inside functions."""
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                raise ValueError("Relative imports are not allowed: the check cannot follow them")
            names = [node.module or ""]
            names += [f"{node.module}.{alias.name}" for alias in node.names]
        else:
            continue
        internal = (n.removeprefix(PACKAGE + ".") for n in names if n.startswith(PACKAGE + "."))
        found |= {n for n in internal if n in modules}
    return found


def _mentions(tree: ast.AST, name: str) -> bool:
    return any(
        (isinstance(n, ast.Name) and n.id == name)
        or (isinstance(n, ast.Attribute) and n.attr == name)
        or (isinstance(n, ast.alias) and n.name == name)
        for n in ast.walk(tree)
    )


def _path_to_forbidden(start: str, graph: dict[str, set[str]]) -> list[str] | None:
    stack, seen = [[start]], {start}
    while stack:
        path = stack.pop()
        if _within(path[-1], FORBIDDEN):
            return path
        for target in sorted(graph[path[-1]] - seen):
            seen.add(target)
            stack.append([*path, target])
    return None


def find_violations(root: Path | None = None) -> list[str]:
    """Return a description of every violation; an empty list means the check passed."""
    root = root or Path(__file__).parent
    trees = {
        _module_name(p, root): ast.parse(p.read_text(encoding="utf-8"))
        for p in sorted(root.rglob("*.py"))
    }
    graph = {name: _imports(tree, set(trees)) for name, tree in trees.items()}
    violations = []
    for name, tree in trees.items():
        if _within(name, TRAINING_PATH) and (chain := _path_to_forbidden(name, graph)):
            violations.append(f"training path reaches ground truth: {' -> '.join(chain)}")
        if ORACLE in graph[name] and not _within(name, ORACLE_USERS):
            violations.append(f"{name} imports the Oracle")
        if _mentions(tree, "read_labels") and name not in LABEL_READERS:
            violations.append(f"{name} uses read_labels")
    return violations
