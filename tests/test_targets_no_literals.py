# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""No module outside ``hawk/targets`` names a target: the build, the package
step and the compile drivers read a row of ``TARGETS``, so a new target is a
new row and nothing else. A word is banned inside a string as well as alone."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import hawk

#: ``(file relative to the scanned root, literal)``: a site that cannot read a row, and why. A new entry is a design change, not a
#: test edit.
_PROSE = "a refusal that says 'host' as the English word for the host side (a host step, host memory), not as a target id: 20 sites, to be reworded at their owners"
ALLOWED: dict[tuple[str, str], str] = {
    ("hawk/graph.py", "arm"): "a member of a graph description node: the arm of a conditional, not a target",
    ("hawk/graph_builder.py", "arm"): "the generated source of a graph conditional calls its ``arm`` method: not a target",
    **{(f"hawk/{name}", "host"): _PROSE for name in (
        "collectives.py", "diff/program.py", "frameworks/cupy.py", "frameworks/warp.py", "graph.py",
        "retired.py", "runner.py", "runtime.py")},
}

#: the target ids and the wing names: a string that selects a target or a wing is read from its row, never spelled.
NAMES = ("cuda", "host", "x86", "arm", "cpu", "simt")


_WORD = re.compile(rf"\b(?:{'|'.join(NAMES)})\b")


def _docstrings(tree) -> set:
    """The ``id`` of every string node that is a docstring: prose, not a spelling the code acts on."""
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            first = node.body[0] if node.body else None
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                found.add(id(first.value))
    return found


def _hits():
    """Every string constant outside ``hawk/targets`` that holds a banned word as a whole word, as a target spelled in a path,
    a message or an option name (``"cuda.arch"``) as much as a bare one. Docstrings are prose and are not scanned."""
    root = Path(hawk.__file__).parent
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root)
        if rel.parts[0] == "targets":
            continue
        tree = ast.parse(path.read_text())
        prose = _docstrings(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in prose:
                for word in sorted(set(_WORD.findall(node.value))):
                    yield f"hawk/{rel}:{node.lineno}", (f"hawk/{rel}", word)


def test_no_target_or_facts_name_is_spelled_outside_the_targets_package():
    hits = list(_hits())
    stray = [where for where, key in hits if key not in ALLOWED]
    assert not stray, f"{len(stray)} target or wing name(s) spelled here; read the row instead: {stray}"
    stale = set(ALLOWED) - {key for _where, key in hits}
    assert not stale, f"stale allowance: {sorted(stale)}"
