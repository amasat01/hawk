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
    ("hawk/backends.py", "host"): "the roster's member that names the library entering host memory: the binding's word, not a target",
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


#: the reads by which hawk would branch on what kind of target a row is: the manifest's ``entry`` compared, or a helper or a host
#: id derived from it. Which library enters host memory, which target is built alone and which takes a device ordinal are the
#: binding's and the plan's answers; the row's ``entry`` is data hawk shows and never reads.
KIND_READS = re.compile(r"\.entry\s*[!=]=|\[\s*[\"']entry[\"']\s*\]\s*[!=]=|\bhost_entry\b|\bmakes_source\b|\bhost_id\b")

def kind_reads(root: Path):
    """``(file, line, enclosing function)`` of every read of a target's kind in the package at ``root``, docstrings and comments
    included: a mention there would be prose describing a branch the code makes."""
    for path in sorted(root.rglob("*.py")):
        rel = f"{root.name}/{path.relative_to(root)}"
        tree = ast.parse(path.read_text())
        owner = {}
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for line in range(node.lineno, node.end_lineno + 1):
                    owner[line] = node.name  # the walk reaches an inner function after its outer one
        for number, text in enumerate(path.read_text().splitlines(), start=1):
            if KIND_READS.search(text):
                yield rel, number, owner.get(number)


def test_hawk_reads_no_target_kind():
    hits = [f"{rel}:{line}" for rel, line, _function in kind_reads(Path(hawk.__file__).parent)]
    assert not hits, f"{len(hits)} read(s) of a target's kind; ask the binding or the plan instead: {hits}"
