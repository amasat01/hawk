# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""No test file uses a spelling hawk refuses, whatever its marks: a row that runs only on a device, or skips where a
toolchain is absent, is read here on any machine, so a rename cannot pass over it.

The refused keywords are read from hawk's own refusals (each ``refuse_moved_keywords`` table, by the entry it names),
and the retired names from ``hawk.retired``. A call is checked when it names the entry, or a test helper that hands its
``**options`` to the entry. A retired name counts where it is reached through the module that refused it; an old sentence
counts where a test pins it (``match=``). A use inside ``pytest.raises`` or a lambda (a trigger handed to one) is a refusal
row and is not counted, and neither is the retired table's own test."""

from __future__ import annotations

import ast
from pathlib import Path
import re

import hawk
from hawk import retired

_PACKAGE = Path(hawk.__file__).parent
_TESTS = Path(__file__).parent
#: the precision and sink contract words hawk refuses, by the rows that refuse them
_RETIRED_PRECISION = ("banded",)
#: the description values the build wrote before and writes under another name now
_RETIRED_DESCRIPTION_WORDS = ("band_partial",)
#: the sentence words hawk no longer says
_RETIRED_SENTENCES = re.compile(r"\blane sets?\b")


def _module_tuples(tree: ast.Module) -> dict:
    """``{name: tuple of strings}`` of the module-level tuples of string constants."""
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Tuple):
            words = [
                e.value
                for e in node.value.elts
                if isinstance(e, ast.Constant) and isinstance(e.value, str)
            ]
            if len(words) == len(node.value.elts):
                found.update(
                    {
                        t.id: tuple(words)
                        for t in node.targets
                        if isinstance(t, ast.Name)
                    }
                )
    return found


def _words(node: ast.AST, tuples: dict) -> set:
    """The keyword names a refusal table states: a dict literal, a dict built over a tuple, or ``dict.fromkeys``."""
    if isinstance(node, ast.Dict):
        words = {k.value for k in node.keys if isinstance(k, ast.Constant)}
        for key, value in zip(node.keys, node.values):
            if key is None:
                words |= _words(value, tuples)
        return words
    if isinstance(node, ast.DictComp):
        source = node.generators[0].iter
    elif isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "fromkeys":
        source = node.args[0]
    else:
        return set()
    if isinstance(source, ast.Name):
        return set(tuples.get(source.id, ()))
    return {e.value for e in getattr(source, "elts", ()) if isinstance(e, ast.Constant)}


def _entry_of(owner: ast.AST, enclosing: str) -> str:
    """The name a caller types for the entry a refusal names: the last word of ``hawk.build`` is ``build``."""
    if isinstance(owner, ast.Constant):
        return owner.value.rsplit(".", 1)[-1]
    tail = (
        owner.values[-1] if isinstance(owner, ast.JoinedStr) and owner.values else None
    )
    if isinstance(tail, ast.Constant) and "." in tail.value:
        return tail.value.rsplit(".", 1)[-1]
    return enclosing


def refused_keywords() -> dict:
    """``{entry name: keywords it refuses by name}`` over every refusal table of hawk."""
    refused: dict = {}
    for path in sorted(_PACKAGE.rglob("*.py")):
        tree = ast.parse(path.read_text())
        tuples = _module_tuples(tree)
        for function in ast.walk(tree):
            if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for call in ast.walk(function):
                if (
                    isinstance(call, ast.Call)
                    and getattr(call.func, "id", "") == "refuse_moved_keywords"
                ):
                    entry = _entry_of(call.args[0], function.name)
                    refused.setdefault(entry, set()).update(
                        _words(call.args[2], tuples)
                    )
    return refused


#: the retired table's own test, which reaches every retired name on purpose
_TABLE_TEST = "test_surface_names.py"


def _retired_names() -> dict:
    """``{module: names it refuses}``: what a test may not reach through that module."""
    return {
        "hawk": set(retired.RETIRED_NAMES),
        "hawk.ext": set(retired.RETIRED_EXT_NAMES),
        "hawk.artifact": {"build_one", "build_bundle"},
        "hawk.geometry": {"PLANES"},
    }


def _dotted(node: ast.AST) -> str:
    """``hawk.ext`` for the expression ``hawk.ext``; empty for anything that is not a dotted name."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        head = _dotted(node.value)
        return f"{head}.{node.attr}" if head else ""
    return ""


def _exempt_nodes(tree: ast.AST) -> set:
    """The ids of the nodes under a ``pytest.raises`` block or a lambda: refusal rows and their triggers."""
    exempt = set()
    for node in ast.walk(tree):
        refusal = isinstance(node, ast.With) and any(
            isinstance(item.context_expr, ast.Call)
            and getattr(item.context_expr.func, "attr", "") in ("raises", "warns")
            for item in node.items
        )
        if refusal or isinstance(node, ast.Lambda):
            exempt |= {id(part) for part in ast.walk(node)}
    return exempt


def _name_of(func: ast.AST) -> str:
    return getattr(func, "attr", getattr(func, "id", ""))


def _forwarders(tree: ast.AST, refused: dict) -> dict:
    """``{helper name: entry}`` for each test helper that hands its ``**options`` to an entry that refuses keywords."""
    found = {}
    for function in ast.walk(tree):
        if isinstance(function, ast.FunctionDef) and function.args.kwarg is not None:
            options = function.args.kwarg.arg
            for call in ast.walk(function):
                if (
                    isinstance(call, ast.Call)
                    and _name_of(call.func) in refused
                    and any(
                        k.arg is None and getattr(k.value, "id", "") == options
                        for k in call.keywords
                    )
                ):
                    found[function.name] = _name_of(call.func)
    return found


def _sites(path: Path, refused: dict, names: dict, forwarded: dict) -> list:
    tree = ast.parse(path.read_text())
    exempt = _exempt_nodes(tree)
    entries = {
        **{entry: entry for entry in refused},
        **forwarded,
        **_forwarders(tree, refused),
    }
    found = []
    for node in ast.walk(tree):
        where = f"{path.relative_to(_TESTS)}:{getattr(node, 'lineno', 0)}"
        if (
            isinstance(node, ast.keyword)
            and node.arg == "match"
            and _RETIRED_SENTENCES.search(str(getattr(node.value, "value", "")))
        ):
            found.append(f"{where}: match={node.value.value[:60]!r}")
        if id(node) in exempt:
            continue
        if isinstance(node, ast.Call) and _name_of(node.func) in entries:
            entry = entries[_name_of(node.func)]
            found += [
                f"{where}: {entry}({k.arg}=)"
                for k in node.keywords
                if k.arg in refused[entry]
            ]
        if (
            isinstance(node, ast.keyword)
            and node.arg in ("precision", "contract")
            and getattr(node.value, "value", None) in _RETIRED_PRECISION
        ):
            found.append(f"{where}: {node.arg}={node.value.value!r}")
        if isinstance(node, ast.Constant) and node.value in _RETIRED_DESCRIPTION_WORDS:
            found.append(f"{where}: {node.value!r}")
        if isinstance(node, ast.Attribute) and node.attr in names.get(
            _dotted(node.value), ()
        ):
            found.append(f"{where}: {_dotted(node)}")
        if isinstance(node, ast.Attribute) and node.attr == "lane_space":
            found.append(f"{where}: .lane_space")
        if isinstance(node, ast.ImportFrom) and node.module in names:
            found += [
                f"{where}: from {node.module} import {a.name}"
                for a in node.names
                if a.name in names[node.module]
            ]
    return found


def _helper_forwarders(refused: dict) -> dict:
    """The forwarding helpers of the shared test modules (``_*.py``), which other test files call by attribute."""
    found = {}
    for path in sorted(_TESTS.rglob("_*.py")):
        found.update(_forwarders(ast.parse(path.read_text()), refused))
    return found


def test_the_refused_keywords_are_read_from_hawk():
    refused = refused_keywords()
    assert {"mode", "emit_form", "launch_bounds"} <= refused["build"]
    assert "scalar_type" in refused["deploy"] and "planes" in refused["reorder"]
    assert (
        "planes" in refused["Kernel"]
        and "plane" in refused["at"]
        and "plane" in refused["correction_name"]
    )


def test_no_test_file_uses_a_spelling_hawk_refuses():
    refused, names = refused_keywords(), _retired_names()
    forwarded = _helper_forwarders(refused)
    used = [
        site
        for path in sorted(_TESTS.rglob("*.py"))
        if path.name not in (Path(__file__).name, _TABLE_TEST)
        for site in _sites(path, refused, names, forwarded)
    ]
    assert used == []
