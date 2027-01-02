# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The word a user reads for the arrays bound to a call is "array": no sentence hawk raises or warns with, and no public
docstring, says "plane"; the attributes that handed those arrays out are named ``arrays``, and the old spelling is refused
by name.

The scan reads the source (it imports nothing it scans). Its exceptions are the names hawk keeps: the graph's store and
its ``PlaneStore.plane``, the developer class ``Plane`` (``decl.Plane``) and its attributes, the backend's keys
``"planes"`` and ``"plane"``, and an old spelling named in its own refusal. Lookup keys (a dictionary's keys, a
retired form's name) are names, not sentences."""

from __future__ import annotations

import ast
from pathlib import Path
import re

import numpy as np
import pytest

import hawk
from hawk import HawkError, Index, Mutable, Scalar, kernel
from hawk.geometry import build_bvh
from hawk.runner import ActiveSet, Runner
from hawk.trace.decl import Fields, Rows

_PACKAGE = Path(hawk.__file__).parent
_PLANE = re.compile(r"\bplanes?\b", re.IGNORECASE)
#: the names hawk keeps; an identifier such as ``plane_view`` or ``PlaneStore`` is one word and never matches the scan
_KEPT = re.compile(
    r"\bPlaneStore\.plane\b|``\(plane, view\)`` pairs the store holds"
    r"|:class:`~?(?:hawk\.trace\.decl\.)?Plane`|\bPlane\.\w+|: Plane\b"
    r"|[\"']planes?[\"']"
    r"|[\w.{}]+\.(?:planes?|PLANES) is (?:gone|now)\b"
)


def _private(relative: Path) -> bool:
    return any(
        part.startswith("_") and part != "__init__.py" for part in relative.parts
    )


def _says_plane(text: str) -> bool:
    return bool(_PLANE.search(_KEPT.sub("", text)))


def _sentences(tree: ast.AST, relative: Path):
    """Every string of words (one with a space) of the module that is not a docstring or a lookup key, with its line: what
    hawk raises, refuses, warns or prints with, wherever the sentence is put together. A one-word string is a name."""
    skipped = _lookup_keys(tree) | _docstring_ids(tree)
    for part in ast.walk(tree):
        if (
            isinstance(part, ast.Constant)
            and isinstance(part.value, str)
            and " " in part.value
            and id(part) not in skipped
        ):
            yield part.lineno, part.value


def _docstring_ids(tree: ast.AST) -> set:
    return {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(
            node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        )
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
    }


def _lookup_keys(node: ast.AST) -> set:
    """The ids of the strings under ``node`` that are lookup keys: a dictionary's keys, a subscript, a retired form's name."""
    keys = set()
    for part in ast.walk(node):
        if isinstance(part, ast.Dict):
            keys |= {id(key) for key in part.keys if key is not None}
        elif isinstance(part, ast.Subscript):
            keys.add(id(part.slice))
        elif (
            isinstance(part, ast.Call)
            and getattr(part.func, "id", "") == "refuse_retired"
            and part.args
        ):
            keys.add(id(part.args[0]))
    return keys


def _public_docstrings(tree: ast.AST):
    """The module's docstring and those of its public functions, classes and methods, with their line."""
    yield 1, ast.get_docstring(tree)
    for node in ast.walk(tree):
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ) and not node.name.startswith("_"):
            yield node.lineno, ast.get_docstring(node)


def _modules():
    for path in sorted(_PACKAGE.rglob("*.py")):
        yield path.relative_to(_PACKAGE), ast.parse(path.read_text())


def test_no_sentence_of_hawk_says_plane():
    said = [
        f"{relative}:{line}: {text.strip()[:80]}"
        for relative, tree in _modules()
        for line, text in _sentences(tree, relative)
        if _says_plane(text)
    ]
    assert said == []


def test_no_public_docstring_of_hawk_says_plane():
    said = [
        f"{relative}:{line}: {text.strip()[:80]}"
        for relative, tree in _modules()
        if not _private(relative)
        for line, doc in _public_docstrings(tree)
        if doc
        for text in doc.splitlines()
        if _says_plane(text)
    ]
    assert said == []


@kernel
def twice(x: Scalar, y: Mutable[Scalar]):
    y = 2.0 * x


def _bound(cache_dir):
    plan = hawk.deploy(twice, targets=("host",), cache_dir=cache_dir)
    return plan.bind(x=np.arange(4.0), y=np.zeros(4))


def _bvh():
    return build_bvh(np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]]))


def test_a_bound_plan_hands_out_its_arrays_as_arrays(cache_dir):
    bound = _bound(cache_dir)
    assert sorted(bound.arrays) == ["x", "y"]


def test_a_bvh_hands_out_its_arrays_as_arrays():
    assert _bvh().arrays().keys() == _bvh().arrays(np.float32).keys()


def test_fields_and_rows_expand_a_parameter_to_its_arrays():
    assert list(Fields(m=Scalar, v=Scalar).arrays("p")) == ["p_m", "p_v"]
    assert list(Rows(Index, Scalar).arrays("r")) == ["r_offsets", "r_values"]


@pytest.mark.parametrize(
    ("owner", "make"),
    [
        ("BoundPlan", lambda cache_dir: _bound(cache_dir)),
        ("Runner", lambda cache_dir: object.__new__(Runner)),
        ("ActiveSet", lambda cache_dir: ActiveSet(mask=np.zeros(4, dtype=bool))),
        ("BVH", lambda cache_dir: _bvh()),
        ("Fields", lambda cache_dir: Fields(m=Scalar)),
        ("Rows", lambda cache_dir: Rows(Index, Scalar)),
    ],
    ids=["BoundPlan", "Runner", "ActiveSet", "BVH", "Fields", "Rows"],
)
def test_the_old_planes_attribute_is_refused_naming_arrays(owner, make, cache_dir):
    with pytest.raises(
        HawkError, match=rf"^{owner}\.planes is gone: .*{owner}\.arrays"
    ):
        make(cache_dir).planes  # noqa: B018


def test_reorder_takes_the_arrays_by_the_keyword_arrays():
    x, order = np.array([1.0, 2.0, 3.0]), np.array([2, 0, 1], dtype=np.int32)
    hawk.reorder(arrays=[x], order=order)
    assert x.tolist() == [3.0, 1.0, 2.0]


def test_reorder_refuses_the_old_keyword_planes_naming_arrays():
    with pytest.raises(
        HawkError, match=r"^hawk\.reorder: planes= is not taken; .*arrays"
    ):
        hawk.reorder(planes=[np.zeros(3)], order=np.zeros(3, dtype=np.int32))


def test_the_names_a_bvh_binds_are_listed_as_arrays():
    from hawk import geometry

    assert "ARRAYS" in geometry.__all__ and "PLANES" not in geometry.__all__
    assert set(_bvh().arrays()) == set(geometry.ARRAYS)


def test_the_old_list_of_the_bvh_arrays_is_refused_naming_arrays():
    from hawk import geometry

    with pytest.raises(
        HawkError, match=r"^hawk\.geometry\.PLANES is now hawk\.geometry\.ARRAYS"
    ):
        geometry.PLANES  # noqa: B018


def test_an_edge_of_a_described_graph_names_its_array_and_refuses_plane():
    from hawk.graph import Edge

    edge = Edge(0, 1, "x", "RAW")
    assert edge.array == "x" and Edge._fields == ("src", "dst", "array", "kind")
    with pytest.raises(HawkError, match=r"^Edge\.plane is now Edge\.array"):
        edge.plane  # noqa: B018


def _staged_read(**axes):
    @kernel
    def staged(feat: hawk.Staged[hawk.Vector[4], 8], s: Index, y: Mutable[Scalar]):
        y = feat.at(**axes, sample=s)

    return staged


def test_a_staged_buffer_is_read_by_its_axes_array_and_sample():
    assert _staged_read(array=1).name == "staged"


def test_the_old_axis_plane_of_a_staged_buffer_is_refused_naming_array():
    with pytest.raises(HawkError, match=r"'feat'\.at: plane= is not taken; .*array="):
        _staged_read(plane=1)


def test_a_correction_name_takes_the_array_it_corrects():
    from hawk.trace.decl import correction_name

    assert correction_name("acc") == correction_name(array="acc") == "acc_c"
    with pytest.raises(
        HawkError, match=r"^correction_name: plane= is not taken; .*array"
    ):
        correction_name(plane="acc")


def test_a_kernel_holds_its_declared_arrays_as_arrays_and_refuses_planes():
    assert list(twice.arrays) == ["x", "y"]
    with pytest.raises(HawkError, match=r"^Kernel\.planes is gone: .*Kernel\.arrays"):
        twice.planes  # noqa: B018
    with pytest.raises(HawkError, match=r"^Kernel: planes= is not taken; .*arrays"):
        hawk.Kernel("again", twice.sinks, planes=twice.arrays)
