# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""What a host of traced kernels reads: ``PlaneType``, ``TableRef.extent``, ``operation`` and ``operands``."""

from __future__ import annotations

import numpy as np
import pytest

import hawk
import hawk.ext
from hawk import Mutable, Quat, Scalar, Table, kernel, runtime
from hawk.artifact import build_bundle
from hawk.errors import HawkError
from hawk.ext import Kind, Output, PlaneType, operands, operation

REAL = Kind("view_real", output=Output.returned(PlaneType((), "f64"), slot="out"))
FLAG = Kind("view_flag", output=Output.returned(PlaneType((), "bool"), slot="out"))
COUNT = Kind("view_count", output=Output.returned(PlaneType((), "i32"), slot="out"))


def _run(k, tmp_path, cache_dir, **planes):
    """Build ``k`` for the host and run it over the bound planes."""
    bundle = build_bundle([k], tmp_path, mode="float64", targets=("host",), cache_dir=cache_dir,
                          options={"host.profile": "native"})
    runtime.run(runtime.load(bundle.directory, k.name), **planes)


# -- PlaneType ---------------------------------------------------------------------------------------------------------

def test_a_plane_type_built_by_a_host_is_the_type_a_returned_output_takes(tmp_path, cache_dir):
    """Oracle: the comparison NumPy makes on the same arrays."""
    @kernel(kind=FLAG)
    def below(r: Scalar, r_min: Scalar):
        return r < r_min

    r, r_min = np.linspace(-1.0, 1.0, 9), np.zeros(9)
    out = np.zeros(9, dtype=bool)
    _run(below, tmp_path, cache_dir, r=r, r_min=r_min, out=out)
    assert np.array_equal(out, r < r_min)


def test_a_plane_type_reads_back_its_shape_dtype_and_tag():
    assert PlaneType((), "f64").tag is None
    assert Quat.tag is not None
    assert (PlaneType((3,), "f64").shape, PlaneType((3,), "f64").dtype) == ((3,), "f64")
    assert PlaneType((), "bool") == PlaneType((), "bool", None)


# -- extent ------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("n", (1, 7, 40))
def test_the_extent_of_a_run_time_table_is_the_length_bound(tmp_path, cache_dir, n):
    """Oracle: the length of the NumPy array bound to the table."""
    @kernel(kind=COUNT)
    def length(t: Table[Scalar]):
        return t.extent()

    out = np.zeros(3, dtype=np.int64)
    _run(length, tmp_path, cache_dir, t=np.zeros(n), out=out)
    assert np.all(out == len(np.zeros(n)))


def test_the_extent_of_a_declared_axis_is_its_declared_size(tmp_path, cache_dir):
    """Oracle: the sizes written in the declaration; the two axes are asked by label."""
    @kernel(kind=REAL)
    def rows(t: Table["row":5, "col":3]):  # noqa: F821  axis labels are strings the declaration resolves
        return t.at(row=0, col=0) * 0.0 + t.extent("row") * 10 + t.extent("col")

    out = np.zeros(2)
    _run(rows, tmp_path, cache_dir, t=np.zeros(15), out=out)
    assert np.all(out == 53.0)


def test_a_run_time_axis_among_declared_ones_is_asked_by_its_label(tmp_path, cache_dir):
    """Oracle: the array's leading dimension; ``Wide`` declares its ``edge`` axis with a run-time size."""
    @kernel(kind=COUNT)
    def edges(w: hawk.Wide[2]):
        return w.extent("edge")

    out = np.zeros(2, dtype=np.int64)
    _run(edges, tmp_path, cache_dir, w=np.zeros((6, 2)), out=out)
    assert np.all(out == 6)


def test_an_extent_is_refused_by_name_where_it_has_no_answer():
    with pytest.raises(HawkError, match="several axes"):
        @kernel
        def no_label(x: Scalar, t: Table["row":5, "col":3], y: Mutable[Scalar]):  # noqa: F821  axis labels are strings the declaration resolves
            y = x * t.extent()

    with pytest.raises(HawkError, match="does not declare"):
        @kernel
        def wrong_label(x: Scalar, t: Table["row":5, "col":3], y: Mutable[Scalar]):  # noqa: F821  axis labels are strings the declaration resolves
            y = x * t.extent("plane")

    with pytest.raises(HawkError, match="does not declare"):
        @kernel
        def label_on_a_flat_table(x: Scalar, t: Table[Scalar], y: Mutable[Scalar]):
            y = x * t.extent("row")


# -- operation and operands --------------------------------------------------------------------------------------------

def test_a_host_takes_the_sides_of_a_comparison_into_a_signed_function(tmp_path, cache_dir):
    """Oracle: NumPy ``r - r_min``."""
    @kernel(kind=REAL)
    def signed(r: Scalar, r_min: Scalar):
        lhs, rhs = operands(r < r_min)
        return lhs - rhs

    r = np.linspace(-2.0, 2.0, 11)
    r_min = np.full(11, 0.25)
    out = np.zeros(11)
    _run(signed, tmp_path, cache_dir, r=r, r_min=r_min, out=out)
    assert np.array_equal(out, r - r_min)


def test_a_host_takes_the_argument_of_an_abs_side(tmp_path, cache_dir):
    """Oracle: NumPy ``x``, the signed side of ``abs(x) < tol``."""
    @kernel(kind=REAL)
    def signed(x: Scalar, tol: Scalar):
        lhs, _rhs = operands(abs(x) < tol)
        (inner,) = operands(lhs)
        return inner

    x = np.linspace(-2.0, 2.0, 11)
    out = np.zeros(11)
    _run(signed, tmp_path, cache_dir, x=x, out=out)
    assert np.array_equal(out, x)


def test_the_operation_words_are_the_contracts_own():
    """Oracle: the words the contract prints for each node, listed here once."""
    seen = {}

    def note(word, value):
        seen[word] = (operation(value), tuple(operation(o) for o in operands(value)))

    @kernel
    def probe(x: Scalar, r: Scalar, t: Table[Scalar], y: Mutable[Scalar]):
        note("lt", x < r)
        note("le", x <= r)
        note("gt", x > r)
        note("ge", x >= r)
        note("eq", x == r)
        note("ne", x != r)
        note("abs", abs(x))
        note("add", x + r)
        note("sub", x - r)
        note("mul", x * r)
        note("div", x / r)
        note("neg", -x)
        note("input", x)
        note("constant", operands(x + 1.0)[1])
        note("table_read", t.at(0))
        y = x

    words = {word: found[0] for word, found in seen.items()}
    assert words == {word: word for word in words} and len(words) == 15
    assert seen["sub"][1] == ("input", "input")
    assert seen["input"][1] == ()
    assert seen["table_read"][1] == ("table", "constant")


@pytest.mark.parametrize("thing", (1.0, "x", None))
def test_a_value_that_is_not_traced_is_refused_by_name(thing):
    with pytest.raises(HawkError, match="not a traced value"):
        operation(thing)
    with pytest.raises(HawkError, match="not a traced value"):
        operands(thing)
