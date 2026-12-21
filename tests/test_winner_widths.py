# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The width of a winner plane, the plane of the lane that won each element of a keyed store or of an ordered minimum or
maximum: ``uint64`` in a kernel stating ``index_width=64``, ``uint32`` otherwise; one dtype for its declaration, its fill, its
read and its compare with the lane number, and kept by every derivative. The rows read the traced IR; no build is needed.

The oracle of the dtype rows is the integer table's statement (a winner plane is the unsigned plane row of the index width);
that of the fill is NumPy's own largest value of the unsigned dtype, which is every bit set.
"""

from __future__ import annotations

import numpy as np
import pytest

import hawk
from hawk import Grid, Index, Mutable, Scalar, kernel
from hawk import _integers, _ir
from hawk.diff import jvp, vjp, with_derivative
from hawk.trace.kernel import Kernel

WINNERS = {None: "uint32", 64: "uint64"}
#: The digest a derivative of an ordered fold states for the unit of the primal run whose winners it reads.
UNIT = "0" * 64
WIDTHS = pytest.mark.parametrize("width", sorted(WINNERS, key=str))


def _ranked(width):
    """An ordered minimum and maximum by key, in a kernel stating ``width``."""

    @kernel(index_width=width)
    def ranked(key: Index, x: Scalar, lo: Mutable[Scalar], hi: Mutable[Scalar]):
        hawk.scatter(lo, contract="ordered")[key].min(x)
        hawk.scatter(hi, contract="ordered")[key].max(x)

    return ranked


def _put(width):
    """A keyed store whose lanes may share a key, in a kernel stating ``width``."""

    @kernel(index_width=width)
    def put(key: Index, x: Scalar, y: Mutable[Scalar]):
        hawk.scatter(y)[key] = x

    return put


def _derive(verb, primal):
    """``verb`` of ``primal`` with respect to ``x``; a derivative of an ordered fold reads the winners of a primal run."""
    ranks = any(getattr(plane, "winner_of", "") for plane in primal.planes.values())
    return verb(primal, wrt=("x",), **({"primal_unit": UNIT} if ranks else {}))


def _kernel_of(made, name="derived"):
    """The kernel ``made`` (a kernel, or the sinks a derivative verb gives)."""
    return made if isinstance(made, Kernel) else Kernel(name, made)


def _nodes(made, name="derived"):
    """Every node of the kernel ``made`` (a kernel, or the sinks a derivative verb gives)."""
    return _ir.walk_order(_kernel_of(made, name).walk)


def _dtypes_named(nodes, names):
    """The dtypes of the nodes that write or read a plane named in ``names``."""
    return {
        _ir.type_of(n).dtype
        for n in nodes
        if _ir.is_a(n, "leaf", "update") and n.field_text("name") in names
    }


@WIDTHS
def test_the_winner_plane_of_an_ordered_minimum_and_maximum_has_the_winner_dtype_of_the_index_width(
    width,
):
    planes = _ranked(width).planes
    assert {planes[p].ttype.dtype for p in ("lo_winner", "hi_winner")} == {
        WINNERS[width]
    }


@WIDTHS
@pytest.mark.parametrize("verb", [vjp, jvp])
def test_a_derivative_reads_an_ordered_folds_winner_plane_in_the_dtype_it_is_declared(
    width, verb
):
    nodes = _nodes(_derive(verb, _ranked(width)))
    assert _dtypes_named(nodes, {"lo_winner", "hi_winner"}) == {WINNERS[width]}


@WIDTHS
@pytest.mark.parametrize("verb", [vjp, jvp, with_derivative])
def test_the_winner_plane_of_a_keyed_store_has_the_winner_dtype_of_the_index_width(
    width, verb
):
    made = _derive(verb, _put(width))
    winners = set(made.winner_planes)
    assert winners
    assert _dtypes_named(_nodes(made), winners) == {WINNERS[width]}


@pytest.mark.parametrize(
    ("verb", "make"),
    [(vjp, _put), (jvp, _put), (with_derivative, _put), (vjp, _ranked), (jvp, _ranked)],
)
def test_a_derivative_of_a_64_bit_kernel_keeps_64_bit_winners_and_lane_numbers(
    verb, make
):
    made = _derive(verb, make(64))
    nodes = _nodes(made)
    assert _kernel_of(made).index_width == 64
    assert {_ir.type_of(n).dtype for n in nodes if n.cls == "SampleIndex"} == {"i64"}
    assert "uint32" not in {_ir.type_of(n).dtype for n in nodes}


def test_the_reverse_of_a_minimum_over_samples_reads_the_lane_of_the_kernels_index_width():
    @kernel(index_width=64)
    def lowest(x: Scalar, lo: Mutable[Scalar]):
        lo = hawk.min(x)

    nodes = _nodes(vjp(lowest, wrt=("x",)))
    assert {_ir.type_of(n).dtype for n in nodes if n.cls == "SampleIndex"} == {"i64"}


@WIDTHS
def test_no_winner_is_every_bit_of_the_winner_dtype_set_named_or_as_a_numpy_dtype(
    width,
):
    # oracle: NumPy's largest value of the unsigned dtype
    dtype = _integers.winner_dtype(width)
    assert dtype == WINNERS[width]
    assert hawk.no_winner(dtype) == np.iinfo(np.dtype(dtype)).max
    assert hawk.no_winner(np.dtype(dtype)) == np.iinfo(np.dtype(dtype)).max


def test_a_signed_dtype_has_no_winner_fill():
    with pytest.raises(hawk.HawkError, match="unsigned"):
        hawk.no_winner("i64")


def _dtypes_of_index(extent, width=None):
    """The dtypes of the traced body that reads ``hawk.math.index(x, extent)``, in a kernel stating ``width``."""

    @kernel(index_width=width)
    def at(x: Scalar, y: Mutable[Scalar]):
        y = hawk.math.floating(hawk.math.index(x, extent))

    return {_ir.type_of(n).dtype for n in _nodes(at)}


def test_an_index_into_an_extent_past_the_32_bit_range_is_a_64_bit_index():
    assert "i64" in _dtypes_of_index(2**31 + 1)
    assert "i64" not in _dtypes_of_index(2**31)


def test_an_index_in_a_64_bit_kernel_is_a_64_bit_index():
    assert "i64" in _dtypes_of_index(13, 64)
    assert "i32" not in _dtypes_of_index(13, 64)


def test_an_index_into_an_extent_past_the_64_bit_range_is_refused_by_name():
    with pytest.raises(hawk.HawkError, match="64-bit index range"):
        _dtypes_of_index(2**63 + 1)


def test_the_pair_of_a_64_bit_kernel_is_computed_in_64_bits():
    @kernel(index_width=64)
    def pairs(lane: Grid["pair"], s: Mutable[Scalar]):  # noqa: F821
        i, j = hawk.math.pair_index()
        s = hawk.math.floating(i) + hawk.math.floating(j)

    dtypes = {_ir.type_of(n).dtype for n in _nodes(pairs)}
    assert "i64" in dtypes and "i32" not in dtypes
