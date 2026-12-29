# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``hawk.math.maximum`` and ``minimum`` keep a missing value, as NumPy's do, and are ONE operation each.

The text rows read the host text: a nest of the two is one nested call, so no operand is named apart for it. The value rows run
built kernels on the host over every special pair (ordinary numbers, both infinities, a missing value in either place and in
both) against ``np.maximum``/``np.minimum``, at rank 0 and on a vector; a sign of zero may differ, as C's ``fmax`` allows. The
derivative rows check that a missing value in either operand gives a missing tangent and a missing adjoint, and that otherwise
the derivative follows the operand that won. An integer pair is the plain maximum and minimum."""

from __future__ import annotations

import re

import _embedded as E
import numpy as np
import pytest
from conftest import deploy_for

import hawk.math as m
from hawk import Int32, Kernel, Mutable, Scalar, Vector, kernel
from hawk.artifact import emit_source
from hawk.diff import jvp, vjp
from hawk.embedded import export

NAN, INF = float("nan"), float("inf")
SPECIAL = (-2.5, -0.0, 0.0, 1.0, 3.0, INF, -INF, NAN)
#: Every ordered pair of the special values, each value in each place.
FIRST, SECOND = (
    np.array(column) for column in zip(*[(a, b) for a in SPECIAL for b in SPECIAL])
)


@kernel
def nested(a: Scalar, b: Scalar, c: Scalar, y: Mutable[Scalar]):
    y = m.maximum(m.minimum(a, b), c)


@kernel
def pair(a: Scalar, b: Scalar, hi: Mutable[Scalar], lo: Mutable[Scalar]):
    hi = m.maximum(a, b)
    lo = m.minimum(a, b)


@kernel
def vector_pair(
    a: Vector[2], b: Vector[2], hi: Mutable[Vector[2]], lo: Mutable[Vector[2]]
):
    hi = m.maximum(a, b)
    lo = m.minimum(a, b)


@kernel
def integer_pair(a: Int32, b: Int32, hi: Mutable[Int32], lo: Mutable[Int32]):
    hi = m.maximum(a, b)
    lo = m.minimum(a, b)


@kernel
def scaled(x: Scalar, b: Scalar, y: Mutable[Scalar]):
    y = m.maximum(2.0 * x, b)


def _host_text(k) -> str:
    return emit_source(k, targets=("host",)).sources["host"].text


def test_a_nest_of_maximum_and_minimum_is_one_nested_call_that_names_no_operand():
    text = _host_text(nested)
    (store,) = [
        line.strip()
        for line in text.splitlines()
        if re.match(r"\s*mut_y\[i\] = ", line)
    ]
    # the store is the whole nest: the inner call is an argument of the outer one, and each operand is read where it is used
    assert re.fullmatch(
        r"mut_y\[i\] = \S*maximum\(\S*minimum\(psc_a\[i\]\S*, psc_b\[i\]\S*\), psc_c\[i\]\S*\);",
        store,
    ), store
    assert "isnan" not in text.split("mut_y", 1)[1]


def _close(got, want) -> None:
    """``got`` equals ``want`` where ``want`` is a number (either zero standing for a zero) and is missing where it is."""
    got, want = np.ravel(got), np.ravel(want)
    assert np.array_equal(np.isnan(got), np.isnan(want)), (FIRST, SECOND, got, want)
    known = ~np.isnan(want)
    assert (got[known] == want[known]).all(), (got[known], want[known])


@pytest.fixture(scope="module")
def plans(tmp_path_factory):
    return deploy_for(
        [pair, vector_pair], str(tmp_path_factory.mktemp("keeping")), ("host",)
    )


def test_maximum_and_minimum_of_every_special_pair_are_numpys(plans):
    got = plans[0](a=FIRST, b=SECOND)
    hi, lo = got["hi"], got["lo"]
    _close(hi, np.maximum(FIRST, SECOND))
    _close(lo, np.minimum(FIRST, SECOND))


def test_maximum_and_minimum_of_a_vector_are_numpys_per_component(plans):
    a = np.stack([FIRST, SECOND[::-1]])  # component-major: one row per component
    b = np.stack([SECOND, FIRST[::-1]])
    got = plans[1](a=a, b=b)
    hi, lo = got["hi"], got["lo"]
    _close(hi, np.maximum(a, b))
    _close(lo, np.minimum(a, b))


def test_maximum_and_minimum_of_integers_are_the_larger_and_the_smaller(tmp_path):
    a = np.array([-3, 0, 7, 2147483647, -2147483648], dtype=np.int32)
    b = np.array([4, 0, -7, 0, 5], dtype=np.int32)
    (plan,) = deploy_for([integer_pair], str(tmp_path), ("host",))
    got = plan(a=a, b=b)
    hi, lo = got["hi"], got["lo"]
    np.testing.assert_array_equal(hi, np.maximum(a, b))
    np.testing.assert_array_equal(lo, np.minimum(a, b))


@pytest.mark.parametrize("derive", [jvp, vjp], ids=["forward", "reverse"])
def test_a_missing_operand_gives_a_missing_derivative_and_otherwise_the_winner_carries_it(
    tmp_path, derive
):
    """Oracle: d/dx max(2x, b) is 2 where 2x wins, 0 where b wins, and missing where either operand is missing."""
    x = np.array([1.0, 1.0, NAN, 1.0])
    b = np.array([0.0, 5.0, 0.0, NAN])
    want = np.array([2.0, 0.0, NAN, NAN])
    (plan,) = deploy_for(
        [Kernel("scaled_d", derive(scaled, wrt=("x",)))], str(tmp_path), ("host",)
    )
    seed = np.ones_like(x)
    got = plan(x=x, b=b, dot_x=seed) if derive is jvp else plan(x=x, b=b, bar_y=seed)
    _close(got, want)


def test_the_plain_c_target_keeps_a_missing_value_over_every_special_pair(
    tmp_path, cache_dir
):
    art = export(pair, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, FIRST.size, psc_a=FIRST, psc_b=SECOND)
    assert status == 0
    _close(held["mut_hi"], np.maximum(FIRST, SECOND))
    _close(held["mut_lo"], np.minimum(FIRST, SECOND))
