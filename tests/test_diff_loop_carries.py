# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The derivative of a loop whose carried names share a next value: two or three names given one value per turn
(`b = a` after `a` is updated), names swapped each turn, a name given another's value at the start of the turn
(`a, b = b, a + b`), the same inside a nested loop, in a loop that leaves early at the end or in the middle of a turn and in one that returns in its
first turn (its done flag and value take one next value). The loop holds one next value per
carried slot even when two slots hold one node, so the reverse and the forward pass read the slot's own. Each kernel is
a plain function run as NumPy for the reference; both derivatives equal its central difference."""

from __future__ import annotations

import numpy as np
import pytest
from _eval import evaluate

import hawk
from hawk import Scalar, Vector
from hawk.diff import jvp, vjp

H = 1e-6
XS = (0.7, 1.3, -0.4, 2.1)
V = np.array([1.0, -2.0, 0.5])


def two_names_one_next(x: Scalar, v: Vector[3]) -> Scalar:
    a = v * 1.0
    b = v * 2.0
    for _k in range(3):
        a = a * x + 1.0
        b = a
    return a[0] + 3.0 * b[1] + 5.0 * b[2]


def two_names_one_next_number(x: Scalar, v: Vector[3]) -> Scalar:
    a = x * 1.0
    b = x * 2.0
    for _k in range(3):
        a = a * x + 1.0
        b = a
    return a + 3.0 * b + v[0]


def two_names_one_next_leaving_early(x: Scalar, v: Vector[3]) -> Scalar:
    a = v * 1.0
    b = v * 2.0
    for _k in range(4):
        a = a * x + 1.0
        b = a
        if a[0] > 3.0:
            break
    return a[0] + 3.0 * b[1]


def two_names_one_next_leaving_mid_turn(x: Scalar, v: Vector[3]) -> Scalar:
    a = v * 1.0
    b = v * 2.0
    c = v * 0.5
    for _k in range(4):
        a = a * x + 1.0
        b = a
        if a[0] > 3.0:
            break
        c = c * x + b
    return a[0] + 3.0 * b[1] + 5.0 * c[2]


def swapped_names(x: Scalar, v: Vector[3]) -> Scalar:
    a = v * 1.0
    b = v * 2.0
    for _k in range(3):
        a, b = b * x, a
    return a[0] + 3.0 * b[1]


def three_names_one_next(x: Scalar, v: Vector[3]) -> Scalar:
    a = x * 1.0
    b = x * 2.0
    c = x * 3.0
    for _k in range(3):
        a = a * x + 0.5 * b + 0.25 * c * c
        b = a
        c = a
    return a + 3.0 * b + 7.0 * c + v[1]


def next_is_another_current(x: Scalar, v: Vector[3]) -> Scalar:
    a = x * 1.0
    b = x * x
    for _k in range(4):
        a, b = b, a * x + b
    return a + 3.0 * b + v[2]


def nested_one_next(x: Scalar, v: Vector[3]) -> Scalar:
    a = v * 1.0
    b = v * 2.0
    for _i in range(2):
        b = b * 0.5 + a
        for _j in range(3):
            a = a * x + 1.0
            b = a
    return a[0] + 3.0 * b[1] + 5.0 * b[2]


def nested_next_is_another_current(x: Scalar, v: Vector[3]) -> Scalar:
    a = x * 1.0
    b = x * x
    for _i in range(2):
        a = a + v[0]
        for _j in range(3):
            a, b = b, a * x + b
    return a + 3.0 * b


def return_in_the_first_turn(x: Scalar, v: Vector[3]) -> Scalar:
    y = x + v[0]
    for _k in range(3):
        y = y * 2.0 + 1.0
        return y
    return y - 1.0


CASES = (
    two_names_one_next,
    two_names_one_next_number,
    two_names_one_next_leaving_early,
    two_names_one_next_leaving_mid_turn,
    swapped_names,
    three_names_one_next,
    next_is_another_current,
    nested_one_next,
    nested_next_is_another_current,
    return_in_the_first_turn,
)


def _central(fn, x: float) -> float:
    return (fn(x + H, V.copy()) - fn(x - H, V.copy())) / (2 * H)


@pytest.mark.parametrize("fn", CASES, ids=[fn.__name__ for fn in CASES])
def test_the_reverse_of_a_loop_with_shared_next_values_equals_central_differences(fn):
    reverse = vjp(hawk.kernel(fn), wrt=("x",))
    for x in XS:
        got = float(evaluate(reverse, {"x": x, "v": V, "bar_out": 1.0})["bar_x"])
        assert got == pytest.approx(_central(fn, x), rel=1e-7, abs=1e-7)


@pytest.mark.parametrize("fn", CASES, ids=[fn.__name__ for fn in CASES])
def test_the_forward_derivative_of_a_loop_with_shared_next_values_equals_central_differences(
    fn,
):
    forward = jvp(hawk.kernel(fn), wrt=("x",))
    for x in XS:
        got = float(evaluate(forward, {"x": x, "v": V, "dot_x": 1.0})["dot_out"])
        assert got == pytest.approx(_central(fn, x), rel=1e-7, abs=1e-7)
