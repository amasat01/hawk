# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A name hawk.math shares with NumPy gives NumPy's result on a table of inputs holding a missing value, both zeros and
halves; a name that differs says so in its docstring and is pinned with its stated difference.

Exact functions (a result rounded once by definition, or a choice among the inputs) are compared by value, a signed zero
by its sign bit where the function defines it; the others within :data:`RTOL`, three units in the last place."""

from __future__ import annotations

import numpy as np
import pytest
from _written import raised_from_text
from conftest import deploy_for

import hawk
import hawk.math as m
from hawk import _ir
from hawk import Kernel, Mutable, Scalar, Vector
from hawk.diff import jvp

#: Three units in the last place of a double: the widest budget of the host parity rows.
RTOL = 3 * 2.0**-52

VALUES = np.array(
    [0.0, -0.0, 0.5, 1.5, 2.5, -0.5, -2.5, 3.0, 1.0, np.inf, -np.inf, np.nan]
)
FIRST = np.ascontiguousarray(np.repeat(VALUES, VALUES.size))
SECOND = np.ascontiguousarray(np.tile(VALUES, VALUES.size))

#: name -> (NumPy's function of one value, exact); an exact result is compared by value and, for a zero, by sign bit.
UNARY = {
    "abs": (np.abs, True),
    "sign": (np.sign, True),
    "floor": (np.floor, True),
    "ceil": (np.ceil, True),
    "trunc": (np.trunc, True),
    "rint": (np.rint, True),
    "round": (np.round, True),
    "sqrt": (np.sqrt, False),
    "exp": (np.exp, False),
    "log": (np.log, False),
    "sin": (np.sin, False),
    "cos": (np.cos, False),
    "tanh": (np.tanh, False),
}

#: name -> (NumPy's function of two values, exact); a tie of the two zeros compares by value only.
BINARY = {
    "maximum": (np.maximum, True),
    "minimum": (np.minimum, True),
    "max": (np.maximum, True),
    "min": (np.minimum, True),
    "fmax": (np.fmax, True),
    "fmin": (np.fmin, True),
    "copysign": (np.copysign, True),
    "fmod": (np.fmod, True),
    "remainder": (np.remainder, True),
    "hypot": (np.hypot, False),
    "atan2": (np.arctan2, False),
    "pow": (np.power, False),
}

#: the choice and logic names, as 1.0 / 0.0 over the conditions ``a > 0`` and ``b > 0``
CONDITIONS = {
    "where": lambda a, b: np.where(a > b, a, b),
    "logical_and": lambda a, b: np.logical_and(a > 0.0, b > 0.0).astype(float),
    "logical_or": lambda a, b: np.logical_or(a > 0.0, b > 0.0).astype(float),
    "logical_not": lambda a, b: np.logical_not(a > 0.0).astype(float),
}


@hawk.kernel
def unary_rows(a: Scalar, y: Mutable[Vector[13]]):
    y = m.vec(
        m.abs(a),
        m.sign(a),
        m.floor(a),
        m.ceil(a),
        m.trunc(a),
        m.rint(a),
        m.round(a),
        m.sqrt(a),
        m.exp(a),
        m.log(a),
        m.sin(a),
        m.cos(a),
        m.tanh(a),
    )


@hawk.kernel
def binary_rows(a: Scalar, b: Scalar, y: Mutable[Vector[12]]):
    y = m.vec(
        m.maximum(a, b),
        m.minimum(a, b),
        m.max(a, b),
        m.min(a, b),
        m.fmax(a, b),
        m.fmin(a, b),
        m.copysign(a, b),
        m.fmod(a, b),
        m.remainder(a, b),
        m.hypot(a, b),
        m.atan2(a, b),
        m.pow(a, b),
    )


@hawk.kernel
def condition_rows(a: Scalar, b: Scalar, y: Mutable[Vector[4]]):
    y = m.vec(
        m.where(a > b, a, b),
        m.where(m.logical_and(a > 0.0, b > 0.0), 1.0, 0.0),
        m.where(m.logical_or(a > 0.0, b > 0.0), 1.0, 0.0),
        m.where(m.logical_not(a > 0.0), 1.0, 0.0),
    )


@hawk.kernel
def builtin_rows(a: Scalar, b: Scalar, y: Mutable[Vector[3]]):
    y = m.vec(max(a, b), min(a, b), max(a, b, 2.0))


@hawk.kernel
def pair_rows(re: Scalar, im: Scalar, y: Mutable[Scalar]):
    y = m.angle(m.vec(re, im))


@hawk.kernel
def argmax_rows(a: Scalar, b: Scalar, y: Mutable[Scalar]):
    y = m.floating(m.argmax(m.vec(a, b, a)))


@hawk.kernel
def conversion_rows(a: Scalar, y: Mutable[Vector[2]]):
    y = m.vec(m.floating(m.int32(a)), m.floating(m.uint32(a)))


@pytest.fixture(scope="module")
def host(tmp_path_factory):
    kernels = [
        unary_rows,
        binary_rows,
        condition_rows,
        pair_rows,
        argmax_rows,
        conversion_rows,
        builtin_rows,
    ]
    plans = deploy_for(kernels, str(tmp_path_factory.mktemp("numpy_names")), ("host",))
    return {
        "unary": np.asarray(plans[0].run(a=FIRST)),
        "binary": np.asarray(plans[1].run(a=FIRST, b=SECOND)),
        "condition": np.asarray(plans[2].run(a=FIRST, b=SECOND)),
        "angle": np.asarray(plans[3].run(re=FIRST, im=SECOND)),
        "argmax": np.asarray(plans[4].run(a=FIRST, b=SECOND)),
        "conversion": np.asarray(plans[5].run(a=FIRST)),
        "builtin": np.asarray(plans[6].run(a=FIRST, b=SECOND)),
    }


def _same(got, want, exact, *, by_sign):
    got, want = np.ravel(got), np.ravel(want)
    both_missing = np.isnan(got) & np.isnan(want)
    if exact:
        equal = (got == want) | both_missing
        if by_sign:
            equal &= np.signbit(got) == np.signbit(want)
    else:
        with np.errstate(all="ignore"):
            equal = (
                np.isclose(got, want, rtol=RTOL, atol=0.0)
                | both_missing
                | (got == want)
            )
    assert equal.all(), (
        f"{np.flatnonzero(~equal).size} of {got.size} differ, first at input {np.flatnonzero(~equal)[:3]}: "
        f"got {got[~equal][:3]}, NumPy {want[~equal][:3]}"
    )


@pytest.mark.parametrize("row", range(len(UNARY)), ids=list(UNARY))
def test_a_one_value_name_gives_numpys_result_on_the_table(host, row):
    reference, exact = list(UNARY.values())[row]
    with np.errstate(all="ignore"):
        want = reference(FIRST)
    _same(host["unary"][row], want, exact, by_sign=True)


@pytest.mark.parametrize("row", range(len(BINARY)), ids=list(BINARY))
def test_a_two_value_name_gives_numpys_result_on_the_table(host, row):
    name = list(BINARY)[row]
    reference, exact = BINARY[name]
    with np.errstate(all="ignore"):
        want = reference(FIRST, SECOND)
    _same(
        host["binary"][row],
        want,
        exact,
        by_sign=name in ("copysign", "fmod", "remainder"),
    )


@pytest.mark.parametrize("row", range(len(CONDITIONS)), ids=list(CONDITIONS))
def test_a_choice_or_logic_name_gives_numpys_result_on_the_table(host, row):
    reference = list(CONDITIONS.values())[row]
    _same(host["condition"][row], reference(FIRST, SECOND), True, by_sign=False)


def test_angle_is_numpys_angle_of_the_pair(host):
    pair = np.empty(FIRST.size, dtype=complex)
    pair.real, pair.imag = FIRST, SECOND
    want = np.angle(pair)
    finite = np.isfinite(FIRST) & np.isfinite(SECOND)
    _same(host["angle"][finite], want[finite], False, by_sign=False)


def test_a_missing_value_is_kept_by_maximum_and_ignored_by_fmax(host):
    nan_first = np.isnan(FIRST) & ~np.isnan(SECOND)
    maximum, fmax = host["binary"][0], host["binary"][4]
    assert (
        np.isnan(maximum[nan_first]).all()
        and np.isnan(maximum[np.isnan(SECOND) & ~np.isnan(FIRST)]).all()
    )
    assert (fmax[nan_first] == SECOND[nan_first]).all()


def test_the_builtin_max_and_min_in_a_body_propagate_a_missing_value_as_numpys_do(host):
    with np.errstate(all="ignore"):
        wants = (
            np.maximum(FIRST, SECOND),
            np.minimum(FIRST, SECOND),
            np.maximum(np.maximum(FIRST, SECOND), 2.0),
        )
    for got, want in zip(host["builtin"], wants):
        _same(got, want, True, by_sign=False)


def test_argmax_returns_the_first_missing_value_as_numpys_argmax_does(host):
    with np.errstate(all="ignore"):
        want = np.array(
            [np.argmax([x, y, x]) for x, y in zip(FIRST, SECOND)], dtype=float
        )
    _same(host["argmax"], want, True, by_sign=False)


def test_a_float_converts_to_a_32_bit_integer_toward_zero_and_a_missing_value_gives_zero(
    host,
):
    signed, unsigned = host["conversion"]
    finite = np.isfinite(FIRST)
    assert (signed[finite] == np.trunc(FIRST[finite])).all()
    assert (signed[np.isnan(FIRST)] == 0.0).all()
    assert (unsigned[np.isnan(FIRST)] == 0.0).all()


def test_the_names_that_differ_from_numpy_say_so_at_the_name():
    assert "``np.max(a)`` reduces an array" in m.maximum.__doc__ and m.max is m.maximum
    assert "``np.min(a)`` reduces an array" in m.minimum.__doc__ and m.min is m.minimum
    assert "``np.real`` is a complex number's real part" in m.floating.__doc__
    assert (
        "a missing value (NaN) is ignored" in m.fmax.__doc__
        and "ignored" in m.fmin.__doc__
    )
    assert "info" in m.lu_factor.__doc__


@hawk.kernel
def derivative_rows(x: Scalar, a: Scalar, b: Scalar, y: Mutable[Vector[9]]):
    y = m.vec(
        m.maximum(x, a),
        m.minimum(x, a),
        m.fmax(x, b),
        m.fmin(x, b),
        max(x, a),
        min(x, b),
        m.angle(m.vec(x, a)),
        m.round(x * 7.0),
        m.floating(m.int32(x * 7.0)) + x,
    )


def test_the_changed_functions_differentiate_as_a_central_difference_does(tmp_path):
    """Away from a tie, a half and a missing value, a tangent through each changed name matches the central
    difference of its own primal (the rounding names have the zero derivative, and an integer cast too)."""
    rng = np.random.default_rng(20261221)
    count = 16
    point = {
        "x": rng.uniform(0.3, 0.45, count),
        "a": np.where(np.arange(count) % 2 == 0, 1.0, -1.0)
        * rng.uniform(1.3, 1.6, count),
        "b": np.where(np.arange(count) % 4 < 2, 1.0, -1.0)
        * rng.uniform(0.8, 0.9, count),
    }
    tangent = {name: rng.normal(size=count) for name in point}
    step = 1e-6
    primal, forward = deploy_for(
        [derivative_rows, Kernel("derivative_rows_jvp", jvp(derivative_rows))],
        str(tmp_path),
        ("host",),
    )

    def run(env):
        return np.asarray(primal.run(**env))

    want = (
        run({k: point[k] + step * tangent[k] for k in point})
        - run({k: point[k] - step * tangent[k] for k in point})
    ) / (2 * step)
    got = np.asarray(
        forward.run(**point, **{f"dot_{k}": v for k, v in tangent.items()})
    )
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(got[7], 0.0)


@hawk.kernel
def larger_and_smaller(a: Scalar, b: Scalar, y: Mutable[Vector[2]]):
    y[0] = m.maximum(a, b)
    y[1] = m.minimum(a, b)


def test_maximum_and_minimum_of_two_floats_are_written_and_raised_to_the_same_program(tmp_path):
    """The written C++ of the propagating pair reads back as the kernel it was written from."""
    text = hawk.write_kernel(larger_and_smaller, name="pair")
    again = raised_from_text(text, "pair", tmp_path)
    assert _ir.digest(again.walk) == _ir.digest(larger_and_smaller.walk)
