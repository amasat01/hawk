# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A real base raised to an integer exponent, such as the index of a counted loop, is written, raised and built.

``m.pow(x, n)`` with a loop index ``n`` records a ``pow`` whose second operand is an integer. The rows build the written
text natively (the interpreter is not the reference) and compare it with NumPy:

* ``power_at``: ``x ** n`` for every ``n`` from 0 to 8 and bases of both signs and zero, with ``n`` the last turn of a
  loop that leaves early. The native routine is one library ``pow`` of the base and the exponent as a real, and NumPy's
  ``x ** n`` is one too: each is within one ulp (a relative ``2 * 2**-53``), so the two differ by at most
  ``4 * 2**-53`` of the result.
* the forward derivative of ``power_at`` against ``n * x ** (n - 1)``: a ``pow``, a product by the exponent and one by
  the tangent are three roundings on each side, the bound ``8 * 2**-53`` of the result's size.
* ``triangle`` of ``test_diff_nested_early_exit``, built natively, in value and forward derivative.
* ``power_sum``, the sum of ``x ** n`` over a fixed loop, in reverse against ``sum(n * x ** (n - 1))``: nine terms, each
  at most six roundings per side (a ``pow``, two products, a sum).

Every text is also raised again to the digest of the kernel it was written from.
"""

from __future__ import annotations

import numpy as np
import pytest
from _written import raised_from_text, run_samples
from test_diff_nested_early_exit import (
    CASES,
    TRIANGLE_SAMPLES,
    _rounding,
    triangle,
    triangle_reference,
)

import hawk
import hawk.math as m
from hawk import _ir
from hawk.diff import jvp, vjp

S = hawk.Scalar
OUT = hawk.Mutable[hawk.Scalar]
EPS = 2.0**-53
EXPONENTS = 9
#: Bases of both signs and both zeros, with a magnitude below and above one.
BASES = [-2.5, -1.0, -0.4, -0.0, 0.0, 0.4, 1.0, 1.7, 3.0]


@hawk.kernel
def power_at(x: S, count: S, out: OUT):
    """``x ** (count - 1)``: the power of the last turn that runs, 1 when none does."""
    last = 1.0
    for n in range(EXPONENTS):
        if n >= count:
            break
        last = m.pow(x, n)
    out = last


@hawk.kernel
def power_sum(x: S, out: OUT):
    total = 0.0
    for n in range(EXPONENTS):
        total = total + m.pow(x, n)
    out = total


def _samples(bases):
    """One sample for every base and every exponent: ``(x, n, count)`` columns, with ``count = n + 1``."""
    x = np.repeat(bases, EXPONENTS)
    n = np.tile(np.arange(EXPONENTS), len(bases))
    return x, n, n + 1.0


def _written(derived, name, folder):
    """The text of a kernel or of its derivative, checked to raise again to the digest of what it was written from."""
    text = hawk.write_kernel(derived, name=name)
    assert "aether::math::pow(" in text
    twin = derived if isinstance(derived, hawk.Kernel) else hawk.Kernel(name, derived)
    assert _ir.digest(raised_from_text(text, name, folder).walk) == _ir.digest(
        twin.walk
    )
    return text


def test_a_power_of_an_integer_exponent_is_built_and_matches_numpy(tmp_path):
    text = _written(power_at, "power_at", tmp_path)
    x, n, count = _samples(BASES)
    native = run_samples(text, "power_at", {"x": x, "count": count}, len(x), tmp_path)[
        "out"
    ]
    want = x**n
    np.testing.assert_allclose(native, want, rtol=4 * EPS, atol=0)


def test_the_forward_derivative_of_the_power_is_built_and_matches_the_closed_form(
    tmp_path,
):
    derived = jvp(power_at, wrt=("x",))
    text = _written(derived, "power_at_forward", tmp_path)
    x, n, count = _samples(BASES)
    inputs = {"x": x, "count": count, "dot_x": np.ones(len(x))}
    native = run_samples(text, "power_at_forward", inputs, len(x), tmp_path)["dot_out"]
    want = np.where(
        n == 0, 0.0, n * x ** np.maximum(n - 1, 0)
    )  # the derivative of the constant 1 is 0
    np.testing.assert_allclose(native, want, rtol=8 * EPS, atol=0)


def test_the_reverse_derivative_of_a_sum_of_powers_is_built_and_matches_the_closed_form(
    tmp_path,
):
    derived = vjp(power_sum, wrt=("x",))
    text = _written(derived, "power_sum_reverse", tmp_path)
    x = np.array(BASES)
    bar = np.linspace(0.5, 2.0, len(x))
    native = run_samples(
        text, "power_sum_reverse", {"x": x, "bar_out": bar}, len(x), tmp_path
    )["bar_x"]
    n = np.arange(1, EXPONENTS)
    terms = n * x[:, None] ** (n - 1)
    want = bar * terms.sum(axis=1)
    scale = bar * np.abs(terms).sum(axis=1)
    assert np.all(np.abs(native - want) <= 12 * EPS * scale), (native, want)


@pytest.mark.parametrize("derivative", [False, True], ids=["primal", "jvp"])
def test_the_triangle_sum_is_built_and_matches_its_numpy_reference(
    derivative, tmp_path
):
    _kernel, _reference, names, wrt = CASES["triangle"]
    derived = jvp(triangle, wrt=("x",)) if derivative else triangle
    text = _written(derived, "triangle_written", tmp_path)
    columns = {
        name: np.array([p[i] for p in TRIANGLE_SAMPLES]) for i, name in enumerate(names)
    }
    if derivative:
        columns["dot_x"] = np.ones(len(TRIANGLE_SAMPLES))
    plane = "dot_out" if derivative else "out"
    native = run_samples(
        text, "triangle_written", columns, len(TRIANGLE_SAMPLES), tmp_path
    )[plane]
    for sample, point in enumerate(TRIANGLE_SAMPLES):
        value, dx, _dy, scale = triangle_reference(*point)
        assert abs(native[sample] - (dx if derivative else value)) <= _rounding(scale), (
            point
        )


@pytest.mark.parametrize("exponent", [0.0, 1.0, 0.5, 2.5])
def test_the_derivatives_of_a_power_of_a_real_exponent_are_built_and_match_the_closed_form(
    exponent, tmp_path
):
    @hawk.kernel
    def real_power(x: S, out: OUT):
        out = m.pow(x, exponent)

    x = np.array([-0.0, 0.0, 0.3, 1.0, 2.0, 3.5])
    # d/dx x ** e is 0 for e = 0, and e * x ** (e - 1) otherwise, an infinity at zero for 0 < e < 1; where the base is
    # negative the power of a fraction is not real, so the negative bases are left to the integer rows.
    with np.errstate(divide="ignore"):
        want = 0.0 * x if exponent == 0.0 else exponent * x ** (exponent - 1.0)
    forward = _written(jvp(real_power, wrt=("x",)), "real_forward", tmp_path)
    native = run_samples(
        forward, "real_forward", {"x": x, "dot_x": np.ones(len(x))}, len(x), tmp_path
    )["dot_out"]
    np.testing.assert_allclose(native, want, rtol=8 * EPS, atol=0)
    reverse = _written(vjp(real_power, wrt=("x",)), "real_reverse", tmp_path)
    native = run_samples(
        reverse, "real_reverse", {"x": x, "bar_out": np.ones(len(x))}, len(x), tmp_path
    )["bar_x"]
    np.testing.assert_allclose(native, want, rtol=8 * EPS, atol=0)


# A power of a vector or a matrix to an exponent of its own shape: the derivative with respect to the base is built on
# the host and checked against ``B * A ** (B - 1)``, which is 0 where the exponent is 0 and the base is zero too.
def _array_power(shape):
    @hawk.kernel
    def power_of_arrays(
        A: hawk.Tensor[shape],
        B: hawk.Tensor[shape],
        out: hawk.Mutable[hawk.Tensor[shape]],
    ):
        out = m.pow(A, B)

    return power_of_arrays


@pytest.mark.parametrize("shape", [(3,), (2, 3)], ids=["vector", "matrix"])
def test_the_derivatives_of_an_array_power_with_zeros_are_built_and_match_the_closed_form(
    shape, tmp_path
):
    from conftest import deploy_for

    kernel = _array_power(shape)
    samples = 4
    rng = np.random.default_rng(31)
    base = rng.uniform(0.5, 2.0, (*shape, samples))
    exponent = rng.choice([0.0, 1.0, 2.0, 2.5], (*shape, samples))
    base[..., 0], base[..., 1] = 0.0, -0.0
    exponent[..., 0] = np.array([0.0, 1.0, 2.0, 2.5])[
        np.arange(np.prod(shape)).reshape(shape) % 4
    ]
    exponent[..., 1] = 0.0
    base[..., 3] = -base[..., 3]
    exponent[..., 3] = np.round(exponent[..., 3])
    forward, reverse = deploy_for(
        [
            hawk.Kernel("array_forward", jvp(kernel, wrt=("A",))),
            hawk.Kernel("array_reverse", vjp(kernel, wrt=("A",))),
        ],
        str(tmp_path),
        ("host",),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        want = np.where(exponent == 0.0, 0.0, exponent * base ** (exponent - 1.0))
    # a plane holds the components of a sample in one axis, in row-major order
    planes = {"A": base, "B": exponent}
    flat = {name: value.reshape(-1, samples) for name, value in planes.items()}
    tangent = np.ones_like(flat["A"])
    got = forward(**flat, dot_A=tangent)
    np.testing.assert_allclose(
        np.asarray(got), want.reshape(-1, samples), rtol=8 * EPS, atol=0
    )
    got = reverse(**flat, bar_out=tangent)
    np.testing.assert_allclose(
        np.asarray(got), want.reshape(-1, samples), rtol=8 * EPS, atol=0
    )


@hawk.kernel
def tensor_select(
    A: hawk.Tensor[(3,)], B: hawk.Tensor[(3,)], out: hawk.Mutable[hawk.Tensor[(3,)]]
):
    """A component-wise comparison of two tensors as the condition of a select; the build refused it before."""
    out = m.where(A == B, 10.0 * A, m.where(A < 0.5, A - B, B))


def test_a_tensor_comparison_and_select_are_built_and_match_numpy(tmp_path):
    from conftest import deploy_for

    (plan,) = deploy_for([tensor_select], str(tmp_path), ("host",))
    a = np.array(
        [
            [0.0, -0.0, 1.0, 2.0, np.nan],
            [1.5, 0.25, -3.0, 0.75, 1.0],
            [-1.0, 2.0, 0.5, 0.5, 0.0],
        ]
    )
    b = np.array(
        [
            [0.0, 0.0, 1.0, 3.0, np.nan],
            [1.5, 0.5, -3.0, 0.5, 1.0],
            [-1.0, 2.0, 0.5, 0.25, 0.0],
        ]
    )
    got = plan(A=a, B=b)
    want = np.where(a == b, 10.0 * a, np.where(a < 0.5, a - b, b))
    np.testing.assert_array_equal(np.asarray(got), want)


def test_a_select_by_a_vector_of_comparisons_is_exported_as_c_and_matches_numpy(
    tmp_path, cache_dir
):
    """The embedded C unit holds the components of the vector of comparisons as truth values, so it compiles under C99 with
    every warning an error."""
    import _embedded as E
    from hawk.embedded import export

    art = export(tensor_select, tmp_path, precision="float64", cache_dir=cache_dir)
    assert [run["diagnostics"] for run in art.report["checks"]["cc"]] == [0, 0]
    a = np.array(
        [
            [0.0, -0.0, 1.0, 2.0, np.nan],
            [1.5, 0.25, -3.0, 0.75, 1.0],
            [-1.0, 2.0, 0.5, 0.5, 0.0],
        ]
    )
    b = np.array(
        [
            [0.0, 0.0, 1.0, 3.0, np.nan],
            [1.5, 0.5, -3.0, 0.5, 1.0],
            [-1.0, 2.0, 0.5, 0.25, 0.0],
        ]
    )
    status, held = E.run_c(art, tmp_path, a.shape[1], vin_A=a, vin_B=b)
    assert status == 0
    want = np.where(a == b, 10.0 * a, np.where(a < 0.5, a - b, b))
    np.testing.assert_array_equal(held["mut_out"], want)
