# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Kernels written in native C++ and raised by ``hawk.raise_kernel``, against the same kernels authored in hawk.

Every raised kernel has an authored twin: the two have one IR digest and run to the same values, and the values are checked
against a NumPy reference written in the test. The C++ sources are in ``tests/data/raised``.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

import hawk
import hawk.math as m
from hawk import HawkError, Mutable, Param, Scalar, _ir
from hawk.diff import jvp, vjp
from hawk.trace.kernel import Kernel

SOURCES = pathlib.Path(__file__).parent / "data" / "raised"
BUILD = {
    "entry": str(SOURCES / "entry.cpp"),
    "roots": [str(SOURCES)],
    "include": [str(SOURCES)],
}
N = 64
RNG = np.random.default_rng(20261203)
#: Positive and well apart, so a square root and an absolute value are smooth at every sample.
X = RNG.uniform(1.0, 2.0, N)
Y = RNG.uniform(-3.0, -2.0, N)
V = RNG.uniform(1.0, 9.0, N)


@hawk.kernel
def scaled(x: Scalar, y: Scalar, k: Param, out: Mutable[Scalar]):
    out = k * x * y + x - 0.5 * y


@hawk.kernel
def clamped(v: Scalar, limit: Param, out: Mutable[Scalar]):
    r = v * 2.0
    if v > limit:
        r = limit + v * 0.5
    else:
        r = r - limit
    out = r


@hawk.kernel
def newton(v: Scalar, out: Mutable[Scalar]):
    root = v
    for i in range(8):
        root = 0.5 * (root + v / root)
        if m.abs(root * root - v) < 1e-12:
            break
    out = root


@hawk.kernel
def magnitude(x: Scalar, y: Scalar, out: Mutable[Scalar]):
    out = m.sqrt(x * x + y * y) + m.abs(x - y)


def _raised(name: str) -> Kernel:
    return hawk.raise_kernel(BUILD, f"tests::{name}")


#: name -> (authored twin, the arguments of a call, the NumPy reference of ``out``, its relative tolerance).
#: The tolerance of the straight cases is the rounding of at most eight operations, 8 * 2**-53 < 1e-15, taken as 1e-14.
#: A Newton iteration stops when the residual of the square is under 1e-12, so the root is within 1e-12 / (2 * sqrt(v))
#: <= 5e-13 of the square root, and 1e-11 absolute covers it.
CASES = {
    "scaled": (
        scaled,
        {"x": X, "y": Y, "k": 1.5},
        lambda a: a["k"] * a["x"] * a["y"] + a["x"] - 0.5 * a["y"],
        1e-14,
    ),
    "clamped": (
        clamped,
        {"v": V, "limit": 4.0},
        lambda a: np.where(
            a["v"] > a["limit"], a["limit"] + 0.5 * a["v"], 2.0 * a["v"] - a["limit"]
        ),
        1e-14,
    ),
    "newton": (newton, {"v": V}, lambda a: np.sqrt(a["v"]), 1e-11),
    "magnitude": (
        magnitude,
        {"x": X, "y": Y},
        lambda a: np.sqrt(a["x"] ** 2 + a["y"] ** 2) + np.abs(a["x"] - a["y"]),
        1e-14,
    ),
}


@pytest.mark.parametrize("name", CASES)
def test_a_raised_kernel_has_the_digest_and_the_values_of_its_authored_twin(name):
    twin, arguments, reference, tolerance = CASES[name]
    raised = _raised(name)
    assert _ir.digest(raised.walk) == _ir.digest(twin.walk)
    got = raised(**arguments)
    assert np.array_equal(got, twin(**arguments))
    np.testing.assert_allclose(
        got, reference(arguments), rtol=tolerance, atol=tolerance
    )


def _derived(make, kernel: Kernel, wrt) -> Kernel:
    return Kernel(f"{kernel.name}_{make.__name__}", make(kernel, wrt=wrt))


def test_the_derivatives_of_a_raised_kernel_are_the_twins_and_match_central_differences():
    raised, twin = _raised("magnitude"), magnitude
    wrt = ("x", "y")
    tangent = {"dot_x": RNG.uniform(-1.0, 1.0, N), "dot_y": RNG.uniform(-1.0, 1.0, N)}
    cotangent = RNG.uniform(-1.0, 1.0, N)
    primal = {"x": X, "y": Y}
    forward = _derived(jvp, raised, wrt)(**primal, **tangent)
    reverse = _derived(vjp, raised, wrt)(**primal, bar_out=cotangent)
    assert np.array_equal(forward, _derived(jvp, twin, wrt)(**primal, **tangent))
    twin_reverse = _derived(vjp, twin, wrt)(**primal, bar_out=cotangent)
    assert reverse.keys() == twin_reverse.keys() == {"bar_x", "bar_y"}
    for plane in reverse:
        assert np.array_equal(reverse[plane], twin_reverse[plane])

    # The central difference (f(a + h) - f(a - h)) / 2h of this kernel, with h = 1e-5 and x - y of every sample over 3
    # (away from the kink of abs): it errs by h**2 / 6 * |f'''| <= 1e-10 * 1 (the third derivative of sqrt(x*x + y*y) is under 1 when
    # the radius is over 2) plus rounding, 2**-53 * |f| / h <= 1.1e-16 * 9 / 1e-5 = 1e-10. The bound 1e-8 keeps a 100-fold margin.
    h, bound = 1e-5, 1e-8

    def difference(shift):
        return (
            raised(x=X + h * shift["x"], y=Y + h * shift["y"])
            - raised(x=X - h * shift["x"], y=Y - h * shift["y"])
        ) / (2 * h)

    along = difference({"x": tangent["dot_x"], "y": tangent["dot_y"]})
    np.testing.assert_allclose(forward, along, rtol=0, atol=bound)
    # Samples do not interact, so the vjp of sample i is the cotangent times the partial derivative of sample i.
    for name in wrt:
        unit = {plane: np.full(N, float(plane == name)) for plane in wrt}
        np.testing.assert_allclose(
            reverse[f"bar_{name}"], cotangent * difference(unit), rtol=0, atol=bound
        )


def test_the_mapping_and_the_response_file_give_the_same_kernel(tmp_path):
    response = tmp_path / "build.rsp"
    response.write_text(
        "\n".join(
            [
                "--entry",
                BUILD["entry"],
                "--root",
                *BUILD["roots"],
                *(f"-I{folder}" for folder in BUILD["include"]),
            ]
        )
        + "\n"
    )
    from_file = hawk.raise_kernel(response, "tests::scaled")
    assert _ir.digest(from_file.walk) == _ir.digest(_raised("scaled").walk)
    assert _ir.digest(from_file.walk) == _ir.digest(scaled.walk)


def test_the_library_states_what_it_refuses_in_its_own_words():
    with pytest.raises(
        HawkError, match="tests::absent is not defined in a project file"
    ):
        hawk.raise_kernel(BUILD, "tests::absent")
    with pytest.raises(
        HawkError, match="the request names cxx, which the library supplies itself"
    ) as named:
        hawk.raise_kernel({**BUILD, "cxx": "/usr/bin/c++"}, "tests::scaled")
    assert named.value.code == "bad_request"
    unbounded = {**BUILD, "entry": str(SOURCES / "unbounded_entry.cpp")}
    with pytest.raises(
        HawkError,
        match="a `while` without `aether::bounded\\(condition, bound\\)` is left; state its bound",
    ):
        hawk.raise_kernel(unbounded, "tests::unbounded")


def test_a_raised_kernel_is_an_ordinary_kernel_built_and_run_for_the_default_target():
    raised = _raised("scaled")
    assert type(raised) is type(scaled)
    plan = hawk.deploy(raised)
    out = np.zeros(N)
    hawk.run(plan, x=X, y=Y, k=1.5, out=out)
    np.testing.assert_allclose(out, 1.5 * X * Y + X - 0.5 * Y, rtol=1e-14)
