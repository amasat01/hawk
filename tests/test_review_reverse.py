# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The adjoint of a selection flows only through the arm that was taken.

An arm whose derivative is not finite outside its own domain (a root, a logarithm, a quotient, a power, an inverse
trigonometric or hyperbolic function, an overflowing exponential) must leave the gradient at the samples where it was not
chosen exactly zero, not ``0 * inf``. Each row is judged against the closed form of the derivative and against central
differences of the selection itself."""

from __future__ import annotations

import numpy as np
import pytest

import hawk
import hawk.math as m
from hawk import Kernel, Mutable, Scalar, kernel
from hawk.diff import vjp
from hawk.trace import flow

#: Samples inside and outside every domain below; 800 overflows the exponential, the others straddle each boundary.
X = np.array([-2.0, -1.0, 0.0, 0.5, 0.9, 3.0, 800.0])
FILL = np.array([5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0])
STEP = 1e-6

#: name: (arm as written in the kernel, domain condition as written, closed-form derivative, the arm in NumPy, domain in NumPy,
#:        samples on a boundary of the domain, where a central difference straddles the two sides)
ROWS = {
    "sqrt": ("hm.sqrt(x)", "x > 0.0", lambda x: 0.5 / np.sqrt(x), np.sqrt, lambda x: x > 0, (0.0,)),
    "rsqrt": ("hm.rsqrt(x)", "x > 0.0", lambda x: -0.5 * x**-1.5, lambda x: 1 / np.sqrt(x), lambda x: x > 0, (0.0,)),
    "log": ("hm.log(x)", "x > 0.0", lambda x: 1 / x, np.log, lambda x: x > 0, (0.0,)),
    "log1p": ("hm.log1p(x)", "x > -1.0", lambda x: 1 / (1 + x), np.log1p, lambda x: x > -1, (-1.0,)),
    "quotient": ("1.0 / x", "x > 0.0", lambda x: -1 / x**2, lambda x: 1 / x, lambda x: x > 0, (0.0,)),
    "power": ("x ** 0.5", "x > 0.0", lambda x: 0.5 * x**-0.5, lambda x: x**0.5, lambda x: x > 0, (0.0,)),
    "acos": ("hm.acos(x)", "(x > -1.0) & (x < 1.0)", lambda x: -1 / np.sqrt(1 - x * x), np.arccos,
             lambda x: (x > -1) & (x < 1), (-1.0,)),
    "asin": ("hm.asin(x)", "(x > -1.0) & (x < 1.0)", lambda x: 1 / np.sqrt(1 - x * x), np.arcsin,
             lambda x: (x > -1) & (x < 1), (-1.0,)),
    "atanh": ("hm.atanh(x)", "(x > -1.0) & (x < 1.0)", lambda x: 1 / (1 - x * x), np.arctanh,
              lambda x: (x > -1) & (x < 1), (-1.0,)),
    "acosh": ("hm.acosh(x)", "x > 1.0", lambda x: 1 / np.sqrt(x * x - 1), np.arccosh, lambda x: x > 1, ()),
    "exp_overflow": ("hm.exp(x)", "x < 50.0", np.exp, np.exp, lambda x: x < 50, ()),
    "log_of_sqrt": ("hm.log(hm.sqrt(x))", "x > 0.0", lambda x: 0.5 / x, lambda x: np.log(np.sqrt(x)), lambda x: x > 0, (0.0,)),
}


def _source() -> str:
    """One kernel with a ``where`` per row (each its own output) and one written as an ``if`` per row."""
    lines = ["def selections(x: Scalar, z: Scalar, " + ", ".join(f"w_{n}: Mutable[Scalar]" for n in ROWS)
             + ", " + ", ".join(f"b_{n}: Mutable[Scalar]" for n in ROWS) + "):"]
    for name, (arm, cond, *_rest) in ROWS.items():
        lines.append(f"    w_{name} = hm.where({cond}, {arm}, z)")
        lines.append(f"    if {cond}:")
        lines.append(f"        b_{name} = {arm}")
        lines.append("    else:")
        lines.append(f"        b_{name} = z")
    return "\n".join(lines) + "\n"


@pytest.fixture(scope="module")
def gradient(cache_dir):
    """``gradient(output, seed)``: bar_x of the reverse of the selection kernel, seeding only ``output`` with ones."""
    scope = flow.exec_source(_source(), {"Scalar": Scalar, "Mutable": Mutable, "hm": m}, name="selections.py")
    traced = kernel(scope["selections"])
    plan = hawk.deploy(Kernel("selections_vjp", vjp(traced, wrt=("x",))), targets=("host",), cache_dir=cache_dir)
    taken = {name for _role, name in plan.kernel.arg_spec}

    def run(output: str) -> np.ndarray:
        planes = {"x": X.copy(), "z": FILL.copy(), "bar_x": np.full(X.size, 7.0)}
        for name in ROWS:
            for prefix in ("w", "b"):
                planes[f"bar_{prefix}_{name}"] = np.ones(X.size) if f"{prefix}_{name}" == output else np.zeros(X.size)
        plan(**{name: value for name, value in planes.items() if name in taken})
        return planes["bar_x"]

    return run


def _central(name: str) -> np.ndarray:
    """Central differences of the selection ``where(domain, arm, FILL)`` at X, with the warnings of the masked samples off."""
    _arm, _cond, _derivative, function, domain, _edges = ROWS[name]

    def selected(x):
        with np.errstate(all="ignore"):
            return np.where(domain(x), function(x), FILL)

    h = STEP * np.maximum(1.0, np.abs(X))
    return (selected(X + h) - selected(X - h)) / (2 * h)


@pytest.mark.parametrize("prefix", ["w", "b"])
@pytest.mark.parametrize("name", list(ROWS))
def test_the_adjoint_is_the_derivative_of_the_taken_arm_and_zero_elsewhere(gradient, name, prefix):
    _arm, _cond, derivative, _function, domain, edges = ROWS[name]
    got = gradient(f"{prefix}_{name}")
    with np.errstate(all="ignore"):
        closed = np.where(domain(X), derivative(X), 0.0)
    assert np.all(np.isfinite(got)), f"{name}: {got.tolist()}"
    np.testing.assert_allclose(got, closed, rtol=1e-12, atol=0.0)
    away = ~np.isin(X, edges) & ~np.isin(X, [800.0])           # a sample on a boundary has no two-sided difference
    np.testing.assert_allclose(got[away], _central(name)[away], rtol=1e-5, atol=1e-7)
