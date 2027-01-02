# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The derivatives of a kernel with a segmented dispatch group, deployed and run as kernels of their own.

Oracles: central differences of the deployed primal (taken away from the points where the selector flips), and the derivative of
the same kernel written as a switch, which runs the same arithmetic of each arm."""

from __future__ import annotations

import numpy as np
import pytest

import hawk
from hawk import Mutable, Scalar
from hawk.diff import jvp, vjp
from hawk.math import dispatch, int32, where

N = 30
STEP = 1e-6
#: One arm's derivative is one correctly rounded product, times the seed or the tangent: two roundings of at most half an ulp each
#: per operation, so the switch form and the segmented form agree to four ulp of the value.
ULP_BOUND = 4 * np.finfo(np.float64).eps


def _picker(strategy: str, selector: str):
    """The kernel of one three-armed dispatch under ``strategy``, selected by the plane ``k`` or by the sign of ``x``."""
    if selector == "plane":
        @hawk.kernel
        def pick(x: Scalar, k: Scalar, y: Mutable[Scalar]):
            y = dispatch(int32(k), [x * 2.0, x * x * x, x + 1.0], strategy=strategy)
    else:
        @hawk.kernel
        def pick(x: Scalar, y: Mutable[Scalar]):
            y = dispatch(int32(where(x > 0.0, 1.0, 0.0)), [x * x * x, 2.0 * x], strategy=strategy)

    return pick


def _inputs(selector: str) -> dict:
    """The planes a run takes: samples of both signs, away from zero, and the arm each takes in the plane selector."""
    rng = np.random.default_rng(20261212)
    x = rng.uniform(0.4, 2.0, N) * rng.choice([-1.0, 1.0], N)
    return {"x": x, "k": np.arange(N) % 3 * 1.0} if selector == "plane" else {"x": x}


def _derivatives(kernel, wrt=("x",)):
    """The deployed vjp and jvp of ``kernel`` as plans."""
    reverse = hawk.Kernel(f"{kernel.name}_vjp", vjp(kernel, wrt=wrt))
    forward = hawk.Kernel(f"{kernel.name}_jvp", jvp(kernel, wrt=wrt))
    return hawk.deploy(reverse, targets=("host",)), hawk.deploy(forward, targets=("host",))


def _run(strategy: str, selector: str, seed: np.ndarray, tangent: np.ndarray):
    """``(value, vjp of the seed, jvp along the tangent)`` of the kernel under ``strategy``, each from its deployed plan."""
    kernel, planes = _picker(strategy, selector), _inputs(selector)
    reverse, forward = _derivatives(kernel)
    value = np.zeros(N)
    hawk.deploy(kernel, targets=("host",))(**planes, y=value)
    gradient, pushed = np.zeros(N), np.zeros(N)
    reverse(**planes, bar_y=seed, bar_x=gradient)
    forward(**planes, dot_x=tangent, dot_y=pushed)
    return value, gradient, pushed


@pytest.mark.parametrize("selector", ["plane", "sign"])
def test_the_deployed_derivatives_of_a_segmented_dispatch_equal_central_differences_of_the_deployed_primal(selector):
    rng = np.random.default_rng(7)
    seed, tangent = rng.normal(size=N), rng.normal(size=N)
    _, gradient, pushed = _run("segmented", selector, seed, tangent)
    kernel, planes = _picker("segmented", selector), _inputs(selector)
    plan = hawk.deploy(kernel, targets=("host",))

    def value_at(shift: float) -> np.ndarray:
        moved, out = {**planes, "x": planes["x"] + shift}, np.zeros(N)
        plan(**moved, y=out)
        return out

    # each sample's arm reads its own x, so one shift of every sample at once gives each sample's own slope
    slope = (value_at(STEP) - value_at(-STEP)) / (2.0 * STEP)
    np.testing.assert_allclose(pushed, tangent * slope, rtol=1e-6)
    np.testing.assert_allclose(gradient, seed * slope, rtol=1e-6)


@pytest.mark.parametrize("selector", ["plane", "sign"])
def test_the_deployed_derivatives_of_a_segmented_dispatch_equal_those_of_the_switch_form_to_the_ulp_bound(selector):
    rng = np.random.default_rng(11)
    seed, tangent = rng.normal(size=N), rng.normal(size=N)
    for segmented, switch in zip(_run("segmented", selector, seed, tangent), _run("switch", selector, seed, tangent), strict=True):
        np.testing.assert_allclose(segmented, switch, rtol=ULP_BOUND, atol=0.0)
