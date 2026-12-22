# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The gradient of a ``return`` inside a ``for`` that runs its count: a loop bounded at run time, a loop with its own
``break`` before or after the return, two loops in sequence, and a hand-written done-flag loop. Each equals central
differences of the NumPy primal on the samples whose path (the iteration and the branch that gave the value) does not
change within the step; the reverse of a recorded run does the same."""

from __future__ import annotations

import numpy as np
import pytest
from _eval import evaluate

import hawk
import hawk.math as m
from hawk import Index, Mutable, Scalar, Terminated
from hawk.diff import vjp

H = 1e-6
CAP = 12
XS = np.random.default_rng(3).uniform(0.6, 1.2, 64)


def _step_of(y, x):
    return np.sin(y) + 0.5 * y * x


def _runtime_reference(x, n=CAP):
    y = x
    for k in range(min(n, CAP)):
        y_new = _step_of(y, x)
        if y_new > 1.8:
            return y_new * x, k
        y = y_new
    return y, -1


def _break_before_reference(x, n=CAP):
    y = x
    for k in range(CAP):
        if y > 1.5:
            return y * 3.0, ("break", k)
        y_new = _step_of(y, x)
        if y_new > 1.8:
            return y_new * x, ("return", k)
        y = y_new
    return y * 3.0, ("end", CAP)


def _break_after_reference(x, n=CAP):
    y = x
    for k in range(CAP):
        y_new = _step_of(y, x)
        if y_new > 1.8:
            return y_new * x, ("return", k)
        y = y_new
        if y > 1.7:
            return y * 3.0, ("break", k)
    return y * 3.0, ("end", CAP)


def _nested_reference(x, n=CAP):
    y = x
    for i in range(4):
        for j in range(4):
            y_new = _step_of(y, x)
            if y_new > 1.8:
                return y_new * x, (i, j)
            y = y_new
    return y, (4, 4)


def _two_loops_reference(x, n=CAP):
    y = x
    for k in range(8):
        y_new = _step_of(y, x)
        if y_new > 1.8:
            return y_new * x, ("first", k)
        y = y_new
    for k in range(8):
        y_new = _step_of(y, x) + 0.3
        if y_new > 2.4:
            return y_new + 1.0, ("second", k)
        y = y_new
    return y, ("end", 8)


@hawk.kernel
def runtime_bound(x: Scalar, n: Index) -> Scalar:
    y = x
    for _k in range(n, max=CAP):
        y_new = m.sin(y) + 0.5 * y * x
        if y_new > 1.8:
            return y_new * x
        y = y_new
    return y


@hawk.kernel
def break_before(x: Scalar) -> Scalar:
    y = x
    for _k in range(CAP):
        if y > 1.5:
            break
        y_new = m.sin(y) + 0.5 * y * x
        if y_new > 1.8:
            return y_new * x
        y = y_new
    return y * 3.0


@hawk.kernel
def break_after(x: Scalar) -> Scalar:
    y = x
    for _k in range(CAP):
        y_new = m.sin(y) + 0.5 * y * x
        if y_new > 1.8:
            return y_new * x
        y = y_new
        if y > 1.7:
            break
    return y * 3.0


@hawk.kernel
def nested(x: Scalar) -> Scalar:
    y = x
    for _i in range(4):
        for _j in range(4):
            y_new = m.sin(y) + 0.5 * y * x
            if y_new > 1.8:
                return y_new * x
            y = y_new
    return y


@hawk.kernel
def two_loops(x: Scalar) -> Scalar:
    y = x
    for _k in range(8):
        y_new = m.sin(y) + 0.5 * y * x
        if y_new > 1.8:
            return y_new * x
        y = y_new
    for _k in range(8):
        y_new = m.sin(y) + 0.5 * y * x + 0.3
        if y_new > 2.4:
            return y_new + 1.0
        y = y_new
    return y


@hawk.kernel
def done_flag(x: Scalar, n: Index) -> Scalar:
    """The loop written by hand: a bool carry, no ``return`` in it."""
    y = x
    r = x * 0.0
    done = x < -1.0e30
    for _k in range(n, max=CAP):
        y_new = m.sin(y) + 0.5 * y * x
        hit = m.logical_not(done) & (y_new > 1.8)
        r = m.where(hit, y_new * x, r)
        done = done | hit
        y = m.where(done, y, y_new)
    return m.where(done, r, y)


def _done_flag_reference(x, n=CAP):
    return _runtime_reference(x, n)


CASES = {
    "run-time bound, n = 0": (runtime_bound, _runtime_reference, {"n": 0}),
    "run-time bound, n = 1": (runtime_bound, _runtime_reference, {"n": 1}),
    "run-time bound, n = 5": (runtime_bound, _runtime_reference, {"n": 5}),
    "run-time bound, n = 12": (runtime_bound, _runtime_reference, {"n": 12}),
    "break before the return": (break_before, _break_before_reference, {}),
    "break after the return": (break_after, _break_after_reference, {}),
    "nested loops": (nested, _nested_reference, {}),
    "two loops in sequence": (two_loops, _two_loops_reference, {}),
    "hand-written done flag": (done_flag, _done_flag_reference, {"n": 7}),
}


@pytest.mark.parametrize("kernel, reference, more", CASES.values(), ids=CASES.keys())
def test_the_gradient_of_a_loop_that_runs_its_count_equals_central_differences(kernel, reference, more):
    reverse = vjp(kernel, wrt=("x",))
    sink = "out" if kernel.returns == "out" else "y"
    n = more.get("n", CAP)
    checked = 0
    for x in XS:
        (up, path_up), (down, path_down) = reference(x + H, n), reference(x - H, n)
        if path_up != path_down:
            continue
        central = (up - down) / (2 * H)
        got = evaluate(reverse, {"x": x, f"bar_{sink}": 1.0, **more})["bar_x"]
        assert got == pytest.approx(central, rel=1e-5, abs=1e-8)
        checked += 1
    assert checked > len(XS) // 2


def _break_helper(q):
    """A plain helper the recorded step inlines: a ``break`` before the ``return``."""
    y = q
    for _k in range(CAP):
        if y > 1.5:
            break
        y_new = m.sin(y) + 0.5 * y * q
        if y_new > 1.8:
            return y_new * q
        y = y_new
    return y * 3.0


def _step(t_final: Scalar, terminated: Terminated, x: Mutable[Scalar], t: Mutable[Scalar]):
    x = 0.25 * _break_helper(x)
    tn = t + 1.0
    t = tn
    terminated = tn >= t_final


def test_the_recorded_run_reverse_through_a_loop_with_a_break_and_a_return_equals_central_differences(tmp_path):
    n = len(XS)
    horizon = 1.0 + (np.arange(n) % 3)
    weight = np.linspace(0.5, 1.5, n)

    def apply(x0):
        return np.array([0.25 * _break_before_reference(q)[0] for q in x0])

    def paths(x0, steps):
        keys, q = [], x0
        for _ in range(int(steps)):
            keys.append(_break_before_reference(q)[1])
            q = 0.25 * _break_before_reference(q)[0]
        return keys

    def model(x0):
        x0 = x0.copy()
        for s in range(3):
            x0 = np.where(s < horizon, apply(x0), x0)
        return x0

    plan = hawk.deploy(hawk.kernel(_step, steps=1), record=True, window=4, cache_dir=str(tmp_path))
    runner = hawk.until_done(plan, max_steps=10, record=True, x=XS.copy(), t=np.zeros(n), t_final=horizon)
    runner.run()
    np.testing.assert_allclose(np.asarray(runner.arrays["x"]), model(XS), rtol=1e-12)
    grads = np.asarray(runner.reverse({"x": weight})["x"])
    central = weight * (model(XS + H) - model(XS - H)) / (2 * H)
    steady = np.array([paths(a + H, s) == paths(a - H, s) for a, s in zip(XS, horizon)])
    assert steady.sum() > n // 2
    np.testing.assert_allclose(grads[steady], central[steady], rtol=1e-5)
