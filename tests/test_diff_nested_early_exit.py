# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A ``for`` that leaves early, nested in a ``for`` that leaves early, differentiates in both directions.

Two kernels, both with per-sample trip counts of the outer loop and of the inner loop:

* ``triangle``: the double sum of ``x**n * y**k`` over the first ``count`` outer turns ``n`` and, in turn ``n``, the
  first ``min(n + 1, depth)`` inner turns ``k``. The inner exit reads a value computed in the outer turn.
* ``level_driven``: the inner loop adds to its own sum until it passes a level that the outer loop raises every turn, so
  the inner exit reads a carried value of the outer loop and a carried value of its own.

The independent references are NumPy: the closed-form derivative of each sum, central differences of the NumPy primal, and
the transpose identity ``<bar, J t> = <J^T bar, t>`` over random tangents and cotangents. Samples differ in their counts:
no outer turn, one, a few, the full bound and beyond it; no inner turn and the full bound.
"""

from __future__ import annotations

import numpy as np
import pytest
from _eval import evaluate
from test_loop_early_exit import _traced

import hawk
import hawk.math as m
from hawk.diff import jvp, step_jvp, step_vjp, vjp
from hawk.errors import HawkError

CAP = 5
S = hawk.Scalar
OUT = hawk.Mutable[hawk.Scalar]
EPS = 2.0**-53
#: Step of the central differences.
H = 1e-5


@hawk.kernel
def triangle(x: S, y: S, count: S, depth: S, out: OUT):
    total = 0.0
    for n in range(CAP):
        if n >= count:
            break
        reach = m.minimum(n + 1.0, depth)
        row = 0.0
        for k in range(CAP):
            if k >= reach:
                break
            row = row + m.pow(x, n) * m.pow(y, k)
        total = total + row
    out = total


@hawk.kernel
def level_driven(x: S, g: S, count: S, out: OUT):
    level = 0.5
    total = 0.0
    for n in range(CAP):
        if n >= count:
            break
        level = level + x
        s = 0.0
        for _k in range(CAP):
            if s > level:
                break
            s = s + g * x + 0.1
        total = total + s * x
    out = total


def _turns(count: float) -> int:
    """How many outer turns run before ``n >= count`` leaves: ``count`` rounded up, within ``0`` and the bound."""
    return int(min(max(np.ceil(count), 0.0), CAP))


def triangle_reference(x, y, count, depth):
    """``(value, d/dx, d/dy, sum of the absolute terms of all three)`` of the double sum, term by term in NumPy."""
    value = dx = dy = scale = 0.0
    for n in range(_turns(count)):
        for k in range(int(min(n + 1.0, depth))):
            term = x**n * y**k
            d_x = n * x ** (n - 1) * y**k if n else 0.0
            d_y = k * x**n * y ** (k - 1) if k else 0.0
            value, dx, dy = value + term, dx + d_x, dy + d_y
            scale += abs(term) + abs(d_x) + abs(d_y)
    return value, dx, dy, scale


def level_reference(x, g, count):
    """``(value, d/dx, d/dg, scale)`` of ``level_driven``, with the inner trip count read from the closed form.

    The inner sum after ``j`` turns is ``j * a`` with ``a = g * x + 0.1``; it passes the level ``0.5 + (n + 1) * x`` at the
    top of turn ``floor(level / a) + 1``, so ``min(that, CAP)`` turns run and the row is ``turns * a * x``. The trip
    count is locally constant, so the derivative holds the count fixed.
    """
    a = g * x + 0.1
    value = dx = dg = scale = 0.0
    for n in range(_turns(count)):
        level = 0.5 + (n + 1) * x
        assert 1e-3 < (level / a) % 1 < 1 - 1e-3, "a sample too close to an inner exit changing"
        turns = min(int(level // a) + 1, CAP)
        value += turns * a * x
        dx += turns * (2 * g * x + 0.1)
        dg += turns * x * x
        scale += turns * (a * x + abs(2 * g * x + 0.1) + x * x)
    return value, dx, dg, scale


# x, y, count, depth: no outer turn; one; a few with a short inner reach; the full bound, with no inner turn,
# with one and with the full bound; and a count beyond the bound
TRIANGLE_SAMPLES = [
    (0.9, 0.7, 0.0, 3.0),
    (0.9, 0.7, 1.0, 4.0),
    (1.1, 0.6, 3.0, 2.0),
    (1.1, 0.6, 3.0, 0.0),
    (0.8, 1.2, 5.0, 9.0),
    (0.8, 1.2, 5.0, 1.0),
    (1.05, 0.95, 7.0, 9.0),
]
# x, g, count: the same spread of outer counts, with inner trip counts from one to the full bound
LEVEL_SAMPLES = [
    (0.8, 0.9, 0.0),
    (0.8, 0.9, 1.0),
    (0.35, 1.3, 3.0),
    (0.35, 0.5, 5.0),
    (1.4, 0.7, 6.0),
]


def _central(function, point, held):
    """A central difference of the NumPy primal in argument ``held``, and the bound its error cannot exceed.

    The error is ``H**2 / 6`` times the third derivative plus two roundings of the value over ``H``. The third derivative
    of the sum is bounded by the one of the same sum with every argument at its largest within the step, by ``300`` times
    the value there (the factor ``n (n - 1) (n - 2)`` of a power of at most ``CAP - 1`` over the power itself).
    """
    up, down = list(point), list(point)
    up[held] += H
    down[held] -= H
    high, low = function(*up)[0], function(*down)[0]
    bound = H**2 / 6 * 300 * max(abs(high), abs(low)) + 2 * EPS * max(abs(high), abs(low)) / H
    return (high - low) / (2 * H), bound


def _rounding(scale):
    """What the evaluation of a derivative may differ from its closed form by.

    Each term is a product of at most ``2 * CAP`` powers and factors, each rounding once, and a sum adds at most
    ``CAP**2`` terms: 100 roundings of the sum of the absolute terms bound it.
    """
    return 100 * EPS * scale


def _env(names, point, **more):
    return {**dict(zip(names, point)), **more}


CASES = {
    "triangle": (triangle, triangle_reference, ("x", "y", "count", "depth"), ("x", "y")),
    "level_driven": (level_driven, level_reference, ("x", "g", "count"), ("x", "g")),
}
SAMPLES = {"triangle": TRIANGLE_SAMPLES, "level_driven": LEVEL_SAMPLES}
POINTS = [(name, point) for name, points in SAMPLES.items() for point in points]
IDS = [f"{name}-{'-'.join(f'{v:g}' for v in point)}" for name, point in POINTS]


@pytest.mark.parametrize("name,point", POINTS, ids=IDS)
def test_the_primal_matches_its_numpy_reference(name, point):
    kernel, reference, names, _wrt = CASES[name]
    got = float(evaluate(kernel.sinks, _env(names, point))["out"])
    want, *_ = reference(*point)
    assert got == pytest.approx(want, rel=100 * EPS, abs=0)


@pytest.mark.parametrize("name,point", POINTS, ids=IDS)
def test_jvp_matches_the_closed_form_and_central_differences(name, point):
    kernel, reference, names, wrt = CASES[name]
    derivative = jvp(kernel, wrt=wrt)
    want = reference(*point)
    for slot, held in enumerate(wrt):
        tangent = {f"dot_{w}": float(w == held) for w in wrt}
        got = float(evaluate(derivative, _env(names, point, **tangent))["dot_out"])
        assert abs(got - want[1 + slot]) <= _rounding(want[3]), held
        central, bound = _central(reference, point, names.index(held))
        assert abs(got - central) <= bound + _rounding(want[3]), held


@pytest.mark.parametrize("name,point", POINTS, ids=IDS)
def test_vjp_matches_the_closed_form_and_central_differences(name, point):
    kernel, reference, names, wrt = CASES[name]
    got = evaluate(vjp(kernel, wrt=wrt), _env(names, point, bar_out=1.0))
    want = reference(*point)
    for slot, held in enumerate(wrt):
        assert abs(float(got[f"bar_{held}"]) - want[1 + slot]) <= _rounding(want[3]), held
        central, bound = _central(reference, point, names.index(held))
        assert abs(float(got[f"bar_{held}"]) - central) <= bound + _rounding(want[3]), held


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_two_directions_are_transposes_of_each_other(name):
    """``<bar, J t>`` against ``<J^T bar, t>`` over every sample with a random tangent and cotangent each.

    Both sides sum the same products in another order: they agree within 100 roundings of the sum of the absolute
    products.
    """
    kernel, reference, names, wrt = CASES[name]
    forward, reverse = jvp(kernel, wrt=wrt), vjp(kernel, wrt=wrt)
    rng = np.random.default_rng(20261209)
    pushed = pulled = scale = 0.0
    for point in SAMPLES[name]:
        tangent, bar = rng.normal(size=len(wrt)), rng.normal()
        env = _env(names, point)
        dot = float(
            evaluate(forward, {**env, **{f"dot_{w}": t for w, t in zip(wrt, tangent)}})["dot_out"]
        )
        back = evaluate(reverse, {**env, "bar_out": bar})
        pushed += bar * dot
        pulled += sum(float(back[f"bar_{w}"]) * t for w, t in zip(wrt, tangent))
        scale += abs(bar) * reference(*point)[3] * float(np.max(np.abs(tangent)))
    assert abs(pushed - pulled) <= _rounding(scale)


def test_the_second_derivative_through_both_loops_is_refused_by_name():
    """The forward derivative of the reverse one meets the inner loop of a derivative, which stays unbuilt."""
    wrt = CASES["triangle"][3]
    with pytest.raises(HawkError, match="differentiating a derivative's nested loop is not built"):
        jvp(vjp(triangle, wrt=wrt), wrt=wrt)


@hawk.kernel(steps=1)
def stepped(y: S, count: S, depth: S, terminated: hawk.Terminated, x: OUT):
    total = 0.0
    for n in range(CAP):
        if n >= count:
            break
        reach = m.minimum(n + 1.0, depth)
        row = 0.0
        for k in range(CAP):
            if k >= reach:
                break
            row = row + m.pow(x, n) * m.pow(y, k)
        total = total + row
    x = 0.5 * x + total


def test_the_step_forms_differentiate_the_nested_loops_of_one_launch():
    """One launch of the state ``x``: its new value is ``x / 2`` plus the triangle sum of the old one."""
    x, y, count, depth = TRIANGLE_SAMPLES[2]
    dx_new = 0.5 + triangle_reference(x, y, count, depth)[1]
    dy_new = triangle_reference(x, y, count, depth)[2]
    env = {"x": x, "y": y, "count": count, "depth": depth, "terminated": False}
    forward = evaluate(
        step_jvp(stepped, wrt=("y",)).sinks, {**env, "dot_x": 1.0, "dot_y": 0.0}
    )
    assert float(forward["dot_x"]) == pytest.approx(dx_new, rel=1e-13)
    forward = evaluate(
        step_jvp(stepped, wrt=("y",)).sinks, {**env, "dot_x": 0.0, "dot_y": 1.0}
    )
    assert float(forward["dot_x"]) == pytest.approx(dy_new, rel=1e-13)
    reverse = evaluate(
        tuple(step_vjp(stepped)), {**env, "bar_x_next": 1.0, "bar_t_next": 0.0}
    )
    assert float(reverse["bar_x"]) == pytest.approx(dx_new, rel=1e-13)
    assert float(reverse["bar_y"]) == pytest.approx(dy_new, rel=1e-13)


NESTED_REFUSALS = [
    (
        "a second break in the inner loop",
        "    s = x\n    for j in range(4):\n        for i in range(3):\n            if s > 1.0:\n"
        "                break\n            s = s * 2.0\n            if s > 2.0:\n                break\n",
        "ONE `if cond: break`",
    ),
    (
        "a continue in the inner loop",
        "    s = x\n    for j in range(4):\n        for i in range(3):\n            if s > 1.0:\n"
        "                continue\n            s = s * 2.0\n",
        "`continue`",
    ),
    (
        "a break meant for the outer loop, in an if of the inner loop",
        "    s = x\n    for j in range(4):\n        for i in range(3):\n            s = s * 2.0\n"
        "            if s > 1.0:\n                if s > 2.0:\n                    break\n",
        "TOP-LEVEL",
    ),
]


@pytest.mark.parametrize("case", NESTED_REFUSALS, ids=[c[0] for c in NESTED_REFUSALS])
def test_what_a_loop_may_not_do_stays_refused_inside_a_nested_loop(case):
    _label, body, needle = case
    source = "@kernel\ndef k(x: Scalar, out: Mutable[Scalar]):\n" + body + "    out = s\n"
    with pytest.raises((HawkError, SyntaxError)) as refusal:
        _traced(source)
    assert needle in str(refusal.value), str(refusal.value)
