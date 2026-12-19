# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A ``return`` inside a ``for``: the first iteration that reaches it gives the value of the kernel.

Rows: a float, an integer and a vector value from a static loop; a return from a nested loop leaves both; a loop
bounded at run time and a loop with its own ``break`` give NumPy's value; a kernel that returns nothing keeps the
Mutable it committed in the loop; the gradient of a loop return equals central differences away from the iteration
where the return switches; each refusal names its construct and its line."""

from __future__ import annotations

import itertools
import linecache

import numpy as np
import pytest
from _eval import evaluate

import hawk
import hawk.math as m
from hawk import HawkError, Index, Mutable, Scalar, Vector
from hawk.diff import vjp

XS = np.linspace(-1.0, 1.4, 25)
LIMIT = 1.8
STATIC = 10
_ids = itertools.count()


def _first_hit(x, cap=STATIC):
    """NumPy's loop for one sample: (iteration, value) of the first ``y > LIMIT``, or (None, final y)."""
    y = x
    for k in range(cap):
        y = np.sin(y) + 0.9 * y + 0.2
        if y > LIMIT:
            return k, y
    return None, y


@hawk.kernel
def float_return(x: Scalar) -> Scalar:
    y = x
    for _k in range(STATIC):
        y = m.sin(y) + 0.9 * y + 0.2
        if y > LIMIT:
            return y * 2.0
    return y - 1.0


@hawk.kernel
def integer_return(x: Scalar) -> Index:
    y = x
    for k in range(STATIC):
        y = m.sin(y) + 0.9 * y + 0.2
        if y > LIMIT:
            return k
    return m.index(x * 0.0 + 99.0, STATIC + 1)


@hawk.kernel
def vector_return(x: Scalar, v: Vector[3]) -> Vector[3]:
    y = x
    for _k in range(STATIC):
        y = m.sin(y) + 0.9 * y + 0.2
        if y > LIMIT:
            return v * y
    return v - y


@hawk.kernel
def nested_return(x: Scalar) -> Scalar:
    y = x
    for _i in range(4):
        for _j in range(4):
            y = m.sin(y) + 0.9 * y + 0.2
            if y > LIMIT:
                return y * 2.0
    return y - 1.0


@hawk.kernel
def runtime_bound_return(x: Scalar, n: Index) -> Scalar:
    y = x
    for _k in range(n, max=STATIC):
        y = m.sin(y) + 0.9 * y + 0.2
        if y > LIMIT:
            return y * 2.0
    return y - 1.0


@hawk.kernel
def author_break_return(x: Scalar) -> Scalar:
    y = x
    z = x * 0.0
    for _k in range(STATIC):
        y = m.sin(y) + 0.9 * y + 0.2
        if y > LIMIT:
            return y * 2.0
        z = z + 1.0
        if z > 6.5:
            break
    return y - 1.0 + z


@hawk.kernel
def mutable_return(x: Scalar, y: Mutable[Scalar]):
    y = x * 0.0
    s = x
    for _k in range(STATIC):
        s = m.sin(s) + 0.9 * s + 0.2
        y = 2.0 * s
        if s > LIMIT:
            return
        y = y + 5.0
    y = y - 1.0


@hawk.kernel
def nested_mutable_return(x: Scalar, y: Mutable[Scalar]):
    y = x * 0.0
    s = x
    for _i in range(3):
        for _j in range(3):
            s = m.sin(s) + 0.9 * s + 0.2
            y = 2.0 * s
            if s > LIMIT:
                return
        y = y + 5.0
    y = y - 1.0


@hawk.kernel
def unconditional_return(x: Scalar) -> Scalar:
    y = x
    for _k in range(3):
        y = y * 2.0 + 1.0
        return y
    return y - 1.0


def _out(kernel, x, **more):
    return np.array([evaluate(kernel.sinks, {"x": xi, **more})["out"] for xi in x])


def test_a_float_returned_from_a_static_loop_equals_numpy():
    want = []
    for x in XS:
        hit, y = _first_hit(x)
        want.append(y * 2.0 if hit is not None else y - 1.0)
    assert any(_first_hit(x)[0] is not None for x in XS) and any(_first_hit(x)[0] is None for x in XS)
    np.testing.assert_allclose(_out(float_return, XS), want, rtol=1e-14)


def test_an_integer_returned_from_a_static_loop_equals_numpy():
    want = [STATIC if _first_hit(x)[0] is None else _first_hit(x)[0] for x in XS]
    np.testing.assert_array_equal(_out(integer_return, XS), want)


def test_a_vector_returned_from_a_static_loop_equals_numpy():
    v = np.array([1.0, -2.0, 0.5])
    want = []
    for x in XS:
        hit, y = _first_hit(x)
        want.append(v * y if hit is not None else v - y)
    got = [evaluate(vector_return.sinks, {"x": x, "v": v})["out"] for x in XS]
    np.testing.assert_allclose(got, want, rtol=1e-14)


def test_a_return_from_a_nested_loop_leaves_both_loops():
    want = []
    for x in XS:
        hit, y = _first_hit(x, cap=16)
        want.append(y * 2.0 if hit is not None else y - 1.0)
    np.testing.assert_allclose(_out(nested_return, XS), want, rtol=1e-14)


@pytest.mark.parametrize("n", [0, 3, 10])
def test_a_return_from_a_loop_bounded_at_run_time_equals_numpy(n):
    want = []
    for x in XS:
        hit, y = _first_hit(x, cap=n)
        want.append(y * 2.0 if hit is not None else y - 1.0)
    np.testing.assert_allclose(_out(runtime_bound_return, XS, n=n), want, rtol=1e-14)


def test_a_return_from_a_loop_with_its_own_break_equals_numpy():
    want = []
    for x in XS:
        y, z, result = x, 0.0, None
        for _k in range(STATIC):
            y = np.sin(y) + 0.9 * y + 0.2
            if y > LIMIT:
                result = y * 2.0
                break
            z += 1.0
            if z > 6.5:
                break
        want.append(result if result is not None else y - 1.0 + z)
    np.testing.assert_allclose(_out(author_break_return, XS), want, rtol=1e-14)


def _mutable_reference(x, loops, cap):
    """NumPy of the Mutable kernels: ``y`` as committed at the first ``s > LIMIT``, else what the loops leave."""
    s, y = x, 0.0
    for _i in range(loops):
        for _j in range(cap):
            s = np.sin(s) + 0.9 * s + 0.2
            y = 2.0 * s
            if s > LIMIT:
                return y
        y = y + 5.0
    return y - 1.0


def test_a_kernel_that_returns_nothing_keeps_the_mutable_committed_before_the_return():
    want = [_mutable_reference(x, STATIC, 1) for x in XS]
    got = [evaluate(mutable_return.sinks, {"x": x})["y"] for x in XS]
    np.testing.assert_allclose(got, want, rtol=1e-14)


def test_a_kernel_that_returns_nothing_from_a_nested_loop_keeps_the_mutable_committed_before_the_return():
    want = [_mutable_reference(x, 3, 3) for x in XS]
    got = [evaluate(nested_mutable_return.sinks, {"x": x})["y"] for x in XS]
    np.testing.assert_allclose(got, want, rtol=1e-14)


def test_a_return_that_every_iteration_reaches_gives_the_first_iterations_value(tmp_path):
    plan = hawk.deploy(unconditional_return, targets=("host",), cache_dir=str(tmp_path))
    out = np.zeros(len(XS))
    plan.run(x=XS, out=out)
    np.testing.assert_allclose(out, 2.0 * XS + 1.0, rtol=1e-14)


COMPILED = {
    "float": (float_return, {}, np.float64),
    "integer": (integer_return, {}, np.int32),
    "nested": (nested_return, {}, np.float64),
    "run-time bound": (runtime_bound_return, {"n": np.full(len(XS), 4, dtype=np.int32)}, np.float64),
    "author break": (author_break_return, {}, np.float64),
}


@pytest.mark.parametrize("kernel, more, dtype", COMPILED.values(), ids=COMPILED.keys())
def test_the_compiled_kernel_returning_from_a_loop_equals_the_interpreter(kernel, more, dtype, tmp_path):
    plan = hawk.deploy(kernel, targets=("host",), cache_dir=str(tmp_path))
    out = np.zeros(len(XS), dtype=dtype)
    plan.run(x=XS, out=out, **more)
    np.testing.assert_allclose(out, _out(kernel, XS, **{k: int(v[0]) for k, v in more.items()}), rtol=1e-12)


def test_the_compiled_kernel_returning_a_vector_from_a_loop_equals_the_interpreter(tmp_path):
    v = np.array([1.0, -2.0, 0.5])
    plan = hawk.deploy(vector_return, targets=("host",), cache_dir=str(tmp_path))
    out = np.zeros((3, len(XS)))
    plan.run(x=XS, v=np.tile(v[:, None], (1, len(XS))), out=out)
    want = [evaluate(vector_return.sinks, {"x": x, "v": v})["out"] for x in XS]
    np.testing.assert_allclose(out.T, want, rtol=1e-12)


@hawk.kernel
def gradient_subject(x: Scalar) -> Scalar:
    y = x
    for _k in range(64):
        y_new = m.sin(y) + 0.5 * y * x
        if y_new > 1.8:
            return y_new * x
        y = y_new
    return y


def _gradient_reference(x):
    """Value and the returning iteration (-1: none) of one NumPy application."""
    y = x
    for k in range(64):
        y_new = np.sin(y) + 0.5 * y * x
        if y_new > 1.8:
            return y_new * x, k
        y = y_new
    return y, -1


def test_the_gradient_of_a_loop_return_equals_central_differences_away_from_the_switch():
    h = 1e-6
    xs = np.random.default_rng(5).uniform(0.6, 1.2, 64)
    reverse = vjp(gradient_subject, wrt=("x",))
    checked = 0
    for x in xs:
        (up, at_up), (down, at_down) = _gradient_reference(x + h), _gradient_reference(x - h)
        if at_up != at_down:
            continue
        central = (up - down) / (2 * h)
        got = evaluate(reverse, {"x": x, "bar_y": 1.0})["bar_x"]
        assert abs(got - central) <= 1e-6 * max(1.0, abs(central))
        checked += 1
    assert checked > 32


def _first_return(q):
    """A plain helper the step below inlines: it returns from its loop."""
    y = q
    for _k in range(64):
        y_new = m.sin(y) + 0.5 * y * q
        if y_new > 1.8:
            return y_new * q
        y = y_new
    return y


def _step(t_final: Scalar, terminated: hawk.Terminated, x: Mutable[Scalar], t: Mutable[Scalar]):
    x = 0.5 * _first_return(x)
    tn = t + 1.0
    t = tn
    terminated = tn >= t_final


def _step_reference(x):
    out = np.empty_like(x)
    for lane, q in enumerate(x):
        out[lane] = 0.5 * _gradient_reference(q)[0]
    return out


def test_the_recorded_run_reverse_through_a_loop_return_equals_central_differences(tmp_path):
    h, n = 1e-6, 64
    x = np.random.default_rng(5).uniform(0.6, 1.2, n)
    horizon = 1.0 + (np.arange(n) % 4)
    weight = np.linspace(0.5, 1.5, n)

    def model(x0):
        x0 = x0.copy()
        for s in range(4):
            x0 = np.where(s < horizon, _step_reference(x0), x0)
        return x0

    plan = hawk.deploy(hawk.kernel(_step, steps=1), record=True, window=4, cache_dir=str(tmp_path))
    runner = hawk.until_done(plan, max_steps=10, record=True, x=x.copy(), t=np.zeros(n), t_final=horizon)
    runner.run()
    np.testing.assert_allclose(np.asarray(runner.planes["x"]), model(x), rtol=1e-12)
    grads = np.asarray(runner.reverse({"x": weight})["x"])
    central = weight * (model(x + h) - model(x - h)) / (2 * h)
    steady = np.array([all(_gradient_reference(q + h)[1] == _gradient_reference(q - h)[1] for q in
                           _orbit(x0, horizon0)) for x0, horizon0 in zip(x, horizon)])
    assert steady.sum() > n // 2
    np.testing.assert_allclose(grads[steady], central[steady], rtol=1e-5)


def _orbit(x0, horizon0):
    """The states one sample's applications start from, for both sides of the difference."""
    q = x0
    for _ in range(int(horizon0)):
        yield q
        q = 0.5 * _gradient_reference(q)[0]


REFUSED = {
    "a return inside a with of a for": (
        "for _k in range(3):\n    with open('x') as fh:\n        return x\nreturn x",
        "`With` is not a HAWK body form"),
    "a bare return beside a value": (
        "y = x\nfor _k in range(3):\n    if y > 1.0:\n        return\n    y = y + 1.0\nreturn y",
        "a bare `return` in a body that returns a value: every path returns one"),
    "a path that ends without a return": (
        "y = x\nfor _k in range(3):\n    if y > 1.0:\n        return y\n    y = y + 1.0",
        "can end without a `return`"),
    "two layouts from one loop": (
        "y = x\nfor _k in range(3):\n    if y > 1.0:\n        return y\n    if y < -1.0:\n        return y, y\n"
        "    y = y + 1.0\nreturn y",
        "returns a float64 scalar at line 5 and a tuple of 2 at line 7; every `return` gives the same layout"),
    "a tuple returned from a loop": (
        "y = x\nfor _k in range(3):\n    if y > 1.0:\n        return y, y\n    y = y + 1.0\nreturn y, y",
        "the `return` at line 5 inside a `for` gives a tuple of 2; a `return` inside a `for` gives one number or "
        "one vector"),
}


def _build(body, params="x: Scalar"):
    source = f"def f({params}) -> Scalar:\n" + "".join(f"    {ln}\n" for ln in body.splitlines())
    name = f"<loop-return-{next(_ids)}>"
    linecache.cache[name] = (len(source), None, source.splitlines(True), name)
    scope = {"hawk": hawk, "m": m, "Scalar": Scalar, "Vector": Vector, "Index": Index, "Mutable": Mutable}
    exec(compile(source, name, "exec"), scope)  # test fixture
    return hawk.kernel(scope["f"])


@pytest.mark.parametrize("body, words", REFUSED.values(), ids=REFUSED.keys())
def test_a_return_inside_a_for_that_the_rules_refuse_is_refused_with_its_words(body, words):
    with pytest.raises(HawkError) as refusal:
        _build(body)
    assert words in str(refusal.value)
    assert "hawk_loop" not in str(refusal.value) and "__hawk" not in str(refusal.value)


SCATTER_PARAMS = "x: Scalar, lane: Index, acc: Mutable[Scalar]"
SCATTER_WORDS = ("a `return` inside a `for` that scatters is not a body form: the loop is unrolled while the body is "
                 "traced and each iteration is its own commit. Keep the value in a name bound before the loop")


SCATTERING = {
    "a return in an if": ("y = x\nfor _k in range(3):\n    y = y + 1.0\n    hawk.scatter(acc)[lane] += y\n"
                          "    if y > 1.0:\n        return y\nreturn y", 6),
    "an unconditional return": ("y = x\nfor _k in range(3):\n    y = y + 1.0\n    hawk.scatter(acc)[lane] += y\n"
                                "    return y\nreturn y", 5),
}


@pytest.mark.parametrize("body, line", SCATTERING.values(), ids=SCATTERING.keys())
def test_a_return_inside_a_for_that_scatters_is_refused_naming_the_return_and_what_to_write(body, line):
    with pytest.raises(HawkError) as refusal:
        _build(body, SCATTER_PARAMS)
    assert SCATTER_WORDS in str(refusal.value)
    assert f">:{line + 1}:" in str(refusal.value)       # the body starts on line 2 of the built source
    assert "branch" not in str(refusal.value)


def _loops_of(node, found):
    if node in found:
        return
    found.append(node)
    for operand in node.operands:
        _loops_of(operand, found)


@pytest.mark.parametrize("kernel", [float_return, nested_return, runtime_bound_return, author_break_return,
                                    vector_return], ids=["float", "nested", "run-time bound", "author break", "vector"])
def test_the_carries_of_a_loop_are_numbered_by_their_position(kernel):
    from hawk import _ir
    nodes: list = []
    for sink in kernel.sinks:
        _loops_of(sink, nodes)
    loops = [n for n in nodes if _ir.is_a(n, "loop")]
    assert loops
    for loop in loops:
        assert [c.field_int("slot") for c in loop.field_nodes("carries")] == list(range(len(loop.field_nodes("carries"))))
