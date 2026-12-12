# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``hawk.reverse`` over a recorded graph: gradients through a chain, a fork, an IF and a WHILE. Each row names its oracle: the
closed form of the arithmetic the graph records, and central differences of the forward replay of the same graph."""

from __future__ import annotations

import numpy as np
import pytest
from _own_views import OwnViews
from conftest import Place

import hawk
from hawk import HawkError, Index, Mutable, Param, Scalar, Table, UInt32, Vector
from hawk.math import dispatch, int32, where

N = 9
RNG = np.random.default_rng(7)
X = 0.5 + 0.3 * np.arange(N)
W = 1.7 + 0.1 * np.arange(N)
RTOL = 1e-12


@hawk.kernel
def scale(x: Scalar, w: Scalar, y: Mutable[Scalar]):
    y = w * x


@hawk.kernel
def axpb(x: Scalar, a: hawk.Param, b: hawk.Param, y: Mutable[Scalar]):
    y = a * x + b


@hawk.kernel
def square(y: Scalar, z: Mutable[Scalar]):
    z = y * y


@hawk.kernel
def product(a: Scalar, b: Scalar, z: Mutable[Scalar]):
    z = a * b


@hawk.kernel
def shift(x: Scalar, a: hawk.Param, k: hawk.Int32, y: Mutable[Scalar]):
    y = where(k > 0, a * x, x)


@hawk.kernel
def tick(c: Mutable[UInt32]):
    c = where(c > 0, c - 1, c)


def cell(value: int) -> np.ndarray:
    """A one-element condition cell."""
    return np.array([value], dtype=np.uint32)


def central(forward, array, index, step=1e-6):
    """The central difference of ``forward()`` (a number) with respect to ``array[index]``."""
    held = float(array[index])                                   # a value: a card array's element is a view
    array[index] = held + step
    high = forward()
    array[index] = held - step
    low = forward()
    array[index] = held
    return (high - low) / (2.0 * step)


# 1. a chain through two launches

@hawk.Graph.builder
def chain(x, w, y, z) -> hawk.Graph:
    g = hawk.Graph(record=True)
    scale(x, w, y=y)
    square(y, z=z)
    return g


def test_a_chain_of_two_launches_gives_the_closed_form_and_agrees_with_central_differences(place):
    x, w, y, z = place.array(X), place.array(W), place.zeros(N), place.zeros(N)
    graph = chain(x, w, y, z)
    assert isinstance(graph.record, hawk.graph.GraphRecord)
    graph()
    gradients = hawk.reverse(graph.record, {"z": place.array(np.ones(N))})
    np.testing.assert_allclose(place.host(gradients["x"]), 2.0 * W * W * X, rtol=RTOL)
    np.testing.assert_allclose(place.host(gradients["w"]), 2.0 * W * X * X, rtol=RTOL)
    assert sorted(gradients) == ["w", "x"]                       # y is written before it is read: not an input

    def forward():
        graph()
        return float(z.sum())

    for index in (0, 4, N - 1):
        np.testing.assert_allclose(float(gradients["x"][index]), central(forward, x, index), rtol=1e-6)
        np.testing.assert_allclose(float(gradients["w"][index]), central(forward, w, index), rtol=1e-6)


def test_a_cotangent_is_a_seed_per_element_and_a_replay_reads_the_arrays_as_they_are_then(place):
    x, w, y, z = place.array(X), place.array(W), place.zeros(N), place.zeros(N)
    graph = chain(x, w, y, z)
    cotangent = RNG.standard_normal(N)
    x += 1.0
    graph()
    gradients = hawk.reverse(graph.record, {"z": place.array(cotangent)})
    np.testing.assert_allclose(place.host(gradients["x"]), 2.0 * W * W * (X + 1.0) * cotangent, rtol=RTOL)


# 2. wrt: every float input by default, a name or a list of names, the refusals by name

def test_wrt_selects_inputs_refuses_the_unknown_and_leaves_an_integer_plane_out():
    x, w, y, z = X.copy(), W.copy(), np.zeros(N), np.zeros(N)
    graph = chain(x, w, y, z)
    graph()
    record = graph.record
    assert sorted(hawk.reverse(record, {"z": np.ones(N)}, wrt="x")) == ["x"]
    assert sorted(hawk.reverse(record, {"z": np.ones(N)}, wrt=["w", "x"])) == ["w", "x"]
    with pytest.raises(HawkError, match=r"wrt 'nope' is not a plane of the graph; its planes are \['w', 'x', 'y', 'z'\]"):
        hawk.reverse(record, {"z": np.ones(N)}, wrt="nope")
    at_y = hawk.reverse(record, {"z": np.ones(N)}, wrt="y")    # written before anything reads it: the cotangent at its write
    assert sorted(at_y) == ["y"]
    np.testing.assert_allclose(at_y["y"], 2.0 * W * X, rtol=RTOL)
    with pytest.raises(HawkError, match="cotangent 'nope' is not a plane"):
        hawk.reverse(record, {"nope": np.ones(N)})
    with pytest.raises(HawkError, match="has shape"):
        hawk.reverse(record, {"z": np.ones(N + 1)})
    with pytest.raises(HawkError, match="wrt= selects among a graph's inputs"):
        hawk.reverse(hawk.until_done.__self__ if False else _run_record(), {}, wrt="x")


BY_VALUE_REFUSAL = "wrt '%s' is bound by value, which has no gradient: gradients through a recorded graph are with respect to arrays"


def _run_record():
    """The record of a recorded run, for the row that a runner's reverse takes no wrt."""
    from hawk.runner import RunRecord

    return RunRecord(None)


def test_a_plane_bound_by_a_number_is_refused_by_name_and_an_integer_plane_is_skipped():
    @hawk.Graph.builder
    def with_number(x, y, c) -> hawk.Graph:
        g = hawk.Graph(record=True)
        axpb(x, a=3.0, b=1.0, y=y)
        tick(c)
        return g

    x, y, c = X.copy(), np.zeros(N), cell(2)
    graph = with_number(x, y, c)
    graph()
    seed = {"y": np.ones(N)}
    np.testing.assert_allclose(hawk.reverse(graph.record, seed)["x"], 3.0, rtol=RTOL)
    assert sorted(hawk.reverse(graph.record, seed)) == ["x"]                    # a number is no input
    assert hawk.reverse(graph.record, seed, wrt="c") == {}                      # an integer plane is left out
    with pytest.raises(HawkError, match=BY_VALUE_REFUSAL % "a"):
        hawk.reverse(graph.record, seed, wrt="a")


def test_a_gradient_asked_of_a_parameter_bound_by_value_is_refused_and_the_plane_it_names_gives_the_gradient():
    """The gradient of a recorded graph with respect to a ``Param`` bound by value is not built yet: asking for it, in ``wrt=``
    or by key in the result, is refused by name, and the way out the refusal gives is held here against the closed form. The
    test becomes a value row for the parameter itself when the ability is built."""

    @hawk.kernel
    def scaled(x: Scalar, a: Param, y: Mutable[Scalar]):
        y = a * x * x

    @hawk.kernel
    def scaled_by_plane(x: Scalar, a: Scalar, y: Mutable[Scalar]):
        y = a * x * x

    def recorded(kernel, a):
        out = np.zeros(N)
        graph = hawk.Graph(record=True).add(hawk.deploy(kernel, reverse=True).bind(x=X.copy(), a=a, y=out), name="s").build()
        graph.launch()
        return hawk.reverse(graph.record, {"s.y": np.ones(N)})

    x = X.copy()
    graph = hawk.Graph(record=True).add(hawk.deploy(scaled, reverse=True).bind(x=x, a=0.5, y=np.zeros(N)), name="s").build()
    graph.launch()
    with pytest.raises(HawkError, match=BY_VALUE_REFUSAL % "a"):
        hawk.reverse(graph.record, {"s.y": np.ones(N)}, wrt=["x", "a"])
    grads = hawk.reverse(graph.record, {"s.y": np.ones(N)})
    assert sorted(grads) == ["x"] and "a" not in grads
    with pytest.raises(KeyError, match="'a' is bound by value, which has no gradient.*one value per sample"):
        grads["a"]
    with pytest.raises(KeyError):
        grads["nope"]

    plane_grads = recorded(scaled_by_plane, np.full(N, 0.5))
    np.testing.assert_allclose(plane_grads["a"], x * x, rtol=RTOL)             # d(a x^2)/da per sample
    np.testing.assert_allclose(plane_grads["a"].sum(), (x * x).sum(), rtol=RTOL)
    np.testing.assert_allclose(plane_grads["x"], 2 * 0.5 * x, rtol=RTOL)


def test_a_kernel_that_reads_an_integer_plane_is_reversed_and_the_integer_plane_has_no_gradient():
    @hawk.Graph.builder
    def with_integer(x, k, y) -> hawk.Graph:
        g = hawk.Graph(record=True)
        shift(x, a=3.0, k=k, y=y)
        return g

    x, k = X.copy(), (np.arange(N) % 2).astype(np.int32)
    graph = with_integer(x, k, np.zeros(N))
    graph()
    gradients = hawk.reverse(graph.record, {"y": np.ones(N)})
    np.testing.assert_allclose(gradients["x"], np.where(k > 0, 3.0, 1.0), rtol=RTOL)   # dy/dx by hand: a where k > 0, else 1
    assert "k" not in gradients


def test_two_launches_that_bind_different_arrays_under_one_name_are_told_apart_by_label():
    @hawk.Graph.builder
    def two_x(x1, x2, w, y, z) -> hawk.Graph:
        g = hawk.Graph(record=True)
        scale(x1, w, y=y)
        scale(x2, w, y=z)
        return g

    x1, x2, w, y, z = X.copy(), X + 1.0, W.copy(), np.zeros(N), np.zeros(N)
    graph = two_x(x1, x2, w, y, z)
    graph()
    with pytest.raises(HawkError, match=r"cotangent 'y' names different arrays.*\['scale\.y', 'scale#2\.y'\]"):
        hawk.reverse(graph.record, {"y": np.ones(N)})
    gradients = hawk.reverse(graph.record, {"scale.y": np.ones(N), "scale#2.y": np.ones(N)})
    np.testing.assert_allclose(gradients["scale.x"], w, rtol=RTOL)
    np.testing.assert_allclose(gradients["scale#2.x"], w, rtol=RTOL)
    np.testing.assert_allclose(gradients["w"], x1 + x2, rtol=RTOL)               # one array under one name: one gradient, summed


# 3. through a fork, an IF and a WHILE

def test_a_gradient_flows_through_a_fork_summing_both_branches(place):
    @hawk.Graph.builder
    def forked(x, w1, w2, y1, y2, z) -> hawk.Graph:
        g = hawk.Graph(record=True)
        with g.parallel() as p:
            with p.branch():
                scale(x, w1, y=y1)
            with p.branch():
                scale(x, w2, y=y2)
        product(y1, y2, z=z)
        return g

    x, w1, w2 = X, W, -0.6 - 0.05 * np.arange(N)
    y1, y2, z = place.zeros(N), place.zeros(N), place.zeros(N)
    graph = forked(place.array(x), place.array(w1), place.array(w2), y1, y2, z)
    graph()
    gradients = hawk.reverse(graph.record, {"z": place.array(np.ones(N))})
    np.testing.assert_allclose(place.host(gradients["x"]), 2.0 * w1 * w2 * x, rtol=RTOL)
    np.testing.assert_allclose(place.host(gradients["scale.w"]), w2 * x * x, rtol=RTOL)
    np.testing.assert_allclose(place.host(gradients["scale#2.w"]), w1 * x * x, rtol=RTOL)


@hawk.Graph.builder
def gated(x, x2, w1, w2, flag, y) -> hawk.Graph:
    g = hawk.Graph(record=True)
    scale(x, w1, y=y)
    if flag:
        scale(x2, w2, y=y)
    return g


@pytest.mark.parametrize("taken", [1, 0])
def test_a_gradient_follows_an_if_that_was_taken_and_adds_nothing_for_one_that_was_not(taken, place):
    x, x2, w1, w2 = X, X - 1.5, W, 0.4 + 0.1 * np.arange(N)
    flag, y = place.cell(taken), place.zeros(N)
    graph = gated(place.array(x), place.array(x2), place.array(w1), place.array(w2), flag, y)
    graph()
    gradients = hawk.reverse(graph.record, {"y": place.array(np.ones(N))})
    zero = np.zeros(N)
    np.testing.assert_allclose(place.host(gradients["scale.x"]), zero if taken else w1, rtol=RTOL)       # a taken arm overwrites y
    np.testing.assert_allclose(place.host(gradients["scale.w"]), zero if taken else x, rtol=RTOL)
    np.testing.assert_allclose(place.host(gradients["scale#2.x"]), w2 if taken else zero, rtol=RTOL)
    np.testing.assert_allclose(place.host(gradients["scale#2.w"]), x2 if taken else zero, rtol=RTOL)


def test_the_arm_a_replay_took_is_the_one_the_gradient_follows_when_the_cell_changes_between_replays(place):
    x2, w2 = X - 1.5, 0.4 + 0.1 * np.arange(N)
    flag, y = place.cell(1), place.zeros(N)
    graph = gated(place.array(X), place.array(x2), place.array(W), place.array(w2), flag, y)
    for taken in (1, 0, 1):
        flag[0] = taken
        graph()
        gradients = hawk.reverse(graph.record, {"y": place.array(np.ones(N))})
        np.testing.assert_allclose(place.host(gradients["scale#2.w"]), x2 if taken else 0.0, rtol=RTOL)


@hawk.Graph.builder
def looped(x, a, one, t, c) -> hawk.Graph:
    g = hawk.Graph(record=True)
    for _ in range(3):
        if not c:
            break
        scale(x, a, y=t)
        scale(t, one, y=x)
        tick(c)
    return g


@pytest.mark.parametrize("start", [2, 6, 0])
def test_a_gradient_flows_through_a_capped_while_by_the_passes_it_made(start, place):
    """x <- a x per pass, for min(start, cap) passes: J = sum(x_p) has dJ/dx0 = a^p and dJ/da = p a^(p-1) x0."""
    x0, a_host = X, 0.9 + 0.02 * np.arange(N)
    a, one = place.array(a_host), place.array(np.ones(N))
    x, t, c = place.array(x0), place.zeros(N), place.cell(start)
    graph = looped(x, a, one, t, c)
    graph()
    passes = min(start, 3)
    np.testing.assert_allclose(place.host(x), a_host**passes * x0, rtol=RTOL)
    gradients = hawk.reverse(graph.record, {"scale#2.y": place.array(np.ones(N))})
    np.testing.assert_allclose(place.host(gradients["x"]), a_host**passes, rtol=RTOL)
    np.testing.assert_allclose(place.host(gradients["scale.w"]), passes * a_host ** (passes - 1) * x0 if passes else 0.0, rtol=RTOL)

    def forward():
        x[:], c[0] = place.array(x0), start
        graph()
        return float(x.sum())

    for index in (0, N - 1):
        np.testing.assert_allclose(float(gradients["scale.w"][index]), central(forward, a, index), rtol=1e-6, atol=1e-9)


# 4. a graph made by hand, and what the library refuses

def test_a_graph_added_by_hand_is_reversed_when_its_plans_carry_the_vjp(place):
    plan, square_plan = hawk.deploy(scale, reverse=True), hawk.deploy(square, reverse=True)
    x, w, y, z = place.array(X), place.array(W), place.zeros(N), place.zeros(N)
    graph = hawk.Graph(record=True).add(plan.bind(x=x, w=w, y=y), name="first").add(square_plan.bind(y=y, z=z), name="second")
    graph.build().launch()
    graph.synchronize()
    gradients = hawk.reverse(graph.record, {"z": place.array(np.ones(N))})
    np.testing.assert_allclose(place.host(gradients["x"]), 2.0 * W * W * X, rtol=RTOL)
    np.testing.assert_allclose(place.host(gradients["w"]), 2.0 * W * X * X, rtol=RTOL)


def test_a_launch_with_no_vjp_a_plain_graph_a_closed_one_and_a_rebind_are_refused_by_the_library_or_by_name():
    x, w, y, z = X.copy(), W.copy(), np.zeros(N), np.zeros(N)
    no_vjp = hawk.Graph(record=True).add(hawk.deploy(scale).bind(x=x, w=w, y=y)).build()
    no_vjp.launch()
    with pytest.raises(HawkError, match="no vjp"):
        hawk.reverse(no_vjp.record, {"y": np.ones(N)})
    plain = chain(x, w, y, z)
    assert plain.record is not None
    unrecorded = hawk.Graph().add(hawk.deploy(scale, reverse=True).bind(x=x, w=w, y=y)).build()
    assert unrecorded.record is None
    with pytest.raises(HawkError, match="takes the record of a run made with record=True"):
        hawk.reverse(None, {})
    plain.close()
    with pytest.raises(HawkError, match="the graph is closed"):
        hawk.reverse(plain.record, {"z": np.ones(N)})
    graph = chain(x, w, y, z)
    graph.bind(x=X + 1.0)
    with pytest.raises(HawkError, match="rebound"):
        graph()
    with pytest.raises(HawkError, match="not both"):
        hawk.deploy(scale, record=True, reverse=True)


# 7. the report of a reverse and strict

@hawk.kernel
def gather(table: Table[Scalar], where: Index, y: Mutable[Scalar]):
    y = table[where] * 2.0


@hawk.Graph.builder
def gathered(table, where, y) -> hawk.Graph:
    g = hawk.Graph(record=True)
    gather(table, where, y=y)
    return g


TABLE = 1.0 + np.arange(5.0)
WHERE = np.array([0, 1, 1, 2, 2, 2, 3, 4, 4], dtype=np.int32)
#: the closed form of the gradient of ``sum(y)`` by the table: twice the number of lanes that read each cell
GATHER_GRADIENT = 2.0 * np.bincount(WHERE, minlength=5)


def test_a_chain_is_reported_bit_exact_in_one_pass_and_its_result_reads_as_a_mapping():
    x, w, y, z = X.copy(), W.copy(), np.zeros(N), np.zeros(N)
    graph = chain(x, w, y, z)
    graph()
    gradients = hawk.reverse(graph.record, {"z": np.ones(N)})
    assert isinstance(gradients, hawk.runner.Gradients) and len(gradients) == 2
    assert gradients.report == hawk.runner.GradientReport(bitwise={"x": True, "w": True}, chunks=1)
    np.testing.assert_allclose(dict(gradients)["x"], 2.0 * w * w * x, rtol=RTOL)
    assert hawk.reverse(graph.record, {"z": np.ones(N)}, strict=True).report.bitwise == {"x": True, "w": True}


def test_a_gradient_through_a_scatter_add_is_reported_not_bit_exact_and_has_the_closed_form():
    table, where, y = TABLE.copy(), WHERE.copy(), np.zeros(N)
    graph = gathered(table, where, y)
    graph()
    gradients = hawk.reverse(graph.record, {"y": np.ones(N)})
    np.testing.assert_allclose(gradients["table"], GATHER_GRADIENT, rtol=RTOL)
    assert gradients.report.bitwise == {"table": False} and gradients.report.chunks == 1


def test_strict_refuses_a_gradient_through_a_scatter_add_with_the_librarys_text_and_returns_nothing():
    table, where, y = TABLE.copy(), WHERE.copy(), np.zeros(N)
    graph = gathered(table, where, y)
    graph()
    with pytest.raises(HawkError, match="cross-sample scatter-add"):
        hawk.reverse(graph.record, {"y": np.ones(N)}, strict=True)
    np.testing.assert_array_equal(table, TABLE)                        # nothing the caller owns was written
    np.testing.assert_array_equal(where, WHERE)
    np.testing.assert_allclose(y, 2.0 * TABLE[WHERE], rtol=RTOL)
    np.testing.assert_allclose(hawk.reverse(graph.record, {"y": np.ones(N)})["table"], GATHER_GRADIENT, rtol=RTOL)


def test_the_policy_words_are_the_librarys_one_deterministic_order_and_the_others_are_refused_by_name():
    x, w, y, z = X.copy(), W.copy(), np.zeros(N), np.zeros(N)
    graph = chain(x, w, y, z)
    graph()
    for word in ("compensated", "auto"):
        assert hawk.reverse(graph.record, {"z": np.ones(N)}, policy=word).report.bitwise["x"]
    with pytest.raises(HawkError, match="policy='ordered' asks for the sums over samples in plain sample order"):
        hawk.reverse(graph.record, {"z": np.ones(N)}, policy="ordered")
    with pytest.raises(HawkError, match=r"policy='fast' is not one of \['auto', 'compensated', 'ordered'\]"):
        hawk.reverse(graph.record, {"z": np.ones(N)}, policy="fast")
    with pytest.raises(HawkError, match="strict= is True or False"):
        hawk.reverse(graph.record, {"z": np.ones(N)}, strict=1)


# 5. a scan and a reorder inside a WHILE body
#
# Each row differentiates a loop whose body holds the node, against central differences of the forward replay in float64
# (step H, so the rounding error of a difference is about eps * |J| / H, below ``FD_TOL`` for the magnitudes here: |J| below
# 1e4, eps 2.2e-16, H 1e-6) and against a closed form built from the loop's matrix. A scan is piecewise linear and a
# reorder linear, so the difference has no truncation error away from a tie.

H = 1e-6
FD_TOL = 1e-5
PASSES = 3


@hawk.Graph.builder
def scanned(x, t, u, v, one, c, op) -> hawk.Graph:
    g = hawk.Graph(record=True)
    for _ in range(PASSES):
        if not c:
            break
        scale(x, one, y=t)
        hawk.scan(t, "sum", out=u)
        if op == "max":
            hawk.scan(u, "max", out=v)
            scale(v, one, y=x)
        else:
            scale(u, one, y=x)
        tick(c)
    return g


@pytest.mark.parametrize("start", [2, 5, 0])
@pytest.mark.parametrize("op", ["sum", "max"])
def test_a_gradient_flows_through_a_scan_in_a_while_body(op, start):
    """``x <- cumsum(x)`` (or ``maximum.accumulate(cumsum(x))``) per pass, ``min(start, cap)`` passes. Oracles: the loop in
    NumPy for the values; central differences of J = seed . x for the gradient; for the sum, also ``(L^T)^p seed`` with L
    the lower triangle of ones, the Jacobian of one pass."""
    x0, seed = RNG.normal(size=N), RNG.normal(size=N)
    x, t, u, c = x0.copy(), np.zeros(N), np.zeros(N), cell(start)
    graph = scanned(x, t, u, np.zeros(N), np.ones(N), c, op)
    graph()
    passes = min(start, PASSES)
    want = x0.copy()
    for _ in range(passes):
        want = np.cumsum(want)
        want = np.maximum.accumulate(want) if op == "max" else want
    np.testing.assert_allclose(x, want, rtol=1e-12)
    gradients = hawk.reverse(graph.record, {"scale#2.y": seed})
    np.testing.assert_allclose(x, want, rtol=1e-12)  # the reverse leaves the state as the forward left it

    def forward():
        x[:], c[0] = x0, start
        graph()
        return float(seed @ x)

    for index in range(N):
        np.testing.assert_allclose(
            gradients["scale.x"][index], central(forward, x0, index, H), atol=FD_TOL, rtol=FD_TOL
        )
    if op == "sum":
        lower = np.tril(np.ones((N, N)))
        np.testing.assert_allclose(gradients["scale.x"], np.linalg.matrix_power(lower.T, passes) @ seed, rtol=1e-12)


@hawk.Graph.builder
def reordered(x, a, t, one, order, c) -> hawk.Graph:
    g = hawk.Graph(record=True)
    for _ in range(PASSES):
        if not c:
            break
        scale(x, a, y=t)
        hawk.reorder([t], order)
        scale(t, one, y=x)
        tick(c)
    return g


@pytest.mark.parametrize("start", [2, 5, 0])
def test_a_gradient_flows_through_a_reorder_in_a_while_body(start):
    """``x <- (a x)[order]`` per pass. Oracles: ``M = P diag(a)`` with ``P[j, order[j]] = 1``, so ``x_p = M^p x0``,
    ``dJ/dx0 = (M^T)^p seed`` and ``dJ/da`` by central differences of the forward replay."""
    x0, a, seed = X.copy(), W.copy(), RNG.normal(size=N)
    order = RNG.permutation(N).astype(np.int32)
    x, t, c = x0.copy(), np.zeros(N), cell(start)
    graph = reordered(x, a, t, np.ones(N), order, c)
    graph()
    passes = min(start, PASSES)
    matrix = np.eye(N)[order] @ np.diag(a)
    np.testing.assert_allclose(x, np.linalg.matrix_power(matrix, passes) @ x0, rtol=1e-12)
    gradients = hawk.reverse(graph.record, {"scale#2.y": seed})
    np.testing.assert_allclose(gradients["x"], np.linalg.matrix_power(matrix.T, passes) @ seed, rtol=1e-12)

    def forward():
        x[:], c[0] = x0, start
        graph()
        return float(seed @ x)

    for index in (0, N - 1):
        np.testing.assert_allclose(
            gradients["scale.w"][index], central(forward, a, index, H), atol=FD_TOL, rtol=FD_TOL
        )


# 6. a keyed add recorded on a device, whose output has a compensation of its own


@hawk.kernel
def add_by_key(x: Scalar, key: Index, acc: Mutable[Scalar]):
    hawk.scatter(acc)[key] += x


@hawk.Graph.builder
def keyed(x, key, acc) -> hawk.Graph:
    g = hawk.Graph(record=True)
    add_by_key(x, key, acc=acc)
    return g


@pytest.mark.gpu
def test_a_keyed_add_recorded_on_a_device_gives_every_term_its_slots_cotangent():
    cupy = pytest.importorskip("cupy")
    key = np.array([0, 2, 1, 0, 2, 2, 1], np.int32)
    x, bar = 0.5 + 0.25 * np.arange(key.size), np.array([1.25, -0.5, 3.5])
    xx, acc = cupy.asarray(x), cupy.zeros(bar.size)
    graph = keyed(xx, cupy.asarray(key), acc)
    for _ in range(2):  # the second replay folds into what the first left; each reverse is of the replay before it
        graph()
        gradients = hawk.reverse(graph.record, {"acc": cupy.asarray(bar)})
        np.testing.assert_array_equal(cupy.asnumpy(gradients["x"]), bar[key])  # J = bar . acc: dJ/dx[i] = bar[key[i]]
    np.testing.assert_allclose(cupy.asnumpy(acc), 2.0 * np.bincount(key, x), rtol=RTOL)


# 7. a cotangent given in any memory order: shaped like the caller's array, like the plane, or a strided view
@hawk.kernel
def double_vectors(x: Vector[3], y: Mutable[Vector[3]]):
    for k in range(3):
        y[k] = 2.0 * x[k]


@hawk.Graph.builder
def doubled(x, y) -> hawk.Graph:
    g = hawk.Graph(record=True)
    double_vectors(x, y=y)
    return g


@pytest.mark.parametrize("place", ("host", pytest.param("card", marks=pytest.mark.gpu)))
@pytest.mark.parametrize("planes", ("component", "sample"))
@pytest.mark.parametrize("seeded", ("component", "sample", "strided"))
def test_a_cotangent_in_any_memory_order_is_read_element_by_element(place, planes, seeded):
    library = np if place == "host" else pytest.importorskip("cupy")
    n = 5
    x = np.arange(3.0 * n).reshape(3, n)                 # component planes: (3, n)
    bar = 100.0 + np.arange(3.0 * n).reshape(3, n) ** 2
    sample = planes == "sample"                          # a sample-major plane is bound without a copy when it is F-ordered
    xx = library.asarray(np.asfortranarray(x.T.copy()) if sample else x.copy())
    y = library.zeros((n, 3), order="F") if sample else library.zeros((3, n))
    graph = doubled(xx, y)
    graph()
    if seeded == "strided":
        wide = library.zeros((3, 2 * n))
        wide[:, ::2] = library.asarray(bar)
        seed = wide[:, ::2]
    else:
        seed = library.asarray(np.ascontiguousarray(bar.T if seeded == "sample" else bar))
    got = hawk.reverse(graph.record, {"y": seed})["x"]
    got = got if place == "host" else library.asnumpy(got)
    np.testing.assert_array_equal(got, 2.0 * (bar.T if sample else bar))  # J = bar . (2 x): dJ/dx = 2 bar, shaped like x

    def J(at):                                           # the same forward, run afresh at component planes ``at``
        xx[...] = library.asarray(at.T if sample else at)
        graph()
        out = y if place == "host" else library.asnumpy(y)
        return float(np.sum(bar * (out.T if sample else out)))

    direction = np.cos(np.arange(3.0 * n)).reshape(3, n)
    central = (J(x + 1e-3 * direction) - J(x - 1e-3 * direction)) / 2e-3
    np.testing.assert_allclose(np.sum(got * (direction.T if sample else direction)), central, rtol=1e-9)


# 8. several launches write one plane: a keyed add leaves the gradient of every earlier writer in place
@hawk.kernel
def twice_scaled(z: Scalar, acc: Mutable[Scalar]):
    acc = 2.0 * z


@hawk.kernel
def thrice(acc: Scalar, out: Mutable[Scalar]):
    out = 3.0 * acc


@hawk.Graph.builder
def accumulated(first, key, z, x1, x2, acc, out) -> hawk.Graph:
    g = hawk.Graph(record=True)
    if first == "store":
        twice_scaled(z, acc=acc)
    else:
        add_by_key(x1, key, acc=acc)
    add_by_key(x2, key, acc=acc)
    thrice(acc, out=out)
    return g


@pytest.mark.parametrize("place", ("host", pytest.param("card", marks=pytest.mark.gpu)))
@pytest.mark.parametrize("first", ("add", "store"))
def test_an_add_into_a_written_plane_leaves_every_earlier_writer_its_gradient(place, first):
    library = np if place == "host" else pytest.importorskip("cupy")
    key = np.array([0, 2, 1, 0, 2, 2, 1], np.int32)
    inputs = {"z": np.array([0.5, 1.5, -2.0]), "x1": 0.5 + 0.25 * np.arange(key.size), "x2": 2.0 - 0.5 * np.arange(key.size)}
    bar = np.array([1.25, -0.5, 3.5])

    def run(at):
        planes = {n: library.asarray(v.copy()) for n, v in at.items()}
        acc, out = library.zeros(bar.size), library.zeros(bar.size)
        graph = accumulated(first, library.asarray(key), planes["z"], planes["x1"], planes["x2"], acc, out)
        graph()
        value = out if place == "host" else library.asnumpy(out)
        return graph, planes, float(bar @ value)

    graph, planes, _ = run(inputs)
    got = hawk.reverse(graph.record, {"out": library.asarray(bar)})
    got = {n: g if place == "host" else library.asnumpy(g) for n, g in got.items()}
    # J = bar . 3 acc; a gradient is named after the kernel's argument, with the launch where two share it
    if first == "store":
        wanted = (("z", "z", 6.0 * bar), ("x", "x2", 3.0 * bar[key]))
    else:
        wanted = (("add_by_key.x", "x1", 3.0 * bar[key]), ("add_by_key#2.x", "x2", 3.0 * bar[key]))
    for gradient, name, expected in wanted:
        np.testing.assert_allclose(got[gradient], expected, rtol=RTOL)
        direction = np.cos(np.arange(inputs[name].size))
        ends = [run({**inputs, name: inputs[name] + h * direction})[2] for h in (1e-3, -1e-3)]
        np.testing.assert_allclose(got[gradient] @ direction, (ends[0] - ends[1]) / 2e-3, rtol=1e-9)


# 9. two launches over one sample-major array, which hawk views by the array's own transpose: they share one plane
@hawk.Graph.builder
def doubled_twice(x, between, out) -> hawk.Graph:
    g = hawk.Graph(record=True)
    double_vectors(x, y=between)
    double_vectors(between, y=out)
    return g


@hawk.Graph.builder
def doubled_into_two(x, first, second) -> hawk.Graph:
    g = hawk.Graph(record=True)
    double_vectors(hawk.samples_first(x), y=first)       # a marker of its own at each launch, over the one array
    double_vectors(hawk.samples_first(x), y=second)
    return g


@pytest.mark.parametrize("place", ("host", pytest.param("card", marks=pytest.mark.gpu)))
@pytest.mark.parametrize("shape", ("chain", "fan"))
def test_launches_that_share_a_sample_major_array_share_its_plane(place, shape):
    library = np if place == "host" else pytest.importorskip("cupy")
    held = OwnViews if place == "host" else (lambda a: a)                # on the host too, an array that is not NumPy's
    n = 5
    x = np.arange(3.0 * n).reshape(n, 3)
    bar = 100.0 + np.arange(3.0 * n).reshape(n, 3) ** 2
    xx = library.asarray(np.asfortranarray(x.copy()))
    a, b = library.zeros((n, 3), order="F"), library.zeros((n, 3), order="F")
    graph = (doubled_twice if shape == "chain" else doubled_into_two)(held(xx), held(a), held(b))
    for factor in (1.0, -3.0):                           # the second replay reads what the caller's own memory holds then
        xx[...] = library.asarray(factor * x)
        graph()
        np.testing.assert_array_equal(_host(a), 2.0 * factor * x)
        np.testing.assert_array_equal(_host(b), (4.0 if shape == "chain" else 2.0) * factor * x)
    seeds = {"chain": {"double_vectors#2.y": bar}, "fan": {"double_vectors.y": bar, "double_vectors#2.y": 10.0 * bar}}
    seeds = {key: library.asarray(value) for key, value in seeds[shape].items()}
    got = hawk.reverse(graph.record, seeds)["x"]
    # chain: J = bar . (4 x); fan: J = bar . (2 x) + 10 bar . (2 x)
    np.testing.assert_array_equal(_host(got), (4.0 if shape == "chain" else 22.0) * bar)


def _host(array):
    """``array``, NumPy's or CuPy's, as a NumPy array; ``asnumpy`` waits for the card."""
    return array.get() if hasattr(array, "get") else np.asarray(array)


# 10. a kernel with a dispatch group or a whole-run sum in a recorded graph

STRATEGIES = ("switch", "predicated", "segmented", "auto")
SELECTOR = np.arange(N) % 3 * 1.0                                 # the arm each sample takes: 2 x, x * x, x + 1
ARMS = (lambda x: 2.0 * x, lambda x: x * x, lambda x: x + 1.0)
ARM_SLOPES = (lambda x: np.full_like(x, 2.0), lambda x: 2.0 * x, lambda x: np.ones_like(x))
FORWARD_RTOL = 1e-14


def _picker(strategy: str):
    """The kernel of one three-armed dispatch under ``strategy``."""
    @hawk.kernel
    def pick(x: Scalar, k: Scalar, y: Mutable[Scalar]):
        y = dispatch(int32(k), [x * 2.0, x * x, x + 1.0], strategy=strategy)

    return pick


def _picker_graph(strategy: str):
    """A builder of the recorded graph of one launch of ``_picker(strategy)``, with the vjp the reverse needs."""
    pick = _picker(strategy)

    @hawk.Graph.builder
    def program(x, k, y) -> hawk.Graph:
        g = hawk.Graph(record=True)
        pick(x, k, y=y)
        return g

    return program


def _replays_like_the_unrecorded_graph(place, strategy: str) -> None:
    """A graph of ``record=True`` and the plain graph store the closed form of the arms, at the first replay and the second."""
    x, k = place.array(X - 2.0), place.array(SELECTOR)
    wanted = np.array([ARMS[int(a)](v) for a, v in zip(SELECTOR, X - 2.0)])
    for record in (False, True):                                   # the recorded graph carries no vjp: it only replays
        y = place.zeros(N)
        bound = hawk.deploy(_picker(strategy)).bind(x=x, k=k, y=y)
        graph = hawk.Graph(record=record).add(bound, name="pick").build()
        graph.launch()
        np.testing.assert_allclose(place.host(y), wanted, rtol=FORWARD_RTOL)
        y[...] = 0.0
        graph.launch()                                             # a second replay stores the same values
        np.testing.assert_allclose(place.host(y), wanted, rtol=FORWARD_RTOL)


@pytest.mark.parametrize("strategy", ("switch", "predicated", "auto"))
def test_a_recorded_graph_over_a_dispatch_group_replays_to_the_values_of_the_unrecorded_graph(place, strategy):
    _replays_like_the_unrecorded_graph(place, strategy)


def test_a_recorded_graph_over_a_segmented_dispatch_group_replays_on_the_host():
    _replays_like_the_unrecorded_graph(Place(np), "segmented")


@pytest.mark.parametrize("strategy", ("switch", "predicated", "auto"))
def test_the_gradient_through_a_dispatch_group_is_the_slope_of_the_arm_each_sample_takes(place, strategy):
    x0 = X - 2.0
    x, k, y = place.array(x0), place.array(SELECTOR), place.zeros(N)
    graph = _picker_graph(strategy)(x, k, y)
    graph()
    gradients = hawk.reverse(graph.record, {"y": place.array(np.ones(N))})
    slopes = np.array([ARM_SLOPES[int(a)](np.array([v]))[0] for a, v in zip(SELECTOR, x0)])
    np.testing.assert_allclose(place.host(gradients["x"]), slopes, rtol=RTOL)

    def forward():
        graph()
        return float(y.sum())

    for index in range(N):                                         # the arm is chosen by k, which the step leaves alone
        np.testing.assert_allclose(float(gradients["x"][index]), central(forward, x, index), rtol=1e-6)


def test_the_gradient_through_a_segmented_dispatch_group_is_refused_by_name():
    x, k, y = X - 2.0, SELECTOR.copy(), np.zeros(N)
    with pytest.raises(HawkError, match=r"derived kernel pick: a set over a kernel that lowers to \d+ units"):
        _picker_graph("segmented")(x, k, y)()


@hawk.kernel
def square_sum(x: Scalar, total: Mutable[Scalar]):
    total = hawk.sum(x * x)


@hawk.Graph.builder
def whole_run_sum(x, total) -> hawk.Graph:
    g = hawk.Graph(record=True)
    square_sum(x, total=total)
    return g


def test_the_gradient_of_a_whole_run_sum_in_a_recorded_graph_is_the_closed_form_on_the_host():
    place = Place(np)
    x, total = place.array(X - 2.0), place.zeros(1)
    graph = whole_run_sum(x, total)
    graph()
    np.testing.assert_allclose(place.host(total), [np.sum((X - 2.0) ** 2)], rtol=1e-14)
    seed = 3.0
    gradients = hawk.reverse(graph.record, {"total": place.array(np.full(1, seed))})
    np.testing.assert_allclose(place.host(gradients["x"]), 2.0 * seed * (X - 2.0), rtol=RTOL)

    def forward():
        graph()
        return seed * float(total[0])

    for index in (0, 4, N - 1):
        np.testing.assert_allclose(float(gradients["x"][index]), central(forward, x, index), rtol=1e-6)
