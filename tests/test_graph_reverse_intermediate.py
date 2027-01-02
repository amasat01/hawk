# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The gradient of a recorded graph with respect to an intermediate array: a plane one launch writes and a later launch reads. It
is the cotangent of the value the later launches read, taken where the plane is last written, and it equals the gradient of the
graph of the launches after the plane, which starts at it, and a central difference on perturbing the plane between the launches."""

from __future__ import annotations

import numpy as np
import pytest

from _event_models import GRAVITY, fall

import hawk
from hawk import Mutable, Param, Scalar, UInt32
from hawk.math import where

N = 7
X = 0.5 + 0.3 * np.arange(N)
U = 1.1 - 0.2 * np.arange(N)
SLOPE, OFFSET = 2.0, 1.0


@hawk.kernel
def affine(x: Scalar, slope: Param, offset: Param, a: Mutable[Scalar]):
    a = slope * x + offset


@hawk.kernel
def double(u: Scalar, a: Mutable[Scalar]):
    a = 2.0 * u


@hawk.kernel
def triple(a: Scalar, b: Mutable[Scalar]):
    b = 3.0 * a


@hawk.kernel
def square(a: Scalar, z: Mutable[Scalar]):
    z = a * a


@hawk.kernel
def square_of_b(b: Scalar, w: Mutable[Scalar]):
    w = b * b


@hawk.Graph.builder
def fit(x, a, z) -> hawk.Graph:
    g = hawk.Graph(record=True)
    affine(x, SLOPE, OFFSET, a=a)
    square(a, z=z)
    return g


@hawk.Graph.builder
def overwritten(x, u, a, z) -> hawk.Graph:
    g = hawk.Graph(record=True)
    affine(x, SLOPE, OFFSET, a=a)
    double(u, a=a)
    square(a, z=z)
    return g


def read_first(a, u, b, z, w) -> hawk.Graph:
    """The launches bound by hand: the builder reads ``a`` first through a copy, which is not the array written after."""
    graph = hawk.Graph(record=True)
    graph.add(hawk.deploy(triple, reverse=True).bind(a=a, b=b))
    graph.add(hawk.deploy(double, reverse=True).bind(u=u, a=a))
    graph.add(hawk.deploy(square, reverse=True).bind(a=a, z=z))
    graph.add(hawk.deploy(square_of_b, reverse=True).bind(b=b, w=w))
    graph.build()
    return graph


@hawk.Graph.builder
def tail(a, z) -> hawk.Graph:
    g = hawk.Graph(record=True)
    square(a, z=z)
    return g


def _tail_gradient(a):
    second = tail(a.copy(), np.zeros(N))
    second()
    return np.asarray(hawk.reverse(second.record, {"z": np.ones(N)}, wrt="a")["a"])


def test_the_cotangent_at_an_intermediate_is_the_tail_graphs_gradient_bit_for_bit_and_the_closed_form():
    """Oracle: z = a^2 with a = 2 x + 1, so the cotangent at a is 2 a. The graph of the launches after a runs the same square
    vjp over the same bits, so the two agree exactly."""
    a, z = np.zeros(N), np.zeros(N)
    graph = fit(X, a, z)
    graph()
    grads = hawk.reverse(graph.record, {"z": np.ones(N)}, wrt=("x", "a"))
    np.testing.assert_array_equal(np.asarray(grads["a"]), _tail_gradient(a))
    np.testing.assert_allclose(grads["a"], 2.0 * (SLOPE * X + OFFSET), rtol=1e-14)
    assert grads.report.bitwise["a"]


def test_the_gradient_of_the_input_does_not_change_when_the_intermediate_is_asked_too():
    """Oracle: dJ/dx = 2 a * slope, and the same bytes as the call that asks x alone."""
    graph = fit(X, np.zeros(N), np.zeros(N))
    graph()
    alone = hawk.reverse(graph.record, {"z": np.ones(N)}, wrt="x")
    both = hawk.reverse(graph.record, {"z": np.ones(N)}, wrt=("x", "a"))
    np.testing.assert_array_equal(np.asarray(both["x"]), np.asarray(alone["x"]))
    np.testing.assert_allclose(both["x"], 2.0 * SLOPE * (SLOPE * X + OFFSET), rtol=1e-14)
    assert sorted(both) == ["a", "x"]


def test_the_cotangent_at_an_intermediate_matches_a_central_difference_of_the_tail_graph_on_perturbing_it():
    """Oracle: J(a) = sum(z) of the graph of the launches after a, run on a +- h e_i; the step is the cube root of the epsilon, the
    error of the difference being (h^2 f''' / 6) with f''' = 0 for the square, and the rounding eps |J| / h."""
    a = np.zeros(N)
    graph = fit(X, a, np.zeros(N))
    graph()
    grads = hawk.reverse(graph.record, {"z": np.ones(N)}, wrt="a")

    def total(value):
        z = np.zeros(N)
        later = tail(value.copy(), z)
        later()
        return z.sum()

    h = 1.0e-3
    central = np.empty(N)
    for i in range(N):
        up, down = a.copy(), a.copy()
        up[i] += h
        down[i] -= h
        central[i] = (total(up) - total(down)) / (2.0 * h)
    np.testing.assert_allclose(grads["a"], central, rtol=1e-9)


def test_a_plane_written_twice_has_its_cotangent_at_its_last_write_and_the_first_source_gets_zero():
    """Oracle: the value later launches read is 2 u, so the cotangent is 2 (2 u); the affine launch's value is overwritten whole,
    so dJ/dx is zero and dJ/du = 2 * 2 * (2 u)."""
    a = np.zeros(N)
    graph = overwritten(X, U, a, np.zeros(N))
    graph()
    grads = hawk.reverse(graph.record, {"z": np.ones(N)}, wrt=("a", "x", "u"))
    np.testing.assert_array_equal(np.asarray(grads["a"]), _tail_gradient(a))
    np.testing.assert_allclose(grads["a"], 4.0 * U, rtol=1e-14)
    np.testing.assert_array_equal(np.asarray(grads["x"]), np.zeros(N))
    np.testing.assert_allclose(grads["u"], 8.0 * U, rtol=1e-14)


def test_a_plane_read_before_it_is_written_is_an_input_and_its_gradient_is_at_the_start_of_the_graph():
    """Oracle: b = 3 a0 and w = b^2, so the gradient with respect to the value a held before the graph is 18 a0; the cotangent
    at the later write (z = (2 u)^2, so 4 u) is not what is returned for it."""
    a0 = 0.4 + 0.5 * np.arange(N)
    graph = read_first(a0.copy(), U, np.zeros(N), np.zeros(N), np.zeros(N))
    graph.launch()
    grads = hawk.reverse(graph.record, {"z": np.ones(N), "w": np.ones(N)}, wrt="a")
    np.testing.assert_allclose(grads["a"], 18.0 * a0, rtol=1e-14)


# -- the writer of the plane is not a plain launch --


@hawk.host_step
def treble(a: Mutable):
    a *= 3.0


@treble.reverse
def treble_reverse(value, cotangent, gradient):
    gradient.a += 3.0 * cotangent.a


@hawk.kernel
def into_v(x: Scalar, v: Mutable[Scalar]):
    v = 2.0 * x


@hawk.kernel
def tick(c: Mutable[UInt32]):
    c = where(c > 0, c - 1, c)


@hawk.kernel
def into_a(x: Scalar, w: Scalar, a: Mutable[Scalar]):
    a = w * x


@hawk.kernel
def back(a: Scalar, x: Mutable[Scalar]):
    x = a


@hawk.Graph.builder
def maybe_written(x, flag, a, z) -> hawk.Graph:
    g = hawk.Graph(record=True)
    if flag:
        affine(x, SLOPE, OFFSET, a=a)
    square(a, z=z)
    return g


@hawk.Graph.builder
def written_in_a_loop(x, w, a, c, z) -> hawk.Graph:
    g = hawk.Graph(record=True)
    for _ in range(3):
        if not c:
            break
        into_a(x, w, a=a)
        back(a, x=x)
        tick(c)
    square(a, z=z)
    return g


def test_a_plane_a_host_step_writes_last_has_the_cotangent_the_tail_graph_gives_and_the_steps_reverse_carries_it_on():
    """Oracle: a = 3 (2 x + 1) (a launch, then a host step in place) and z = a^2: the cotangent at a is the tail graph's, 2 a, and
    dJ/dx = 3 * 2 * 2 a. A host step's Mutable argument is read and written, so a plane no launch wrote first would be an input."""
    a = np.zeros(N)
    graph = hawk.Graph(record=True)
    graph.add(hawk.deploy(affine, reverse=True).bind(x=X.copy(), slope=SLOPE, offset=OFFSET, a=a)).add(treble(a=a))
    graph.add(hawk.deploy(square, reverse=True).bind(a=a, z=np.zeros(N))).build()
    graph()
    grads = hawk.reverse(graph.record, {"z": np.ones(N)}, wrt=("a", "x"))
    np.testing.assert_array_equal(np.asarray(grads["a"]), _tail_gradient(a))
    np.testing.assert_allclose(grads["a"], 2.0 * 3.0 * (SLOPE * X + OFFSET), rtol=1e-14)
    np.testing.assert_allclose(grads["x"], 3.0 * SLOPE * grads["a"], rtol=1e-14)


def test_a_plane_a_runner_node_leaves_last_has_the_cotangent_the_tail_graph_gives():
    """Oracle: a launch writes v = 2 x, a recorded runner then falls for five steps (v <- v - g dt each), and z = v^2: the
    cotangent at v is 2 v of the end, the same bits as the tail graph."""
    v, y = np.zeros(N), np.linspace(1.0, 5.0, N)
    runner = hawk.until_done(fall, dt=0.05, g=GRAVITY, y=y, v=v, t=np.zeros(N), max_steps=5, record=True)
    graph = hawk.Graph(record=True).add(hawk.deploy(into_v, reverse=True).bind(x=X.copy(), v=v)).add(runner)
    graph.add(hawk.deploy(square, reverse=True).bind(a=v, z=np.zeros(N))).build()
    graph()
    graph.synchronize()
    np.testing.assert_allclose(v, 2.0 * X - 5 * GRAVITY * 0.05, rtol=1e-13)
    grads = hawk.reverse(graph.record, {"z": np.ones(N)}, wrt=("v", "x"))
    np.testing.assert_array_equal(np.asarray(grads["v"]), _tail_gradient(v))
    np.testing.assert_allclose(grads["x"], 2.0 * grads["v"], rtol=1e-13)


@pytest.mark.parametrize("taken", [1, 0])
def test_a_conditional_writer_gives_the_cotangent_of_the_value_the_readers_saw(taken):
    """Oracle: taken, a = 2 x + 1 and the cotangent is 2 a; not taken, the writer did not run, a is the caller's value a0, and
    the readers' pending adjoint is 2 a0, the tail graph's result on it either way."""
    a0 = 0.3 + 0.4 * np.arange(N)
    a = a0.copy()
    graph = maybe_written(X, np.array([taken], np.uint32), a, np.zeros(N))
    graph()
    grads = hawk.reverse(graph.record, {"z": np.ones(N)}, wrt="a")
    np.testing.assert_array_equal(np.asarray(grads["a"]), _tail_gradient(a))
    np.testing.assert_allclose(grads["a"], 2.0 * (SLOPE * X + OFFSET if taken else a0), rtol=1e-14)


@pytest.mark.parametrize("turns", [3, 2])
def test_a_plane_written_in_a_loop_has_the_cotangent_at_the_last_turns_write(turns):
    """Oracle: each turn a = w x, x = a, so after the turns a = w^turns x0 and the cotangent at a is 2 a, the tail graph's result
    on the final a."""
    w, a = 0.9 + 0.02 * np.arange(N), np.zeros(N)
    graph = written_in_a_loop(X.copy(), w, a, np.array([turns], np.uint32), np.zeros(N))
    graph()
    np.testing.assert_allclose(a, w**turns * X, rtol=1e-14)
    grads = hawk.reverse(graph.record, {"z": np.ones(N)}, wrt="a")
    np.testing.assert_array_equal(np.asarray(grads["a"]), _tail_gradient(a))
    np.testing.assert_allclose(grads["a"], 2.0 * w**turns * X, rtol=1e-13)


@hawk.kernel
def bump(v: Scalar, a: Mutable[Scalar]):
    a = v + 1.0


def test_the_cotangent_at_a_plane_a_launch_with_no_vjp_writes_needs_no_reverse_of_that_launch():
    """Oracle: the tail graph. Asking nothing upstream of the writer gives it; asking x, which the earlier launch reads, would
    need the sweep to pass through the launch with no vjp and is refused by the library's sentence."""
    v, a, x = np.zeros(N), np.zeros(N), X.copy()
    graph = hawk.Graph(record=True)
    graph.add(hawk.deploy(into_v, reverse=True).bind(x=x, v=v)).add(hawk.deploy(bump).bind(v=v, a=a))
    graph.add(hawk.deploy(square, reverse=True).bind(a=a, z=np.zeros(N))).build()
    graph()
    grads = hawk.reverse(graph.record, {"z": np.ones(N)}, wrt="a")
    np.testing.assert_array_equal(np.asarray(grads["a"]), _tail_gradient(a))
    with pytest.raises(hawk.HawkError, match=r"a gradient flows through launch 1 \(unit 'bump'\), which has no vjp"):
        hawk.reverse(graph.record, {"z": np.ones(N)}, wrt=("a", "x"))
