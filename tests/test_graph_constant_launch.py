# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``grad=False``: a launch that runs in every replay and that the reverse holds constant.

A controller picks a per-sample step ``h = 1 / (1 + x^2)`` and a later launch computes ``y = h x^2``. With the controller
differentiated the gradient of ``sum y`` is ``d/dx x^2 / (1 + x^2) = 2 x / (1 + x^2)^2``; with it held constant ``h`` is a
number of the forward pass and the gradient is ``2 h x``. The independent reference of the second is central differences of
``sum y`` over ``x`` with the controller's output frozen: a graph of the later launch alone over the planes ``h`` was
computed into.
"""

from __future__ import annotations

import numpy as np
import pytest

import hawk
from hawk import HawkError, Mutable, Scalar

N = 12
X = np.linspace(-1.2, 1.4, N)
EPS = 1e-6


@hawk.kernel
def controller(x: Scalar, h: Mutable[Scalar]):
    h = 1.0 / (1.0 + x * x)


@hawk.kernel
def move(x: Scalar, h: Scalar, y: Mutable[Scalar]):
    y = h * x * x


def _graph(grad: bool, x=None):
    """``(built graph, x, h, y)``: the controller, then the move that reads its step."""
    x = X.copy() if x is None else x
    h, y = np.zeros(N), np.zeros(N)
    graph = hawk.Graph(record=True)
    graph.add(
        hawk.deploy(controller, reverse=True).bind(x=x, h=h), name="pick", grad=grad
    )
    graph.add(hawk.deploy(move, reverse=True).bind(x=x, h=h, y=y), name="move")
    return graph.build(), x, h, y


def _central_differences_with_the_step_frozen(h):
    """``d/dx_i sum y`` of the move alone, over a copy of ``h``: the controller does not run, so it cannot move."""
    frozen = np.asarray(h).copy()
    grads = np.empty(N)
    for i in range(N):
        value = []
        for sign in (1.0, -1.0):
            x, y = X.copy(), np.zeros(N)
            x[i] += sign * EPS
            alone = hawk.Graph().add(hawk.deploy(move).bind(x=x, h=frozen, y=y)).build()
            alone.launch()
            value.append(y.sum())
        grads[i] = (value[0] - value[1]) / (2.0 * EPS)
    return grads


def test_a_controller_held_constant_leaves_the_gradient_of_its_step_as_a_number():
    graph, _x, h, _y = _graph(grad=False)
    graph.launch()
    got = hawk.reverse(graph.record, {"y": np.ones(N)})
    np.testing.assert_allclose(h, 1.0 / (1.0 + X * X), rtol=1e-15)
    np.testing.assert_allclose(got["x"], 2.0 * h * X, rtol=1e-12)


def test_the_gradient_with_the_controller_held_constant_matches_central_differences_with_its_step_frozen():
    graph, _x, h, _y = _graph(grad=False)
    graph.launch()
    got = hawk.reverse(graph.record, {"y": np.ones(N)})
    # y is quadratic in x, so the central difference is exact up to rounding: error about 1e-16 * |sum y| / EPS
    np.testing.assert_allclose(
        got["x"], _central_differences_with_the_step_frozen(h), rtol=1e-7, atol=1e-8
    )


def test_the_gradient_with_the_controller_differentiated_is_the_other_closed_form():
    graph, *_ = _graph(grad=True)
    graph.launch()
    got = hawk.reverse(graph.record, {"y": np.ones(N)})
    np.testing.assert_allclose(got["x"], 2.0 * X / (1.0 + X * X) ** 2, rtol=1e-12)
    frozen, *_ = _graph(grad=False)
    frozen.launch()
    held = hawk.reverse(frozen.record, {"y": np.ones(N)})
    assert not np.allclose(got["x"], held["x"], rtol=1e-3)


def test_a_controller_that_writes_the_step_a_later_launch_reads_gets_a_new_step_at_every_replay():
    graph, x, h, _y = _graph(grad=False)
    for scale in (1.0, 0.5, 2.0):
        x[:] = scale * X
        graph.launch()
        got = hawk.reverse(graph.record, {"y": np.ones(N)})
        np.testing.assert_allclose(h, 1.0 / (1.0 + x * x), rtol=1e-15)
        np.testing.assert_allclose(got["x"], 2.0 * h * x, rtol=1e-12)


def test_a_graph_whose_every_launch_is_held_constant_is_refused_by_name_when_reversed():
    x, h, y = X.copy(), np.zeros(N), np.zeros(N)
    graph = hawk.Graph(record=True)
    graph.add(hawk.deploy(controller, reverse=True).bind(x=x, h=h), grad=False)
    graph.add(hawk.deploy(move, reverse=True).bind(x=x, h=h, y=y), grad=False)
    graph.build().launch()
    with pytest.raises(
        HawkError, match="every launch of the graph was added with grad=False"
    ):
        hawk.reverse(graph.record, {"y": np.ones(N)})


def test_a_controller_held_constant_needs_no_reverse_of_its_kernel():
    x, h, y = X.copy(), np.zeros(N), np.zeros(N)
    graph = hawk.Graph(record=True)
    graph.add(hawk.deploy(controller).bind(x=x, h=h), grad=False)
    graph.add(hawk.deploy(move, reverse=True).bind(x=x, h=h, y=y))
    graph.build().launch()
    got = hawk.reverse(graph.record, {"y": np.ones(N)})
    np.testing.assert_allclose(got["x"], 2.0 * h * X, rtol=1e-12)


@pytest.mark.parametrize(
    "step",
    [
        pytest.param(
            lambda: hawk.skippable(
                hawk.deploy(move).bind(x=X, h=np.ones(N), y=np.zeros(N)),
                hawk.SkipGuard.nonzero(np.ones(1, np.uint32)),
            ),
            id="skippable",
        ),
        pytest.param(
            lambda: (
                hawk.Graph()
                .add(hawk.deploy(move).bind(x=X, h=np.ones(N), y=np.zeros(N)))
                .build()
            ),
            id="graph",
        ),
    ],
)
def test_grad_false_on_a_step_that_is_not_a_bound_plan_is_refused_by_name(step):
    with pytest.raises(
        HawkError,
        match="grad=False holds the launch of a bound plan out of the reverse",
    ):
        hawk.Graph(record=True).add(step(), grad=False)


def test_a_value_bound_by_number_in_a_held_constant_launch_has_no_gradient():
    graph = hawk.Graph(record=True)
    x, y = X.copy(), np.zeros(N)

    @hawk.kernel
    def scaled(x: Scalar, k: hawk.Param[Scalar], y: Mutable[Scalar]):
        y = k * x

    graph.add(hawk.deploy(scaled, reverse=True).bind(x=x, k=2.0, y=y), grad=False)
    graph.add(hawk.deploy(move, reverse=True).bind(x=x, h=y, y=np.zeros(N)))
    graph.build().launch()
    with pytest.raises(HawkError, match="added with grad=False"):
        hawk.reverse(graph.record, {"y": np.ones(N)}, wrt=["k"])
