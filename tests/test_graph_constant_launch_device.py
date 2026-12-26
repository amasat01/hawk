# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``grad=False`` on a card: a launch of a device graph that runs in every replay and that the reverse holds constant.

The kernels and closed forms are those of ``test_graph_constant_launch``: with the controller held constant the gradient of
``sum y`` is ``2 h x`` for the step ``h`` the forward pass made, and with it differentiated ``2 x / (1 + x^2)^2``.
"""

from __future__ import annotations

import numpy as np
import pytest

import hawk
import test_graph_constant_launch as held
from hawk import HawkError

pytestmark = pytest.mark.gpu


def _graph(grad: bool, every_launch_constant: bool = False):
    """``(built graph, x, h)`` over card arrays: the controller, then the move that reads its step."""
    cupy = pytest.importorskip("cupy")
    x, h, y = cupy.asarray(held.X), cupy.zeros(held.N), cupy.zeros(held.N)
    graph = hawk.Graph(record=True)
    graph.add(hawk.deploy(held.controller, reverse=True).bind(x=x, h=h), name="pick", grad=grad)
    graph.add(hawk.deploy(held.move, reverse=True).bind(x=x, h=h, y=y), name="move", grad=not every_launch_constant)
    return graph.build(), x, h


def _reverse(graph):
    cupy = pytest.importorskip("cupy")
    got = hawk.reverse(graph.record, {"y": cupy.ones(held.N)})
    return {name: cupy.asnumpy(value) for name, value in got.items()}


def test_a_controller_held_constant_on_the_card_leaves_the_gradient_of_its_step_as_a_number():
    cupy = pytest.importorskip("cupy")
    graph, _x, h = _graph(grad=False)
    graph.launch()
    got = _reverse(graph)
    np.testing.assert_allclose(cupy.asnumpy(h), 1.0 / (1.0 + held.X * held.X), rtol=1e-15)
    np.testing.assert_allclose(got["x"], 2.0 * cupy.asnumpy(h) * held.X, rtol=1e-12)


def test_the_gradient_with_the_controller_differentiated_on_the_card_is_the_other_closed_form():
    graph, *_ = _graph(grad=True)
    graph.launch()
    np.testing.assert_allclose(_reverse(graph)["x"], 2.0 * held.X / (1.0 + held.X * held.X) ** 2, rtol=1e-12)


def test_a_controller_held_constant_on_the_card_gets_a_new_step_at_every_replay():
    cupy = pytest.importorskip("cupy")
    graph, x, h = _graph(grad=False)
    for scale in (1.0, 0.5, 2.0):
        x[:] = cupy.asarray(scale * held.X)
        graph.launch()
        got = _reverse(graph)
        np.testing.assert_allclose(cupy.asnumpy(h), 1.0 / (1.0 + scale * scale * held.X * held.X), rtol=1e-15)
        np.testing.assert_allclose(got["x"], 2.0 * cupy.asnumpy(h) * scale * held.X, rtol=1e-12)


def test_a_graph_on_the_card_whose_every_launch_is_held_constant_is_refused_by_name_when_reversed():
    graph, *_ = _graph(grad=False, every_launch_constant=True)
    graph.launch()
    with pytest.raises(HawkError, match="every launch of the graph was added with grad=False"):
        _reverse(graph)
