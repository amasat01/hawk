# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A graph whose launches carry no vjp: it replays, keeps no record, and a reverse over it is refused by name.

A controller launch (it halves a parameter and counts the replays) is added beside a model launch that reads the parameter.
Every value is held against the closed form of that arithmetic. In a graph made with ``record=True`` the controller carries no
vjp and the gradient of the model is the closed form when the controller runs after it; when the gradient flows through
the controller, the library refuses by name.
"""

from __future__ import annotations

import numpy as np
import pytest

import hawk
from hawk import HawkError, Mutable, Scalar, UInt32

N = 16
X = np.linspace(-1.0, 1.0, N)
A0 = 0.8


@hawk.kernel
def model(x: Scalar, a: Scalar, y: Mutable[Scalar]):
    y = a * x * x


@hawk.kernel
def controller(a: Mutable[Scalar], count: Mutable[UInt32]):
    a = a * 0.5
    count = count + 1


def _graph(place, *, record: bool, controller_first: bool):
    """``(built graph, a, count, y)``: the controller and the model over one parameter plane ``a``."""
    a, count, y = place.array(np.full(N, A0)), place.zeros(N, np.uint32), place.zeros(N)
    steps = [hawk.deploy(model, reverse=record).bind(x=place.array(X), a=a, y=y),
             hawk.deploy(controller).bind(a=a, count=count)]
    if controller_first:
        steps.reverse()
    graph = hawk.Graph(record=record)
    for step in steps:
        graph.add(step)
    return graph.build(), a, count, y


@pytest.mark.parametrize("controller_first", [False, True], ids=["model_first", "controller_first"])
def test_a_graph_kept_for_no_reverse_replays_the_controller_and_the_model(controller_first, place):
    graph, a, count, y = _graph(place, record=False, controller_first=controller_first)
    for launch in range(1, 4):
        read = A0 * 0.5 ** (launch if controller_first else launch - 1)
        graph.launch().synchronize()
        np.testing.assert_allclose(place.host(y), read * X * X, rtol=1e-15)
        np.testing.assert_array_equal(place.host(count), np.full(N, launch, dtype=np.uint32))
    np.testing.assert_allclose(place.host(a), A0 * 0.5 ** 3, rtol=1e-15)
    assert graph.record is None
    graph.close()


def test_a_reverse_over_a_graph_with_no_record_is_refused(place):
    graph, *_ = _graph(place, record=False, controller_first=False)
    graph.launch()
    with pytest.raises(HawkError, match="takes the record of a run made with record=True"):
        hawk.reverse(graph.record, {"y": place.array(np.ones(N))})


def test_a_controller_after_the_model_without_a_vjp_leaves_the_gradient_of_the_closed_form(place):
    graph, a, count, _ = _graph(place, record=True, controller_first=False)
    for launch in range(1, 4):
        read = float(a[0])
        graph.launch().synchronize()
        gradients = hawk.reverse(graph.record, {"y": place.array(np.ones(N))})
        np.testing.assert_allclose(place.host(gradients["x"]), 2.0 * read * X, rtol=1e-12)
        assert int(count[0]) == launch


def test_a_controller_the_gradient_flows_through_is_refused_by_name_when_it_has_no_vjp(place):
    graph, *_ = _graph(place, record=True, controller_first=True)
    graph.launch()
    with pytest.raises(HawkError, match=r"a gradient flows through launch 0 \(unit 'controller'\), which has no vjp"):
        hawk.reverse(graph.record, {"y": place.array(np.ones(N))})
