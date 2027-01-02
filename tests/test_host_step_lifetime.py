# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A host step whose function reaches back to its own built graph is collected with it.

The graph's door handles reach the functions of its host steps, and a function that holds its graph closes a cycle through
them. A registry that held the handles would be a root of that cycle and keep the graph, the function and the caller's arrays
alive for ever; the handles free themselves when the cycle is collected.
The row that builds the same graph without the reach states that the oracle collects what it should.
"""

from __future__ import annotations

import gc
import threading
import weakref

import _aerie

import numpy as np
import pytest

import hawk
from hawk import Mutable

N = 9


def _forward(reach: bool):
    """A built graph over one host step, weak references to the graph and one of its arrays; ``reach`` makes the step's
    function hold the graph."""
    x, y = np.arange(N, dtype=np.float64), np.zeros(N)
    holder = {}

    @hawk.host_step
    def peek(x, y: Mutable):
        holder.get("graph")
        np.multiply(x, 2.0, out=y)

    graph = hawk.Graph()
    graph.add(peek(x=x, y=y))
    graph = graph.build()
    if reach:
        holder["graph"] = graph
    graph()
    np.testing.assert_array_equal(y, 2.0 * x)
    return weakref.ref(graph), weakref.ref(x)


def _reverse(reach: bool):
    """The same with a reverse function, on a graph that records for it, which has run backwards once."""
    x, y, z = np.arange(N, dtype=np.float64), np.zeros(N), np.zeros(N)
    holder = {}

    @hawk.host_step
    def square(y, t: Mutable):
        holder.get("graph")
        t[...] = y * y

    @square.reverse
    def square_reverse(value, cotangent, gradient):
        holder.get("graph")
        gradient.y += 2.0 * value.y * cotangent.t

    @hawk.kernel
    def double(x: hawk.Scalar, y: Mutable[hawk.Scalar]):
        y = 2.0 * x

    graph = hawk.Graph(record=True)
    graph.add(hawk.deploy(double, reverse=True).bind(x=x, y=y))
    graph.add(square(y=y, t=z))
    graph = graph.build()
    if reach:
        holder["graph"] = graph
    graph()
    hawk.reverse(graph.record, {"square.t": np.ones(N)})
    return weakref.ref(graph), weakref.ref(x)


@pytest.mark.parametrize(
    "make", [_forward, _reverse], ids=["built graph", "reverse graph"]
)
@pytest.mark.parametrize(
    "reach", [False, True], ids=["function apart", "function reaches its graph"]
)
def test_a_graph_and_the_arrays_it_binds_are_collected_with_the_function_that_holds_the_graph(
    make, reach
):
    graph, x = make(reach)
    gc.collect()
    gc.collect()
    assert graph() is None
    assert x() is None


def test_a_graph_dropped_on_another_thread_frees_its_handles_there_and_is_collected():
    """The door lets any thread call its handles, one call at a time, so the release may run on the thread that drops the last
    reference."""
    graph, x = _forward(reach=True)  # built here, unreachable but for its own cycle
    thread = threading.Thread(target=gc.collect)
    thread.start()
    thread.join()
    assert graph() is None and x() is None


def test_a_runner_dropped_without_a_close_frees_its_handles_and_its_arrays_go_with_it(
    place,
):
    hawk.until_done(
        ramp, max_steps=5, rate=place.array(RATE), goal=3.0, x=place.zeros(N)
    ).close()  # loads what is kept
    before = _live_handles()
    x = place.zeros(N)
    runner = hawk.until_done(ramp, max_steps=5, rate=place.array(RATE), goal=3.0, x=x)
    runner.run()
    array = weakref.ref(x)
    del runner, x
    assert _live_handles() == before
    if place.library is np:
        assert array() is None


def _live_handles() -> int:
    """The door handles of this process that are not freed."""
    gc.collect()
    return sum(1 for o in gc.get_objects() if isinstance(o, _aerie.Handle) and o.live)


def ramp_step(
    rate: hawk.Scalar,
    goal: hawk.Param,
    terminated: hawk.Terminated,
    x: Mutable[hawk.Scalar],
):
    xn = x + rate
    x = xn
    terminated = xn >= goal


ramp = hawk.steps(hawk.kernel(ramp_step), 1)
RATE = np.linspace(0.25, 1.0, N)
