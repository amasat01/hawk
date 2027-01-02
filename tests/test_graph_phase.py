# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A runner as a step of a graph: ``g.add(runner)`` records one run to completion, which the library restarts at every replay,
so a graph of phases is a kernel before, a run, a kernel after. Values are held against the NumPy loop of the ramp."""

from __future__ import annotations

import numpy as np
import pytest

import hawk
from hawk import HawkError, Mutable, Param, Scalar, Terminated

N = 50
GOAL = 3.0
RATE = np.linspace(0.2, 1.0, N)


@hawk.kernel
def ramp(rate: Scalar, goal: Param, terminated: Terminated, x: Mutable[Scalar]):
    xn = x + rate
    x = xn
    terminated = xn >= goal


@hawk.kernel
def clear(x: Mutable[Scalar]):
    x = x * 0.0


@hawk.kernel
def shift(x: Mutable[Scalar], by: Param):
    x = x + by


def _ramped() -> np.ndarray:
    """The NumPy loop of the ramp: every sample steps until it has reached the goal, and then rests."""
    x, done = np.zeros(N), np.zeros(N, dtype=bool)
    while not done.all():
        stepped = x + RATE
        x = np.where(done, x, stepped)
        done |= stepped >= GOAL
    return x


def _phases(x, place):
    runner = hawk.until_done(ramp, max_steps=1000, rate=place.array(RATE), goal=GOAL, x=x)
    g = hawk.Graph()
    g.add(hawk.deploy(clear).bind(x=x))
    g.add(runner)
    g.add(hawk.deploy(shift).bind(x=x, by=1.0))
    return g, runner


def test_a_phase_is_a_run_node_between_two_launches_and_each_replay_restarts_it(place):
    x = place.array(np.full(N, 7.0))
    g, _runner = _phases(x, place)
    g.build()
    assert g.node_labels() == ["clear", "run", "shift"]
    g.launch()
    g.synchronize()
    np.testing.assert_array_equal(
        place.host(x), _ramped() + 1.0
    )  # the clear before the run is what makes the replay restart from zero
    g.launch()
    g.synchronize()
    np.testing.assert_array_equal(place.host(x), _ramped() + 1.0)


def test_a_phase_in_a_graph_is_ordered_by_the_planes_it_shares_with_its_neighbours(place):
    x = place.zeros(N)
    g, _runner = _phases(x, place)
    g.build()
    assert {(e.src, e.dst) for e in g.edges()} >= {(0, 1), (1, 2)}


def test_a_closed_runner_is_refused_by_name_when_added():
    runner = hawk.until_done(ramp, max_steps=5, rate=RATE, goal=GOAL, x=np.zeros(N))
    runner.close()
    with pytest.raises(HawkError, match="Runner.add: the runner is closed"):
        hawk.Graph().add(runner)


@hawk.kernel
def grow(rate: Scalar, goal: Param, terminated: Terminated, x: Mutable[Scalar]):
    xn = x + rate * x * 0.1 + rate
    x = xn
    terminated = xn >= goal


@hawk.kernel
def square(x: Scalar, z: Mutable[Scalar]):
    z = x * x


def _grown_square(x0: np.ndarray) -> np.ndarray:
    """The NumPy loop of ``grow`` to the goal, squared."""
    x, done = x0.copy(), np.zeros(N, dtype=bool)
    while not done.all():
        stepped = x + RATE * x * 0.1 + RATE
        x = np.where(done, x, stepped)
        done |= stepped >= GOAL
    return x * x


def test_the_gradient_through_a_phase_equals_the_central_difference_of_the_numpy_loop(place):
    x, z = place.array(np.ones(N)), place.zeros(N)
    plan = hawk.deploy(grow, record=True)
    runner = hawk.until_done(
        plan, max_steps=1000, record=True, rate=place.array(RATE), goal=GOAL, x=x
    )

    @hawk.Graph.builder
    def program(x, z) -> hawk.Graph:
        g = hawk.Graph(record=True)
        g.add(runner)
        square(x, z=z)
        return g

    graph = program(x, z)
    graph.launch()
    graph.synchronize()
    step = 1e-6
    central = (_grown_square(np.ones(N) + step) - _grown_square(np.ones(N) - step)) / (
        2.0 * step
    )
    np.testing.assert_allclose(
        place.host(hawk.reverse(graph.record, {"z": place.array(np.ones(N))})["x"]), central, rtol=1e-6
    )
