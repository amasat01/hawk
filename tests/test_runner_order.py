# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""What a runner reads back about the order of its samples and about the loop it captured: ``permuted``, ``in_sample_order`` and
``pipeline``."""

from __future__ import annotations

import numpy as np
import pytest

import hawk
from hawk import Mutable, Param, Scalar, Terminated
from hawk.ext import Guard, Kind

N = 200
#: These read members of the library's door that the binding does not have yet: ``runner_order(runner, order)`` writes the
#: permutation, and ``runner_graph(runner)`` returns the captured loop as a graph handle that ``hawk.Graph.from_handle`` adopts.
pytestmark = pytest.mark.xfail(reason="needs door.runner_order, door.runner_graph and Graph.from_handle", strict=True)

LIVE = Kind("runner_order_rows", guard=Guard(active_set=True))


@hawk.kernel(kind=LIVE, steps=1)
def ramp(rate: Scalar, goal: Param, terminated: Terminated, x: Mutable[Scalar]):
    xn = x + rate
    x = xn
    terminated = xn >= goal


def _runner(reorder):
    rate = np.linspace(0.05, 1.0, N)[::-1].copy()
    return hawk.until_done(ramp, max_steps=50, active=hawk.ActiveSet(every=4, reorder=reorder), rate=rate, goal=3.0, x=np.zeros(N)), rate


def test_a_runner_that_never_reorders_reads_back_in_sample_order_unchanged():
    runner, rate = _runner(None)
    runner.run()
    assert not runner.permuted
    np.testing.assert_array_equal(runner.in_sample_order("x"), runner.planes["x"])
    runner.close()


def test_a_reordering_runner_reads_back_the_samples_as_bound():
    """Oracle: the same run with no reordering, whose planes stay in sample order."""
    plain, rate = _runner(None)
    plain.run()
    moved, _ = _runner(0.5)
    moved.run()
    np.testing.assert_array_equal(moved.in_sample_order("x"), plain.planes["x"])
    plain.close()
    moved.close()


def test_the_runner_hands_back_its_captured_loop_as_a_graph_that_launches():
    runner, _ = _runner(None)
    runner.run()
    graph = runner.pipeline
    graph.launch().synchronize()
    runner.close()
