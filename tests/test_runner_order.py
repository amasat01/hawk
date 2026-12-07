# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The order of a runner's samples after a run, and the loop it captured as a graph (``pipeline``)."""

from __future__ import annotations

import numpy as np

import hawk
from hawk import Mutable, Param, Scalar, Terminated
from hawk.ext import Guard, Kind

N = 200
LIVE = Kind("runner_order_rows", guard=Guard(active_set=True))


@hawk.kernel(kind=LIVE, steps=1)
def ramp(rate: Scalar, goal: Param, terminated: Terminated, x: Mutable[Scalar]):
    xn = x + rate
    x = xn
    terminated = xn >= goal


def _runner(reorder):
    rate = np.linspace(0.05, 1.0, N)[::-1].copy()
    return hawk.until_done(ramp, max_steps=50, active=hawk.ActiveSet(every=4, reorder=reorder), rate=rate, goal=3.0, x=np.zeros(N)), rate


def test_a_reordering_runner_leaves_its_planes_in_the_order_they_were_bound():
    """Oracle: the same run with no reordering, whose samples never move."""
    plain, _ = _runner(None)
    plain.run()
    moved, _ = _runner(0.5)
    moved.run()
    np.testing.assert_array_equal(moved.planes["x"], plain.planes["x"])
    plain.close()
    moved.close()


def test_the_runner_hands_back_its_captured_loop_as_a_graph_that_launches():
    runner, _ = _runner(None)
    runner.run()
    graph = runner.pipeline
    graph.launch().synchronize()
    runner.close()
