# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A caller-made map bound to the launches of an active-set kernel: plain ``active_map`` and ``active_count`` planes, launched a
fixed number of times without a finish, give what a NumPy loop over the listed samples gives."""

from __future__ import annotations

import numpy as np

import hawk
from hawk import Mutable, Param, Scalar, Terminated
from hawk.ext import Guard, Kind

N = 64
STEPS = 5
RATE = np.linspace(0.1, 1.0, N)
LISTED = Kind("listed_rows", guard=Guard(active_set=True))


@hawk.kernel(kind=LISTED, steps=1)
def ramp(rate: Scalar, goal: Param, terminated: Terminated, x: Mutable[Scalar]):
    xn = x + rate
    x = xn
    terminated = xn >= goal


def _planes():
    return {"rate": RATE, "goal": 1e9, "x": np.zeros(N), "terminated": np.zeros(N, dtype=bool)}


def _loop_over(positions, steps):
    """The NumPy oracle: only the listed samples step."""
    want = np.zeros(N)
    for _ in range(steps):
        want[positions] += RATE[positions]
    return want


def test_launches_over_a_hand_made_map_step_only_the_listed_samples():
    listed = np.array([40, 3, 17, 55, 0], dtype=np.int32)
    planes = _planes()
    bound = hawk.deploy(ramp).bind(**planes, active_map=listed.copy(), active_count=np.array([listed.size], dtype=np.uint32))
    for _ in range(STEPS):
        bound.launch()
    np.testing.assert_allclose(planes["x"], _loop_over(listed, STEPS), rtol=1e-15)
    bound.close()


def test_a_map_made_from_a_mask_and_the_same_map_by_hand_run_alike():
    done = np.zeros(N, dtype=bool)
    done[::3] = True
    live = np.flatnonzero(~done)
    by_mask, by_hand = _planes(), _planes()
    plan = hawk.deploy(ramp)
    from_mask = plan.bind(**by_mask, **hawk.ActiveSet(done).planes(plan))
    from_hand = plan.bind(**by_hand, active_map=live.astype(np.int32), active_count=np.array([live.size], dtype=np.uint32))
    for _ in range(STEPS):
        from_mask.launch()
        from_hand.launch()
    np.testing.assert_array_equal(by_mask["x"], by_hand["x"])
    np.testing.assert_allclose(by_hand["x"], _loop_over(live, STEPS), rtol=1e-15)
    from_mask.close()
    from_hand.close()
