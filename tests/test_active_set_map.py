# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A caller-made map bound to the launches of an active-set kernel: plain ``active_map`` and ``active_count`` planes, launched a
fixed number of times without a finish, give what a NumPy loop over the listed samples gives."""

from __future__ import annotations

import numpy as np
import pytest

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


@hawk.kernel(kind=LISTED, compact_by=32, steps=1)
def grouped(rate: Scalar, goal: Param, terminated: Terminated, x: Mutable[Scalar]):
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
    from_mask = plan.bind(**by_mask, **hawk.ActiveSet(done).arrays(plan))
    from_hand = plan.bind(**by_hand, active_map=live.astype(np.int32), active_count=np.array([live.size], dtype=np.uint32))
    for _ in range(STEPS):
        from_mask.launch()
        from_hand.launch()
    np.testing.assert_array_equal(by_mask["x"], by_hand["x"])
    np.testing.assert_allclose(by_hand["x"], _loop_over(live, STEPS), rtol=1e-15)
    from_mask.close()
    from_hand.close()


@pytest.mark.gpu
@pytest.mark.parametrize("kernel", [ramp, grouped], ids=["samples", "groups"])
def test_a_mask_in_card_memory_gives_card_arrays_that_follow_the_mask(kernel):
    """The set of a mask on a card binds beside the card's other arrays, and asking again writes the mask as it is then into the
    same arrays. A sample of a live group that the mask marks finished rests, so the live samples step in both kernels."""
    cupy = pytest.importorskip("cupy")
    done = np.zeros(N, dtype=bool)
    done[: N // 2] = True
    planes = {name: cupy.asarray(v) if isinstance(v, np.ndarray) else v for name, v in _planes().items()}
    planes["terminated"][:] = cupy.asarray(done)
    plan = hawk.deploy(kernel, targets=("cuda",))
    stated = hawk.ActiveSet(planes["terminated"])
    made = stated.arrays(plan)
    assert all(isinstance(array, cupy.ndarray) for array in made.values())
    bound = plan.bind(**planes, **made)
    bound.launch()
    np.testing.assert_allclose(hawk.to_numpy(planes["x"]), _loop_over(np.flatnonzero(~done), 1), rtol=1e-15)
    planes["terminated"][:] = cupy.asarray(~done)
    planes["x"][:] = 0.0
    again = stated.arrays(plan)
    assert all(again[name] is made[name] for name in made)
    bound.launch()
    np.testing.assert_allclose(hawk.to_numpy(planes["x"]), _loop_over(np.flatnonzero(done), 1), rtol=1e-15)
    bound.close()


def test_a_count_below_the_map_runs_its_first_entries_and_a_larger_count_runs_more():
    """The count plane is read at every launch: the listed samples up to it step, the rest of the map waits."""
    listed = np.array([40, 3, 17, 55, 0, 9], dtype=np.int32)
    count = np.array([2], dtype=np.uint32)
    planes = _planes()
    bound = hawk.deploy(ramp).bind(**planes, active_map=listed.copy(), active_count=count)
    bound.launch()
    np.testing.assert_allclose(planes["x"], _loop_over(listed[:2], 1), rtol=1e-15)
    count[0] = 5
    bound.launch()
    want = _loop_over(listed[:2], 2) + _loop_over(listed[2:5], 1)
    np.testing.assert_allclose(planes["x"], want, rtol=1e-15)
    bound.close()


def test_a_listed_sample_the_mask_marks_finished_does_not_step():
    """The map names the samples a launch visits and the mask still decides whether one steps: a finished sample rests."""
    listed = np.array([5, 6, 7, 8], dtype=np.int32)
    planes = _planes()
    planes["terminated"][[6, 8]] = True
    bound = hawk.deploy(ramp).bind(**planes, active_map=listed.copy(), active_count=np.array([listed.size], dtype=np.uint32))
    for _ in range(STEPS):
        bound.launch()
    np.testing.assert_allclose(planes["x"], _loop_over(np.array([5, 7]), STEPS), rtol=1e-15)
    bound.close()


def test_a_hand_made_map_of_a_group_kernel_lists_group_indices_and_counts_lanes():
    """A kernel emitted for groups of 32 samples reads group indices; the count is in samples, so one entry is 32 of them, and the
    map is as long as the samples, whatever it lists."""
    plan = hawk.deploy(grouped)
    planes = _planes()
    bound = plan.bind(**planes, active_map=np.r_[1, np.zeros(N - 1)].astype(np.int32), active_count=np.array([32], dtype=np.uint32))
    bound.launch()
    np.testing.assert_allclose(planes["x"], _loop_over(np.arange(32, 64), 1), rtol=1e-15)
    bound.close()
