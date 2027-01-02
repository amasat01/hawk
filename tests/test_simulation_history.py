# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A per-step state history: ``simulate(..., history=k)`` keeps the state after every k-th step, and every row equals the
same run taken in one go."""

from __future__ import annotations

import numpy as np
import pytest

import hawk
from hawk import HawkError, Mutable, Param, Scalar, Terminated

N, STEPS = 4, 5
NAMES = ("x", "v", "t")


@hawk.kernel(steps=1)
def osc(dt: Param, t_final: Scalar, terminated: Terminated, x: Mutable[Scalar], v: Mutable[Scalar], t: Mutable[Scalar]):
    v0 = v
    v = v0 - dt * x
    x = x + dt * v0
    tn = t + dt
    t = tn
    terminated = tn >= t_final


def _start(t_final=None):
    return dict(dt=0.1, t_final=np.full(N, 99.0) if t_final is None else np.array(t_final), x=np.linspace(1.0, 2.0, N),
                v=np.zeros(N), t=np.zeros(N))


@pytest.mark.parametrize("stride", [1, 3])
@pytest.mark.parametrize("t_final", [[99.0] * N, [0.25, 0.35, 99.0, 99.0]], ids=["running", "early-finish"])
def test_history_rows_equal_the_same_run_taken_in_one_go(stride, t_final):
    res = hawk.simulate(osc, max_steps=STEPS, history=stride, **_start(t_final))
    rows = STEPS // stride + 1
    for name in NAMES:
        assert res.history[name].shape == (rows, N)
    for i in range(rows):
        whole = hawk.simulate(osc, max_steps=i * stride, **_start(t_final)) if i else None
        for name in NAMES:
            want = _start()[name] if whole is None else whole.state[name]
            np.testing.assert_array_equal(res.history[name][i], want)
    final = hawk.simulate(osc, max_steps=STEPS, **_start(t_final))
    for name in NAMES:
        np.testing.assert_array_equal(res.state[name], final.state[name])
    assert res.steps == final.steps


def test_a_sample_that_finished_early_repeats_its_final_state():
    res = hawk.simulate(osc, max_steps=STEPS, history=True, **_start([0.25, 0.35, 99.0, 99.0]))
    x = res.history["x"]
    np.testing.assert_array_equal(x[3:, 0], np.full(STEPS - 2, x[3, 0]))
    assert not np.array_equal(x[3:, 2], np.full(STEPS - 2, x[3, 2]))


def test_history_is_off_by_default_and_refuses_what_a_step_loop_cannot_keep():
    assert hawk.simulate(osc, max_steps=2, **_start()).history is None
    for bad in (0, -1, 1.5, "2"):
        with pytest.raises(HawkError, match="history= is True or a step interval"):
            hawk.simulate(osc, max_steps=2, history=bad, **_start())
    with pytest.raises(HawkError, match="cannot be combined"):
        hawk.simulate(osc, max_steps=2, history=True, record=True, **_start())
