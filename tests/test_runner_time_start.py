# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A recorded run of a kernel that declares ``time_step=``: the gradient of the start time is named and reversed."""

from __future__ import annotations

import numpy as np

import hawk
from hawk import Mutable, Param, Scalar, Terminated

N = 6
DT = 0.25


@hawk.kernel(steps=1, time="t", time_step="dt")
def driven(dt: Param, t_final: Scalar, terminated: Terminated, x: Mutable[Scalar], t: Mutable[Scalar]):
    """Explicit Euler of ``x' = t``: the start time enters the dynamics, so ``x`` depends on it."""
    x = x + dt * t
    tn = t + dt
    t = tn
    terminated = tn >= t_final


def test_the_gradient_of_the_start_time_is_the_closed_form(place):
    """Oracle: ``x_T = x0 + dt * sum_k (t0 + k dt)`` over ``T`` steps, so ``dx_T/dt0 = T dt`` and ``dx_T/dx0 = 1``."""
    steps = 1.0 + (np.arange(N) % 5)
    sim = hawk.simulate(driven, max_steps=40, record=True, dt=DT, t_final=place.array(steps * DT), x=place.array(np.ones(N)), t=place.zeros(N))
    grads = hawk.reverse(sim.record, {"x": place.array(np.ones(N))})
    np.testing.assert_allclose(place.host(grads["t"]), steps * DT, rtol=1e-13)
    np.testing.assert_allclose(place.host(grads["x"]), np.ones(N), rtol=1e-13)
    assert "t_0" not in grads
