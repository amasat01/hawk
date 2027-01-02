# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The default ``events="step"`` run costs nothing of the refined one: it locates no stop inside its step and keeps no refinement.

The reference is the stepped arithmetic itself: a run that stops at a step ends on the lattice ``t = n dt`` (``n`` the step it
stopped at), a refined run ends at the closed-form time ``sqrt(2 y0 / g)``, which is on that lattice for no sample of the set.
"""

from __future__ import annotations

import numpy as np
import pytest
from _event_models import GRAVITY, fall

import hawk
from hawk import HawkError

N = 16
DT = 0.1


def _state():
    return {"y": np.linspace(1.0, 20.0, N), "v": np.zeros(N), "t": np.zeros(N)}


def test_a_default_run_stops_on_the_step_lattice_and_a_refined_run_between_its_steps():
    stepped = hawk.simulate(fall, dt=DT, g=GRAVITY, max_steps=200, **_state())
    refined = hawk.simulate(fall, dt=DT, g=GRAVITY, max_steps=200, events="refine", **_state())
    lattice = np.asarray(stepped.t) / DT
    assert np.allclose(lattice, np.rint(lattice), rtol=0, atol=1e-9)
    t_star = np.sqrt(2.0 * np.linspace(1.0, 20.0, N) / GRAVITY)
    assert np.allclose(np.asarray(refined.t_stop), t_star, rtol=1e-9)
    off_lattice = np.abs(t_star / DT - np.rint(t_star / DT)) > 1e-6
    assert off_lattice.any()                                   # the refined stop is not a step for these samples
    assert (np.asarray(stepped.t)[off_lattice] != np.asarray(refined.t_stop)[off_lattice]).all()


def test_a_default_runner_has_no_refined_stop_to_read():
    runner = hawk.until_done(fall, dt=DT, g=GRAVITY, max_steps=200, **_state())
    runner.run()
    for read in ("t_stop", "event_status"):
        with pytest.raises(HawkError, match="events='refine'"):
            getattr(runner, read)()
