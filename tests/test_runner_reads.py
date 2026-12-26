# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""What a runner reads back after a run: the report's build time, mode and the slot fill it leaves unstated, and the figures of the loop."""

from __future__ import annotations

import numpy as np

import hawk
from hawk import Mutable, Param, Scalar, Terminated

N = 64
RATE = np.linspace(0.25, 1.0, N)


def ramp_step(rate: Scalar, goal: Param, terminated: Terminated, x: Mutable[Scalar]):
    xn = x + rate
    x = xn
    terminated = xn >= goal


ramp = hawk.steps(hawk.kernel(ramp_step), 1)


def test_the_report_carries_the_librarys_build_time_slot_fill_and_mode(place):
    runner = hawk.until_done(ramp, max_steps=100, rate=place.array(RATE), goal=3.0, x=place.zeros(N))
    report = runner.run()
    assert report.build_s >= 0.0
    assert report.slot_fill is None   # the library counts it only when asked (``slot_fill=True``)
    assert report.mode == runner.figures()["mode"]
    runner.close()


def test_the_figures_name_the_launch_the_loop_resolved(place):
    runner = hawk.until_done(ramp, max_steps=5, rate=place.array(RATE), goal=3.0, x=place.zeros(N))
    runner.run()
    figures = runner.figures()
    assert {"mode", "block", "chunk", "grid"} <= set(figures)
    runner.close()
