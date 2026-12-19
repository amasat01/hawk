# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A batch above one wave, whose unit has no persistent entry, runs on a card by the band loop of the automatic step count.

The device text gives an automatic unit its persistent entry when one trip of its step loop holds no loop of its own; the step
here sums a rolled ``for``, so its unit has none, which the first row checks on the written text without a card.

The loop launches the fused entry once per band: the first launch takes 16 steps and each next one the steps the finishing rate
asks for (``bandK`` of the eagle launch policy). The answer is that of the same kernel run with a fixed number of
steps per launch: the launches only group the steps.
"""

from __future__ import annotations

import numpy as np
import pytest

import hawk
import hawk.math as M
from hawk import Mutable, Param, Scalar, Terminated, Vector
from hawk.artifact import build_bundle, emit_source

N = 65536
MODE_BAND = 1


def _climb(steps):
    """A step whose rise is a sum over a rolled ``for``: a loop inside the step loop, which keeps the persistent entry out."""

    @hawk.kernel(steps=steps)
    def climb(terminated: Terminated, y: Mutable[Scalar], x: Vector[2], limit: Param):
        rise = 0.0
        for j in range(4):
            rise = rise + M.sin(x[0] + j) * x[1]
        y = y + 0.25 * rise + 0.25
        terminated = y >= limit

    return climb


def _straight(steps):
    """The same climb without the inner loop: a step the persistent entry admits."""

    @hawk.kernel(steps=steps)
    def straight(
        terminated: Terminated, y: Mutable[Scalar], x: Vector[2], limit: Param
    ):
        y = y + M.sin(x[0]) * x[1] + 0.25
        terminated = y >= limit

    return straight


def _inputs():
    import cupy as cp

    x = np.random.default_rng(3).uniform(0.1, 1.0, (2, N))
    return cp.asarray(x), cp.zeros(N)


def test_the_automatic_unit_of_a_step_with_an_inner_loop_has_no_persistent_entry():
    # contrast row: the same step without the inner loop holds the entry, so the check reads the writer's choice
    def entry_written(kernel):
        return (
            f"{kernel.name}_persist("
            in emit_source(kernel, targets=("cuda",)).sources["cuda"].text
        )

    assert not entry_written(_climb("auto"))
    assert entry_written(_straight("auto"))


@pytest.mark.gpu
def test_on_a_card_an_automatic_batch_above_a_wave_with_no_persistent_entry_is_run_by_the_band_loop():
    x, y = _inputs()
    report = hawk.simulate(_climb("auto"), max_steps=400, y=y, x=x, limit=40.0).report
    assert report.mode == MODE_BAND and report.finished == N and report.done, report
    assert (
        report.launches > 1 and sum(report.launches_by_k.values()) == report.launches
    ), report


@pytest.mark.gpu
def test_on_a_card_the_band_loop_answers_as_the_fixed_step_runs_do():
    """The fused body of 16 steps is the one the band loop launches, so a run of fixed 16 steps equals it bit for bit; the
    run stepped once per launch compiles the sum into a different fused multiply-add and stays within a rounding of it."""
    import cupy as cp

    answers = {}
    for steps in ("auto", 16, 1):
        x, y = _inputs()
        answers[steps] = cp.asnumpy(
            hawk.simulate(_climb(steps), max_steps=400, y=y, x=x, limit=40.0).y
        )
    np.testing.assert_array_equal(answers["auto"], answers[16])
    np.testing.assert_allclose(answers["auto"], answers[1], rtol=1e-12, atol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("parts", [2, 3])
def test_on_a_card_a_plan_of_partitions_is_paced_band_by_band_and_answers_as_the_plan_of_one(
    parts, tmp_path, cache_dir
):
    import cupy as cp

    kernel = _climb("auto")
    bundle = build_bundle([kernel], tmp_path, targets=("cuda",), cache_dir=cache_dir)
    loaded = hawk.load(bundle.directory, kernel.name)
    answers, reports = {}, {}
    for count in (1, parts):
        x, y = _inputs()
        plan = hawk.plan(loaded, hawk.DeviceKernel, npartitions=count)
        result = hawk.simulate(plan, max_steps=400, y=y, x=x, limit=40.0)
        answers[count], reports[count] = cp.asnumpy(result.y), result.report
    assert (
        reports[parts].mode == MODE_BAND
        and reports[parts].finished == N
        and reports[parts].done
    ), reports[parts]
    np.testing.assert_array_equal(answers[parts], answers[1])
