# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A runner's extras: the step budget of a per-step host step, the pacing of an automatic-steps loop, what the run report counts,
a second thread that runs while another holds the library, and the captured loop launched again over new inputs.

Every oracle is a plain loop in NumPy, a count made by the test itself, or a closed form of the step ``x <- a x + b``."""

from __future__ import annotations

import threading

import numpy as np
import pytest

import hawk
from hawk import HawkError, Mutable, Param, Scalar, Terminated

N = 8
RATE = np.array([1.0, 0.5, 0.25, 0.2, 0.1, 0.1, 0.05, 0.05])


def ramp_step(rate: Scalar, goal: Param, terminated: Terminated, x: Mutable[Scalar]):
    xn = x + rate
    x = xn
    terminated = xn >= goal


one_step = hawk.kernel(ramp_step, steps=1)
four_steps = hawk.kernel(ramp_step, steps=4)
automatic = hawk.kernel(ramp_step, steps="auto")


def planes(goal: float) -> dict:
    return dict(rate=RATE.copy(), goal=goal, x=np.zeros(N))


@pytest.fixture
def counted():
    """A host step that counts its calls in ``calls`` and leaves its plane alone."""
    calls = []

    @hawk.host_step
    def tick(x: Mutable):
        calls.append(1)

    return tick, calls


# R1: the budget of the steps a per-step host step runs in


def test_a_host_step_runs_once_per_step_up_to_the_steps_the_cap_allows(counted):
    """Oracle: the step count is the cap (no sample reaches the goal), the calls are counted by the step itself, and the state
    is ``rate * steps`` in NumPy."""
    tick, calls = counted
    arrays = planes(goal=1e9)
    report = hawk.until_done([tick(x=arrays["x"]), one_step], max_steps=7, **arrays).run()
    assert report.steps == 7 and len(calls) == 7
    np.testing.assert_allclose(arrays["x"], RATE * 7, rtol=1e-14)


def test_a_host_step_stops_with_the_plans_when_every_sample_has_finished(counted):
    """Oracle: every sample takes ``goal / rate`` steps, so the loop ends after the largest of them (here 4), the cap is far."""
    tick, calls = counted
    arrays = dict(rate=np.full(N, 0.25), goal=1.0, x=np.zeros(N))
    report = hawk.until_done([tick(x=arrays["x"]), one_step], max_steps=40, **arrays).run()
    assert report.done and report.steps == 4 and len(calls) == 4


@pytest.mark.parametrize(("kernel", "advance"), [(four_steps, "takes 4 steps"), (automatic, "takes an automatic count of steps")])
def test_a_step_graph_over_a_kernel_that_advances_more_than_one_step_is_refused_by_name(counted, kernel, advance):
    tick, _ = counted
    arrays = planes(goal=1e9)
    with pytest.raises(HawkError, match=f"each plan must advance exactly one step per launch.*{advance}"):
        hawk.until_done([tick(x=arrays["x"]), kernel], max_steps=8, **arrays)


# R6: the pacing of an automatic-steps loop


def test_an_automatic_loop_opens_with_sixteen_steps_and_ends_on_the_cap_exactly():
    """Oracle: no sample finishes, so the state is ``rate * max_steps`` in NumPy whatever the launches were; the first launch is
    one of sixteen steps (the bin keyed 16) and the last is cut to the steps left."""
    arrays = planes(goal=1e9)
    runner = hawk.until_done(automatic, max_steps=100, **arrays)
    report = runner.run()
    assert report.exact_steps and report.steps == 100 and not report.done
    assert report.launches_by_k[16] >= 1
    assert sum(report.launches_by_k.values()) == report.launches > 1
    np.testing.assert_allclose(arrays["x"], RATE * 100, rtol=1e-14)
    runner.close()


def test_an_automatic_loop_with_a_cap_below_sixteen_runs_one_launch_of_the_cap():
    arrays = planes(goal=1e9)
    runner = hawk.until_done(automatic, max_steps=10, **arrays)
    report = runner.run()
    assert report.launches == 1 and report.steps == 10
    np.testing.assert_allclose(arrays["x"], RATE * 10, rtol=1e-14)
    runner.close()


# the report's counts


def test_a_loop_that_finishes_nothing_maps_every_sample_at_every_launch_and_compacts_nothing():
    """Oracle: ``n * launches``, the samples a launch can step when none is done."""
    for model, active in ((one_step, None), (automatic, hawk.ActiveSet())):
        arrays = planes(goal=1e9)
        runner = hawk.until_done(model, max_steps=30, active=active, **arrays)
        report = runner.run()
        assert report.mapped == N * report.launches and report.compactions == 0 and report.finished == 0
        runner.close()


def test_the_report_counts_the_samples_that_reached_the_goal():
    """Oracle: the samples of NumPy's own loop whose ``rate * steps`` reached the goal when the run stopped."""
    arrays = planes(goal=3.0)
    report = hawk.until_done(one_step, max_steps=10, **arrays).run()
    assert report.finished == int(np.sum(RATE * 10 >= 3.0)) == 2 and not report.done and report.n == N


# R4: the slot fill the library counts on request


def test_the_slot_fill_is_stated_only_for_a_loop_made_to_count_it_and_the_host_library_refuses_to_count():
    arrays = planes(goal=3.0)
    plain = hawk.until_done(automatic, max_steps=100, **arrays)
    assert plain.run().slot_fill is None
    plain.close()
    with pytest.raises(HawkError, match="a host runner has none"):
        hawk.until_done(automatic, max_steps=100, slot_fill=True, **planes(goal=3.0))
    with pytest.raises(HawkError, match=r"slot_fill= is True or False, got 1"):
        hawk.until_done(automatic, max_steps=100, slot_fill=1, **planes(goal=3.0))


@pytest.mark.gpu
def test_on_a_card_a_loop_of_automatic_steps_runs_fused_not_persistent_and_states_no_slot_fill():
    """The library counts the slot fill for a persistent run only; a built automatic unit has no persistent entry."""
    import cupy as cp

    runner = hawk.until_done(automatic, max_steps=100, slot_fill=True, rate=cp.asarray(RATE), goal=3.0, x=cp.zeros(N))
    report = runner.run()
    assert report.mode == 2   # EG_MODE_FUSED_ONE of the door header, not EG_MODE_PERSIST (3)
    assert report.slot_fill is None
    runner.close()


# R7: a second thread waits for the library where the old runner refused it


def test_a_run_started_while_another_thread_holds_the_library_waits_and_then_completes():
    """The first thread's host step holds the library until the test lets go; the second thread's run must neither raise nor
    finish before then, and both end with the NumPy result."""
    release, inside = threading.Event(), threading.Event()

    @hawk.host_step
    def hold(x: Mutable):
        inside.set()
        assert release.wait(30.0)

    first = planes(goal=1e9)
    second = planes(goal=1e9)
    holder = hawk.until_done([hold(x=first["x"]), one_step], max_steps=3, **first)
    waiter = hawk.until_done(one_step, max_steps=3, **second)
    errors, ran = [], []

    def work(runner, name):
        try:
            ran.append((name, runner.run().steps))
        except Exception as error:  # reported by the assertion below
            errors.append(error)

    threads = [threading.Thread(target=work, args=(holder, "holder"), daemon=True)]
    threads[0].start()
    assert inside.wait(30.0)
    threads.append(threading.Thread(target=work, args=(waiter, "waiter"), daemon=True))
    threads[1].start()
    threads[1].join(0.5)
    assert threads[1].is_alive() and not errors, f"the second run did not wait: {errors}"
    release.set()
    for thread in threads:
        thread.join(30.0)
    assert not errors and sorted(ran) == [("holder", 3), ("waiter", 3)]
    for arrays in (first, second):
        np.testing.assert_allclose(arrays["x"], RATE * 3, rtol=1e-14)
    holder.close()
    waiter.close()


# the captured loop, launched again over new inputs

A, B, T = 0.5, 0.25, 5


def affine(a: Param, b: Param, t_final: Scalar, terminated: Terminated, x: Mutable[Scalar], t: Mutable[Scalar]):
    x = a * x + b
    tn = t + 1.0
    t = tn
    terminated = tn >= t_final


def affine_loop(x0: np.ndarray) -> np.ndarray:
    """The oracle: ``T`` steps of ``x <- A x + B`` in NumPy."""
    x = x0.copy()
    for _ in range(T):
        x = A * x + B
    return x


def affine_planes(x0: np.ndarray) -> dict:
    return dict(x=x0.copy(), t=np.zeros(N), t_final=np.full(N, float(T)), a=A, b=B)


def test_the_captured_loop_launched_over_rewritten_state_equals_a_fresh_run_of_it():
    first = np.linspace(1.0, 2.0, N)
    second = np.linspace(-3.0, 5.0, N)
    arrays = affine_planes(first)
    runner = hawk.until_done(hawk.kernel(affine, steps=1), max_steps=40, **arrays)
    runner.run()
    np.testing.assert_allclose(arrays["x"], affine_loop(first), rtol=1e-13)
    graph = runner.pipeline
    arrays["x"][:] = second
    arrays["t"][:] = 0.0
    graph.launch().synchronize()
    np.testing.assert_allclose(arrays["x"], affine_loop(second), rtol=1e-13)
    runner.close()


def test_a_recorded_loop_launched_again_reverses_the_launch_it_last_ran():
    """Oracle: the closed form of the gradient of ``x_T`` along a cotangent ``G``, ``G * A**T``, which holds for any start."""
    cotangent = np.linspace(0.5, 1.5, N)
    arrays = affine_planes(np.linspace(1.0, 2.0, N))
    runner = hawk.until_done(hawk.kernel(affine, steps=1), max_steps=40, record=True, **arrays)
    runner.run()
    arrays["x"][:] = np.linspace(-3.0, 5.0, N)
    arrays["t"][:] = 0.0
    runner.pipeline.launch().synchronize()
    gradients = hawk.reverse(runner.record, {"x": cotangent})
    np.testing.assert_allclose(gradients["x"], cotangent * A**T, rtol=1e-13)
    runner.close()


def test_a_launch_of_the_captured_loop_runs_its_host_steps_again_once_per_step(counted):
    """Oracle: the calls are counted by the step itself; the run took 4 steps (a goal of 1 at a rate of 1/4), so each launch of
    the graph from a state rewound to zero calls the step 4 more times and ends at the goal."""
    tick, calls = counted
    arrays = dict(rate=np.full(N, 0.25), goal=1.0, x=np.zeros(N))
    runner = hawk.until_done([tick(x=arrays["x"]), one_step], max_steps=40, **arrays)
    assert runner.run().steps == 4 and len(calls) == 4
    graph = runner.pipeline
    arrays["x"][:] = 0.0
    graph.launch().synchronize()
    assert len(calls) == 8
    np.testing.assert_array_equal(arrays["x"], np.ones(N))
    runner.close()
