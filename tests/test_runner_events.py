# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``events="refine"``: a stop located inside its stop step, its time and status, and the reverse through it. Free fall to the
ground is held against the closed form, the oscillator and pendulum against central differences of the same refined run and the
oscillator also against a reference sensitivity, and every refusal by its text."""

from __future__ import annotations

import numpy as np
import pytest
from _event_models import GRAVITY, fall, fall_over_a_set, oscillator, pendulum, stepwise, tangent, two_rules, untimed

import hawk
from hawk import HawkError

N = 32
FD_H = 1e-6
FD_RTOL = 1e-7


def _within(got, want, rtol):
    ratio = np.abs(got - want) / (np.abs(want) * rtol)
    assert ratio.max() <= 1.0, f"worst error is {ratio.max():.3g}x the bound"


def _own(place, value):
    """``value`` as the run's own copy: an array in the place's memory, a number as it is."""
    return place.array(value) if isinstance(value, np.ndarray) else value


def _fall(place, y0, **options):
    n = len(y0)
    return hawk.simulate(fall, dt=0.1, g=GRAVITY, y=place.array(y0, float), v=place.zeros(n), t=place.zeros(n), max_steps=200,
                         events="refine", **options)


def test_free_fall_matches_the_closed_form(place):
    """Oracle: t* = sqrt(2 y0 / g), v* = -g t*, dt*/dy0 = 1 / (g t*), dv*/dy0 = -1 / t*; the bound is the refine's rounding
    (eight Newton rounds) plus a few units per step of the stepped path."""
    y0 = np.linspace(1.0, 20.0, N)
    res = _fall(place, y0, record=True)
    t_star = np.sqrt(2.0 * y0 / GRAVITY)
    rtol = np.finfo(float).eps * (64 + 4 * res.steps)
    _within(place.host(res.t_stop), t_star, rtol)
    assert set(place.host(res.event_status).tolist()) <= {1, 2}
    _within(place.host(res.v), -GRAVITY * t_star, rtol * 4)
    assert np.abs(place.host(res.y)).max() < 1e-12
    _within(place.host(hawk.reverse(res.record, {"t": place.array(np.ones(N))})["y"]), 1.0 / (GRAVITY * t_star), rtol * 16)
    # a record is reversed once: the second seed needs its own run
    _within(place.host(hawk.reverse(_fall(place, y0, record=True).record, {"v": place.array(np.ones(N))})["y"]), -1.0 / t_star, rtol * 16)


def test_a_refined_runner_reverses_itself_to_the_closed_form():
    """Oracle: free fall to the ground, t* = sqrt(2 y0 / g), so dt*/dy0 = 1 / (g t*); the runner is reversed directly."""
    y0 = np.linspace(1.0, 20.0, N)
    runner = hawk.until_done(fall, dt=0.1, g=GRAVITY, y=y0.copy(), v=np.zeros(N), t=np.zeros(N), max_steps=200,
                             events="refine", record=True)
    runner.run()
    t_star = np.sqrt(2.0 * y0 / GRAVITY)
    _within(runner.reverse({"t": np.ones(N)})["y"], 1.0 / (GRAVITY * t_star), np.finfo(float).eps * 2048)


def test_the_time_plane_of_a_finished_sample_holds_its_located_stop(place):
    res = _fall(place, np.linspace(1.0, 20.0, N))
    np.testing.assert_array_equal(place.host(res.t), place.host(res.t_stop))


def test_moving_surface_reproduces_the_reference_sensitivities(place):
    """Oracle: published values of the RK4 oscillator (w = 2, h = 0.1, from x = 1 at rest) stopping at x = a t, a = 0.3."""
    n = 8
    res = hawk.simulate(oscillator, dt=0.1, w=2.0, a=0.3, x=place.array(np.ones(n)), v=place.zeros(n), t=place.zeros(n), max_steps=200,
                        events="refine", record=True)
    assert set(place.host(res.event_status).tolist()) == {1}
    grads = hawk.reverse(res.record, {"t": place.array(np.ones(n))})
    assert float(place.host(grads["w"])) / n == pytest.approx(-0.295819832, abs=5e-10)
    assert float(place.host(grads["a"])) / n == pytest.approx(-0.302237878, abs=5e-10)


def _stop(place, model, **planes):
    """``(t_stop, v)`` of a refined run, read back to the host; the run writes its state in place, so each gets its own copies."""
    res = hawk.simulate(model, max_steps=400, events="refine", **{k: _own(place, v) for k, v in planes.items()})
    return place.host(res.t_stop), place.host(res.v)


def _central(place, model, name, base, **planes):
    plus = _stop(place, model, **{**planes, name: base + FD_H})
    minus = _stop(place, model, **{**planes, name: base - FD_H})
    return [(p - m) / (2 * FD_H) for p, m in zip(plus, minus)]


@pytest.mark.parametrize("model, a", [(oscillator, 0.0), (pendulum, 0.05)], ids=["oscillator", "pendulum"])
def test_reverse_matches_central_differences(model, a, place):
    n = 6
    x0 = np.linspace(0.6, 1.1, n)
    second, value = ("w", 2.0) if model is oscillator else ("c", 0.2)
    planes = dict(dt=0.05, a=a, v=np.zeros(n), t=np.zeros(n), **{second: value})
    for seed, column in (("t", 0), ("v", 1)):
        res = hawk.simulate(model, max_steps=400, events="refine", record=True,
                            **{k: _own(place, v) for k, v in {**planes, "x": x0}.items()})
        grads = hawk.reverse(res.record, {seed: place.array(np.ones(n))})
        for name, base in ((second, value), ("a", a)):
            others = {k: v for k, v in planes.items() if k != name}
            want = _central(place, model, name, base, x=x0, **others)[column]
            assert float(place.host(grads[name])) == pytest.approx(want.sum(), rel=FD_RTOL, abs=1e-9)
        shifted = [(p - m) / (2 * FD_H) for p, m in zip(_stop(place, model, x=x0 + FD_H, **planes), _stop(place, model, x=x0 - FD_H, **planes))]
        np.testing.assert_allclose(place.host(grads["x"]), shifted[column], rtol=FD_RTOL, atol=1e-9)


def test_a_stop_rule_with_no_smooth_crossing_is_refused():
    with pytest.raises(HawkError, match=r"not a smooth crossing"):
        hawk.simulate(stepwise, dt=0.1, x=np.ones(4), t=np.zeros(4), max_steps=50, events="refine")


def test_a_sample_with_no_crossing_is_refused_unless_it_keeps_its_stepped_stop(place):
    def start():
        return dict(dt=0.05, g=9.81, y=place.array([0.5, 1.0, 1e6, 1e6]), v=place.zeros(4), t=place.zeros(4), max_steps=40, events="refine")

    with pytest.raises(HawkError, match=r"samples? .*no crossing"):
        hawk.simulate(fall, **start())
    res = hawk.simulate(fall, on_no_event="zero", record=True, **start())
    assert place.host(res.event_status).tolist()[2:] == [3, 3]
    np.testing.assert_array_equal(place.host(res.t_stop)[2:], 40 * 0.05)
    grads = place.host(hawk.reverse(res.record, {"t": place.array(np.ones(4))})["y"])
    assert (grads[2:] == 0).all() and (grads[:2] != 0).all()


def test_a_grazing_crossing_is_refused():
    with pytest.raises(HawkError, match="graze"):
        hawk.simulate(tangent, dt=0.125, x=np.zeros(4), t=np.zeros(4), max_steps=50, events="refine")


def test_two_rules_crossing_in_one_step_are_refused():
    with pytest.raises(HawkError, match="two stop rules"):
        hawk.simulate(two_rules, dt=0.1, big_t=0.8, x=np.ones(4), v=np.zeros(4), t=np.zeros(4), max_steps=50, events="refine")


def test_the_options_are_checked_by_name():
    start = dict(dt=0.1, w=2.0, a=0.3, x=np.ones(4), v=np.zeros(4), t=np.zeros(4), max_steps=10)
    with pytest.raises(HawkError, match="events= is one of"):
        hawk.simulate(oscillator, events="exact", **start)
    with pytest.raises(HawkError, match="on_no_event= is one of"):
        hawk.simulate(oscillator, events="refine", on_no_event="skip", **start)
    with pytest.raises(HawkError, match="on_no_event= applies to events='refine' only"):
        hawk.simulate(oscillator, on_no_event="zero", **start)
    with pytest.raises(HawkError, match="time_step="):
        hawk.simulate(untimed, dt=0.1, y=np.ones(4), max_steps=50, events="refine")


@pytest.mark.parametrize("active", [hawk.ActiveSet(every=4), hawk.ActiveSet(every=4, reorder=0.5)], ids=["compacting", "reordering"])
def test_a_refined_run_over_an_active_set_is_refused_by_the_library_naming_the_step_it_cannot_reverse(active):
    """The refine locates a stop with the step's reverse, and the reverse of an active-set kernel does not bind the mask the
    set follows: the run is refused before it starts, whatever the cadence and the reordering."""
    n = 64
    with pytest.raises(HawkError, match='"fall_over_a_set_step_vjp": an active set needs the kernel to bind the mask the map follows'):
        hawk.until_done(fall_over_a_set, dt=0.1, g=GRAVITY, y=np.linspace(1.0, 20.0, n), v=np.zeros(n), t=np.zeros(n), max_steps=200,
                        events="refine", active=active)
