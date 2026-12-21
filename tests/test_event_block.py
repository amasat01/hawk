# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``hawk.diff.event_jvp`` / ``event_vjp``: the sensitivity block of one located event. A terminal event, a reset and a
switch of the rate are each held against their closed form, the reset and a condition parameter also against a central
difference of an independent numpy integration, the two directions against each other (transpose identity), the rate
planes against the rate kernels, a grazing sample against its flag, a vector state, and every refusal by its text."""

from __future__ import annotations

import numpy as np
import pytest

import hawk
from hawk import HawkError, Mutable, Param, Scalar, Terminated, Vector
from hawk import math as m
from hawk.diff import event_jvp, event_vjp

EPS = np.finfo(float).eps
GRAVITY = 9.81
#: Each block output is a sum of a few products of at most a dozen roundings; the closed forms below are evaluated
#: in the same order of magnitude, so a bound of 64 eps times the sum of the magnitudes of the terms holds with room.
ULPS = 64


def _close(got, want, scale):
    """``|got - want| <= ULPS * eps * scale`` elementwise, ``scale`` the sum of the magnitudes of the terms."""
    err = np.abs(np.asarray(got) - np.asarray(want))
    assert (err <= ULPS * EPS * np.asarray(scale)).all(), f"worst error {err.max():.3g}"


def _launch(place, block, **planes):
    """Run ``block`` on the planes it declares (a block reads only what its formulas need), where ``place`` keeps its arrays.
    The caller's NumPy arrays are the planes on the host; on the card they are copied over, and each comes back into the
    caller's array, so a row reads its results the same way in both places."""
    declared = {name for _, name in block.arg_spec}
    given = {k: v for k, v in planes.items() if k in declared}
    if place.library is np:
        hawk.deploy(block).run(**given)
        return
    place.library.cuda.Device().synchronize()
    moved = {k: place.array(v) if isinstance(v, np.ndarray) else v for k, v in given.items()}
    place.library.cuda.Device().synchronize()
    hawk.deploy(block).run(**moved)
    hawk.synchronize()
    for k, v in given.items():
        if isinstance(v, np.ndarray):
            v[...] = place.host(moved[k])


# ---------------------------------------------------------------------------------------------------------------
# kernels: the event conditions, the resets and the rates the cases are made of


@hawk.kernel
def line_reaches(x: Scalar, a: Param, terminated: Terminated):
    terminated = x >= a


@hawk.kernel
def moving_surface(x: Scalar, t: Scalar, s0: Param, w: Param, terminated: Terminated):
    terminated = x >= s0 + w * t


@hawk.kernel
def floor_reached(h: Scalar, terminated: Terminated):
    terminated = h <= 0.0


@hawk.kernel
def surface_reached(h: Scalar, p: Scalar, terminated: Terminated):
    terminated = h <= p


@hawk.kernel
def restitution(v: Mutable[Scalar], e: Param):
    v = -e * v


@hawk.kernel
def two_ways(h: Scalar, terminated: Terminated):
    terminated = m.logical_or(h <= 0.0, h >= 5.0)


@hawk.kernel
def slope_rate(slope_before: Scalar, dx: Mutable[Scalar]):
    dx = slope_before


@hawk.kernel
def slope_rate_after(slope_after: Scalar, dx: Mutable[Scalar]):
    dx = slope_after


def _directions(n, seed):
    return np.random.default_rng(seed).uniform(-1.0, 1.0, n)


# ---------------------------------------------------------------------------------------------------------------
# the stop: a linear flow reaching a threshold


def test_a_terminal_event_gives_the_event_time_and_the_state_at_the_event(place):
    """Oracle: x(t) = x0 + v t reaches x = a at t* = (a - x0) / v, so
    dt* = (da - dx0) / v - (a - x0) dv / v^2; the state at the event is a, so its total derivative is da."""
    x0, v, a = np.array([0.0, -1.0, 1.0]), np.array([2.0, 0.5, 4.0]), 3.0
    block = event_jvp(line_reaches, state={"x": "dx"}, rate_switches=True)
    t_star = (a - x0) / v
    for dx0, dv, da in [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.3, -0.7, 0.9)]:
        dot_x = dx0 + t_star * dv  # the incoming tangent at the fixed time t*
        out, flag = np.zeros(3), np.zeros(3, dtype=bool)
        _launch(
            place, block, dx_before=v, dx_after=np.zeros(3), dot_x=dot_x, dot_a=da, dot_t_event=out, event_grazing=flag
        )
        want = (da - dx0) / v - (a - x0) * dv / v**2
        _close(out, want, np.abs(da / v) + np.abs(dx0 / v) + np.abs((a - x0) * dv / v**2))
        assert not flag.any()
        _close(dot_x, da, np.abs(dx0) + np.abs(t_star * dv) + np.abs(v * want))


def test_a_moving_threshold_reads_the_time_plane_and_advances_its_tangent(place):
    """Oracle: x = x0 + v t meets s0 + w t at t* = (s0 - x0) / (v - w), whose partials are the closed forms below;
    the tangent of the time plane after the event is its tangent before plus the event time's."""
    x0, v, s0, w = np.array([0.0, -1.0, 1.0]), np.array([2.0, 0.5, 4.0]), 3.0, 0.25
    t_star = (s0 - x0) / (v - w)
    block = event_jvp(moving_surface, state={"x": "dx"}, time="t", rate_switches=True)
    for dx0, dv, ds0, dw in [(1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0)]:
        dot_x, dot_t = dx0 + t_star * dv, np.zeros(3)
        out = np.zeros(3)
        _launch(
            place, block,
            x=x0 + v * t_star,
            t=t_star,
            s0=s0,
            w=w,
            dx_before=v,
            dx_after=np.zeros(3),
            dot_x=dot_x,
            dot_t=dot_t,
            dot_s0=ds0,
            dot_w=dw,
            dot_t_event=out,
        )
        # dt* = (ds0 - dx0 + t* (dw - dv)) / (v - w) holds for the four unit directions
        want = (ds0 - dx0 + t_star * (dw - dv)) / (v - w)
        _close(out, want, np.abs(want) + np.abs(ds0 / (v - w)) + np.abs(dx0 / (v - w)) + 1.0)
        np.testing.assert_array_equal(dot_t, out)


# ---------------------------------------------------------------------------------------------------------------
# the reset: a bouncing ball, against the analytic jump and an independent integration


def _hit_time(h0, v0, p):
    """First time ``h0 + v0 t - G t^2 / 2`` is at ``p`` (above it at the start): the positive root."""
    return (v0 + np.sqrt(v0**2 + 2.0 * GRAVITY * (h0 - p))) / GRAVITY


def _ball_at(T, h0, v0, e, p):
    """Oracle: the state ``(h, v)`` at ``T`` after one bounce off ``h = p``, from the closed form of the ballistic
    arc (the time of the bounce is a root of a quadratic: no ODE solver)."""
    t = _hit_time(h0, v0, p)
    after = -e * (v0 - GRAVITY * t)
    dt = T - t
    return p + after * dt - 0.5 * GRAVITY * dt**2, after - GRAVITY * dt


def _ball_planes(h0, v0, e, p, direction):
    """The block's planes at the bounce for the incoming tangents of the arc along ``direction`` = (dh0, dv0, de, dp)."""
    dh0, dv0, de, dp = direction
    t = _hit_time(h0, v0, p)
    v = v0 - GRAVITY * t
    n = len(h0)
    return t, dict(
        v=v,
        p=p,
        e=e,
        dh_before=v,
        dv_before=np.full(n, -GRAVITY),
        dh_after=-e * v,
        dv_after=np.full(n, -GRAVITY),
        dot_h=dh0 + t * dv0,  # tangent of the incoming arc at the fixed time t*
        dot_v=dv0.copy(),
        dot_p=dp,
        dot_e=de,
    )


def _bounce_block(condition=floor_reached):
    return event_jvp(condition, state={"h": "dh", "v": "dv"}, reset=restitution, rate_switches=True)


H0, V0 = np.array([2.0, 1.5, 3.0]), np.array([-1.0, 2.0, 0.5])
LATER = 1.2  # after the three bounces (they are at 0.55, 0.79 and 0.84)


def test_a_bounce_applies_the_analytic_jump_to_the_state_tangent(place):
    """Oracle: g = h, R = diag(1, -e) (v+ = -e v-), f- = (v-, -G), f+ = (-e v-, -G). With gdot = v-,
    dt = -dh- / v-, R_x f- + R_t - f+ = ((1+e) v-, (1+e) G), so
    dh+ = dh- + (1+e) v- dt = -e dh-,  dv+ = -e dv- - v- de + (1+e) G dt = -e dv- - v- de - (1+e) G dh- / v-."""
    e = 0.7
    direction = (_directions(3, 1), _directions(3, 2), 0.4, np.zeros(3))
    t, planes = _ball_planes(H0, V0, e, np.zeros(3), direction)
    dot_h, dot_v = planes["dot_h"].copy(), planes["dot_v"].copy()
    dot_t, flag = np.zeros(3), np.zeros(3, dtype=bool)
    _launch(place, _bounce_block(), **planes, dot_t_event=dot_t, event_grazing=flag)
    v = planes["v"]
    _close(dot_t, -dot_h / v, np.abs(dot_h / v))
    _close(planes["dot_h"], -e * dot_h, np.abs(e * dot_h) + np.abs(dot_h))
    want_v = -e * dot_v - v * 0.4 - (1 + e) * GRAVITY * dot_h / v
    _close(planes["dot_v"], want_v, np.abs(e * dot_v) + np.abs(v * 0.4) + np.abs((1 + e) * GRAVITY * dot_h / v))
    assert not flag.any()


def _after_the_bounce(place, block, h0, v0, e, p, direction):
    """The block's tangent of the state at ``LATER``, the host's part being the trivial linear flow after the event
    (``dh/dt = v``, ``dv/dt = -G``, whose rate does not depend on the state)."""
    t, planes = _ball_planes(h0, v0, e, p, direction)
    launched = {k: np.copy(v) if isinstance(v, np.ndarray) else v for k, v in planes.items()}
    _launch(place, block, **launched, dot_t_event=np.zeros(len(h0)), event_grazing=np.zeros(len(h0), dtype=bool))
    dt = LATER - t
    return launched["dot_h"] + dt * launched["dot_v"], launched["dot_v"]


def _central_difference(h0, v0, e, p, direction, step=1e-5):
    """Oracle: ``dF/d(direction)`` of the closed-form state at ``LATER`` by a central difference."""
    dh0, dv0, de, dp = direction
    plus = _ball_at(LATER, h0 + step * dh0, v0 + step * dv0, e + step * de, p + step * dp)
    minus = _ball_at(LATER, h0 - step * dh0, v0 - step * dv0, e - step * de, p - step * dp)
    return [(a - b) / (2.0 * step) for a, b in zip(plus, minus)]


#: The central difference's error is (step^2 / 6) |F'''| + 2 eps |F| / step. With step = 1e-5, |F| < 10 and
#: |F'''| < 10 for these arcs (halving the step moves the difference by under 1e-10) that is under 1e-9; 1e-8 leaves
#: a factor of ten.
FD_BOUND = 1e-8


@pytest.mark.parametrize("seed", [3, 4])
def test_a_bounce_matches_a_central_difference_of_the_closed_form_arc(seed, place):
    e = 0.7
    direction = (_directions(3, seed), _directions(3, seed + 10), 0.4, np.zeros(3))
    got = _after_the_bounce(place, _bounce_block(), H0, V0, e, np.zeros(3), direction)
    want = _central_difference(H0, V0, e, 0.0, direction)
    for g, w in zip(got, want):
        assert np.abs(g - w).max() <= FD_BOUND


def test_a_parameter_inside_the_condition_and_the_reset_matches_a_central_difference(place):
    """The surface height ``p`` enters the condition (g_p = -1) and ``e`` the reset (R_p = (0, -v-))."""
    e, p = 0.6, np.array([0.1, -0.2, 0.3])
    block = _bounce_block(surface_reached)
    for direction in [(np.zeros(3), np.zeros(3), 0.0, np.ones(3)), (np.zeros(3), np.zeros(3), 1.0, np.zeros(3)),
                      (_directions(3, 5), _directions(3, 6), 0.3, _directions(3, 7))]:
        got = _after_the_bounce(place, block, H0, V0, e, p, direction)
        want = _central_difference(H0, V0, e, p, direction)
        for g, w in zip(got, want):
            assert np.abs(g - w).max() <= FD_BOUND


# ---------------------------------------------------------------------------------------------------------------
# the switch: the rate changes at a threshold


A, B, C0 = np.array([2.0, 1.5, 0.5]), np.array([-1.0, 3.0, 0.2]), 3.0
X0, LATE = np.array([0.0, 1.0, -1.0]), 10.0  # the three events are at 1.5, 1.33 and 8


def _switch_block(**options):
    return event_jvp(line_reaches, state={"x": "dx"}, **{"rate_switches": True, **options})


def _switch_planes(direction):
    dx0, da, db, dc = direction
    t = (C0 - X0) / A
    return t, dict(dx_before=A, dx_after=B, a=C0, dot_x=dx0 + t * da, dot_a=dc)


def test_a_switch_of_the_rate_gives_the_derivative_of_the_piecewise_linear_solution(place):
    """Oracle: x(T) = c + b (T - t*) with t* = (c - x0) / a, so
    dx(T) = dc + db (T - t*) - b dt*,  dt* = (dc - dx0) / a - (c - x0) da / a^2.
    The block gives the tangent at the event; the host's trivial flow adds db (T - t*)."""
    direction = (_directions(3, 8), _directions(3, 9), _directions(3, 10), 0.35)
    t, planes = _switch_planes(direction)
    _launch(place, _switch_block(), **planes, dot_t_event=np.zeros(3), event_grazing=np.zeros(3, dtype=bool))
    got = planes["dot_x"] + (LATE - t) * direction[2]
    dx0, da, db, dc = direction
    dt = (dc - dx0) / A - (C0 - X0) * da / A**2
    want = dc + db * (LATE - t) - B * dt
    _close(got, want, np.abs(dc) + np.abs(db * (LATE - t)) + np.abs(B * dt) + np.abs(dx0) + np.abs(t * da))


def test_the_rate_kernels_give_what_the_rate_planes_give(place):
    """The kernels are evaluated inside the block with the expressions the planes stand for, so the two forms run the
    same operations: equal to within 4 eps."""
    direction = (_directions(3, 11), _directions(3, 12), _directions(3, 13), 0.35)
    t, planes = _switch_planes(direction)
    by_planes = {k: np.copy(v) if isinstance(v, np.ndarray) else v for k, v in planes.items()}
    by_kernels = {k: np.copy(v) if isinstance(v, np.ndarray) else v for k, v in planes.items()}
    _launch(place, _switch_block(), **by_planes, dot_t_event=np.zeros(3), event_grazing=np.zeros(3, dtype=bool))
    kernels = _switch_block(rate_before=slope_rate, rate_after=slope_rate_after)
    _launch(place, kernels, **by_kernels, slope_before=A, slope_after=B, dot_t_event=np.zeros(3), event_grazing=np.zeros(3, dtype=bool))
    np.testing.assert_allclose(by_kernels["dot_x"], by_planes["dot_x"], rtol=4 * EPS, atol=4 * EPS)


# ---------------------------------------------------------------------------------------------------------------
# the transpose: forward and reverse blocks are adjoint


def _copies(planes):
    return {k: np.copy(v) if isinstance(v, np.ndarray) else v for k, v in planes.items()}


def _transpose_gap(place, forward, reverse, planes, tracked, uniforms, seed):
    """``w . J u`` of the forward block against ``(J^T w) . u`` of the reverse block over the samples, for random
    cotangents ``w`` of the planes in ``tracked`` and of the event time; the uniform inputs in ``uniforms`` get their
    per-sample gradients summed. Returns the gap and the sum of the magnitudes of the terms."""
    rng = np.random.default_rng(seed)
    n = len(planes[f"dot_{tracked[0]}"])
    cotangent = {k: rng.uniform(-1, 1, n) for k in tracked}
    cot_t = rng.uniform(-1, 1, n)
    fwd, t_event = _copies(planes), np.zeros(n)
    _launch(place, forward, **fwd, dot_t_event=t_event, event_grazing=np.zeros(n, dtype=bool))
    lhs = (cot_t * t_event).sum() + sum((cotangent[k] * fwd[f"dot_{k}"]).sum() for k in tracked)
    seeds = {f"bar_{k}": np.copy(v) for k, v in cotangent.items()}
    gradients = {f"bar_{w}": np.zeros(n) for w in uniforms}
    _launch(place, reverse, **planes, **seeds, **gradients, bar_t_event=cot_t, event_grazing=np.zeros(n, dtype=bool))
    terms = [seeds[f"bar_{k}"] * planes[f"dot_{k}"] for k in tracked]
    terms += [gradients[f"bar_{w}"] * planes[f"dot_{w}"] for w in uniforms]
    rhs = sum(t.sum() for t in terms)
    return abs(lhs - rhs), abs(lhs) + sum(np.abs(t).sum() for t in terms)


def test_forward_and_reverse_of_a_bounce_are_transposes(place):
    direction = (_directions(3, 14), _directions(3, 15), 0.4, np.zeros(3))
    _, planes = _ball_planes(H0, V0, 0.7, np.zeros(3), direction)
    both = dict(state={"h": "dh", "v": "dv"}, reset=restitution, rate_switches=True)
    gap, scale = _transpose_gap(
        place, event_jvp(floor_reached, **both), event_vjp(floor_reached, **both), planes, ("h", "v"), ("e",), 20
    )
    assert gap <= ULPS * EPS * scale


def test_forward_and_reverse_of_a_switch_are_transposes(place):
    _, planes = _switch_planes((_directions(3, 16), _directions(3, 17), _directions(3, 18), 0.35))
    both = dict(state={"x": "dx"}, rate_switches=True)
    gap, scale = _transpose_gap(
        place, event_jvp(line_reaches, **both), event_vjp(line_reaches, **both), planes, ("x",), ("a",), 21
    )
    assert gap <= ULPS * EPS * scale


def test_forward_and_reverse_with_a_time_plane_are_transposes(place):
    x0, v = np.array([0.0, -1.0, 1.0]), np.array([2.0, 0.5, 4.0])
    planes = dict(
        x=x0, t=np.array([0.3, 0.4, 0.5]), s0=3.0, w=0.25, dx_before=v, dx_after=np.zeros(3),
        dot_x=_directions(3, 22), dot_t=_directions(3, 23), dot_s0=0.4, dot_w=-0.3,
    )
    both = dict(state={"x": "dx"}, time="t", rate_switches=True)
    gap, scale = _transpose_gap(
        place, event_jvp(moving_surface, **both), event_vjp(moving_surface, **both), planes, ("x", "t"), ("s0", "w"), 24
    )
    assert gap <= ULPS * EPS * scale


# ---------------------------------------------------------------------------------------------------------------
# grazing


def test_a_sample_whose_condition_does_not_move_is_flagged_and_gets_no_correction(place):
    """gdot = v- is exactly zero for the second sample: flagged, event time and corrections zero (the tangent of the
    reset's own dependence stays); the transversal samples of the same launch are those of a launch without it."""
    v = np.array([-1.0, 0.0, -2.0])
    n = 3

    dot_h, dot_v = np.array([0.5, 0.5, -0.25]), np.array([0.1, 0.2, 0.3])

    def run(v, keep):
        got = dict(v=v, e=0.7, dh_before=v, dv_before=np.full(len(v), -GRAVITY), dh_after=-0.7 * v,
                   dv_after=np.full(len(v), -GRAVITY), dot_h=dot_h[keep], dot_v=dot_v[keep], dot_e=0.0)
        t_event, flag = np.zeros(len(v)), np.zeros(len(v), dtype=bool)
        _launch(place, _bounce_block(), **got, dot_t_event=t_event, event_grazing=flag)
        return got, t_event, flag

    got, t_event, flag = run(v, [0, 1, 2])
    assert flag.tolist() == [False, True, False]
    assert t_event[1] == 0.0
    assert got["dot_h"][1] == 0.5 and got["dot_v"][1] == -0.7 * 0.2
    apart, t_apart, _ = run(v[[0, 2]], [0, 2])
    np.testing.assert_array_equal(got["dot_h"][[0, 2]], apart["dot_h"])
    np.testing.assert_array_equal(got["dot_v"][[0, 2]], apart["dot_v"])
    np.testing.assert_array_equal(t_event[[0, 2]], t_apart)


# ---------------------------------------------------------------------------------------------------------------
# a vector state


@hawk.kernel
def wall_reached(r: Vector[3], n: Vector[3], c: Param, terminated: Terminated):
    terminated = m.sum(n * r) <= c


@hawk.kernel
def reflect(u: Mutable[Vector[3]], n: Vector[3], e: Param):
    u = u - (1.0 + e) * m.sum(n * u) * n


def one(vector):
    """A one-sample plane holding ``vector``."""
    return np.array([vector])


def _flight(T, r0, u0, n, e, c):
    """Oracle: position and velocity at ``T`` of a body in the uniform field, reflected once by the plane
    ``n . r = c``, in numpy (the crossing time is the later root of a quadratic)."""
    g = np.array([0.0, 0.0, -GRAVITY])
    a, b, d = 0.5 * n @ g, n @ u0, n @ r0 - c
    t = (-b - np.sqrt(b * b - 4 * a * d)) / (2 * a)  # a < 0, d > 0: the positive root
    r_hit, u_hit = r0 + u0 * t + 0.5 * g * t * t, u0 + g * t
    u_after = u_hit - (1.0 + e) * (n @ u_hit) * n
    dt = T - t
    return t, r_hit + u_after * dt + 0.5 * g * dt * dt, u_after + g * dt


def test_a_vector_state_is_differentiated_over_its_components_and_planes(place):
    """Oracle: central difference of ``_flight`` along random directions of r0, u0, e and c (the plane's normal
    ``n`` is held, with a zero direction). Error bound as for the ball: (step^2 / 6) |F'''| + eps |F| / step."""
    rng = np.random.default_rng(30)
    r0, u0 = np.array([0.3, -0.2, 2.0]), np.array([1.0, 0.5, 1.0])
    n, e, c, T = np.array([0.0, 0.6, 0.8]), 0.5, 0.4, 1.4
    d_r0, d_u0, d_e, d_c = rng.uniform(-1, 1, 3), rng.uniform(-1, 1, 3), 0.3, -0.2
    t = _flight(0.0, r0, u0, n, e, c)[0]
    g = np.array([0.0, 0.0, -GRAVITY])
    r_before = r0 + u0 * t + 0.5 * g * t * t
    u_before = u0 + g * t
    block = event_jvp(wall_reached, state={"r": "dr", "u": "du"}, reset=reflect, rate_switches=True)
    after = n @ u_before
    planes = dict(
        n=one(n), r=one(r_before), u=one(u_before), e=e, c=c,
        dr_before=one(u_before), du_before=one(g), dr_after=one(u_before - (1 + e) * after * n), du_after=one(g),
        dot_r=one(d_r0 + t * d_u0), dot_u=one(d_u0.copy()), dot_e=d_e, dot_c=d_c, dot_n=one(np.zeros(3)),
    )
    t_event, flag = np.zeros(1), np.zeros(1, dtype=bool)
    _launch(place, block, **planes, dot_t_event=t_event, event_grazing=flag)
    dt = T - t
    got_r = planes["dot_r"][0] + dt * planes["dot_u"][0]
    step = 1e-5

    def flight(sign):
        return _flight(T, r0 + sign * step * d_r0, u0 + sign * step * d_u0, n, e + sign * step * d_e,
                       c + sign * step * d_c)

    want_r = (flight(1)[1] - flight(-1)[1]) / (2 * step)
    want_u = (flight(1)[2] - flight(-1)[2]) / (2 * step)
    assert not flag.any()
    assert np.abs(got_r - want_r).max() <= FD_BOUND
    assert np.abs(planes["dot_u"][0] - want_u).max() <= FD_BOUND


# ---------------------------------------------------------------------------------------------------------------
# refusals


def test_a_condition_with_two_guards_is_refused_by_name():
    with pytest.raises(HawkError, match=r"two_ways_event_jvp.*one block per event"):
        event_jvp(two_ways, state={"h": "dh"})


def test_a_rate_kernel_must_commit_exactly_the_rate_planes_state_names():
    with pytest.raises(HawkError, match=r"slope_rate.*exactly the rate planes"):
        event_jvp(floor_reached, state={"h": "dh", "v": "dv"}, reset=restitution, rate_before=slope_rate)


def test_a_state_plane_no_body_declares_is_refused_by_name():
    with pytest.raises(HawkError, match=r"state plane 'ghost' is declared by no body"):
        event_jvp(floor_reached, state={"h": "dh", "ghost": "dg"})


def test_a_wrt_name_nobody_reads_is_refused_by_name():
    with pytest.raises(HawkError, match=r"wrt names \['nowhere'\] are read by neither"):
        event_vjp(floor_reached, state={"h": "dh"}, wrt=("nowhere",))


def test_a_reset_committing_a_plane_state_does_not_name_is_refused_by_name():
    with pytest.raises(HawkError, match=r"the reset commits \['v'\]"):
        event_jvp(floor_reached, state={"h": "dh"}, reset=restitution)
