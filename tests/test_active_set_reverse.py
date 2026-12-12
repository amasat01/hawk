# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The reverse of a kernel built under ``Guard(active_set=True)``: its vjp over the listed samples, a recorded graph that holds a
launch over a set, and a recorded run that compacts or reorders its live samples. Every value names its oracle: the same kernel run
without a set over the same samples, central differences of the primal, or the plain recorded run."""

from __future__ import annotations

import numpy as np
import pytest
from _event_models import GRAVITY, fall, fall_over_a_set

import hawk
from hawk import Mutable, Scalar, Terminated
from hawk.diff import step_vjp, vjp
from hawk.ext import Guard, Kind
from hawk.trace.kernel import Kernel

N = 12
SET = Kind("listed_rows", guard=Guard(active_set=True))
#: The samples that run, in the order the map lists them: not ascending, so a reverse that visited them in sample order is seen.
LISTED = np.array([9, 2, 5, 11, 0], dtype=np.int32)
HELD = 7.0
RNG = np.random.default_rng(11)
RATE = 0.5 + RNG.random(N)
X = 0.3 + RNG.random(N)
SEED = RNG.standard_normal(N)
#: Central differences of a value that is smooth in its input are exact to about h^2 f''' / 6 plus eps f / h.
FD_H = 1e-5
FD_RTOL = 1e-8


def _cubic(rate: Scalar, x: Scalar, terminated: Terminated, y: Mutable[Scalar]):
    y = rate * x * x * x
    terminated = y > 1.0e9


def _decay(rate: Scalar, terminated: Terminated, y: Mutable[Scalar]):
    yn = y * rate
    y = yn
    terminated = yn > 1.0e9


def _set_planes(count: int = LISTED.size) -> dict:
    """The map and count planes of the listed samples: the map is as long as the samples, its tail unread."""
    amap = np.zeros(N, dtype=np.int32)
    amap[: LISTED.size] = LISTED
    return {"active_map": amap, "active_count": np.array([count], dtype=np.uint32)}


def _listed_mask(count: int = LISTED.size) -> np.ndarray:
    mask = np.zeros(N, dtype=bool)
    mask[LISTED[:count]] = True
    return mask


def _vjp_over_set(kernel, planes: dict, **held) -> dict:
    """Launch the vjp ``kernel`` once over the listed samples; ``held`` are the planes it writes, bound with their held values."""
    plan = hawk.deploy(kernel)
    bound = {**planes, **{name: np.full(N, value) for name, value in held.items()}}
    plan.bind(**bound, **_set_planes()).launch()
    return bound


def test_the_vjp_of_a_kernel_over_an_active_set_equals_the_same_vjp_without_a_set_on_the_listed_samples():
    """Oracle: the vjp of the same body with no set, run over the listed samples gathered in the map's order, scattered back."""
    primal = hawk.kernel(_cubic, kind=SET)
    planes = {"rate": RATE.copy(), "x": X.copy(), "bar_y": SEED.copy(), "terminated": np.zeros(N, dtype=bool)}
    got = _vjp_over_set(Kernel("cubic_vjp", vjp(primal)), planes, bar_x=HELD, bar_rate=HELD)
    plain = Kernel("cubic_plain_vjp", vjp(hawk.kernel(_cubic)))
    dense = {"rate": RATE[LISTED], "x": X[LISTED], "bar_y": SEED[LISTED], "terminated": np.zeros(LISTED.size, dtype=bool),
             "bar_x": np.zeros(LISTED.size), "bar_rate": np.zeros(LISTED.size)}
    hawk.deploy(plain).bind(**dense).launch()
    for name in ("bar_x", "bar_rate"):
        want = np.full(N, HELD)
        want[LISTED] = dense[name]
        np.testing.assert_allclose(got[name], want, rtol=1e-14, err_msg=name)


def test_the_vjp_of_a_kernel_over_an_active_set_equals_central_differences_of_the_deployed_primal():
    primal = hawk.deploy(hawk.kernel(_cubic, kind=SET))

    def forward(rate, x):
        y = np.full(N, HELD)
        primal.bind(rate=rate, x=x, y=y, terminated=np.zeros(N, dtype=bool), **_set_planes()).launch()
        return y

    got = _vjp_over_set(Kernel("cubic_vjp", vjp(hawk.kernel(_cubic, kind=SET))),
                        {"rate": RATE.copy(), "x": X.copy(), "bar_y": SEED.copy(), "terminated": np.zeros(N, dtype=bool)},
                        bar_x=0.0, bar_rate=0.0)
    for index in range(N):
        for name, values in (("bar_x", X), ("bar_rate", RATE)):
            up, down = (RATE.copy(), X.copy()), (RATE.copy(), X.copy())
            side = 1 if name == "bar_x" else 0
            up[side][index] += FD_H
            down[side][index] -= FD_H
            want = float(((forward(*up) - forward(*down)) / (2.0 * FD_H) * SEED).sum())
            np.testing.assert_allclose(got[name][index], want, rtol=FD_RTOL, atol=1e-9, err_msg=f"{name}[{index}]")
    assert (got["bar_x"][~_listed_mask()] == 0.0).all()


def test_the_step_vjp_of_a_kernel_over_an_active_set_runs_the_listed_samples():
    """The step vjp binds no mask, which an active-set kernel's own kind refuses; its set is the primal's, listed by the caller."""
    primal = hawk.kernel(_decay, kind=SET)
    adjoint = Kernel("decay_step_vjp", step_vjp(primal))
    got = _vjp_over_set(adjoint, {"y": np.ones(N), "rate": RATE.copy(), "bar_y_next": SEED.copy()}, bar_y=HELD, bar_rate=HELD)
    mask = _listed_mask()
    np.testing.assert_allclose(got["bar_y"][mask], (RATE * SEED)[mask], rtol=1e-14)
    np.testing.assert_allclose(got["bar_rate"][mask], SEED[mask], rtol=1e-14)
    assert (got["bar_y"][~mask] == HELD).all() and (got["bar_rate"][~mask] == HELD).all()


@pytest.mark.parametrize("count", [LISTED.size, 2, 0])
def test_a_recorded_graph_with_a_launch_over_an_active_set_between_two_plain_ones_reverses_to_central_differences(count):
    """Oracle: central differences of the graph's output ``J = <seed, z>``; an unlisted sample's ``y`` keeps ``a**2`` and a
    listed one's is ``cubic``, so the gradient of ``a`` is that of the first launch at the unlisted samples only."""
    @hawk.kernel
    def square(a: Scalar, y: Mutable[Scalar]):
        y = a * a

    @hawk.kernel
    def square_again(y: Scalar, z: Mutable[Scalar]):
        z = y * y

    listed = hawk.kernel(_cubic, kind=SET)

    @hawk.Graph.builder
    def program(a, rate, x, y, z, terminated, active_map, active_count) -> hawk.Graph:
        graph = hawk.Graph(record=True)
        square(a, y=y)
        listed(rate, x, terminated, y=y, active_map=active_map, active_count=active_count)
        square_again(y, z=z)
        return graph

    a = 0.5 + RNG.random(N)
    arrays = {"a": a, "rate": RATE.copy(), "x": X.copy(), "y": np.zeros(N), "z": np.zeros(N), "terminated": np.zeros(N, dtype=bool),
              **_set_planes(count)}
    graph = program(*arrays.values())
    graph()
    grads = hawk.reverse(graph.record, {"z": SEED.copy()})

    def forward(name, index, delta):
        held = arrays[name][index]
        arrays[name][index] = held + delta
        graph()
        value = float((SEED * arrays["z"]).sum())
        arrays[name][index] = held
        return value

    for name in ("a", "rate", "x"):
        for index in range(N):
            want = (forward(name, index, FD_H) - forward(name, index, -FD_H)) / (2.0 * FD_H)
            np.testing.assert_allclose(float(grads[name][index]), want, rtol=1e-7, atol=1e-8, err_msg=f"{name}[{index}]")
    unlisted = ~_listed_mask(count)
    assert (np.asarray(grads["x"])[unlisted] == 0.0).all()


def test_a_recorded_run_over_an_active_set_that_compacts_equals_the_plain_recorded_run():
    """Oracle: the same recurrence recorded with no set; the forward states and every gradient agree to the rounding of the
    recurrence, which is the same arithmetic in the same order per sample."""
    n = 64
    rate = np.linspace(0.2, 1.0, n)

    def step(rate: Scalar, terminated: Terminated, x: Mutable[Scalar]):
        xn = x + rate
        x = xn
        terminated = xn >= 3.0

    plain = hawk.kernel(step, steps=1)
    listed = hawk.kernel(step, steps=1, kind=SET)
    runs = {}
    for name, kernel, active in (("plain", plain, None), ("none", listed, None), ("every_4", listed, hawk.ActiveSet(every=4))):
        result = hawk.simulate(kernel, max_steps=30, record=True, active=active, rate=rate, x=np.zeros(n))
        runs[name] = (np.array(result.x), hawk.reverse(result.record, {"x": np.ones(n)}))
        assert result.report.compactions == (3 if name == "every_4" else 0)
    for name in ("none", "every_4"):
        np.testing.assert_allclose(runs[name][0], runs["plain"][0], rtol=4 * np.finfo(float).eps)
        for plane in ("rate", "x"):
            np.testing.assert_allclose(runs[name][1][plane], runs["plain"][1][plane], rtol=4 * np.finfo(float).eps, atol=0.0)


@pytest.mark.parametrize("active", [hawk.ActiveSet(every=4), hawk.ActiveSet(every=4, reorder=0.5)], ids=["compacting", "reordering"])
def test_a_refined_run_over_an_active_set_equals_the_refined_run_over_every_sample(active):
    """Oracle: the same fall refined with no set (fall and fall_over_a_set state one recurrence). The samples start in a shuffled
    order, so that the reordering run moves them (checked on the run's own report); 4100 is above the reorder threshold."""
    n = 4100
    y0 = np.random.default_rng(3).permutation(np.linspace(1.0, 20.0, n))
    options = dict(dt=0.1, g=GRAVITY, v=np.zeros(n), t=np.zeros(n), max_steps=200, events="refine", record=True)
    want = hawk.until_done(fall, y=y0.copy(), **{k: v.copy() if hasattr(v, "copy") else v for k, v in options.items()})
    want.run()
    got = hawk.until_done(fall_over_a_set, y=y0.copy(), active=active, **{k: v.copy() if hasattr(v, "copy") else v for k, v in options.items()})
    report = got.run()
    assert report.compactions > 0
    assert (report.reorders > 0) == (active.reorder is not None)
    rtol = np.finfo(float).eps * (64 + 4 * report.steps)
    np.testing.assert_allclose(got.planes["t"], want.planes["t"], rtol=rtol)
    np.testing.assert_allclose(got.planes["v"], want.planes["v"], rtol=rtol)
    seeds = {"t": np.ones(n)}
    np.testing.assert_allclose(got.reverse(seeds)["y"], want.reverse(seeds)["y"], rtol=rtol * 16)
