# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A refined, recorded runner added to a graph reverses as it does alone: a ball falls to the ground (a refined stop), a reset
kernel bounces it (``v -> -e v``) and a second runner takes it to the apex (a refined stop at ``v = 0``). The apex after one bounce
is exactly ``h = e^2 y0``, so ``dh/dy0 = e^2`` and ``dh/de = 2 e y0``: the closed form, central differences of the whole run, and
the two runners reversed alone and chained by hand are the references."""

from __future__ import annotations

import numpy as np
import pytest
from _event_models import GRAVITY, bounce, fall, rise

import hawk

N = 16
UNIT = np.finfo(float).eps
DT = 0.05
Y0 = np.linspace(1.0, 5.0, N)
E = np.linspace(0.5, 0.9, N)


def _runners(y0, down_v, up_v):
    """The fall and the rise over one ``y`` and one ``t``, each with its own velocity plane, both refined and recorded."""
    y, t = y0.copy(), np.zeros(N)
    common = {"dt": DT, "g": GRAVITY, "y": y, "t": t, "max_steps": 4000, "events": "refine", "record": True}
    return y, hawk.until_done(fall, v=down_v, **common), hawk.until_done(rise, v=up_v, **common)


def _graph(y0, e):
    """``(graph, y, e)``: fall, bounce, rise, recorded as one graph."""
    down, up, e = np.zeros(N), np.zeros(N), e.copy()
    y, falling, rising = _runners(y0, down, up)
    g = hawk.Graph(record=True)
    g.add(falling)
    g.add(hawk.deploy(bounce, reverse=True).bind(e=e, v_in=down, v=up))
    g.add(rising)
    g.build()
    return g, y, e


def _apex(y0, e):
    g, y, _e = _graph(y0, e)
    g()
    g.synchronize()
    return y.copy()


def test_the_apex_after_a_bounce_and_its_sensitivities_match_the_closed_form():
    """Oracle: the dynamics are exact, so ``h = e^2 y0``; the bound is the refine's rounding over both stops."""
    g, y, _e = _graph(Y0, E)
    g()
    g.synchronize()
    np.testing.assert_allclose(y, E**2 * Y0, rtol=4e3 * UNIT)
    grads = hawk.reverse(g.record, {"y": np.ones(N)})
    np.testing.assert_allclose(grads["e"], 2 * E * Y0, rtol=1e5 * UNIT)
    np.testing.assert_allclose(grads["y"], E**2, rtol=1e5 * UNIT)


def test_the_gradient_through_the_graph_equals_central_differences_of_the_whole_run():
    """Oracle: central differences of the apex of the same graph; the step 1e-6 of a smooth map gives the 1e-6 agreement the
    runner's own tests pin."""
    g, _y, _e = _graph(Y0, E)
    g()
    g.synchronize()
    grads = hawk.reverse(g.record, {"y": np.ones(N)})
    h = 1e-6
    d_y0 = (_apex(Y0 + h, E) - _apex(Y0 - h, E)) / (2 * h)
    d_e = (_apex(Y0, E + h) - _apex(Y0, E - h)) / (2 * h)
    np.testing.assert_allclose(grads["y"], d_y0, rtol=1e-6)
    np.testing.assert_allclose(grads["e"], d_e, rtol=1e-6)


def test_the_graph_gradient_equals_the_two_runners_reversed_alone_and_chained_by_hand():
    """The reference is ``Runner.reverse`` on each runner and the reset's own adjoint (``bar v_in = -e bar v``,
    ``bar e = -v_in bar v``); one code path reverses a refined run, so the two agree to the rounding of the sums."""
    g, _y, _e = _graph(Y0, E)
    g()
    g.synchronize()
    in_graph = hawk.reverse(g.record, {"y": np.ones(N)})

    down, up = np.zeros(N), np.zeros(N)
    _y, falling, rising = _runners(Y0, down, up)
    falling.run()
    v_in = down.copy()
    up[:] = -E * v_in
    rising.run()
    after_rise = rising.reverse({"y": np.ones(N)})
    bar_v = after_rise["v"]
    by_hand = falling.reverse({"y": after_rise["y"], "v": -E * bar_v})
    np.testing.assert_allclose(in_graph["y"], by_hand["y"], rtol=1e3 * UNIT)
    np.testing.assert_allclose(in_graph["e"], -v_in * bar_v, rtol=1e3 * UNIT)


def test_a_runner_without_events_in_a_graph_keeps_its_gradient():
    """Oracle: the apex of a plain fall to a fixed number of steps is ``y0 + v0 n dt - g (n dt)^2 / 2``, so the gradient with
    respect to the start height is one."""
    y, v, t = Y0.copy(), np.zeros(N), np.zeros(N)
    runner = hawk.until_done(fall, dt=DT, g=GRAVITY, y=y, v=v, t=t, max_steps=4, record=True)
    g = hawk.Graph(record=True)
    g.add(runner)
    g.build()
    g()
    g.synchronize()
    grads = hawk.reverse(g.record, {"y": np.ones(N)})
    np.testing.assert_allclose(grads["y"], np.ones(N), rtol=4 * UNIT)



def test_the_forward_derivative_of_a_graph_holding_a_runner_is_refused_by_name():
    """A runner has no tangent inside a graph, so the forward derivative refuses it instead of dropping the run's part."""
    y, v, t = Y0.copy(), np.zeros(N), np.zeros(N)

    @hawk.Graph.builder
    def program(y, v, t) -> hawk.Graph:
        g = hawk.Graph()
        g.add(hawk.until_done(fall, dt=DT, g=GRAVITY, y=y, v=v, t=t, max_steps=4, record=True))
        return g

    with pytest.raises(hawk.HawkError, match="a runner inside a graph has no tangent"):
        hawk.diff.jvp(program)(y, v, t, tangents={"y": np.ones(N)})


def test_a_name_given_with_a_runner_is_refused_by_name():
    """A runner is the node, so ``name=`` has nothing to label: the old ``add(phase(run), name=...)`` is refused, not ignored."""
    _y, falling, _rising = _runners(Y0, np.zeros(N), np.zeros(N))
    with pytest.raises(hawk.HawkError, match=r"Graph\.add: name='fall' was given with a runner; .*write g\.add\(runner\)"):
        hawk.Graph(record=True).add(falling, name="fall")
