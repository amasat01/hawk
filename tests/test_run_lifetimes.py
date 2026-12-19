# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""How long the run objects and their door handles live: a handle frees itself when nothing holds it, ``close()`` frees it at
once, every call on a closed object is refused by name as closed, and ``with`` closes the object at the end of the block."""

from __future__ import annotations

import gc

import _aerie
import numpy as np
import pytest

import hawk
from hawk import HawkError, Mutable, Param, Scalar, Terminated

N = 16
GOAL = 3.0
RATE = np.linspace(0.2, 1.0, N)


@hawk.kernel
def axpb(x: Scalar, a: Param, b: Param, y: Mutable[Scalar]):
    y = a * x + b


@hawk.kernel
def ramp(rate: Scalar, goal: Param, terminated: Terminated, x: Mutable[Scalar]):
    xn = x + rate
    x = xn
    terminated = xn >= goal


@pytest.fixture(scope="module")
def plans(cache_dir):
    return {
        k.name: hawk.deploy(k, targets=("host",), cache_dir=cache_dir)
        for k in (axpb, ramp)
    }


def _bound(plans):
    return plans["axpb"].bind(
        x=np.arange(N, dtype=np.float64), a=2.0, b=1.0, y=np.zeros(N)
    )


def _runner(plans):
    return hawk.until_done(
        plans["ramp"], max_steps=10, rate=RATE, goal=GOAL, x=np.zeros(N)
    )


def _graph(plans):
    return hawk.Graph().add(_bound(plans)).build()


#: each run object, made over the host door
MAKERS = {"plan": _bound, "runner": _runner, "graph": _graph}

#: every verb of each run object that reaches its door handle, as a call on the object
VERBS = {
    "plan": {
        "launch": lambda o: o.launch(),
        "launch(block=)": lambda o: o.launch(block=32),
        "tile_count": lambda o: o.tile_count(),
        "entry_reports": lambda o: o.entry_reports(),
        "set_count": lambda o: o.set_count(1),
        "clear": lambda o: o.clear("y"),
        "enqueue": lambda o: o.enqueue(),
        "counters": lambda o: o.counters(),
        "rebind": lambda o: o.rebind(a=3.0),
        "handle": lambda o: o.handle,
    },
    "runner": {
        "run": lambda o: o.run(),
        "reset": lambda o: o.reset(),
        "figures": lambda o: o.figures(),
        "pipeline": lambda o: o.pipeline,
    },
    "graph": {
        "launch": lambda o: o.launch(),
        "call": lambda o: o(),
        "edges": lambda o: o.edges(),
    },
}

#: what a refusal of each closed object says
CLOSED = {
    "plan": "this plan is closed",
    "runner": "the runner is closed",
    "graph": "is closed",
}


def _live_handles() -> int:
    """The door handles of this process that are not freed."""
    gc.collect()
    return sum(1 for o in gc.get_objects() if isinstance(o, _aerie.Handle) and o.live)


@pytest.mark.parametrize(
    ("kind", "verb"), [(k, v) for k, verbs in VERBS.items() for v in verbs]
)
def test_every_closed_run_object_refuses_by_hawk_error(plans, kind, verb):
    made = MAKERS[kind](plans)
    made.close()
    made.close()
    with pytest.raises(HawkError, match=CLOSED[kind]):
        VERBS[kind][verb](made)


def test_a_closed_event_refuses_by_hawk_error():
    event = hawk.Event()
    event.record()
    event.close()
    event.close()
    for call in (event.record, event.wait):
        with pytest.raises(HawkError, match="is closed"):
            call()


@pytest.mark.parametrize("kind", MAKERS)
def test_a_dropped_plan_frees_its_handles_when_collected(plans, kind):
    MAKERS[kind](
        plans
    ).close()  # what a first use loads and keeps (units, doors) is loaded before counting
    before = _live_handles()
    made = MAKERS[kind](plans)
    assert _live_handles() > before
    del made
    assert _live_handles() == before


@pytest.mark.parametrize("kind", MAKERS)
def test_leaving_the_with_block_closes_the_object(plans, kind):
    with MAKERS[kind](plans) as made:
        VERBS[kind][next(iter(VERBS[kind]))](made)
    with pytest.raises(HawkError, match=CLOSED[kind]):
        VERBS[kind][next(iter(VERBS[kind]))](made)


@pytest.mark.parametrize("kind", MAKERS)
def test_an_exception_inside_the_block_still_closes_it_and_is_not_swallowed(
    plans, kind
):
    class Raised(Exception):
        pass

    with pytest.raises(Raised):
        with MAKERS[kind](plans) as made:
            raise Raised
    with pytest.raises(HawkError, match=CLOSED[kind]):
        VERBS[kind][next(iter(VERBS[kind]))](made)


@pytest.mark.parametrize("kind", MAKERS)
def test_a_closed_object_used_after_the_block_is_refused_by_name(plans, kind):
    with MAKERS[kind](plans) as made:
        pass
    for verb, call in VERBS[kind].items():
        with pytest.raises(HawkError, match=CLOSED[kind]):
            call(made)


def test_a_closed_plan_held_by_a_graph_keeps_running_in_it(plans):
    x, y = np.arange(N, dtype=np.float64), np.zeros(N)
    bound = plans["axpb"].bind(x=x, a=2.0, b=1.0, y=y)
    graph = hawk.Graph().add(bound).build()
    bound.close()
    graph.launch()
    np.testing.assert_array_equal(y, 2.0 * x + 1.0)
    with pytest.raises(HawkError, match="this plan is closed"):
        bound.launch()
