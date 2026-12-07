# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The composer over built graphs: routing, fired history, nesting and its refusals. Every value row is held against the same
members run one by one in a plain loop. Rows that need a device carry the ``gpu`` marker."""

from __future__ import annotations

import numpy as np
import pytest

import hawk
from hawk import HawkError, Mutable, Scalar

N = 17
X = np.linspace(0.5, 2.5, N)
UNTOUCHED = -777.0


@hawk.kernel
def double(x: Scalar, y: Mutable[Scalar]):
    y = x * 2.0


@hawk.kernel
def shift(x: Scalar, y: Mutable[Scalar]):
    y = x + 3.0


def member(kernel, out: np.ndarray, name: str):
    """A built one-launch graph of ``kernel`` writing ``out``."""
    return hawk.Graph().add(hawk.deploy(kernel).bind(x=X, y=out), name=name).build()


@pytest.fixture
def pair():
    """Two built members and their output arrays, both starting untouched."""
    outs = [np.full(N, UNTOUCHED), np.full(N, UNTOUCHED)]
    return [member(double, outs[0], "a"), member(shift, outs[1], "b")], outs


def reset(outs):
    for out in outs:
        out[:] = UNTOUCHED


def flags(*values) -> np.ndarray:
    return np.array(values, dtype=np.uint32)


def composer(mode, members, routing):
    """A built composer of ``members`` with the starting ``routing``."""
    cell = flags(*routing) if mode == "conditional" else list(routing)
    made = hawk.GraphComposer(cell, mode=mode)
    for graph in members:
        made.register(graph)
    return made.build()


@pytest.mark.parametrize("mode", ["sequenced", "conditional"])
def test_a_routing_runs_the_active_members_only_and_changes_without_a_new_recording(pair, mode):
    members, outs = pair
    made = composer(mode, members, (1, 0))
    made.launch().synchronize()
    np.testing.assert_array_equal(outs[0], 2.0 * X)
    assert (outs[1] == UNTOUCHED).all()
    reset(outs)
    made.set_routing([0, 1]).launch().synchronize()
    assert (outs[0] == UNTOUCHED).all()
    np.testing.assert_array_equal(outs[1], X + 3.0)


@pytest.mark.parametrize("mode", ["sequenced", "conditional"])
def test_the_fired_history_lists_the_active_members_of_each_replay_and_resets(pair, mode):
    members, _ = pair
    made = composer(mode, members, (1, 1))
    made.launch()
    made.set_routing([0, 1]).launch(2)
    made.set_routing([0, 0]).launch()
    assert made.fired_history() == [frozenset({0, 1}), frozenset({1}), frozenset({1}), frozenset()]
    made.reset_fired_history()
    assert made.fired_history() == []


def test_a_conditional_routing_is_the_callers_cell_and_a_write_to_it_is_a_routing(pair):
    members, outs = pair
    cell = flags(0, 1)
    made = hawk.GraphComposer(cell, mode="conditional")
    for graph in members:
        made.register(graph)
    made.build()
    cell[:] = (1, 0)
    made.launch().synchronize()
    np.testing.assert_array_equal(outs[0], 2.0 * X)
    assert (outs[1] == UNTOUCHED).all() and made.member_flags is cell


def test_a_conditional_composer_takes_a_bound_plan_as_a_member():
    out = np.full(N, UNTOUCHED)
    made = hawk.GraphComposer(flags(1), mode="conditional")
    made.register(hawk.deploy(double).bind(x=X, y=out))
    made.build().launch().synchronize()
    np.testing.assert_array_equal(out, 2.0 * X)


def test_a_sequenced_composer_in_a_sequenced_composer_is_gated_by_the_outer_routing(pair):
    members, outs = pair
    inner = composer("sequenced", members, (1, 1))
    outer = composer("sequenced", [inner], (1,))
    outer.launch().synchronize()
    np.testing.assert_array_equal(outs[0], 2.0 * X)
    np.testing.assert_array_equal(outs[1], X + 3.0)
    reset(outs)
    inner.set_routing([1, 0])
    outer.launch().synchronize()
    assert (outs[1] == UNTOUCHED).all()
    reset(outs)
    outer.set_routing([0]).launch().synchronize()
    assert (outs[0] == UNTOUCHED).all() and (outs[1] == UNTOUCHED).all()
    assert outer.fired_history() == [frozenset({0}), frozenset({0}), frozenset()]
    assert inner.fired_history() == [frozenset({0, 1}), frozenset({0})]


@pytest.mark.parametrize("mode", ["enabled", "rebuild"])
def test_the_modes_that_a_conditional_routing_replaces_are_refused_by_name(mode):
    with pytest.raises(HawkError, match=f"mode {mode!r} is not offered"):
        hawk.GraphComposer([1], mode=mode)


def test_an_unknown_mode_and_a_conditional_composer_without_flags_are_refused():
    with pytest.raises(HawkError, match="mode is one of"):
        hawk.GraphComposer([1], mode="eager")
    with pytest.raises(HawkError, match="needs flags"):
        hawk.GraphComposer(None, mode="conditional")


def test_registration_refusals_name_the_cause(pair):
    members, outs = pair
    made = hawk.GraphComposer(None)
    made.register(members[0], name="a")
    with pytest.raises(HawkError, match="already registered"):
        made.register(members[0])
    with pytest.raises(HawkError, match="already taken"):
        made.register(members[1], name="a")
    with pytest.raises(HawkError, match="takes a built Graph"):
        made.register(hawk.deploy(double).bind(x=X, y=outs[0]))
    with pytest.raises(HawkError, match="built first"):
        made.register(hawk.Graph())
    unbuilt = hawk.GraphComposer(None)
    with pytest.raises(HawkError, match="built first"):
        made.register(unbuilt)
    made.build()
    with pytest.raises(HawkError, match="register every member before build"):
        made.register(members[1])


def test_a_composer_is_a_member_of_a_sequenced_composer_only(pair):
    members, _ = pair
    inner = composer("sequenced", members, (1, 1))
    with pytest.raises(HawkError, match="only of a sequenced composer"):
        hawk.GraphComposer(flags(1), mode="conditional").register(inner)
    conditional = composer("conditional", members, (1, 1))
    with pytest.raises(HawkError, match="only a sequenced one"):
        hawk.GraphComposer(None).register(conditional)


def test_build_and_routing_refusals(pair):
    members, _ = pair
    with pytest.raises(HawkError, match="no member"):
        hawk.GraphComposer(None).build()
    made = hawk.GraphComposer(None)
    with pytest.raises(HawkError, match="build the composer first"):
        made.launch()
    with pytest.raises(HawkError, match="build the composer first"):
        made.set_routing([1])
    for graph in members:
        made.register(graph)
    made.build()
    with pytest.raises(HawkError, match="already built"):
        made.build()
    with pytest.raises(HawkError, match="2 members"):
        made.set_routing([1])


def test_the_flags_of_a_conditional_composer_are_checked_at_build(pair):
    members, _ = pair
    for bad, match in ((np.zeros(2, dtype=np.float64), "int32 or uint32"), (flags(1, 1, 1), "3 flag cells")):
        made = hawk.GraphComposer(bad, mode="conditional")
        for graph in members:
            made.register(graph)
        with pytest.raises(HawkError, match=match):
            made.build()
