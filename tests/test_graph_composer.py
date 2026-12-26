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
def twice(x: Scalar, y: Mutable[Scalar]):
    y = x * 2.0


@hawk.kernel
def shift(x: Scalar, y: Mutable[Scalar]):
    y = x + 3.0


def member(kernel, x, out, name: str):
    """A built one-launch graph of ``kernel`` over ``x`` writing ``out``."""
    return hawk.Graph().add(hawk.deploy(kernel).bind(x=x, y=out), name=name).build()


@pytest.fixture
def pair(place):
    """Two built members and their output arrays, both starting untouched, in the place's memory."""
    outs = [place.array(np.full(N, UNTOUCHED)), place.array(np.full(N, UNTOUCHED))]
    x = place.array(X)
    return [member(twice, x, outs[0], "a"), member(shift, x, outs[1], "b")], outs


def reset(outs, place):
    for out in outs:
        out[:] = UNTOUCHED


def flags(place, *values):
    return place.array(values, np.uint32)


def composer(mode, members, routing, place):
    """A built composer of ``members`` with the starting ``routing``."""
    cell = flags(place, *routing) if mode == "conditional" else list(routing)
    made = hawk.GraphComposer(cell, mode=mode)
    for graph in members:
        made.register(graph)
    return made.build()


@pytest.mark.parametrize("mode", ["sequenced", "conditional"])
def test_a_routing_runs_the_active_members_only_and_changes_without_a_new_recording(pair, mode, place):
    members, outs = pair
    made = composer(mode, members, (1, 0), place)
    made.launch().synchronize()
    np.testing.assert_array_equal(place.host(outs[0]), 2.0 * X)
    assert (place.host(outs[1]) == UNTOUCHED).all()
    reset(outs, place)
    made.set_routing([0, 1]).launch().synchronize()
    assert (place.host(outs[0]) == UNTOUCHED).all()
    np.testing.assert_array_equal(place.host(outs[1]), X + 3.0)


@pytest.mark.parametrize("mode", ["sequenced", "conditional"])
def test_the_fired_history_lists_the_active_members_of_each_replay_and_resets(pair, mode, place):
    members, _ = pair
    made = composer(mode, members, (1, 1), place)
    made.launch()
    made.set_routing([0, 1]).launch(2)
    made.set_routing([0, 0]).launch()
    assert made.fired_history() == [frozenset({0, 1}), frozenset({1}), frozenset({1}), frozenset()]
    made.reset_fired_history()
    assert made.fired_history() == []


def test_a_conditional_routing_is_the_callers_cell_and_a_write_to_it_is_a_routing(pair, place):
    members, outs = pair
    cell = flags(place, 0, 1)
    made = hawk.GraphComposer(cell, mode="conditional")
    for graph in members:
        made.register(graph)
    made.build()
    cell[:] = flags(place, 1, 0)
    made.launch().synchronize()
    np.testing.assert_array_equal(place.host(outs[0]), 2.0 * X)
    assert (place.host(outs[1]) == UNTOUCHED).all() and made.member_flags is cell


def test_a_conditional_composer_takes_a_bound_plan_as_a_member(place):
    out = place.array(np.full(N, UNTOUCHED))
    made = hawk.GraphComposer(flags(place, 1), mode="conditional")
    made.register(hawk.deploy(twice).bind(x=place.array(X), y=out))
    made.build().launch().synchronize()
    np.testing.assert_array_equal(place.host(out), 2.0 * X)


def test_a_sequenced_composer_in_a_sequenced_composer_is_gated_by_the_outer_routing(pair, place):
    members, outs = pair
    inner = composer("sequenced", members, (1, 1), place)
    outer = composer("sequenced", [inner], (1,), place)
    outer.launch().synchronize()
    np.testing.assert_array_equal(place.host(outs[0]), 2.0 * X)
    np.testing.assert_array_equal(place.host(outs[1]), X + 3.0)
    reset(outs, place)
    inner.set_routing([1, 0])
    outer.launch().synchronize()
    assert (place.host(outs[1]) == UNTOUCHED).all()
    reset(outs, place)
    outer.set_routing([0]).launch().synchronize()
    assert (place.host(outs[0]) == UNTOUCHED).all() and (place.host(outs[1]) == UNTOUCHED).all()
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


def test_registration_refusals_name_the_cause(pair, place):
    members, outs = pair
    made = hawk.GraphComposer(None)
    made.register(members[0], name="a")
    with pytest.raises(HawkError, match="already registered"):
        made.register(members[0])
    with pytest.raises(HawkError, match="already taken"):
        made.register(members[1], name="a")
    with pytest.raises(HawkError, match="takes a built Graph"):
        made.register(hawk.deploy(twice).bind(x=place.array(X), y=outs[0]))
    with pytest.raises(HawkError, match="built first"):
        made.register(hawk.Graph())
    unbuilt = hawk.GraphComposer(None)
    with pytest.raises(HawkError, match="built first"):
        made.register(unbuilt)
    made.build()
    with pytest.raises(HawkError, match="register every member before build"):
        made.register(members[1])


def test_a_composer_is_a_member_of_a_sequenced_composer_only(pair, place):
    members, _ = pair
    inner = composer("sequenced", members, (1, 1), place)
    with pytest.raises(HawkError, match="only of a sequenced composer"):
        hawk.GraphComposer(flags(place, 1), mode="conditional").register(inner)
    conditional = composer("conditional", members, (1, 1), place)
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


def test_the_flags_of_a_conditional_composer_are_checked_at_build(pair, place):
    members, _ = pair
    for bad, match in ((place.zeros(2, np.float64), "int32 or uint32"), (flags(place, 1, 1, 1), "3 flag cells")):
        made = hawk.GraphComposer(bad, mode="conditional")
        for graph in members:
            made.register(graph)
        with pytest.raises(HawkError, match=match):
            made.build()


def test_a_conditional_composer_answers_node_labels_and_num_nodes_as_its_recorded_graph(pair, place):
    made = composer("conditional", pair[0], (1, 1), place)
    labels = made.node_labels()
    assert made.num_nodes() == len(labels)
    assert [label for label in labels if label in ("a", "b")] == ["a", "b"]


def test_a_sequenced_composer_has_no_single_graph_to_ask_and_is_refused_by_name(pair, place):
    made = composer("sequenced", pair[0], (1, 1), place)
    for ask in (made.node_labels, made.num_nodes):
        with pytest.raises(HawkError, match=r"mode='sequenced' has no single graph.*on each registered member"):
            ask()
    unbuilt = hawk.GraphComposer([1], mode="sequenced")
    with pytest.raises(HawkError, match="build the composer first"):
        unbuilt.num_nodes()
