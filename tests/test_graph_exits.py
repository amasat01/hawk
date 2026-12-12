# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``break`` and ``continue`` in the middle of a graph loop body: the rest of the turn is skipped, and ``break`` ends the loop,
as read at every replay. Every value row is held against the same function run eagerly, as plain Python on NumPy arrays."""

from __future__ import annotations

import numpy as np
import pytest

import hawk
from hawk import HawkError, Mutable, Scalar, UInt32
from hawk.math import where

pytestmark = pytest.mark.filterwarnings(
    "ignore:.*a graph loop with no cap"
)  # the rows type `while c:`, the form that warns

N = 11
X = np.linspace(0.5, 2.5, N)


@hawk.kernel
def grow(x: Scalar, y: Mutable[Scalar]):
    y = y + x


@hawk.kernel
def tick(c: Mutable[UInt32]):
    c = where(c > 0, c - 1, c)


@hawk.kernel
def hit(c: UInt32, at: UInt32, flag: Mutable[UInt32]):
    flag = where(c == at, c * 0 + 1, c * 0)


def cell(value: int) -> np.ndarray:
    """A one-element condition cell."""
    return np.array([value], dtype=np.uint32)


def replayed(block, settings):
    """Build ``block`` once over its cells, then for each of ``settings`` (the values of its cells ``c``, ``at`` and ``aux``,
    written in place between replays) replay it and run the same function eagerly, as plain Python over NumPy; returns the pairs
    ``(replay, eager)`` of the result and of the cell ``c`` after the run."""

    @hawk.Graph.builder
    def build(x, c, at, aux, y) -> hawk.Graph:
        g = hawk.Graph()
        block(g, x, c, at, aux, y)
        g.result = y
        return g

    c, at, aux, y = cell(0), cell(0), cell(0), np.zeros(N)
    graph = build(X, c, at, aux, y)
    pairs = []
    for values in settings:
        mine = [cell(v) for v in values]
        block.__wrapped__(None, X, *mine, eager := np.zeros(N))
        c[0], at[0], aux[0], y[:] = *values, 0.0
        pairs.append(((np.array(graph()), int(c[0])), (eager, int(mine[0][0]))))
    return pairs


def agree(pairs) -> None:
    """Every replay holds the values, and leaves the cell ``c``, as the eager run did."""
    for (got, count), (want, want_count) in pairs:
        np.testing.assert_allclose(got, want, rtol=1e-14)
        assert count == want_count


@hawk.Graph.builder
def breaks(g: hawk.Graph, x, c, at, aux, y):
    done = cell(0)
    while c:
        grow(x, y=y)
        hit(c, at, done)
        if done:
            break
        tick(c)


@hawk.Graph.builder
def continues(g: hawk.Graph, x, c, at, aux, y):
    skip = cell(0)
    while c:
        tick(c)
        hit(c, at, skip)
        if skip:
            continue
        grow(x, y=y)


@hawk.Graph.builder
def both(g: hawk.Graph, x, c, at, aux, y):
    skip, stop = cell(0), cell(0)
    while c:
        tick(c)
        hit(c, at, skip)
        if skip:
            continue
        grow(x, y=y)
        hit(c, aux, stop)
        if stop:
            break
        grow(x, y=y)


@hawk.Graph.builder
def under_a_conditional(g: hawk.Graph, x, c, at, aux, y):
    done = cell(0)
    while c:
        tick(c)
        grow(x, y=y)
        hit(c, at, done)
        if aux:
            if done:
                break
        else:
            if done:
                continue
        grow(x, y=y)


@hawk.Graph.builder
def capped(g: hawk.Graph, x, c, at, aux, y):
    skip = cell(0)
    for _ in range(6):
        if not c:
            break
        tick(c)
        hit(c, at, skip)
        if skip:
            continue
        grow(x, y=y)


def test_a_break_ends_the_loop_at_its_first_a_middle_and_no_turn():
    agree(
        replayed(
            breaks, [(5, 5, 0), (5, 3, 0), (5, 99, 0), (5, 1, 0), (0, 0, 0), (2, 2, 0)]
        )
    )


def test_the_break_cell_is_clear_again_at_every_replay():
    agree(replayed(breaks, [(5, 4, 0), (5, 99, 0), (5, 4, 0), (3, 99, 0)]))


def test_a_continue_skips_the_rest_of_the_turns_it_is_taken_in():
    agree(replayed(continues, [(6, 3, 0), (6, 99, 0), (6, 5, 0), (6, 0, 0), (1, 0, 0)]))


def test_a_continue_and_a_break_in_one_body():
    agree(
        replayed(
            both, [(7, 5, 3), (7, 99, 99), (7, 2, 4), (7, 6, 6), (7, 3, 3), (7, 4, 4)]
        )
    )


def test_an_exit_under_a_nested_conditional_leaves_only_where_both_hold():
    agree(
        replayed(
            under_a_conditional,
            [(4, 2, 1), (4, 99, 1), (4, 2, 0), (4, 99, 0), (4, 4, 0), (4, 4, 1)],
        )
    )


def test_a_capped_loop_takes_its_exits_the_same_way():
    agree(replayed(capped, [(9, 5, 0), (4, 2, 0), (3, 99, 0), (0, 1, 0)]))


@hawk.Graph.builder
def counted(x, trips, at, done, y) -> hawk.Graph:
    g = hawk.Graph()
    skip = cell(0)
    for i in range(trips):
        hit(i, at, skip)
        if skip:
            continue
        grow(x, y=y)
        if done:
            break
    g.result = y
    return g


@hawk.Graph.builder
def nested(x, trips, at, inner0, at_outer, y) -> hawk.Graph:
    g = hawk.Graph()
    inner, done, stop = cell(0), cell(0), cell(0)
    for i in range(trips):
        hawk.copy(inner0, inner)
        while inner:
            grow(x, y=y)
            hit(inner, at, done)
            if done:
                break
            tick(inner)
        hit(i, at_outer, stop)
        if stop:
            break
        grow(x, y=y)
    g.result = y
    return g


def counted_model(trips: int, at: int, done: int) -> int:
    """The turns of ``counted`` that run ``grow``, in plain Python."""
    turns = 0
    for i in range(trips):
        if i == at:
            continue
        turns += 1
        if done:
            break
    return turns


def nested_model(trips: int, at: int, inner0: int, at_outer: int) -> int:
    """The ``grow`` calls of ``nested``, in plain Python."""
    turns = 0
    for i in range(trips):
        c = inner0
        while c:
            turns += 1
            if c == at:
                break
            c -= 1
        if i == at_outer:
            break
        turns += 1
    return turns


def test_a_counted_loop_takes_its_exits_by_the_trip_count_it_reads():
    trips, at, done, y = cell(0), cell(0), cell(0), np.zeros(N)
    graph = counted(X, trips, at, done, y)
    for values in ((5, 2, 0), (5, 99, 0), (5, 0, 1), (0, 0, 0), (5, 2, 1), (3, 99, 1)):
        trips[0], at[0], done[0], y[:] = *values, 0.0
        np.testing.assert_allclose(graph(), counted_model(*values) * X, rtol=1e-14)


def test_an_exit_binds_to_the_innermost_loop():
    trips, at, inner0, at_outer, y = cell(0), cell(0), cell(0), cell(0), np.zeros(N)
    graph = nested(X, trips, at, inner0, at_outer, y)
    for values in (
        (4, 2, 5, 99),
        (4, 99, 3, 99),
        (4, 3, 3, 1),
        (4, 3, 2, 2),
        (0, 3, 3, 0),
        (3, 1, 4, 0),
    ):
        trips[0], at[0], inner0[0], at_outer[0], y[:] = *values, 0.0
        np.testing.assert_allclose(graph(), nested_model(*values) * X, rtol=1e-14)


def test_a_loop_that_runs_in_python_keeps_break_and_continue_as_python_has_them():
    @hawk.Graph.builder
    def python_loop(x, y, stop, jump) -> hawk.Graph:
        g = hawk.Graph()
        for k in range(6):
            if k == jump:
                continue
            if k == stop:
                break
            grow(x, y=y)
        g.result = y
        return g

    for stop, jump in ((3, 1), (9, 9), (1, 9), (9, 2)):
        y = np.zeros(N)
        want = sum(1 for k in range(min(stop, 6)) if k != jump)
        np.testing.assert_allclose(
            python_loop(X, y, stop, jump)(), want * X, rtol=1e-14
        )


def test_a_break_on_a_python_value_in_a_graph_loop_is_decided_at_build():
    @hawk.Graph.builder
    def decided(x, c, y, leave) -> hawk.Graph:
        g = hawk.Graph()
        while c:
            grow(x, y=y)
            if leave:
                break
            tick(c)
        g.result = y
        return g

    for leave, turns in ((True, 1), (False, 3)):
        y = np.zeros(N)
        np.testing.assert_allclose(
            decided(X, cell(3), y, leave)(), turns * X, rtol=1e-14
        )


def test_what_cannot_be_recorded_is_refused_by_name_with_what_to_type():
    @hawk.Graph.builder
    def returns(x, c, y) -> hawk.Graph:
        g = hawk.Graph()
        while c:
            grow(x, y=y)
            if c:
                return g
            tick(c)
        return g

    @hawk.Graph.builder
    def from_a_python_loop(x, c, y) -> hawk.Graph:
        g = hawk.Graph()
        for _ in range(3):
            grow(x, y=y)
            if c:
                break
        return g

    @hawk.Graph.builder
    def from_a_tuple_loop(x, c, y) -> hawk.Graph:
        g = hawk.Graph()
        for _ in (1, 2):
            grow(x, y=y)
            if c:
                break
        return g

    arguments = (X, cell(1), np.zeros(N))
    with pytest.raises(HawkError, match="`return` cannot be recorded"):
        returns(*arguments)
    with pytest.raises(
        HawkError,
        match="`break` under a recorded conditional cannot leave a loop that runs in Python",
    ):
        from_a_python_loop(*arguments)
    with pytest.raises(
        HawkError,
        match="`break` here would leave a Python loop from a recorded conditional",
    ):
        from_a_tuple_loop(*arguments)
