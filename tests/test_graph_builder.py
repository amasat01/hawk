# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The graph builder: kernel calls recorded inside ``@hawk.Graph.builder``, forks with ``wait``, the conditional forms and
``Graph.bind``. Every value row is held against a NumPy computation of the same arithmetic, in the order the graph records it."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

import hawk
from hawk import HawkError, Mutable, Param, Scalar, UInt32
from hawk.math import where

N = 23
X = np.linspace(0.5, 2.5, N)


@hawk.kernel
def axpb(x: Scalar, a: Param, b: Param, y: Mutable[Scalar]):
    y = a * x + b


@hawk.kernel
def twice(y: Scalar, w: Mutable[Scalar]):
    w = y * 2.0


@hawk.kernel
def grow(x: Scalar, y: Mutable[Scalar]):
    y = y + x


@hawk.kernel
def tick(c: Mutable[UInt32]):
    c = where(c > 0, c - 1, c)


@hawk.kernel
def add_index(i: UInt32, total: Mutable[UInt32]):
    total = total + i


def close(got, want) -> None:
    """``got`` against ``want`` to the rounding of a fused multiply-add, which the kernels contract and NumPy does not."""
    got = got.get() if hasattr(got, "get") else got
    np.testing.assert_allclose(got, want, rtol=1e-14, atol=1e-15)


def cell(value: int) -> np.ndarray:
    """A one-element condition cell."""
    return np.array([value], dtype=np.uint32)


# 1. a builder records kernel calls and returns arrays; replaying it reads the planes as they are then

def test_a_builder_records_kernel_calls_and_a_replay_runs_them(place):
    @hawk.Graph.builder
    def chain(x) -> hawk.Graph:
        g = hawk.Graph()
        y = axpb(x, a=3.0, b=-2.0)
        g.result = twice(y)
        return g

    x = place.array(X)
    graph = chain(x)
    assert isinstance(graph, hawk.Graph) and isinstance(graph.result, type(x))
    np.testing.assert_array_equal(place.host(graph.result), 0.0)           # building runs nothing
    close(graph(), 2.0 * (3.0 * X - 2.0))
    x += 1.0
    close(graph(), 2.0 * (3.0 * (X + 1.0) - 2.0))
    graph.close()


def test_graph_call_replays_n_times(place):
    @hawk.Graph.builder
    def accumulate(x, y) -> hawk.Graph:
        g = hawk.Graph()
        grow(x, y=y)
        g.result = y
        return g

    y = place.zeros(N)
    out = accumulate(place.array(X), y)(3)
    want = np.zeros(N)
    for _ in range(3):
        want = want + X
    np.testing.assert_array_equal(place.host(out), want)
    assert out is y                                             # the caller's own array is what the graph returns


def test_a_result_is_a_tree_of_arrays_and_is_read_only_once_built(place):
    @hawk.Graph.builder
    def two(x) -> hawk.Graph:
        g = hawk.Graph()
        y = axpb(x, a=1.0, b=1.0)
        g.result = {"y": y, "pair": (y, twice(y))}
        return g

    graph = two(place.array(X))
    out = graph()
    close(out["y"], X + 1.0)
    close(out["pair"][1], 2.0 * (X + 1.0))
    with pytest.raises(HawkError, match="graph is built"):
        graph.result = None
    with pytest.raises(HawkError, match="tuple, list or dict of arrays"):
        hawk.Graph().__setattr__("result", object())


def test_a_builder_names_its_launches_and_numbers_a_repeated_kernel():
    @hawk.Graph.builder
    def twice_over(x) -> hawk.Graph:
        g = hawk.Graph()
        y = axpb(x, a=1.0, b=0.0)
        axpb(y, a=2.0, b=0.0)
        return g

    assert repr(twice_over(X.copy())) == "<hawk.Graph built: axpb, axpb#2>"


def test_the_builder_forms_refuse_what_they_cannot_record_by_name():
    @hawk.Graph.builder
    def two_graphs(x) -> hawk.Graph:
        hawk.Graph()
        return hawk.Graph()

    @hawk.Graph.builder
    def no_graph(x) -> hawk.Graph:
        return None

    @hawk.Graph.builder
    def not_returned(x) -> hawk.Graph:
        g = hawk.Graph()
        axpb(x, a=1.0, b=0.0)
        return None

    @hawk.Graph.builder
    def before_graph(x) -> hawk.Graph:
        axpb(x, a=1.0, b=0.0)
        return hawk.Graph()

    @hawk.Graph.builder
    def inner(g: hawk.Graph, x):
        axpb(x, a=1.0, b=0.0)

    @hawk.Graph.builder
    def nested(x) -> hawk.Graph:
        g = hawk.Graph()
        two_graphs(x)
        return g

    with pytest.raises(HawkError, match="builds ONE graph|makes ONE graph"):
        two_graphs(X)
    with pytest.raises(HawkError, match="a builder makes its graph"):
        no_graph(X)
    with pytest.raises(HawkError, match="a builder returns its graph"):
        not_returned(X)
    with pytest.raises(HawkError, match="make the graph"):
        before_graph(X)
    with pytest.raises(HawkError, match="a builder inside a builder; make it a block"):
        nested(X)
    with pytest.raises(HawkError, match="takes the open hawk.Graph"):
        inner(object(), X)
    with pytest.raises(HawkError, match="a builder returns its graph"):
        hawk.Graph.builder(_bad_return)


def _bad_return(x) -> int:
    return 0


# 2. a block appends to the graph it is given

def test_a_block_appends_to_the_graph_it_is_given_by_hand_or_inside_a_builder():
    @hawk.Graph.builder
    def stage(g: hawk.Graph, x, y):
        axpb(x, a=2.0, b=1.0, y=y)

    y = np.zeros(N)
    by_hand = hawk.Graph()
    stage(by_hand, X, y)
    by_hand.build().launch()
    close(y, 2.0 * X + 1.0)

    @hawk.Graph.builder
    def whole(x, y) -> hawk.Graph:
        g = hawk.Graph()
        stage(g, x, y)
        stage(g, y, y)
        return g

    y2 = np.zeros(N)
    whole(X, y2)()
    close(y2, 2.0 * (2.0 * X + 1.0) + 1.0)


# 3. forks: automatic edges, the race refused by the library, wait as the way out

def test_a_fork_over_disjoint_planes_equals_the_recording_order_run(place):
    @hawk.Graph.builder
    def fork(x, y1, y2) -> hawk.Graph:
        g = hawk.Graph()
        with g.parallel() as p:
            with p.branch():
                axpb(x, a=2.0, b=1.0, y=y1)
            with p.branch():
                axpb(x, a=-1.0, b=4.0, y=y2)
        g.result = (y1, y2)
        return g

    y1, y2 = place.zeros(N), place.zeros(N)
    out = fork(place.array(X), y1, y2)()
    close(out[0], 2.0 * X + 1.0)
    close(out[1], -1.0 * X + 4.0)


def test_a_sibling_race_is_refused_by_the_librarys_text_and_wait_resolves_it(place):
    def build(waiting: bool):
        @hawk.Graph.builder
        def fork(x, y, w) -> hawk.Graph:
            g = hawk.Graph()
            with g.parallel() as p:
                with p.branch():
                    axpb(x, a=3.0, b=-2.0, y=y)
                with p.branch() as b:
                    if waiting:
                        b.wait(y)
                    twice(y, w=w)
            g.result = w
            return g

        return fork(place.array(X), place.zeros(N), place.zeros(N))

    with pytest.raises(HawkError, match=r"RAW race between node"):
        build(False)
    close(build(True)(), 2.0 * (3.0 * X - 2.0))
    # the refusal ended that recording only: the next graph records
    assert build(True) is not None


def test_a_fork_nests_and_takes_hand_added_launches(place):
    plan, x = hawk.deploy(axpb), place.array(X)
    y1, y2, y3 = place.zeros(N), place.zeros(N), place.zeros(N)
    graph = hawk.Graph()
    with graph.parallel() as p:
        with p.branch() as b:
            b.add(plan.bind(x=x, a=1.0, b=1.0, y=y1))
            with b.parallel() as inner:
                with inner.branch() as ib:
                    ib.add(plan.bind(x=x, a=2.0, b=2.0, y=y2))
                with inner.branch() as ib:
                    ib.add(plan.bind(x=x, a=3.0, b=3.0, y=y3), name="third")
        with p.branch() as b:
            b.add(plan.bind(x=x, a=4.0, b=4.0, y=place.zeros(N)))
    graph.build().launch()
    graph.synchronize()
    for y, a in ((y1, 1.0), (y2, 2.0), (y3, 3.0)):
        close(y, a * X + a)


def test_the_handle_of_the_scope_is_the_one_that_adds_and_forks():
    plan = hawk.deploy(axpb)
    bound = plan.bind(x=X, a=1.0, b=0.0, y=np.zeros(N))
    graph = hawk.Graph()
    with graph.parallel() as p:
        with pytest.raises(HawkError, match="add steps in a branch"):
            p.add(bound)
        with pytest.raises(HawkError, match="nested fork from a branch"):
            p.parallel()
        with p.branch() as b:
            with pytest.raises(HawkError, match="use the branch handle"):
                graph.add(bound)
            with pytest.raises(HawkError, match="use the branch handle"):
                graph.parallel()
            with pytest.raises(HawkError, match="name the arrays to wait for"):
                b.wait()
            b.add(bound)
    with pytest.raises(HawkError, match="the region is closed"):
        p.branch()
    with pytest.raises(HawkError, match="a branch is still open"):
        with graph.parallel() as q, q.branch():
            graph.build()


# 4. conditionals: a cell is read at every replay, any other condition is decided once at build

def _if_else_graph(flag, place):
    @hawk.Graph.builder
    def pick(x, flag, y) -> hawk.Graph:
        g = hawk.Graph()
        if flag:
            axpb(x, a=2.0, b=0.0, y=y)
        else:
            axpb(x, a=-1.0, b=0.0, y=y)
        g.result = y
        return g

    return pick(place.array(X), flag, place.zeros(N))


def test_an_if_on_a_cell_takes_each_arm_at_replay_and_not_at_build(place):
    @hawk.Graph.builder
    def gated(x, flag, y) -> hawk.Graph:
        g = hawk.Graph()
        if flag:
            axpb(x, a=5.0, b=0.0, y=y)
        g.result = y
        return g

    @hawk.Graph.builder
    def gated_not(x, flag, y) -> hawk.Graph:
        g = hawk.Graph()
        if not flag:
            axpb(x, a=5.0, b=0.0, y=y)
        g.result = y
        return g

    for build, negated in ((gated, False), (gated_not, True)):
        flag, y = place.cell(1), place.zeros(N)
        graph = build(place.array(X), flag, y)
        for value in (1, 0, 1):
            flag[0], y[:] = value, 0.0
            close(graph(), 5.0 * X if (value != 0) != negated else 0.0)


def test_if_else_and_elif_take_exactly_one_arm_each_replay(place, conditional_arms):
    @hawk.Graph.builder
    def chain(x, first, second, y) -> hawk.Graph:
        g = hawk.Graph()
        if first:
            axpb(x, a=1.0, b=0.0, y=y)
        elif second:
            axpb(x, a=2.0, b=0.0, y=y)
        else:
            axpb(x, a=3.0, b=0.0, y=y)
        g.result = y
        return g

    first, second, y = place.cell(0), place.cell(0), place.zeros(N)
    graph = chain(place.array(X), first, second, y)
    for (a, b), factor in (((1, 0), 1.0), ((0, 1), 2.0), ((0, 0), 3.0), ((1, 1), 1.0)):
        first[0], second[0] = a, b
        close(graph(), factor * X)


def test_a_python_condition_is_decided_once_at_build(place):
    for flag, factor in ((True, 2.0), (False, -1.0)):
        graph = _if_else_graph(flag, place)
        close(graph(), factor * X)
        assert "axpb" in repr(graph) and repr(graph).count("axpb") == 1


def test_a_condition_that_is_not_one_integer_cell_is_refused_by_name():
    @hawk.Graph.builder
    def bad(x, flag) -> hawk.Graph:
        g = hawk.Graph()
        if flag:
            axpb(x, a=1.0, b=0.0)
        return g

    for flag in (np.zeros(2, dtype=np.uint32), np.zeros(1, dtype=np.float64), np.zeros(1, dtype=np.int64)):
        with pytest.raises(HawkError, match="a one-element int32 or uint32 array"):
            bad(X, flag)


def test_an_if_chain_may_not_mix_a_cell_with_a_python_value():
    @hawk.Graph.builder
    def mixed(x, flag) -> hawk.Graph:
        g = hawk.Graph()
        if flag:
            axpb(x, a=1.0, b=0.0)
        elif len(x) > 3:
            axpb(x, a=2.0, b=0.0)
        return g

    with pytest.raises(HawkError, match="mixes a cell and a Python value"):
        mixed(X, cell(0))


def test_a_name_assigned_from_a_call_in_an_arm_and_read_after_it_is_refused_by_name():
    @hawk.Graph.builder
    def leak(x, flag) -> hawk.Graph:
        g = hawk.Graph()
        if flag:
            y = axpb(x, a=1.0, b=0.0)
        g.result = y
        return g

    with pytest.raises(HawkError, match=r"y is assigned from a kernel call inside graph control flow"):
        leak(X, cell(1))


def test_a_return_in_a_recorded_body_is_refused_by_name():
    @hawk.Graph.builder
    def leaves(x, flag) -> hawk.Graph:
        g = hawk.Graph()
        if flag:
            axpb(x, a=1.0, b=0.0)
            return g
        return g

    with pytest.raises(HawkError, match="`return` cannot be recorded"):
        leaves(X, cell(1))
    assert repr(leaves(X, 1)) == "<hawk.Graph built: axpb>"      # a Python condition keeps `return` as Python has it


def test_a_skipguard_carries_an_element_and_a_baseline_into_the_conditional(place):
    @hawk.Graph.builder
    def guarded(x, flags, count, base, y) -> hawk.Graph:
        g = hawk.Graph()
        if hawk.SkipGuard(flags, 2):
            axpb(x, a=2.0, b=0.0, y=y)
        if not hawk.SkipGuard(count, 0, base, 1):
            axpb(x, a=3.0, b=0.0, y=y)
        g.result = y
        return g

    flags = place.array([9, 9, 0, 9], np.uint32)
    count, base, y = place.cell(3), place.array([0, 3], np.uint32), place.zeros(N)
    graph = guarded(place.array(X), flags, count, base, y)
    for flag, value, factor in ((0, 3, 3.0), (1, 3, 3.0), (1, 4, 2.0), (0, 4, 0.0)):
        flags[2], count[0], y[:] = flag, value, 0.0
        close(graph(), factor * X)
    flags[2] = 5
    guard = hawk.SkipGuard.intent(flags, 2)
    assert guard.evaluate() is True and guard.negated().evaluate() is False
    assert hawk.SkipGuard.nonzero(place.cell(0)).evaluate() is False
    assert hawk.SkipGuard(count, 0, base, 1, negate=True).evaluate() is False


def test_a_while_on_a_cell_repeats_until_the_cell_clears_and_a_for_with_a_break_is_capped(place):
    @hawk.Graph.builder
    def countdown(x, c, y) -> hawk.Graph:
        g = hawk.Graph()
        for _ in range(4):
            if not c:
                break
            grow(x, y=y)
            tick(c)
        g.result = y
        return g

    @hawk.Graph.builder
    def uncapped(x, c, y) -> hawk.Graph:
        g = hawk.Graph()
        while c:
            grow(x, y=y)
            tick(c)
        g.result = y
        return g

    for start in (0, 2, 4, 6):
        c, y = place.cell(start), place.zeros(N)
        out = countdown(place.array(X), c, y)()
        np.testing.assert_allclose(place.host(out), min(start, 4) * X, rtol=1e-14)
        assert c[0] == max(start - 4, 0)                    # the cap stops the loop, not the cell
    with pytest.warns(UserWarning, match="a graph loop with no cap"):
        graph = uncapped(place.array(X), place.cell(3), place.zeros(N))
    np.testing.assert_allclose(place.host(graph()), 3 * X, rtol=1e-14)


def test_a_for_over_range_of_a_cell_runs_the_cells_trips_and_reads_its_index(place):
    @hawk.Graph.builder
    def counted(x, n, y, total) -> hawk.Graph:
        g = hawk.Graph()
        for i in range(n):
            grow(x, y=y)
            add_index(i, total=total)
        g.result = y
        return g

    n, y, total = place.cell(1), place.zeros(N), place.zeros(1, np.uint32)
    graph = counted(place.array(X), n, y, total)
    for trips in (0, 1, 5, 3):                       # the cell changes between replays, with no rebuild
        n[0], y[:], total[:] = trips, 0.0, 0
        graph()
        expect, indices = np.zeros(N), 0
        for i in range(trips):
            expect, indices = expect + X, indices + i
        close(place.host(y), expect)
        assert int(place.host(total)[0]) == indices


def test_a_for_over_range_of_a_python_integer_stays_a_python_loop(place):
    @hawk.Graph.builder
    def repeated(x, y) -> hawk.Graph:
        g = hawk.Graph()
        for _ in range(3):
            grow(x, y=y)
        g.result = y
        return g

    close(place.host(repeated(place.array(X), place.zeros(N))()), 3 * X)


def test_a_for_over_range_of_a_cell_that_is_not_a_uint32_cell_is_refused_by_name(place):
    @hawk.Graph.builder
    def counted(x, n, y) -> hawk.Graph:
        g = hawk.Graph()
        for _ in range(n):
            grow(x, y=y)
        g.result = y
        return g

    with pytest.raises(HawkError, match="trip count of a graph loop is a one-element uint32 array, got int32"):
        counted(place.array(X), place.array([2], np.int32), place.zeros(N))
    with pytest.raises(HawkError, match="a graph condition is a one-element"):
        counted(place.array(X), place.array([2, 2], np.uint32), place.zeros(N))


MATCH_SOURCE = """
import hawk
from hawk import Mutable, Param, Scalar


@hawk.kernel
def axpb(x: Scalar, a: Param, b: Param, y: Mutable[Scalar]):
    y = a * x + b


@hawk.Graph.builder
def switch(x, c, y) -> hawk.Graph:
    g = hawk.Graph()
    match c:
        case 0:
            axpb(x, a=1.0, b=0.0, y=y)
        case 1:
            axpb(x, a=2.0, b=0.0, y=y)
        case 2:
            axpb(x, a=3.0, b=0.0, y=y)
    g.result = y
    return g


@hawk.Graph.builder
def python_match(x, mode) -> hawk.Graph:
    g = hawk.Graph()
    match mode:
        case 0:
            axpb(x, a=1.0, b=0.0)
        case _:
            axpb(x, a=2.0, b=0.0)
            axpb(x, a=2.0, b=0.0)
    return g
"""


def test_a_match_on_a_cell_is_one_switch_and_takes_the_arm_of_its_value(tmp_path, place, conditional_arms):
    path = tmp_path / "match_builders.py"
    path.write_text(MATCH_SOURCE)
    spec = importlib.util.spec_from_file_location("match_builders", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    c, y, x = place.cell(0), place.zeros(N), place.array(X)
    graph = module.switch(x, c, y)
    for value in (2, 0, 1):
        c[0] = value
        close(graph(), (value + 1.0) * X)
    assert repr(module.python_match(x, 0)).count("axpb") == 1
    assert repr(module.python_match(x, 5)).count("axpb") == 2


# 5. skippable and repeat_while over a SkipGuard

def test_skippable_runs_its_step_only_while_the_guard_holds(place):
    plan = hawk.deploy(axpb)
    flag, y = place.cell(1), place.zeros(N)
    step = plan.bind(x=place.array(X), a=4.0, b=0.0, y=y)
    graph = hawk.Graph().add(hawk.skippable(step, hawk.SkipGuard.nonzero(flag))).build()
    for value in (1, 0, 1):
        flag[0], y[:] = value, 0.0
        graph.launch()
        graph.synchronize()
        close(y, 4.0 * X if value else 0.0)
    with pytest.raises(HawkError, match="the guard is a hawk.SkipGuard"):
        hawk.skippable(step, flag)
    with pytest.raises(HawkError, match="takes a bound plan, a built Graph"):
        hawk.Graph().add(hawk.skippable(lambda: None, hawk.SkipGuard.nonzero(flag)))


def test_repeat_while_runs_its_steps_while_the_guard_holds_up_to_the_cap(place):
    grow_plan, tick_plan, x = hawk.deploy(grow), hawk.deploy(tick), place.array(X)
    for start, cap, expect in ((3, None, 3), (5, 2, 2), (0, 4, 0)):
        c, y = place.cell(start), place.zeros(N)
        body = [grow_plan.bind(x=x, y=y), tick_plan.bind(c=c)]
        graph = hawk.Graph().add(hawk.repeat_while(body, hawk.SkipGuard.nonzero(c), cap)).build()
        graph.launch()
        graph.synchronize()
        np.testing.assert_allclose(place.host(y), expect * X, rtol=1e-14)
        assert c[0] == start - expect
    for cap in (0, -1, True, 2.0):
        with pytest.raises(HawkError, match="max_iters is a whole number of 1 or more"):
            hawk.repeat_while(body, hawk.SkipGuard.nonzero(c), cap)


def test_skippable_and_repeat_while_take_a_function_inside_a_builder_and_nest(place):
    @hawk.Graph.builder
    def nested(x, c, flag, y) -> hawk.Graph:
        g = hawk.Graph()
        inner = hawk.skippable(lambda: grow(x, y=y), hawk.SkipGuard.nonzero(flag))
        g.add(hawk.repeat_while([inner, lambda: tick(c)], hawk.SkipGuard.nonzero(c), 6))
        g.result = y
        return g

    c, flag, y = place.cell(3), place.cell(1), place.zeros(N)
    graph = nested(place.array(X), c, flag, y)
    np.testing.assert_allclose(place.host(graph()), 3 * X, rtol=1e-14)
    c[0], flag[0], y[:] = 4, 0, 0.0
    np.testing.assert_allclose(place.host(graph()), 0.0)


# 6. Graph.bind swaps the arrays of a builder's parameters with no new record

def test_bind_swaps_same_shape_arrays_and_the_next_replay_reads_them(place):
    @hawk.Graph.builder
    def affine(x, y, flag) -> hawk.Graph:
        g = hawk.Graph()
        axpb(x, a=2.0, b=1.0, y=y)
        g.result = y
        return g

    x0, y0, flag = place.array(X), place.zeros(N), place.cell(1)
    graph = affine(x0, y0, flag)
    close(graph(), 2.0 * X + 1.0)
    x1, y1 = place.array(X + 10.0), place.zeros(N)
    assert graph.bind(x=x1, y=y1) is graph
    out = graph()
    assert out is y1
    close(y1, 2.0 * (X + 10.0) + 1.0)
    np.testing.assert_allclose(place.host(y0), 2.0 * X + 1.0, rtol=1e-14)    # the old output is left as it was
    for bad, match in (({"x": place.zeros(N - 1)}, "must keep its shape and dtype"), ({"x": place.array(X, np.float32)}, "must keep its shape"),
                       ({"nope": x0}, "is not a parameter of the builder")):
        with pytest.raises(HawkError, match=match):
            graph.bind(**bad)


def test_bind_refuses_a_python_value_a_condition_cell_and_a_graph_made_by_hand():
    @hawk.Graph.builder
    def gated(x, flag, scale) -> hawk.Graph:
        g = hawk.Graph()
        if flag:
            axpb(x, a=scale, b=0.0)
        return g

    graph = gated(X, cell(1), 2.0)
    with pytest.raises(HawkError, match="'scale' is a Python value, decided at build"):
        graph.bind(scale=3.0)
    with pytest.raises(HawkError, match="'flag' is a condition cell, recorded at build"):
        graph.bind(flag=cell(0))
    with pytest.raises(HawkError, match="only a graph made by a builder has parameters"):
        hawk.Graph().bind(x=X)


# 7. a built graph is a step of another

def test_a_built_graph_added_as_a_step_runs_its_launches_where_it_stands_and_an_unbuilt_one_is_refused(place):
    plan = hawk.deploy(axpb)
    y, w = place.zeros(N), place.zeros(N)
    child = hawk.Graph().add(plan.bind(x=place.array(X), a=2.0, b=1.0, y=y)).build()
    parent = hawk.Graph().add(child).add(hawk.deploy(twice).bind(y=y, w=w)).build()
    parent.launch()
    parent.synchronize()
    close(w, 2.0 * (2.0 * X + 1.0))
    with pytest.raises(HawkError, match="a graph added as a step is built first"):
        hawk.Graph().add(hawk.Graph())


# 9. a graph runs where its arrays live: the target keywords of the old build are refused by name

@pytest.mark.parametrize("option", [{"backend": "cpu"}, {"device": 0}, {"dispatch": "fused"}])
@pytest.mark.parametrize("make", [hawk.Graph, hawk.GraphPipeline])
def test_build_refuses_a_target_option_by_name_and_names_the_way(make, option):
    graph = make()
    graph.add(hawk.deploy(axpb).bind(x=X, a=1.0, b=0.0, y=np.zeros(N)))
    with pytest.raises(HawkError, match=r"build: \w+= is not taken; a graph runs where its arrays live.*hawk.asarray\(device=\)"
                                        r".*hawk.deploy\(targets=, dispatch=\)"):
        graph.build(**option)
    graph.build().launch()          # the refusal left the graph untouched


def test_build_still_refuses_an_unknown_keyword_as_a_type_error():
    with pytest.raises(TypeError, match="unexpected keyword argument 'speed'"):
        hawk.Graph().build(speed=1)
