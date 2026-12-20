# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``Graph.host_table()``: the stages of a built graph as a table another runtime runs. Calling through the table gives what a
replay gives, which is held against NumPy; the table holds its graph alive and goes stale when the graph is bound again."""

from __future__ import annotations

import ctypes
import gc
import weakref

import numpy as np
import pytest

import hawk
from conftest import refuse_device_row
from hawk import HawkError, Mutable, Scalar

N = 1000
X = np.linspace(0.5, 2.5, N)

_RUN = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)


@hawk.kernel
def twice(x: Scalar, y: Mutable[Scalar]):
    y = x * 2.0


@hawk.kernel
def shift(x: Scalar, y: Mutable[Scalar]):
    y = x + 3.0


def run_table(table: hawk.graph.HostTable) -> int:
    """The table's own entry, which is its first member, called on the table as the library's header states."""
    entry = ctypes.cast(ctypes.c_void_p(table.handle), ctypes.POINTER(ctypes.c_void_p))[0]
    return _RUN(entry)(ctypes.c_void_p(table.handle))


@hawk.Graph.builder
def chain(x, y, z) -> hawk.Graph:
    """A graph of ``twice`` of ``x`` into ``y``, then ``shift`` of ``y`` into ``z``."""
    g = hawk.Graph()
    g.add(hawk.deploy(twice).bind(x=x, y=y), name="a")
    g.add(hawk.deploy(shift).bind(x=y, y=z), name="b")
    return g


def test_calling_through_the_table_gives_the_replay_result_of_the_numpy_chain():
    y, z = np.zeros(N), np.zeros(N)
    table = chain(X, y, z).host_table()
    assert table.handle != 0 and run_table(table) == 0
    np.testing.assert_array_equal(y, 2.0 * X)
    np.testing.assert_array_equal(z, 2.0 * X + 3.0)


def test_the_table_holds_the_graph_alive():
    graph = chain(X, np.zeros(N), np.zeros(N))
    table, alive = graph.host_table(), weakref.ref(graph)
    del graph
    gc.collect()
    assert alive() is not None and table.handle != 0


def test_a_new_bind_makes_the_table_stale_and_the_next_table_is_fresh():
    graph = chain(X, np.zeros(N), np.zeros(N))
    table = graph.host_table()
    assert not table.stale and graph.host_table().handle == table.handle
    graph.bind(x=2.0 * X)
    assert table.stale and not graph.host_table().stale


def test_a_graph_that_is_not_built_has_no_table():
    with pytest.raises(HawkError, match="the graph is not built, or is closed"):
        hawk.Graph().host_table()


def test_a_graph_over_the_host_has_no_driver_graph_and_the_refusal_says_why():
    graph = chain(X, np.zeros(N), np.zeros(N))
    with pytest.raises(HawkError, match="host graph"):
        graph.driver_graph()


def test_a_graph_that_is_not_built_has_no_driver_graph():
    with pytest.raises(HawkError, match="the graph is not built, or is closed"):
        hawk.Graph().driver_graph()


@pytest.mark.gpu
def test_a_graph_of_a_card_gives_a_driver_graph_that_holds_the_graph_alive():
    x, y = hawk.asarray(X, device="cuda"), hawk.asarray(np.zeros(N), device="cuda")
    graph = hawk.Graph().add(hawk.deploy(twice).bind(x=x, y=y)).build()
    driver, alive = graph.driver_graph(), weakref.ref(graph)
    del graph
    gc.collect()
    assert driver.handle != 0 and alive() is not None


#: what a close of a graph that has handed out a live table or driver graph says
STILL_HELD = r"close: 1 host table taken from this graph is still alive"


def test_closing_a_graph_with_a_live_host_table_is_refused_by_name_and_the_table_still_runs():
    y, z = np.zeros(N), np.zeros(N)
    graph = chain(X, y, z)
    table = graph.host_table()
    with pytest.raises(HawkError, match=STILL_HELD + r".*drop it"):
        graph.close()
    assert run_table(table) == 0
    np.testing.assert_array_equal(z, 2.0 * X + 3.0)


def test_a_stale_table_still_holds_the_graph_open():
    graph = chain(X, np.zeros(N), np.zeros(N))
    table = graph.host_table()
    graph.bind(x=2.0 * X)
    assert table.stale
    with pytest.raises(HawkError, match=STILL_HELD):
        graph.close()


def test_after_the_table_is_dropped_the_graph_closes():
    graph = chain(X, np.zeros(N), np.zeros(N))
    table = graph.host_table()
    del table
    gc.collect()
    graph.close()
    with pytest.raises(HawkError, match="the graph is not built, or is closed"):
        graph.host_table()


def test_leaving_a_with_block_while_a_table_lives_is_refused_and_after_it_is_dropped_it_closes():
    with pytest.raises(HawkError, match=STILL_HELD):
        with chain(X, np.zeros(N), np.zeros(N)) as graph:
            table = graph.host_table()
    assert run_table(table) == 0
    del table
    gc.collect()
    graph.close()


def test_an_error_in_a_with_block_stays_the_cause_of_the_refusal():
    with pytest.raises(HawkError, match=STILL_HELD) as refused:
        with chain(X, np.zeros(N), np.zeros(N)) as graph:
            table = graph.host_table()
            raise KeyError("the block's own error")
    assert isinstance(refused.value.__cause__, KeyError)
    del table, refused  # the caught error's traceback holds the block's frame, and with it the table
    gc.collect()
    graph.close()


@pytest.mark.gpu
def test_closing_a_graph_of_a_card_with_a_live_driver_graph_is_refused_by_name():
    refuse_device_row()
    x, y = hawk.asarray(X, device="cuda"), hawk.asarray(np.zeros(N), device="cuda")
    graph = hawk.Graph().add(hawk.deploy(twice).bind(x=x, y=y)).build()
    driver = graph.driver_graph()
    with pytest.raises(HawkError, match=r"close: 1 driver graph taken from this graph is still alive"):
        graph.close()
    assert driver.handle != 0
    del driver
    gc.collect()
    graph.close()
