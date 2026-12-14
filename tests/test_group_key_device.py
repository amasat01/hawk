# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A group by key run on the card: the runtime sorts the lanes by key before the blocks, one block per key of the bound.

The kernels are those of ``test_group_key_host`` and one whose groups hold more lanes than a block has threads. Every value is
checked against a reference written here from the keys alone: NumPy's per-key selection of the lanes
(``np.flatnonzero(keys == k)``, which is in lane order) with ``np.sum``, ``np.cumsum`` and ``np.max``. The values are whole
numbers in 64-bit floats, so any association of the additions gives the same bits.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_group_key_host import (
    KEYS,
    LANES,
    MAX_RUN,
    _keys,
    key_bounded,
    key_place,
    key_scan,
    key_sum,
)

import hawk
from hawk import HawkError, Index, Mutable, Param, Scalar, Terminated
from hawk import math as m
from hawk.artifact import build_bundle

pytestmark = pytest.mark.gpu

RNG = np.random.default_rng(20261204)
LONG_RUN = 600  # more lanes than a block has threads


@hawk.kernel
def key_long(cell: Index, x: Scalar, y: Mutable[Scalar]):
    with hawk.group(key=cell, keys=3, max_size=LONG_RUN) as g:
        t = g.scratch("t", Scalar)
        t[g.rank] = x
        g.barrier()
        y = g.scan(t[g.rank]) + g.max(x)


@hawk.kernel
def ramp(rate: Param, terminated: Terminated, t: Mutable[Scalar]):
    tn = t + rate
    t = tn
    terminated = tn >= 2.0


@hawk.kernel
def key_place_open(cell: Index, y: Mutable[Scalar]):
    with hawk.group(key=cell, keys=KEYS) as g:  # no stated bound on a run
        y = m.real(g.rank) * 1000.0 + m.real(g.size)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory, cache_dir):
    """The kernels built for the card and the host in 64-bit floats, once."""
    return build_bundle(
        [key_sum, key_scan, key_place, key_bounded, key_long, key_place_open, ramp],
        tmp_path_factory.mktemp("group_key_device"),
        targets=("cuda", "host"),
        options={"host.profile": "native"},
        cache_dir=cache_dir,
    )


def _run(bundle, name, **planes):
    """The kernel ``name`` run on the card over the NumPy ``planes``; each is copied back into its array."""
    cupy = pytest.importorskip("cupy")
    on_card = {key: cupy.asarray(value) for key, value in planes.items()}
    bound = hawk.plan(hawk.load(bundle.directory, name), hawk.DeviceKernel).bind(
        **on_card
    )
    bound.launch()
    bound.wait()
    for key, value in planes.items():
        value[...] = on_card[key].get()


def _per_key(cell, of_run):
    """``of_run(lanes)`` written at the lanes of each key, the lanes of a key in lane order."""
    want = np.zeros(len(cell))
    for key in np.unique(cell):
        lanes = np.flatnonzero(cell == key)
        want[lanes] = of_run(lanes)
    return want


@pytest.mark.parametrize(
    "name, reference",
    [
        ("key_sum", lambda x, lanes: np.sum(x[lanes])),
        ("key_scan", lambda x, lanes: np.cumsum(x[lanes])),
    ],
)
def test_a_group_sum_and_scan_by_key_on_the_card_are_numpys_over_the_lanes_of_the_key(
    bundle, name, reference
):
    cell, x = _keys(), RNG.integers(-50, 50, size=LANES).astype(np.float64)
    y = np.zeros(LANES)
    _run(bundle, name, cell=cell, x=x, y=y)
    np.testing.assert_array_equal(y, _per_key(cell, lambda lanes: reference(x, lanes)))


@pytest.mark.parametrize("name", ["key_place", "key_place_open"])
def test_the_rank_and_size_on_the_card_are_the_place_in_the_run_of_the_key_and_its_length(
    bundle, name
):
    cell = _keys()
    y = np.zeros(LANES)
    _run(bundle, name, cell=cell, y=y)
    np.testing.assert_array_equal(
        y, _per_key(cell, lambda lanes: np.arange(len(lanes)) * 1000.0 + len(lanes))
    )


def test_runs_longer_than_a_block_has_threads_and_an_empty_key_between_them(bundle):
    cell = np.where(np.arange(1100) % 11 < 5, 0, 2).astype(np.int32)  # key 1 is empty
    x = RNG.integers(-50, 50, size=cell.size).astype(np.float64)
    y = np.zeros(cell.size)
    _run(bundle, "key_long", cell=cell, x=x, y=y)
    np.testing.assert_array_equal(
        y, _per_key(cell, lambda lanes: np.cumsum(x[lanes]) + np.max(x[lanes]))
    )


def test_a_key_outside_the_bound_is_refused_on_the_card_with_the_message_of_the_sort(
    bundle,
):
    cell = _keys()
    cell[3], cell[9] = KEYS, -1
    with pytest.raises(Exception, match=r"sort: 2 keys are outside \[0, 8\)"):
        _run(bundle, "key_place", cell=cell, y=np.zeros(LANES))


def test_a_run_longer_than_the_stated_size_is_refused_on_the_card_before_any_block_runs(
    bundle,
):
    cupy = pytest.importorskip("cupy")
    y = cupy.zeros(MAX_RUN)
    bound = hawk.plan(
        hawk.load(bundle.directory, "key_bounded"), hawk.DeviceKernel
    ).bind(cell=cupy.zeros(MAX_RUN, dtype=cupy.int32), y=y)
    with pytest.raises(
        Exception,
        match=r"the group of key 0 holds 64 lanes, more than the max_size 3 the group states",
    ):
        bound.launch()
    assert not y.get().any()
    # runs of exactly 3 lanes: within the bound
    cell = (np.arange(3 * KEYS) % KEYS).astype(np.int32)
    out = np.zeros(len(cell))
    _run(bundle, "key_bounded", cell=cell, y=out)
    np.testing.assert_array_equal(out, np.bincount(cell, minlength=KEYS)[cell])


def _recorded(bundle, name, **planes):
    """The kernel ``name`` bound on the card over ``planes`` and the graph that holds its one launch."""
    bound = hawk.plan(hawk.load(bundle.directory, name), hawk.DeviceKernel).bind(
        **planes
    )
    return bound, hawk.GraphPipeline().add(bound).build()


def test_a_replayed_graph_sorts_by_the_keys_the_plane_holds_at_each_replay(bundle):
    cupy = pytest.importorskip("cupy")
    first, second = _keys(), _keys()
    x = RNG.integers(-50, 50, size=LANES).astype(np.float64)
    cell, y = cupy.asarray(first), cupy.zeros(LANES)
    _, graph = _recorded(bundle, "key_sum", cell=cell, x=cupy.asarray(x), y=y)
    for keys in (first, second):
        cell[:] = cupy.asarray(keys)
        graph.launch()
        graph.synchronize()
        np.testing.assert_array_equal(
            y.get(), _per_key(keys, lambda lanes: np.sum(x[lanes]))
        )


def test_a_replay_whose_run_grew_past_the_stated_size_fails_by_name_and_that_group_writes_nothing(
    bundle,
):
    cupy = pytest.importorskip("cupy")
    keys = (np.arange(3 * KEYS) % KEYS).astype(np.int32)  # runs of 3, the stated size
    cell, y = cupy.asarray(keys), cupy.zeros(keys.size)
    _, graph = _recorded(bundle, "key_bounded", cell=cell, y=y)
    graph.launch()
    graph.synchronize()
    keys[keys == 5] = 2  # key 2 now holds 6 lanes, key 5 none
    cell[:] = cupy.asarray(keys)
    y[:] = -1.0
    with pytest.raises(
        Exception,
        match=r"the group of key 2 holds 6 lanes, more than the max_size 3 the group states",
    ):
        graph.launch()
        graph.synchronize()
    np.testing.assert_array_equal(y.get(), np.where(keys == 2, -1.0, 3.0))


def test_a_key_plane_rebound_after_the_recording_is_refused_at_the_replay(bundle):
    cupy = pytest.importorskip("cupy")
    bound, graph = _recorded(
        bundle,
        "key_sum",
        cell=cupy.asarray(_keys()),
        x=cupy.ones(LANES),
        y=cupy.zeros(LANES),
    )
    bound.rebind(cell=cupy.asarray(_keys()))
    with pytest.raises(
        HawkError,
        match=r"the keys a group by key sorts are fixed in the recording: record it again",
    ):
        graph.launch()


def test_a_loop_whose_step_holds_a_group_by_key_is_refused_by_name_on_the_card(bundle):
    cupy = pytest.importorskip("cupy")
    plans = [
        hawk.plan(hawk.load(bundle.directory, name), hawk.DeviceKernel)
        for name in ("ramp", "key_sum")
    ]
    with pytest.raises(
        HawkError, match=r"a group by key inside a device runner loop is not written"
    ):
        hawk.until_done(
            plans,
            max_steps=2,
            rate=1.0,
            terminated=cupy.zeros(LANES, dtype=bool),
            t=cupy.zeros(LANES),
            cell=cupy.asarray(_keys()),
            x=cupy.ones(LANES),
            y=cupy.zeros(LANES),
        ).run()
