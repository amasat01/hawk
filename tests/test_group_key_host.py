# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A group by key run on the host: the lanes of one key are a group, in lane order, and the rank of a lane is its place in the run.

Every value is checked against a reference written here from the keys alone, never against the kernel's own output: NumPy's
per-key selection of the lanes (``np.flatnonzero(keys == k)``, which is in lane order) with ``np.sum`` and ``np.cumsum``. The
values are whole numbers in 64-bit floats, so any association of the additions gives the same bits.
"""

from __future__ import annotations

import numpy as np
import pytest

import hawk
from hawk import HawkError, Index, Mutable, Scalar
from hawk import math as m
from hawk.artifact import build_bundle, emit_source

RNG = np.random.default_rng(20261203)
KEYS = 8
MAX_RUN = 64
LANES = 61


@hawk.kernel
def key_sum(cell: Index, x: Scalar, y: Mutable[Scalar]):
    with hawk.group(key=cell, keys=KEYS, max_size=MAX_RUN) as g:
        y = g.sum(x)


@hawk.kernel
def key_scan(cell: Index, x: Scalar, y: Mutable[Scalar]):
    with hawk.group(key=cell, keys=KEYS, max_size=MAX_RUN) as g:
        y = g.scan(x)


@hawk.kernel
def key_place(cell: Index, y: Mutable[Scalar]):
    with hawk.group(key=cell, keys=KEYS, max_size=MAX_RUN) as g:
        y = m.real(g.rank) * 1000.0 + m.real(g.size)


@hawk.kernel
def key_bounded(cell: Index, y: Mutable[Scalar]):
    with hawk.group(key=cell, keys=KEYS, max_size=3) as g:
        y = m.real(g.size)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory, cache_dir):
    """The kernels above built for the host in 64-bit floats, once."""
    return build_bundle(
        [key_sum, key_scan, key_place, key_bounded],
        tmp_path_factory.mktemp("group_key"),
        targets=("host",),
        cache_dir=cache_dir,
        host_profile="native",
    )


def _run(bundle, name, **planes):
    hawk.run(hawk.load(bundle.directory, name), **planes)


def _keys():
    """Lane keys in which keys 1 and 6 are held by no lane, so their groups are empty."""
    return RNG.choice([0, 2, 3, 4, 5, 7], size=LANES).astype(np.int32)


def test_a_group_sum_by_key_equals_numpy_sum_over_the_lanes_of_the_key(bundle):
    cell, x = _keys(), RNG.integers(-50, 50, size=LANES).astype(np.float64)
    y = np.zeros(LANES)
    _run(bundle, "key_sum", cell=cell, x=x, y=y)
    want = np.zeros(LANES)
    for key in np.unique(cell):
        lanes = np.flatnonzero(cell == key)
        want[lanes] = np.sum(x[lanes])
    np.testing.assert_array_equal(y, want)


def test_a_group_scan_by_key_is_the_cumulative_sum_of_the_lanes_of_the_key_in_lane_order(
    bundle,
):
    cell, x = _keys(), RNG.integers(-50, 50, size=LANES).astype(np.float64)
    y = np.zeros(LANES)
    _run(bundle, "key_scan", cell=cell, x=x, y=y)
    want = np.zeros(LANES)
    for key in np.unique(cell):
        lanes = np.flatnonzero(cell == key)
        want[lanes] = np.cumsum(x[lanes])
    np.testing.assert_array_equal(y, want)


def test_the_rank_of_a_lane_is_its_place_among_the_lanes_of_its_key_and_the_size_is_the_run(
    bundle,
):
    cell = _keys()
    y = np.zeros(LANES)
    _run(bundle, "key_place", cell=cell, y=y)
    want = np.zeros(LANES)
    for key in np.unique(cell):
        lanes = np.flatnonzero(cell == key)
        want[lanes] = np.arange(len(lanes)) * 1000.0 + len(lanes)
    np.testing.assert_array_equal(y, want)


def test_a_key_outside_the_bound_is_refused_with_the_message_of_the_sort(bundle):
    cell = _keys()
    cell[3], cell[9] = KEYS, -1
    with pytest.raises(Exception, match=r"sort: 2 keys are outside \[0, 8\)"):
        _run(bundle, "key_place", cell=cell, y=np.zeros(LANES))


def test_a_run_longer_than_the_stated_size_is_refused_by_name(bundle):
    cell = np.zeros(LANES, dtype=np.int32)
    with pytest.raises(
        Exception,
        match=r"the group of key 0 holds 61 lanes, more than the max_size 3 the group states",
    ):
        _run(bundle, "key_bounded", cell=cell, y=np.zeros(LANES))
    # runs of exactly 3 lanes: within the bound
    cell = (np.arange(3 * KEYS) % KEYS).astype(np.int32)
    y = np.zeros(len(cell))
    _run(bundle, "key_bounded", cell=cell, y=y)
    np.testing.assert_array_equal(y, np.bincount(cell, minlength=KEYS)[cell])


def test_a_group_by_key_is_still_refused_by_name_on_the_device():
    with pytest.raises(
        HawkError, match=r"a group by key is not written on the device yet"
    ):
        emit_source(key_place, targets=("cuda",))
