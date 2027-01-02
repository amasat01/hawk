# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A plan bound over a lookup table reads the table it was rebound to, not the one it was first bound over.

The first launch after a rebind must see the new cells, whether the new table is another array or a window of a longer one.
"""

from __future__ import annotations

import numpy as np
import pytest

import hawk
from hawk import Index, Mutable, Scalar, Table

LENGTH = 24


@hawk.kernel
def read_at(table: Table[Scalar], where: Index, y: Mutable[Scalar]):
    y = table.at(where)


@pytest.fixture
def private_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HAWK_CACHE_DIR", str(tmp_path / "cache"))


def test_a_rebound_table_is_the_one_read_by_the_next_launch(private_cache):
    rng = np.random.default_rng(11)
    first, second = rng.random(LENGTH), rng.random(LENGTH)
    where = rng.integers(0, LENGTH, 40).astype(np.int32)
    y = np.zeros(where.size)
    bound = hawk.deploy(read_at).bind(table=first, where=where, y=y)
    bound.launch()
    np.testing.assert_array_equal(y, first[where])
    bound.rebind(table=second).launch()
    np.testing.assert_array_equal(y, second[where])


def test_a_rebound_window_of_a_longer_table_is_read_from_its_own_first_cell(private_cache):
    rng = np.random.default_rng(12)
    first, longer = rng.random(LENGTH), rng.random(3 * LENGTH)
    where = rng.integers(0, LENGTH, 40).astype(np.int32)
    y = np.zeros(where.size)
    bound = hawk.deploy(read_at).bind(table=first, where=where, y=y)
    bound.launch()
    window = longer[LENGTH:2 * LENGTH]
    bound.rebind(table=window).launch()
    np.testing.assert_array_equal(y, window[where])
