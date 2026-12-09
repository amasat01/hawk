# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A kernel of a class derived from hawk's kernel class is a kernel: it deploys and runs like one."""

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


def test_a_subclass_of_the_kernel_class_deploys_and_runs_as_a_kernel(private_cache):
    class Labelled(type(read_at)):
        """A kernel class of another package: nothing but its type differs."""

    mine = Labelled("read_labelled", read_at.sinks, read_at.planes, kind=read_at.kind)
    table = np.random.default_rng(13).random(LENGTH)
    where = np.arange(LENGTH, dtype=np.int32)[::-1].copy()
    y = np.zeros(LENGTH)
    hawk.deploy(mine).run(table=table, where=where, y=y)
    np.testing.assert_array_equal(y, table[where])
