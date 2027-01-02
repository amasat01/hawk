# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The class offsets a by-hand sort returns, the read that stands for the class boundaries of a class-sorted set."""

from __future__ import annotations

import numpy as np

import hawk

N = 200
CLASSES = 7


def test_the_offsets_of_a_class_sort_are_the_cumulative_class_counts_and_the_order_is_stable():
    """Oracle: ``np.bincount`` accumulated for the offsets and the stable ``np.argsort`` for the order."""
    keys = np.random.default_rng(3).integers(0, CLASSES, size=N).astype(np.int32)
    order, starts = hawk.sort(keys, bound=CLASSES)
    counts = np.bincount(keys, minlength=CLASSES)
    np.testing.assert_array_equal(starts[: CLASSES + 1], np.concatenate(([0], np.cumsum(counts))))
    np.testing.assert_array_equal(order[:N], np.argsort(keys, kind="stable"))
