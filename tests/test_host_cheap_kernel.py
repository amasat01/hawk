# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A kernel that does a few arithmetic operations per sample is not slower on a team of host threads than on one.

The oracle is the same launch on one thread: each row times launches of one bound plan, as the best of several runs, and compares the
team with itself on one thread."""

from __future__ import annotations

import time

import numpy as np
import pytest

import hawk
from hawk import Mutable, Scalar


@hawk.kernel
def affine(x: Scalar, y: Mutable[Scalar]):
    y = x * 2.0 + 1.0


@pytest.fixture
def host_threads():
    """Set the host thread count for a row and put the process's own back."""
    before = hawk.host_threads()
    yield hawk.set_host_threads
    hawk.set_host_threads(before)


def _microseconds_per_launch(bound, launches: int = 200, runs: int = 7) -> float:
    """The best of ``runs`` timings of ``launches`` launches of ``bound``, per launch."""
    bound.launch()
    best = float("inf")
    for _ in range(runs):
        start = time.perf_counter()
        for _ in range(launches):
            bound.launch()
        best = min(best, (time.perf_counter() - start) / launches * 1e6)
    return best


@pytest.mark.parametrize("n", [1024, 4096, 16384])
def test_a_cheap_kernel_on_four_threads_is_not_slower_than_on_one(host_threads, n):
    x, y = np.arange(float(n)), np.zeros(n)
    bound = hawk.deploy(affine).bind(x=x, y=y)
    host_threads(1)
    alone = _microseconds_per_launch(bound)
    host_threads(4)
    team = _microseconds_per_launch(bound)
    np.testing.assert_array_equal(y, 2.0 * x + 1.0)
    assert team <= 1.25 * alone + 1.0, f"n={n}: {team:.1f} us on 4 threads against {alone:.1f} us on one"
