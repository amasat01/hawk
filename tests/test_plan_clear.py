# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``BoundPlan.clear``: zeroing the output planes that accumulate, with the library's compensation plane, between launches.
Values are held against NumPy and ``math.fsum``; every refusal is pinned by its text."""

from __future__ import annotations

import math

import numpy as np
import pytest

import hawk
from hawk import HawkError, Mutable, Scalar

N = 8


@hawk.kernel
def tally(x: Scalar, sample: hawk.Index, acc: Mutable[Scalar], other: Mutable[Scalar]):
    hawk.scatter(acc, contract="compensated")[sample] += x
    hawk.scatter(other, contract="plain")[sample] += x


@pytest.fixture(scope="module")
def plan(cache_dir):
    return hawk.deploy(tally, targets=("host",), cache_dir=cache_dir)


def _planes(x):
    return {"x": x, "sample": (np.arange(N) % 2).astype(np.int32), "acc": np.zeros(2), "other": np.zeros(2)}


def _by_sample(x):
    return np.array([x[0::2].sum(), x[1::2].sum()])


def test_clear_zeroes_the_named_plane_and_leaves_the_others(plan):
    x = np.arange(N, dtype=np.float64) + 0.25
    planes = _planes(x)
    bound = plan.bind(**planes)
    bound.launch()
    bound.launch()
    np.testing.assert_allclose(planes["acc"], 2 * _by_sample(x))
    bound.clear("acc")
    assert not planes["acc"].any()
    np.testing.assert_allclose(planes["other"], 2 * _by_sample(x))


def test_a_launch_after_a_clear_equals_a_launch_of_a_fresh_plan(plan):
    x = np.arange(N, dtype=np.float64) + 0.25
    planes = _planes(x)
    bound = plan.bind(**planes)
    bound.launch()
    bound.clear("acc", "other")
    bound.launch()
    fresh = _planes(x)
    plan.bind(**fresh).launch()
    np.testing.assert_array_equal(planes["acc"], fresh["acc"])
    np.testing.assert_array_equal(planes["other"], fresh["other"])


def test_a_launch_after_a_clear_gives_the_exact_sums_though_the_launch_before_it_cancelled_to_rounding_error(plan):
    cancelling = np.array([1e16, 1.0, -1e16, 3.0, 1e16, 1.0, -1e16, 3.0])
    planes = _planes(cancelling)
    bound = plan.bind(**planes)
    bound.launch()
    bound.clear("acc", "other")
    small = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    planes["x"][:] = small
    bound.launch()
    want = [math.fsum(small[0::2]), math.fsum(small[1::2])]
    np.testing.assert_allclose(planes["acc"], want, rtol=1e-15, atol=0)


def test_clear_refuses_a_name_that_is_not_an_output_plane_and_names_the_planes(plan):
    bound = plan.bind(**_planes(np.ones(N)))
    with pytest.raises(HawkError, match=r"clear: \['x'\] are not output arrays of the kernel; they are \['acc', 'other'\]"):
        bound.clear("x")
    with pytest.raises(HawkError, match=r"clear: \['nowhere'\] are not output arrays"):
        bound.clear("acc", "nowhere")


def test_clear_refuses_no_name_and_a_name_given_twice(plan):
    bound = plan.bind(**_planes(np.ones(N)))
    with pytest.raises(HawkError, match="clear takes the names of the output arrays to zero, got none"):
        bound.clear()
    with pytest.raises(HawkError, match=r"clear names an array twice: \['acc', 'acc'\]"):
        bound.clear("acc", "acc")


def test_a_closed_plan_refuses_clear(plan):
    bound = plan.bind(**_planes(np.ones(N)))
    bound.close()
    with pytest.raises(HawkError, match="this plan is closed"):
        bound.clear("acc")
