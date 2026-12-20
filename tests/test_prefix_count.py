# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A run-time sample count: ``bind(capacity=n)`` of a prefix kernel (``IndexSet(prefix=True)``) and ``set_count(m)``. One bind
runs any count ``m <= n``; only the one-element count plane changes. Lanes at or past the count keep their outputs, a sum adds
the live lanes only, and a count above the capacity is refused by the library's reason. Values are held against NumPy."""

from __future__ import annotations

import numpy as np
import pytest

import hawk
from hawk import HawkError, Mutable, Scalar
from hawk.artifact import build_bundle
from hawk.ext import IndexSet, Kind

PRE = Kind("prefix", samples=IndexSet(prefix=True))
N = 200
COUNTS = (N, 77, 1, 0)


def _square(x: Scalar, y: Mutable[Scalar]):
    y = x * x + 1.0


def _loss(x: Scalar, total: Mutable[Scalar]):
    total = hawk.sum(x * x)


def _plain(x: Scalar, y: Mutable[Scalar]):
    y = x + 1.0


def _plan(fn, tmp_path_factory, cache_dir, kind=None):
    kernel = hawk.kernel(fn, kind=kind) if kind else hawk.kernel(fn)
    directory = tmp_path_factory.mktemp(fn.__name__)
    options = {"kind": kind} if kind else {}
    bundle = build_bundle(
        [kernel],
        directory,
        targets=("host",),
        cache_dir=cache_dir,
        options={"host.profile": "native"},
        **options,
    )
    return hawk.plan(hawk.load(bundle.directory, kernel.name))


@pytest.fixture(scope="module")
def square(tmp_path_factory, cache_dir):
    return _plan(_square, tmp_path_factory, cache_dir, PRE)


@pytest.fixture(scope="module")
def loss(tmp_path_factory, cache_dir):
    return _plan(_loss, tmp_path_factory, cache_dir, PRE)


def test_one_bind_runs_every_count_and_leaves_the_lanes_past_it_alone(square):
    x, prior = np.random.default_rng(1).normal(size=N), np.linspace(-5, -4, N)
    y = prior.copy()
    bound = square.bind(capacity=N, x=x, y=y)
    for m in COUNTS:
        bound.set_count(m)
        y[:] = prior
        bound.launch()
        np.testing.assert_allclose(y[:m], x[:m] * x[:m] + 1.0, rtol=1e-15)
        np.testing.assert_array_equal(y[m:], prior[m:])


def test_a_sum_adds_the_live_lanes_only_at_every_count(loss):
    x = np.random.default_rng(2).normal(size=N)
    total = np.zeros(1)
    bound = loss.bind(capacity=N, x=x, total=total)
    for m in COUNTS:
        bound.set_count(m)
        total[:] = 0
        bound.launch()
        np.testing.assert_allclose(total[0], float(x[:m] @ x[:m]), rtol=1e-13, atol=0)


def test_the_count_plane_capacity_makes_starts_at_the_capacity(square):
    x, y = np.arange(30.0), np.zeros(30)
    square.bind(capacity=30, x=x, y=y).launch()
    np.testing.assert_allclose(y, x * x + 1.0, rtol=1e-15)


def test_set_count_also_changes_a_count_plane_the_caller_bound(square):
    x, y, count = np.arange(30.0), np.zeros(30), np.array([30], dtype=np.uint32)
    bound = square.bind(x=x, y=y, active_count=count)
    bound.set_count(4)
    assert count[0] == 4
    bound.launch()
    np.testing.assert_allclose(y[:4], x[:4] * x[:4] + 1.0, rtol=1e-15)
    assert not y[4:].any()


def test_a_count_above_the_capacity_is_refused_by_the_librarys_reason(square):
    bound = square.bind(capacity=120, x=np.zeros(120), y=np.zeros(120))
    bound.set_count(120)
    with pytest.raises(
        HawkError, match=r"the index count 121 is above the sample count's 120 entries"
    ):
        bound.set_count(121)


@pytest.mark.parametrize("count", [-1, 2.5, True, "3"])
def test_set_count_takes_a_whole_number_of_lanes(square, count):
    bound = square.bind(capacity=8, x=np.zeros(8), y=np.zeros(8))
    with pytest.raises(HawkError, match=r"set_count takes a whole number of samples"):
        bound.set_count(count)


def test_a_closed_plan_refuses_set_count(square):
    bound = square.bind(capacity=8, x=np.zeros(8), y=np.zeros(8))
    bound.close()
    with pytest.raises(HawkError, match=r"this plan is closed"):
        bound.set_count(1)


def test_capacity_is_refused_by_name_where_it_has_no_meaning(
    square, tmp_path_factory, cache_dir
):
    plain = _plan(_plain, tmp_path_factory, cache_dir)
    with pytest.raises(
        HawkError, match=r"capacity= is for a kernel built with IndexSet\(prefix=True\)"
    ):
        plain.bind(capacity=4, x=np.zeros(4), y=np.zeros(4))
    with pytest.raises(
        HawkError, match=r"capacity= takes a whole number of samples, got -1"
    ):
        square.bind(capacity=-1, x=np.zeros(4), y=np.zeros(4))
    with pytest.raises(
        HawkError,
        match=r"capacity= makes the count plane 'active_count'; do not bind it as well",
    ):
        square.bind(
            capacity=4,
            x=np.zeros(4),
            y=np.zeros(4),
            active_count=np.array([4], dtype=np.uint32),
        )
    with pytest.raises(
        HawkError, match=r"capacity=4 is the plan's sample count, but n_samples=3"
    ):
        square.bind(capacity=4, n_samples=3, x=np.zeros(4), y=np.zeros(4))


def test_set_count_of_a_kernel_with_no_prefix_set_is_refused_by_the_librarys_reason(
    tmp_path_factory, cache_dir
):
    plain = _plan(_plain, tmp_path_factory, cache_dir)
    bound = plain.bind(x=np.zeros(4), y=np.zeros(4))
    with pytest.raises(HawkError, match=r"index count"):
        bound.set_count(1)
