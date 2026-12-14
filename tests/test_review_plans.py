# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A plan never invents the starting value of a plane the kernel reads first, and a bound plan reports the arrays it is bound
to now."""

from __future__ import annotations

import numpy as np
import pytest

import hawk
from hawk import Mutable, Scalar, kernel
from hawk.errors import HawkError

X = np.array([-1.0, 2.0, -3.0, 4.0])


@kernel
def accumulate(x: Scalar, y: Mutable[Scalar]):
    y = y + x


@kernel
def keeps_the_rest(x: Scalar, y: Mutable[Scalar]):
    if x > 0.0:
        y = x


@kernel
def doubles(x: Scalar, y: Mutable[Scalar]):
    y = x * 2.0


@kernel
def writes_then_reads(x: Scalar, y: Mutable[Scalar], z: Mutable[Scalar]):
    y = x * 2.0
    z = y + 1.0


def _plan(fn, cache_dir):
    return hawk.deploy(fn, targets=("host",), cache_dir=cache_dir)


@pytest.mark.parametrize("fn", [accumulate, keeps_the_rest])
def test_run_refuses_an_in_out_plane_it_was_not_given_naming_it_and_the_kernel(cache_dir, fn):
    with pytest.raises(HawkError, match=rf"{fn.name}\(\): 'y' is updated from its previous value.*pass y=") as refused:
        _plan(fn, cache_dir).run(x=X)
    assert "'y'" in str(refused.value)


def test_a_call_refuses_the_same_plane_the_same_way(cache_dir):
    with pytest.raises(HawkError, match=r"accumulate\(\): 'y' is updated from its previous value"):
        _plan(accumulate, cache_dir)(x=X)


def test_run_starts_an_in_out_plane_from_the_array_it_is_given(cache_dir):
    y = np.full(4, 10.0)
    _plan(accumulate, cache_dir).run(x=X, y=y)
    np.testing.assert_array_equal(y, 10.0 + X)


def test_run_makes_an_output_only_plane_the_kernel_writes_first(cache_dir):
    np.testing.assert_array_equal(_plan(doubles, cache_dir).run(x=X), 2.0 * X)
    made = _plan(writes_then_reads, cache_dir).run(x=X)
    np.testing.assert_array_equal(made["y"], 2.0 * X)
    np.testing.assert_array_equal(made["z"], 2.0 * X + 1.0)


def test_planes_follow_a_rebind(cache_dir):
    plan = _plan(doubles, cache_dir)
    first, second = np.zeros(4), np.zeros(4)
    bound = plan.bind(x=X, y=first)
    assert bound.planes["y"] is first          # read once, so the name is held
    bound.rebind(y=second)
    assert bound.planes["y"] is second
    bound.launch()
    bound.wait()
    np.testing.assert_array_equal(second, 2.0 * X)
    np.testing.assert_array_equal(first, np.zeros(4))
    bound.close()


def test_planes_that_were_not_rebound_stay_the_same_objects(cache_dir):
    plan = _plan(doubles, cache_dir)
    x, first, second = X.copy(), np.zeros(4), np.zeros(4)
    bound = plan.bind(x=x, y=first)
    assert bound.planes["x"] is x
    bound.rebind(y=second)
    assert bound.planes["x"] is x
    bound.close()
