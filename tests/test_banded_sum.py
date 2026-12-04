# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``hawk.sum`` over the samples, built in the ``banded`` scalar mode: the library folds the terms into aether's
compensated accumulators, one row for every 32 samples, folds the rows as accumulators and rounds once into the cell. The sum is
held against an exact rational reference, on a series that cancels by about 2^30 as well as on ordinary data, at sample counts
below, at and above one row of samples, one fold block of rows (32 x 32) and two such blocks."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

import hawk

#: One sample; one row short, full and over; one fold block of rows; more than two blocks, so the fold has a second level.
COUNTS = (1, 31, 32, 33, 1000, 5000)
#: The cell is the exact sum rounded once (0.5 ULP53); the accumulators' own error stays below the cancelling bound.
ORDINARY_ULP53 = 0.6
#: The compensated fold's bound on a series cancelling by 2^30: within 0.01 ULP53 of the exact sum.
CANCEL_ULP53 = 0.01


@hawk.kernel
def total(x: hawk.Scalar, s: hawk.Mutable[hawk.Scalar], s_c: hawk.Mutable[hawk.Scalar]):
    s = hawk.sum(x)
    s_c = hawk.sum(x * x)


def _ordinary(n):
    return np.random.default_rng(5).uniform(-2.0, 2.0, n).astype(np.float32).astype(np.float64)


def _cancelling(n):
    """``2^30, 1, -2^30, 1, ...``: every term float32-exact, the exact sum small against the terms."""
    x = np.tile([2.0 ** 30, 1.0, -(2.0 ** 30), 1.0], n // 4 + 1)[:n]
    return x.astype(np.float32).astype(np.float64)


def _exact(x):
    return sum(Fraction(float(v)) for v in x)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    from hawk.artifact import build_bundle

    return build_bundle([total], tmp_path_factory.mktemp("banded_sum"), mode="banded", targets=("cuda",))


def _run(built, x):
    planes = {"x": x, "s": np.zeros(1), "s_c": np.zeros(1)}
    planes = {k: hawk.banded_pack(hawk.asarray(v)) for k, v in planes.items()}
    planes = {k: hawk.asarray(v, device="cuda:0") for k, v in planes.items()}
    hawk.plan(hawk.load(built.directory, "total"), hawk.DeviceKernel).bind(**planes).launch()
    hawk.synchronize()
    return float(np.asarray(hawk.banded_unpack(hawk.to_numpy(planes["s"])))[0])


@pytest.mark.gpu
@pytest.mark.parametrize("n", COUNTS)
@pytest.mark.parametrize("data,bound", ((_ordinary, ORDINARY_ULP53), (_cancelling, CANCEL_ULP53)), ids=("ordinary", "cancelling"))
def test_a_banded_sum_on_the_gpu_is_within_its_bound_of_the_exact_sum(built, data, bound, n):
    x = data(n)
    got, want = _run(built, x), _exact(x)
    ulp = abs(Fraction(got) - want) / Fraction(float(np.spacing(abs(float(want)))))
    assert ulp <= bound, (got, float(want), float(ulp))
