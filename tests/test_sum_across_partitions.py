# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A sum over samples does not depend on how the samples are cut into partitions.

The sum of a run is one value per column, combined from the partitions by one fixed rule. A run cut into 2, 3 or 7
partitions therefore gives the bits of the uncut run, for sample counts on both sides of the sizes the rule groups by, on
data that cancels. The exact sum (``math.fsum``) is the independent reference of the value itself.
"""

from __future__ import annotations

import math

import _deployable as D
import numpy as np
import pytest

import hawk

#: one sample, a count below one group of the rule, exactly one group, one more, and several groups with a remainder
COUNTS = (1, 33, 4096, 4097, 10_000)
PARTITIONS = (2, 3, 7)


@pytest.fixture(scope="module")
def loaded(tmp_path_factory):
    """``energy`` (the sum over samples of ``v . v``) built once for this machine."""
    root = tmp_path_factory.mktemp("sum_partitions")
    bundle = hawk.artifact.build_bundle([D.energy], root / "bundle", targets=("host",), cache_dir=root / "cache")
    return hawk.load(bundle.directory, "energy")


def _cancelling(n: int) -> np.ndarray:
    """``(3, n)`` components whose squares span sixteen decades, so the order of additions shows in the last bits."""
    rng = np.random.default_rng(20261204 + n)
    return rng.standard_normal((3, n)) * 10.0 ** rng.integers(-8, 9, size=(1, n))


@pytest.mark.parametrize("n", COUNTS)
def test_a_sum_cut_into_partitions_has_the_bits_of_the_uncut_sum(loaded, n):
    """For every partition count the cell equals, bit for bit, the cell of the run in one partition."""
    v = _cancelling(n)
    whole = np.asarray(hawk.plan(loaded, hawk.HostTeam, npartitions=1).run(v=v))
    for k in PARTITIONS:
        cut = np.asarray(hawk.plan(loaded, hawk.HostTeam, npartitions=k).run(v=v))
        assert cut.tobytes() == whole.tobytes(), f"{k} partitions of {n} samples: {cut!r} is not {whole!r}"


@pytest.mark.parametrize("n", COUNTS)
def test_the_uncut_sum_is_the_exact_sum_within_the_bound_of_a_compensated_sum(loaded, n):
    """The value itself, against the exact sum of the per-sample terms as the kernel computes them in float64.

    A compensated sum of ``n`` terms is within ``eps * |S| + 2 * (n * eps) ** 2 * sum(|terms|)`` of the exact sum ``S``.
    """
    v = _cancelling(n)
    terms = (v * v).sum(axis=0)
    exact = math.fsum(terms)
    eps = np.finfo(np.float64).eps
    bound = eps * abs(exact) + 2.0 * (n * eps) ** 2 * math.fsum(np.abs(terms))
    got = float(np.asarray(hawk.plan(loaded, hawk.HostTeam, npartitions=1).run(v=v)).reshape(-1)[0])
    assert abs(got - exact) <= bound, f"n={n}: {got!r} against {exact!r}, bound {bound!r}"


@pytest.mark.gpu
@pytest.mark.parametrize("n", COUNTS)
def test_a_sum_cut_into_partitions_on_a_device_has_the_bits_of_the_uncut_sum(tmp_path, n):
    """The same on the device structure, over arrays in device memory: the cell of every cut is that of one partition."""
    bundle = hawk.artifact.build_bundle(
        [D.energy], tmp_path / "bundle", targets=("cuda", "host"), cache_dir=tmp_path / "cache"
    )
    kernel = hawk.load(bundle.directory, "energy")
    v = hawk.asarray(_cancelling(n), device="cuda:0")
    whole = hawk.to_numpy(hawk.plan(kernel, hawk.DeviceKernel, npartitions=1).run(v=v))
    for k in PARTITIONS:
        cut = hawk.to_numpy(hawk.plan(kernel, hawk.DeviceKernel, npartitions=k).run(v=v))
        assert cut.tobytes() == whole.tobytes(), f"{k} partitions of {n} samples: {cut!r} is not {whole!r}"
