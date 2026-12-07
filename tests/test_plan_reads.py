# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""What a bound plan states back of how it was made: its partitions, and where a plan may run."""

from __future__ import annotations

import numpy as np
import pytest

import hawk
from hawk import HawkError, Mutable, Scalar
from hawk.artifact import build_bundle

N = 37


def _axpb(x: Scalar, y: Mutable[Scalar]):
    y = 2.0 * x + 1.0


@pytest.fixture(scope="module")
def loaded(tmp_path_factory, cache_dir):
    kernel = hawk.kernel(_axpb)
    bundle = build_bundle(
        [kernel],
        tmp_path_factory.mktemp("reads"),
        targets=("host",),
        cache_dir=cache_dir,
        host_profile="native",
    )
    return hawk.load(bundle.directory, kernel.name)


def _planes():
    return {"x": np.arange(N, dtype=np.float64), "y": np.zeros(N)}


def test_a_plan_with_no_partitioning_reads_back_the_whole_range(loaded):
    assert hawk.plan(loaded).bind(**_planes()).partitions == (hawk.Partition.whole(N),)


def test_explicit_partitions_read_back_as_stated(loaded):
    cut = [hawk.Partition(0, 10, N), hawk.Partition(10, N - 10, N)]
    assert hawk.plan(loaded, partitions=cut).bind(**_planes()).partitions == tuple(cut)


def test_the_partitions_of_a_split_the_library_cuts_are_refused_by_name(loaded):
    bound = hawk.plan(loaded, npartitions=3).bind(**_planes())
    with pytest.raises(
        HawkError,
        match=r"made with npartitions=3, so the library cuts the range and does not report where",
    ):
        bound.partitions


@hawk.kernel
def _scaled(x: Scalar, a: hawk.Param, y: Mutable[Scalar]):
    y = a * x


@hawk.kernel
def _share(x: Scalar, y: Mutable[Scalar]):
    y = x / hawk.sum(x)


def test_a_forced_deployed_plan_keeps_its_call_signature_and_the_structure():
    forced = hawk.deploy(_scaled).on(hawk.HostSerial)
    assert forced.structure is hawk.HostSerial
    np.testing.assert_array_equal(forced(np.arange(4.0), a=3.0), 3.0 * np.arange(4.0))
    assert forced.bind(x=np.arange(4.0), a=3.0, y=np.zeros(4)).launch() == 1


def test_forcing_the_device_structure_over_host_arrays_is_refused_by_the_library():
    forced = hawk.deploy(_scaled).on(hawk.DeviceKernel)
    with pytest.raises(HawkError, match=r"structure DEVICE"):
        forced.bind(x=np.arange(4.0), a=3.0, y=np.zeros(4))


def test_a_structure_that_is_none_is_refused_by_name():
    with pytest.raises(
        HawkError,
        match=r"structure='host' is none of hawk.HostTeam, hawk.HostSerial, hawk.DeviceKernel",
    ):
        hawk.deploy(_scaled).on("host")


def test_load_and_plan_attach_the_stages_of_a_split_kernel_themselves(
    tmp_path, cache_dir
):
    """A kernel that reads a sum over the samples is split in two units; the caller loads the one name and plans it, and the
    result equals NumPy's (the stage units are loaded by the plan, the device loader is the library's own choice)."""
    bundle = build_bundle(
        [_share],
        tmp_path,
        targets=("host",),
        cache_dir=cache_dir,
        host_profile="native",
    )
    assert len(bundle.artifacts) == 2
    x = np.arange(1.0, 8.0)
    y = np.zeros(7)
    hawk.plan(hawk.load(bundle.directory, "_share")).bind(x=x, y=y).launch()
    np.testing.assert_allclose(y, x / x.sum(), rtol=1e-14)
