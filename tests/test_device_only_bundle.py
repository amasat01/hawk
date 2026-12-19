# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A build with no host target links one library holding its units' records and device images, and no host code."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

import hawk
from hawk import Mutable, Scalar
from hawk.artifact import build_bundle


@hawk.kernel
def doubled(x: Scalar, y: Mutable[Scalar]):
    y = 2.0 * x


@pytest.fixture(scope="module")
def device_only(tmp_path_factory, cache_dir):
    return build_bundle(
        [doubled],
        tmp_path_factory.mktemp("device_only"),
        targets=("cuda",),
        cache_dir=cache_dir,
    )


def test_a_device_only_build_links_a_library_that_holds_no_host_entry(device_only):
    """Needs the device compiler and no card. Oracle: the system loader's own symbol lookup, and the host entry's name as a host
    build exports it (``<unit>_host``)."""
    link = device_only.directory / "doubled"
    assert link.resolve() == device_only.library.resolve()
    assert device_only.library.name == "units"
    library = ctypes.CDLL(str(link))
    assert hasattr(library, "eg_unit_library_meta") and hasattr(
        library, "doubled__image"
    )
    assert not hasattr(library, "doubled_host")
    assert not device_only.artifacts[0].description.get("host_entry")


@pytest.mark.gpu
def test_a_device_only_bundle_loads_runs_on_the_device_and_refuses_a_host_plan(
    device_only,
):
    import cupy as cp

    loaded = hawk.load(device_only.directory, "doubled")
    out = cp.zeros(40)
    hawk.plan(loaded, hawk.DeviceKernel).bind(x=cp.arange(40.0), y=out).launch()
    np.testing.assert_array_equal(out.get(), 2.0 * np.arange(40.0))
    with pytest.raises(hawk.errors.HawkError, match="has no host entry"):
        hawk.plan(loaded, hawk.HostTeam).bind(
            x=np.arange(40.0), y=np.zeros(40)
        ).launch()
