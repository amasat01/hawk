# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A lane-set sum, max and min compile under a FORCED NVRTC (``HAWK_DEVICE_COMPILER=nvrtc``) and run bit-identically to nvcc.

The shipped tier has no nvcc, so a lane reduction that only nvcc builds would leave it without ``hawk.max`` / ``hawk.min``
over lanes while every nvcc row stayed green. A machine without NVRTC's headers reports the row as toolchain-absent."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import assert_within, sum_bound

import hawk
from hawk import Mutable, Scalar, kernel

N = 1000
ROWS = -(-N // 32)      # one partial per 32-lane row; the host side folds them


@kernel
def lane_sum(x: Scalar, s: Mutable[Scalar]):
    s = hawk.sum(x, where=x > 0.0)


@kernel
def lane_max(x: Scalar, top: Mutable[Scalar]):
    top = hawk.max(x, where=x > 0.0)


@kernel
def lane_min(x: Scalar, low: Mutable[Scalar]):
    low = hawk.min(x, where=x > 0.0)


CASES = [(lane_sum, "s", lambda p: p.sum(), lambda x: x[x > 0].sum()),
         (lane_max, "top", lambda p: p.max(), lambda x: x[x > 0].max()),
         (lane_min, "low", lambda p: p.min(), lambda x: x[x > 0].min())]


def _run(kern, out, tmp_path, compiler, monkeypatch, x):
    import cupy as cp

    monkeypatch.setenv("HAWK_DEVICE_COMPILER", compiler)
    bundle = hawk.build([kern], tmp_path / compiler, targets=("cuda",), cache_dir=str(tmp_path / f"c_{compiler}"))
    planes = {"x": cp.asarray(x), out: cp.full(ROWS, cp.nan)}
    hawk.plan(hawk.load(bundle.directory, kern.name), hawk.DeviceKernel, npartitions=1).run(**planes)
    return planes[out].get()


@pytest.mark.gpu
@pytest.mark.parametrize("kern,out,fold,ref", CASES, ids=[c[1] for c in CASES])
def test_nvrtc_builds_the_lane_reduction_and_matches_nvcc(kern, out, fold, ref, tmp_path, monkeypatch):
    x = np.random.default_rng(3).uniform(-2, 2, N)
    got = _run(kern, out, tmp_path, "nvrtc", monkeypatch, x)
    want = _run(kern, out, tmp_path, "nvcc", monkeypatch, x)
    assert np.array_equal(got, want, equal_nan=True)
    # max and min are exact; the sum folds the row partials in another order than the reference
    assert_within(fold(got), ref(x), sum_bound(x[x > 0]) if kern is lane_sum else 0.0)


@kernel
def banded_chain(x: Scalar, y: Scalar, out: Mutable[Scalar]):
    r = (x + y) * x / (y + 1.5)
    out = hawk.math.sqrt(r) + hawk.math.exp(x) - hawk.math.log(y + 1.5) + hawk.math.sin(x) + hawk.math.atan2(x, y + 1.5)


@pytest.mark.gpu
def test_a_banded_device_chain_builds_under_a_forced_nvrtc_from_the_sealed_headers(tmp_path, monkeypatch):
    """The banded carrier's headers ship with the package: a banded device unit compiles with no checkout and no nvcc."""
    monkeypatch.setenv("HAWK_DEVICE_COMPILER", "nvrtc")
    bundle = hawk.artifact.build_bundle([banded_chain], tmp_path, mode="banded", targets=("cuda",), cache_dir=str(tmp_path / "c"))
    assert any(a.name == "banded_chain" for a in bundle.artifacts)
