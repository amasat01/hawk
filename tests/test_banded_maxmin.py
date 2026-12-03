# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``hawk.max`` and ``hawk.min`` over the samples of a warp row, built in the ``banded`` scalar mode: the fold is exact
(the certified ``fmax``/``fmin`` carry no accumulator state), so a lane holds a bare ``Band`` and the warp tree is
eagle's ``shflXor`` plus the same exact op. Each row is held BITWISE against NumPy's max/min of the decoded terms."""

from __future__ import annotations

import numpy as np
import pytest

import hawk

N = 1000
ROWS = -(-N // 32)


@hawk.kernel
def peak(x: hawk.Scalar, hi: hawk.Mutable[hawk.Scalar]):
    hi = hawk.max(x)


@hawk.kernel
def trough(x: hawk.Scalar, lo: hawk.Mutable[hawk.Scalar]):
    lo = hawk.min(x)


def _data():
    """Signed terms over several binades, ties and both signs of zero included; float32-exact."""
    rng = np.random.default_rng(11)
    x = rng.uniform(-2.0, 2.0, N) * np.exp2(rng.integers(-20, 20, N))
    x[::97] = 0.0
    x[5::97] = -0.0
    return x.astype(np.float32).astype(np.float64)


def _run(kernel, name, x, target, tmp_path):
    from hawk.artifact import build_bundle

    bundle = build_bundle([kernel], tmp_path / target, mode="banded", targets=(target,), host_profile="native")
    planes = {"x": x, name: np.zeros(ROWS)}
    planes = {k: hawk.banded_pack(hawk.asarray(v)) for k, v in planes.items()}
    if target == "cuda":
        planes = {k: hawk.asarray(v, device="cuda:0") for k, v in planes.items()}
    hawk.plan(hawk.load(bundle.directory, kernel.name), hawk.DeviceKernel).bind(**planes).launch()
    if target == "cuda":
        hawk.synchronize()
    out = hawk.to_numpy(planes[name])
    return np.asarray(hawk.banded_unpack(out)).copy(), np.asarray(out).view(np.uint64).copy()


def _decoded(x):
    return np.asarray(hawk.banded_unpack(hawk.banded_pack(hawk.asarray(x)))).copy()


CASES = ((peak, "hi", np.max), (trough, "lo", np.min))
IDS = ("max", "min")


@pytest.mark.gpu
@pytest.mark.parametrize("kernel,name,ref", CASES, ids=IDS)
def test_a_banded_row_extreme_on_the_gpu_is_bitwise_numpys(kernel, name, ref, tmp_path):
    x = _data()
    got, _ = _run(kernel, name, x, "cuda", tmp_path)
    d = _decoded(x)
    want = np.array([ref(d[r * 32:(r + 1) * 32]) for r in range(ROWS)])
    assert np.array_equal(got.view(np.uint64), want.view(np.uint64))
