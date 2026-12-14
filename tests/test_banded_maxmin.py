# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``hawk.max`` and ``hawk.min`` over the samples, built in the ``banded`` scalar mode: the fold is exact (the
certified ``fmax``/``fmin`` carry no accumulator state) and the library finishes each cell as one value, held BITWISE against
NumPy's max/min of the decoded terms."""

from __future__ import annotations

import numpy as np
import pytest

import hawk

#: One sample; one row of samples short, full and over; one fold block of rows (32 x 32); more than two blocks.
COUNTS = (1, 31, 32, 33, 1000, 5000)


@hawk.kernel
def peak(x: hawk.Scalar, hi: hawk.Mutable[hawk.Scalar]):
    hi = hawk.max(x)


@hawk.kernel
def trough(x: hawk.Scalar, lo: hawk.Mutable[hawk.Scalar]):
    lo = hawk.min(x)


def _data(n):
    """Signed terms over several binades, both signs of zero and a tie for each extreme, its two holders far apart;
    float32-exact."""
    rng = np.random.default_rng(11)
    x = rng.uniform(-2.0, 2.0, n) * np.exp2(rng.integers(-20, 20, n))
    x[::97] = 0.0
    x[5::97] = -0.0
    if n > 3:
        x[1] = x[-1] = 2.0 ** 22
        x[2] = x[-2] = -(2.0 ** 22)
    return x.astype(np.float32).astype(np.float64)


def _run(kernel, name, x, target, tmp_path):
    from hawk.artifact import build_bundle

    bundle = build_bundle([kernel], tmp_path / target, mode="banded", targets=(target,), options={"host.profile": "native"})
    planes = {"x": x, name: np.zeros(1)}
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
@pytest.mark.parametrize("n", COUNTS)
@pytest.mark.parametrize("kernel,name,ref", CASES, ids=IDS)
def test_a_banded_extreme_on_the_gpu_is_bitwise_numpys(kernel, name, ref, n, tmp_path):
    x = _data(n)
    got, _ = _run(kernel, name, x, "cuda", tmp_path)
    want = np.array([ref(_decoded(x))])
    assert np.array_equal(got.view(np.uint64), want.view(np.uint64))
