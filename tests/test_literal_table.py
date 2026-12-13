# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The ``cuda.literal_table`` build option: the device source reads its ``double`` literals from one ``__constant__`` table,
the same bits as the immediates; the host build is not touched and the device result is bit-identical on and off."""

from __future__ import annotations

import numpy as np
import pytest

import hawk
import hawk.math as M
from hawk import Mutable, Scalar, kernel

X = np.linspace(-2.0, 2.0, 257)


@kernel(steps=1)
def poly(x: Scalar, y: Mutable[Scalar]):
    y = ((0.1 * x + 2.5e-3) * x - 1.75) * x + M.exp(x * 0.5) * 0.1 + 3.141592653589793


def _build(target, directory, cache_dir, table):
    return hawk.build([poly], directory, targets=(target,), cache_dir=cache_dir, options={f"{target}.literal_table": table})


@pytest.mark.gpu
def test_a_device_build_with_the_table_compiles_and_names_the_table_in_its_source(tmp_path, cache_dir):
    _build("cuda", tmp_path / "on", cache_dir, True)
    _build("cuda", tmp_path / "off", cache_dir, False)
    assert "hawk_f64_literals" in (tmp_path / "on" / "poly.cu").read_text()
    assert "hawk_f64_literals" not in (tmp_path / "off" / "poly.cu").read_text()


@pytest.mark.gpu
def test_the_device_result_is_bit_identical_with_the_table(tmp_path, cache_dir):
    import cupy as cp

    got = []
    for tag, table in (("off", False), ("on", True)):
        bundle = _build("cuda", tmp_path / tag, cache_dir, table)
        x, y = cp.asarray(X), cp.zeros(len(X))
        hawk.plan(hawk.load(bundle.directory, "poly"), hawk.DeviceKernel, npartitions=1).run(x=x, y=y)
        got.append(cp.asnumpy(y))
    np.testing.assert_array_equal(*got)
    assert np.any(got[0] != 0.0)
