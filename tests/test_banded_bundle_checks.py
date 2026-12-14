# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""What a banded build checks of its own output: no FP64 anywhere in it, and no register spills on the device.

The FP64 check reads the device object (the SASS of a CUBIN, else the opcodes of PTX) and refuses by name; it is held RED
against a planted FP64, so a check that finds nothing is not a blind one."""

from __future__ import annotations

import pytest
from conftest import device_spill_stores

import hawk
import hawk.math as m
from hawk.artifact import build_bundle


@hawk.kernel
def kq(x: hawk.Scalar, y: hawk.Scalar, out: hawk.Mutable[hawk.Scalar]):
    t = x * x * 0.5 + y
    out = m.exp(t) / (y + 1.5) - m.sin(x) * 0.25


@hawk.kernel
def stepping(x: hawk.Scalar, out: hawk.Mutable[hawk.Scalar]):
    acc = x
    for _k in range(16):
        acc = acc * 0.5 + m.sin(acc) * 0.25
    out = acc




@pytest.mark.gpu
@pytest.mark.parametrize("kernel", (kq, stepping), ids=lambda k: k.name)
def test_a_banded_device_build_has_no_fp64_and_no_spills(kernel, tmp_path):
    """The build itself refuses an FP64 instruction; the sidecar's figures of the device library say the frame does not spill."""
    bundle = build_bundle([kernel], tmp_path / kernel.name, mode="banded", targets=("cuda",), options={"host.profile": "native"})
    stores = device_spill_stores(bundle, kernel.name, tmp_path / kernel.name)
    assert stores and set(stores) == {0}, stores
