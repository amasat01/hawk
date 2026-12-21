# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A bundle with a host target and a device target builds the device unit the device-only bundle builds.

The form of the device unit (a warp per lane for a wide value, a team of threads for a small eigen solve) is the device
library's choice for its own unit: a host target beside it changes the host unit only. The rows compare the device unit's
compiler figures (registers, stack, spill) in the two bundles, as the build's own record states them.
"""

from __future__ import annotations

import _wide_kernels as W
import pytest
from _linalg_kernels import eigh_values_kernel
from _oracle import sidecar_at
from conftest import cuda_target

from hawk import _ir
from hawk.artifact import build_bundle

pytestmark = pytest.mark.gpu

#: The context of the shared kernel builders.
CTX = _ir.new_context()

#: ``(kernel, scalar mode)``: a wide value the device form places a warp per lane, and an eigen solve of at most 32 rows the
#: device works with a team of threads.
CASES = {
    "matvec_in_vjp-float64": (W.CORPUS["matvec_in_vjp"].kernel, "float64"),
    "eigh_values32-float32": (eigh_values_kernel(CTX, 32), "float32"),
}


def _device_figures(kernel, mode, targets, directory, cache_dir) -> dict:
    """``{entry: {regs, stack_B, spill_store_B, spill_load_B}}`` of the device unit of ``kernel`` built for ``targets``."""
    bundle = build_bundle(
        [kernel], directory, mode=mode, targets=targets, cache_dir=cache_dir
    )
    return cuda_target(sidecar_at(bundle.directory, kernel.name))["figures"]


@pytest.mark.parametrize("case", sorted(CASES))
def test_a_host_target_beside_the_device_leaves_the_device_unit_as_the_device_only_bundle_builds_it(
    case, tmp_path, cache_dir
):
    """Oracle: the device-only bundle of the same kernel, built in the same process by the same compiler."""
    kernel, mode = CASES[case]
    alone = _device_figures(kernel, mode, ("cuda",), tmp_path / "alone", cache_dir)
    mixed = _device_figures(
        kernel, mode, ("host", "cuda"), tmp_path / "mixed", cache_dir
    )
    assert mixed == alone
