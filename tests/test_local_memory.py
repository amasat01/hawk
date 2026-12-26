# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The local memory one thread of a device unit holds is recorded in the sidecar as the device library states it.

The library refuses a unit past the device's per-thread limit by name (its own tests, with fake tools); here the sidecar of a
real device build carries the record the runtime reads at bind.
"""

from __future__ import annotations

from _linalg_kernels import lu_kernel
from conftest import cuda_target, sidecar_of

import hawk
from hawk import _ir
from hawk.build_settings import BuildSettings

#: The device's per-thread local memory limit the card states (512 KB).
LOCAL_LIMIT_B = 512 * 1024


def test_a_team_form_matrix_holds_no_per_thread_frame_and_the_sidecar_states_the_limit(
    tmp_path, cache_dir
):
    bundle = hawk.build(
        [lu_kernel(_ir.new_context(), 71)],
        tmp_path,
        targets=("cuda",),
        cache_dir=cache_dir,
    )
    measured = cuda_target(sidecar_of(bundle, "la_lu_71"))["measured"]
    assert measured["local_limit"] == LOCAL_LIMIT_B and measured["local_source"] in (
        "ptx",
        "ptxas",
    )
    assert (
        0 <= measured["local_bytes"] < LOCAL_LIMIT_B // 8
    )  # the matrix lives in team scratch


def test_a_wide_value_placed_in_a_plane_holds_no_local_frame_and_the_thread_form_keeps_it(
    tmp_path, cache_dir, monkeypatch
):
    from _wide_kernels import fill_mask

    # The frame is the assembler's: the front end keeps a wide value in virtual registers and only the assembler
    # spills it, so the builds name a real architecture and the record must come from the assembler.
    monkeypatch.setenv("HAWK_CUDA_ARCH", "sm_70")

    placed = hawk.build(
        [fill_mask], tmp_path / "auto", targets=("cuda",), cache_dir=cache_dir
    )
    pinned = hawk.build(
        [fill_mask],
        tmp_path / "thread",
        targets=("cuda",),
        cache_dir=tmp_path / "cache",
        settings=BuildSettings(wide_form="thread"),
    )
    assert cuda_target(sidecar_of(placed, "fill_mask"))["measured"]["local_bytes"] == 0
    kept = cuda_target(sidecar_of(pinned, "fill_mask"))["measured"]
    assert kept["local_source"] == "ptxas"
    assert kept["local_bytes"] > 0  # the 512-wide value in one thread
