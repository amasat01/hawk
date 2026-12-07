# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The plan-time view of a sidecar states the fp64 op count of an automatic kernel under either spelling of its key."""

from __future__ import annotations

import pytest
from conftest import sidecar_of
from test_host_interchange import oscillator

from hawk.artifact import build_bundle, plan_view


@pytest.fixture(scope="module")
def bundle(tmp_path_factory, cache_dir):
    return build_bundle([oscillator], tmp_path_factory.mktemp("persist"), targets=("host",), cache_dir=cache_dir)


def test_the_plan_view_reads_the_fp64_op_count_under_either_key(bundle):
    """``plan_view`` carries ``fp64_ops_ir``, and reads a sidecar that still
    spells it ``ops_per_step`` the same."""
    sidecar = sidecar_of(bundle, "oscillator")
    want = sidecar["fp64_ops_ir"]
    assert plan_view(sidecar)["fp64_ops_ir"] == want
    old = {k: v for k, v in sidecar.items() if k != "fp64_ops_ir"}
    assert plan_view(dict(old, ops_per_step=want))["fp64_ops_ir"] == want
    assert "fp64_ops_ir" not in plan_view(old)
