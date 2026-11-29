# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""What ``build`` builds when ``targets`` is not given: every row eagle enters that builds on this platform and
in the build's mode. On Linux that is ``cuda`` and ``host``, as before; on a Mac it is ``host``, and ``metal`` for
a float32 build (Metal has no float64, and there is no CUDA on macOS)."""

from __future__ import annotations

import json
import sys

import _kernels as K
import pytest

from hawk.artifact import build_bundle, reset_unit_memo
from hawk.targets import TARGETS, default_targets

HOST = next(t for t, row in TARGETS.items() if row.entry == "host")
CUDA = next(t for t, row in TARGETS.items() if row.format == "ptx")
METAL = next(t for t, row in TARGETS.items() if row.format == "msl")


@pytest.mark.parametrize("mode", ["float64", "float32"])
def test_linux_builds_cuda_and_host(monkeypatch, mode):
    monkeypatch.setattr(sys, "platform", "linux")
    assert default_targets(mode) == (CUDA, HOST)


def test_a_mac_builds_the_host_and_for_float32_metal(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    assert default_targets("float64") == (HOST,)
    assert default_targets("float32") == (HOST, METAL)


@pytest.mark.skipif(sys.platform != "darwin", reason="the Mac's defaults")
def test_a_default_float32_build_on_a_mac_carries_the_metal_unit(tmp_path):
    reset_unit_memo()
    bundle = build_bundle([K.drag], tmp_path, mode="float32")
    assert bundle.manifest["plugins"][0]["format"] == "msl"
    sidecar = json.loads((tmp_path / "drag.json").read_text())
    assert sorted(sidecar["exec_targets"]) == ["device", "host"]
