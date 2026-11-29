# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The ``metal`` target through ``build_bundle``.

A metal row enters the manifest (``entry="device"``, format ``msl``) although hawk does not compile it: eagle's
Metal backend compiles the ``.metal`` source when it loads the bundle. Rows:

* **metal-only** — ``<name>.metal``, ``<name>.json`` (float32, exec target ``device``) and the manifest, whose
  entry names the ``.metal`` file with format ``msl``; no ``.embedded.json``;
* **host + metal** — one sidecar with both exec targets; the manifest's entry is the device unit;
* **modes** — a metal build in float64 is refused by name before anything is built;
* **one device row** — ``cuda`` and ``metal`` in one bundle are refused by name (one device entry per kernel);
* **plugins** — a metal unit's plugin carries ``device_backend == "metal"`` beside its device function.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import _kernels as K
import pytest

from hawk.artifact import build_bundle, plugins, reset_unit_memo
from hawk.ir import HawkError
from hawk.targets import TARGETS

METAL = next(t for t, row in TARGETS.items() if row.format == "msl")
HOST = next(t for t, row in TARGETS.items() if row.entry == "host")
CUDA = next(t for t, row in TARGETS.items() if row.format == "ptx")


@pytest.fixture(autouse=True)
def fresh():
    reset_unit_memo()
    yield
    reset_unit_memo()


def test_a_metal_unit_enters_the_manifest(tmp_path):
    bundle = build_bundle([K.drag], tmp_path, mode="float32", targets=(METAL,))
    names = sorted(p.name for p in tmp_path.iterdir() if not p.name.startswith("."))
    assert "drag.metal" in names and "drag.json" in names and "manifest.json" in names
    assert not any(n.endswith(".embedded.json") for n in names)
    entry, = bundle.manifest["plugins"]
    assert (entry["artifact"], entry["format"], entry["sidecar"]) == ("drag.metal", "msl", "drag.json")
    sidecar = json.loads((tmp_path / "drag.json").read_text())
    assert sidecar["scalar_type"] == "float32" and sidecar["exec_targets"] == ["device"]
    assert "kernel void drag(" in (tmp_path / "drag.metal").read_text()


def test_host_and_metal_share_one_sidecar(tmp_path):
    bundle = build_bundle([K.drag], tmp_path, mode="float32", targets=(HOST, METAL))
    entry, = bundle.manifest["plugins"]
    assert entry["format"] == "msl"
    sidecar = json.loads((tmp_path / "drag.json").read_text())
    assert sorted(sidecar["exec_targets"]) == ["device", "host"] and sidecar["host_entry"] == "drag_host"


def test_a_float64_metal_build_is_refused_by_name(tmp_path):
    with pytest.raises(HawkError, match=r"'metal' builds float32 only.*mode='float32'"):
        build_bundle([K.drag], tmp_path, mode="float64", targets=(METAL,))
    assert not any(tmp_path.iterdir())


def test_two_device_rows_are_refused_by_name(tmp_path):
    with pytest.raises(HawkError, match=r"'cuda' and 'metal' are both device targets"):
        build_bundle([K.drag], tmp_path, mode="float32", targets=(CUDA, METAL))


def test_a_metal_plugin_names_its_backend(tmp_path):
    bundle = build_bundle([K.drag], tmp_path, mode="float32", targets=(METAL,))
    seen = []

    def loader(manifest):
        seen.append(manifest)
        return {"drag": SimpleNamespace(fn=SimpleNamespace(kernel=SimpleNamespace(ptr=1234)))}

    plugin = plugins(bundle, device_loader=loader)["drag"]
    assert seen == [bundle.manifest_path]
    assert (plugin.device_function, plugin.device_backend) == (1234, "metal")
