# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The C target through ``hawk.build``: ``targets=("embedded-c",)`` alone and beside the native target.

A C unit is source for a build of the reader's own: eagle never loads it, so a build for ``c`` alone has no manifest and no
library, and a build beside ``host`` lists ``host`` only in its manifest.
"""

from __future__ import annotations

import _kernels as K

import hawk
from hawk.embedded import export

C_FILES = [".hawk_stamp", "drag.c", "drag.embedded.json", "drag.h"]


def _names(directory):
    return sorted(p.name for p in directory.iterdir())


def test_a_build_for_c_alone_writes_the_three_files_and_the_stamp_and_no_manifest(tmp_path, cache_dir):
    bundle = hawk.build([K.drag], tmp_path, targets=("embedded-c",), cache_dir=cache_dir)
    assert _names(tmp_path) == C_FILES
    assert bundle.manifest is None and bundle.manifest_path is None
    entry = bundle.artifacts[0].entries["embeddedc"]
    assert (entry.artifact, entry.source) == (tmp_path / "drag.c", tmp_path / "drag.h")


def test_a_build_for_c_alone_writes_the_bytes_export_writes(tmp_path, cache_dir):
    hawk.build([K.drag], tmp_path / "build", targets=("embedded-c",), cache_dir=cache_dir)
    exported = export(K.drag, tmp_path / "export", cache_dir=cache_dir)
    for name in ("drag.c", "drag.h", "drag.embedded.json"):
        assert (tmp_path / "build" / name).read_bytes() == (exported.directory / name).read_bytes()


def test_a_build_beside_host_keeps_the_manifest_to_the_loadable_targets(tmp_path, cache_dir):
    bundle = hawk.build([K.drag], tmp_path, targets=("host", "embedded-c"), cache_dir=cache_dir)
    assert bundle.manifest["exec_targets"] == ["host"]
    assert set(bundle.artifacts[0].entries) == {"host", "embeddedc"}
    assert {"drag.c", "drag.h", "drag.embedded.json", "manifest.json"} <= set(_names(tmp_path))
    assert [plugin["format"] for plugin in bundle.manifest["plugins"]] == ["host"]


def test_the_single_kernel_door_returns_the_c_entry_too(tmp_path, cache_dir):
    artifact = hawk.artifact.build(K.drag, tmp_path, targets=("host", "embedded-c"), cache_dir=cache_dir)
    assert set(artifact.entries) == {"host", "embeddedc"}
    only = hawk.artifact.build(K.drag, tmp_path / "c_only", targets=("embedded-c",), cache_dir=cache_dir)
    assert set(only.entries) == {"embeddedc"} and only.library is None


def test_a_second_build_of_the_same_unit_runs_no_compiler(tmp_path, cache_dir):
    hawk.build([K.drag], tmp_path / "first", targets=("embedded-c",), cache_dir=cache_dir)
    again = hawk.build([K.drag], tmp_path / "second", targets=("embedded-c",), cache_dir=cache_dir)
    assert again.artifacts[0].entries["embeddedc"].hit


def test_a_default_build_makes_no_c_unit(tmp_path, cache_dir):
    hawk.build([K.drag], tmp_path, cache_dir=cache_dir)
    assert "drag.c" not in _names(tmp_path)


def test_a_set_of_two_kernels_writes_each_unit_s_files(tmp_path, cache_dir):
    bundle = hawk.build([K.drag, K.scale], tmp_path, targets=("embedded-c",), cache_dir=cache_dir)
    assert {"drag.c", "drag.h", "scale.c", "scale.h"} <= set(_names(tmp_path))
    assert [a.name for a in bundle.artifacts] == ["drag", "scale"]


def test_a_deploy_runs_what_a_library_holds_and_refuses_a_source_target_by_name(tmp_path, cache_dir):
    import pytest

    import hawk
    from hawk.errors import HawkError

    with pytest.raises(HawkError, match="writes source for a build of your own"):
        hawk.deploy(K.drag, targets=("embedded-c",), cache_dir=cache_dir)
    assert "embeddedc" not in hawk.plans._targets_here(None)
