# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The C target is built alone, as source: ``hawk.embedded.export`` writes it, and a build of a stored library refuses it by name.

A C unit is source for a build of the reader's own: eagle never loads it, so the plan builds it alone and no library or
published record holds it.
"""

from __future__ import annotations

import _kernels as K
import pytest

import hawk
from hawk.embedded import export
from hawk.errors import HawkError


def _names(directory):
    return sorted(p.name for p in directory.iterdir())


def test_a_build_asked_for_the_c_target_alone_is_refused_by_name_and_writes_nothing(
    tmp_path, cache_dir
):
    with pytest.raises(HawkError, match="'embedded-c' is built alone, as source"):
        hawk.build([K.drag], tmp_path, targets=("embedded-c",), cache_dir=cache_dir)
    assert _names(tmp_path) == []


def test_a_build_asked_for_the_c_target_beside_host_is_refused_by_name(
    tmp_path, cache_dir
):
    with pytest.raises(
        HawkError, match="built alone, as source, and a build of it is not published"
    ):
        hawk.build(
            [K.drag], tmp_path, targets=("host", "embedded-c"), cache_dir=cache_dir
        )
    with pytest.raises(
        HawkError, match="built alone, as source, and a build of it is not published"
    ):
        hawk.artifact.build_one(
            K.drag, tmp_path, targets=("host", "embedded-c"), cache_dir=cache_dir
        )


def test_a_source_build_asked_for_the_c_target_beside_host_is_refused_by_name_and_writes_nothing(
    tmp_path, cache_dir
):
    from hawk.artifact import build_source

    with pytest.raises(
        HawkError,
        match="'embedded-c' is built alone, as source, and cannot be asked for with 'host'",
    ):
        build_source(
            K.drag, tmp_path, targets=("host", "embedded-c"), cache_dir=cache_dir
        )
    assert _names(tmp_path) == []


def test_the_plan_of_a_source_build_states_its_steps_and_linker_and_no_stored_build():
    assert hawk.backends._plan(("embedded-c",)) == {
        "steps": [
            {
                "target": "embedded-c",
                "aerie": "embedded_c",
                "backend": "embedded-c",
                "companions": [],
                "follows": None,
            }
        ],
        "linker": "embedded_c",
        "linker_backend": "embedded-c",
        "loads": None,
        "loads_backend": None,
        "alone": [],
        "stored": False,
    }
    assert hawk.backends._plan(("host",))["stored"] is True


def test_a_source_build_asked_for_a_linked_target_is_refused_by_name(
    tmp_path, cache_dir
):
    from hawk.artifact import build_source

    with pytest.raises(
        HawkError,
        match="'host' is linked into a library and published as a stored build",
    ):
        build_source(K.drag, tmp_path, targets=("host",), cache_dir=cache_dir)


def test_a_second_export_of_the_same_unit_runs_no_compiler(tmp_path, cache_dir):
    export(K.drag, tmp_path / "first", cache_dir=cache_dir)
    before = hawk.artifact.cache_stats(cache_dir)["embedded-c"]
    export(K.drag, tmp_path / "second", cache_dir=cache_dir)
    after = hawk.artifact.cache_stats(cache_dir)["embedded-c"]
    assert after["tool_runs"] == before["tool_runs"] and after["hits"] > before["hits"]


def test_an_export_writes_the_three_files_and_nothing_else(tmp_path, cache_dir):
    export(K.drag, tmp_path, cache_dir=cache_dir)
    assert _names(tmp_path) == ["drag.c", "drag.embedded.json", "drag.h"]


def test_a_default_build_makes_no_c_unit(tmp_path, cache_dir):
    hawk.build([K.drag], tmp_path, cache_dir=cache_dir)
    assert "drag.c" not in _names(tmp_path)


def test_a_deploy_runs_what_a_library_holds_and_refuses_a_source_target_by_name(
    tmp_path, cache_dir
):
    import pytest

    import hawk
    from hawk.errors import HawkError

    with pytest.raises(HawkError, match="writes source for a build of your own"):
        hawk.deploy(K.drag, targets=("embedded-c",), cache_dir=cache_dir)
    assert "embedded-c" not in hawk.plans._targets_here(None)
