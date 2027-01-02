# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Finding the backend libraries a build calls: the search list, the manifest, the refusals by name."""

from __future__ import annotations

import dataclasses
import json
import os
from types import SimpleNamespace

import pytest

import hawk
from hawk import backends
from hawk.errors import HawkError, ToolchainAbsentError
from hawk.targets import TARGETS, Target

HOST_ROW = {"request": "host", "about": "for the CPU", "entry": "host", "format": "host"}
DEVICE_ROW = {"request": "cuda", "about": "builds for the GPU", "entry": "device", "format": "ptx"}


def write_aerie(folder, name, targets, **extra):
    """Write a backend folder holding a manifest (the library is not needed to be found); ``targets`` maps id to row."""
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {"name": name, "version": "0", "targets": list(targets.values()), **extra}
    (folder / "aerie.json").write_text(json.dumps(manifest))
    return folder


@pytest.fixture
def searched(monkeypatch):
    """Point the search list at the folders a test names; nothing installed is read."""
    monkeypatch.setattr(backends.metadata, "entry_points", lambda group: [])

    def point(*folders):
        monkeypatch.setenv(backends.SEARCH_ENV, os.pathsep.join(str(f) for f in folders))
        backends.forget()

    yield point
    backends.forget()


def test_a_backend_folder_named_by_the_environment_is_found(tmp_path, searched):
    searched(write_aerie(tmp_path / "cpu", "cpu", {"host": HOST_ROW}))
    assert list(backends.found()) == ["cpu"]
    assert backends.serving("host").name == "cpu"


def test_a_distribution_declares_a_folder_by_a_data_path(tmp_path, monkeypatch, searched):
    folder = write_aerie(tmp_path / "dist" / "data" / "cuda", "cuda", {"cuda": DEVICE_ROW})
    point = SimpleNamespace(value="data/cuda", dist=SimpleNamespace(locate_file=lambda value: tmp_path / "dist" / value))
    monkeypatch.setattr(backends.metadata, "entry_points", lambda group: [point] if group == backends.ENTRY_POINT_GROUP else [])
    backends.forget()
    assert backends.found()["cuda"].folder == folder


def test_a_target_nobody_serves_is_refused_by_name(tmp_path, searched):
    searched(write_aerie(tmp_path / "cpu", "cpu", {"host": HOST_ROW}))
    with pytest.raises(HawkError, match=r"target 'tpu' is served by no backend found.*host"):
        backends.serving("tpu")


def test_two_backends_serving_one_target_are_refused_by_name(tmp_path, searched):
    searched(write_aerie(tmp_path / "a", "a", {"host": HOST_ROW}), write_aerie(tmp_path / "b", "b", {"host": HOST_ROW}))
    with pytest.raises(HawkError, match=r"target 'host' is served by both 'a' and 'b'"):
        backends.found()


def test_a_manifest_that_names_python_wings_is_refused(tmp_path, searched):
    searched(write_aerie(tmp_path / "w", "w", {"host": HOST_ROW}, wings={"raptor": "x"}))
    assert "Python wing is refused" in next(iter(backends.refused().values()), "")


@pytest.mark.parametrize("drop", ["name", "version", "targets"])
def test_a_manifest_missing_a_member_is_refused_naming_it(tmp_path, searched, drop):
    folder = write_aerie(tmp_path / "m", "m", {"host": HOST_ROW})
    manifest = json.loads((folder / "aerie.json").read_text())
    del manifest[drop]
    (folder / "aerie.json").write_text(json.dumps(manifest))
    searched(folder)
    assert f"lacks {drop}" in next(iter(backends.refused().values()), "")


def test_the_targets_table_is_what_the_found_backends_serve(tmp_path, searched):
    searched(write_aerie(tmp_path / "cuda", "cuda", {"cuda": DEVICE_ROW}), write_aerie(tmp_path / "cpu", "cpu", {"host": HOST_ROW}))
    assert list(TARGETS) == ["cuda", "host"]
    assert TARGETS["cuda"].entry == "device" and TARGETS["host"].entry == "host"
    assert backends.host().name == "cpu"
    assert "tpu" not in TARGETS


def test_the_host_backend_is_the_library_the_roster_names_and_none_is_refused_by_name(tmp_path, searched):
    searched(write_aerie(tmp_path / "cuda", "cuda", {"cuda": DEVICE_ROW}), write_aerie(tmp_path / "cpu", "cpu", {"host": HOST_ROW}))
    assert backends.host() is backends.found()[backends._roster()[1]["host_backend"]]
    searched(write_aerie(tmp_path / "alone", "alone", {"cuda": DEVICE_ROW}))
    with pytest.raises(HawkError, match="the one backend a runtime enters by symbol: 0 are served"):
        backends.host()


def test_two_libraries_that_enter_host_memory_are_refused_by_the_roster_naming_both(tmp_path, searched):
    second = {**HOST_ROW, "request": "hostb"}
    searched(write_aerie(tmp_path / "a", "a", {"host": HOST_ROW}), write_aerie(tmp_path / "b", "b", {"hostb": second}))
    with pytest.raises(HawkError, match="two libraries enter host memory: a and b; remove one from the search path"):
        backends.host()


def test_a_machine_with_no_tools_is_stated_and_only_a_build_raises_toolchain_absent(tmp_path, searched, monkeypatch):
    searched(write_aerie(tmp_path / "aerie_cpu", "cpu", {"host": HOST_ROW}))
    given = {"key": "k", "stated": {"isa": "x"}, "tools_absent": "no compiler is installed"}
    monkeypatch.setattr(backends.Backend, "_call", lambda self, door, *args: given)
    backend = backends.serving("host")
    assert backend.machine({"target": "host"}) is given
    with pytest.raises(ToolchainAbsentError, match="cpu: no compiler is installed") as caught:
        backend.require_tools(given)
    assert caught.value.toolchain == "cpu"
    backend.require_tools({**given, "tools_absent": None})


def test_a_refusal_with_the_code_tool_absent_is_toolchain_absent(tmp_path, searched):
    searched(write_aerie(tmp_path / "aerie_cpu", "cpu", {"host": HOST_ROW}))
    refusal = ValueError("no compiler")
    refusal.code = "tool_absent"
    assert isinstance(backends.serving("host")._refused("build", refusal), ToolchainAbsentError)


def test_a_machine_answer_is_kept_as_given(tmp_path, searched, monkeypatch):
    searched(write_aerie(tmp_path / "cpu", "cpu", {"host": HOST_ROW}))
    given = {"key": "opaque", "stated": {"anything": [1, 2]}, "tools_absent": None}
    monkeypatch.setattr(backends.Backend, "_call", lambda self, door, *args: given)
    assert backends.serving("host").machine({"target": "host"}) is given


def test_a_build_for_an_unserved_target_is_refused_by_name_before_any_lowering(tmp_path, searched):
    import _deployable as D

    searched(write_aerie(tmp_path / "cpu", "cpu", {"host": HOST_ROW}))
    with pytest.raises(HawkError, match="target 'cuda' is served by no backend found"):
        hawk.build([D.axpb], tmp_path / "out", targets=("cuda",))


def test_a_search_again_keeps_the_backend_objects_it_found_before(tmp_path, searched):
    folder = write_aerie(tmp_path / "cpu", "cpu", {"host": HOST_ROW})
    searched(folder)
    before = backends.found()["cpu"]
    searched(folder)
    assert backends.found()["cpu"] is before


def test_a_served_target_states_what_it_builds_how_it_is_entered_and_its_format_and_no_cut():
    """A build of several targets lowers each from the same request, so no target leads another and none states a cut."""
    assert [f.name for f in dataclasses.fields(Target)] == ["id", "backend", "about", "entry", "format"]
