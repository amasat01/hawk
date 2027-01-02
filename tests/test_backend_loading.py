# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A library folder is found, loaded or refused by name, and the libraries are isolated from one another.

The rows use the real library folders the machine finds (installed entry points or ``HAWK_BACKEND_PATH``) and folders written under ``tmp_path``: a
third-party folder, a folder with a malformed or incomplete manifest, a library of another door version, a file that is no
library. A refusal names the folder and the member. The libraries' own isolation (each one's facts, in a folder holding only
itself) is the binding's ``test_sideways.py``; these rows are the same property read through hawk's search list.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import hawk
from hawk import backends
from _unit_sidecar import build_key
from hawk.errors import HawkError

SUFFIX = "dylib" if sys.platform == "darwin" else "so"
TPU_ROW = {
    "request": "tpu",
    "about": "a third-party accelerator",
    "entry": "device",
    "format": "host",
}


def _installed_folders() -> list:
    """The library folders this machine finds: those distributions declare as entry points, then those of the search variable."""
    declared = [
        Path(point.dist.locate_file(point.value))
        for point in backends.metadata.entry_points(group=backends.ENTRY_POINT_GROUP)
    ]
    named = [
        Path(p) for p in os.environ.get(backends.SEARCH_ENV, "").split(os.pathsep) if p
    ]
    return declared + named


#: ``{name: folder}`` of the real libraries, read once at import: the ``searched`` fixture hides the entry points from hawk for
#: the length of a test, and a machine may find its libraries either way.
REAL_FOLDERS = {
    json.loads((f / "aerie.json").read_text())["name"]: f for f in _installed_folders()
}


def real_folders() -> dict:
    """``{name: folder}`` of the real library folders, however this machine finds them."""
    return REAL_FOLDERS


#: Names the folder that holds the loader's fixture libraries: the binding build of the library repository (``binding/build``).
FIXTURES_ENV = "AERIE_FIXTURES"


def fixture_library(stem: str) -> Path:
    """The library ``<stem>.<suffix>``, ``stem`` a path under the folder :data:`FIXTURES_ENV` states. A row is skipped where no
    folder is stated; a stated folder that lacks the library fails it."""
    stated = os.environ.get(FIXTURES_ENV, "")
    if not stated:
        pytest.skip(f"{FIXTURES_ENV} states no folder of fixture libraries")
    library = Path(stated) / f"{stem}.{SUFFIX}"
    assert library.is_file(), f"{FIXTURES_ENV}={stated} holds no {library.name}"
    return library


@pytest.fixture
def searched(monkeypatch):
    """Point the search list at the folders a test names; nothing installed is read."""
    monkeypatch.setattr(backends.metadata, "entry_points", lambda group: [])

    def point(*folders):
        monkeypatch.setenv(
            backends.SEARCH_ENV, os.pathsep.join(str(f) for f in folders)
        )
        backends.forget()

    yield point
    monkeypatch.undo()
    backends.forget()


def ask(backend, tmp_path) -> dict:
    """The machine answer of ``backend`` for its first target."""
    target = next(iter(backend.targets))
    return backend.machine(
        {
            "target": target,
            "options": {},
            "opt_level": "",
            "root": str(tmp_path / "store"),
        }
    )


def copied(tmp_path, name, *, library=None):
    """A copy of the real cpu folder as the third-party folder ``name`` (library file renamed to match)."""
    source = real_folders()["cpu"]
    folder = tmp_path / name
    shutil.copytree(source, folder)
    manifest = json.loads((folder / "aerie.json").read_text())
    manifest["name"] = name
    (folder / "aerie.json").write_text(json.dumps(manifest))
    for stale in folder.glob("libaerie_*"):
        stale.rename(folder / f"libaerie_{name}.{SUFFIX}")
    if library is not None:
        shutil.copy(library, folder / f"libaerie_{name}.{SUFFIX}")
    return folder


def test_a_manifest_that_is_not_json_is_refused_naming_the_file(tmp_path, searched):
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "aerie.json").write_text("{not json")
    searched(tmp_path / "bad")
    assert re.search(
        r"bad/aerie\.json: no readable aerie\.json",
        next(iter(backends.refused().values()), ""),
    )


def test_a_folder_without_a_manifest_is_refused_naming_the_file(tmp_path, searched):
    (tmp_path / "empty").mkdir()
    searched(tmp_path / "empty")
    assert re.search(
        r"empty/aerie\.json: no readable aerie\.json",
        next(iter(backends.refused().values()), ""),
    )


@pytest.mark.parametrize("drop", ["request", "about", "entry", "format"])
def test_a_target_row_missing_a_member_is_refused_naming_the_folder_and_the_member(
    tmp_path, searched, drop
):
    folder = copied(tmp_path, "rowless")
    manifest = json.loads((folder / "aerie.json").read_text())
    del manifest["targets"][0][drop]
    (folder / "aerie.json").write_text(json.dumps(manifest))
    searched(folder)
    assert re.search(
        rf"rowless/aerie\.json: target .* lacks {drop}",
        next(iter(backends.refused().values()), ""),
    )


def test_a_folder_without_its_library_is_refused_naming_the_backend_the_folder_and_the_file(
    tmp_path, searched
):
    folder = copied(tmp_path, "hollow")
    next(folder.glob("libaerie_*")).unlink()
    searched(folder)
    with pytest.raises(
        HawkError,
        match=rf"the hollow backend at .*hollow holds no libaerie_hollow\.{SUFFIX}",
    ):
        ask(backends.serving("host"), tmp_path)


def test_a_third_backend_found_by_path_is_listed_with_its_name_and_target_and_answers_as_itself(
    tmp_path, searched
):
    # the reference is the fixture's own source (the binding's fixture/third.c): it states the name third, serves the target
    # tpu, answers the machine it states and refuses an ask whose options name refuse
    folder = fixture_library("third/libaerie_third").parent
    searched(folder)
    assert "tpu" in backends.targets()
    third = backends.serving("tpu")
    assert (third.name, list(third.targets)) == ("third", ["tpu"])
    assert ask(third, tmp_path) == {
        "key": "third",
        "stated": {"backend": "third"},
        "tools_absent": "this backend builds nothing",
    }
    refusing = {
        "target": "tpu",
        "options": {"refuse": True},
        "opt_level": "",
        "root": str(tmp_path),
    }
    with pytest.raises(
        HawkError,
        match=r"^the third backend refuses machine: .*third: the asked options name no machine this backend builds on",
    ) as refused:
        third.machine(refusing)
    assert refused.value.code == "bad_request"


def test_a_copied_library_under_another_manifest_name_is_refused_naming_both_names(
    tmp_path, searched
):
    searched(copied(tmp_path, "renamed"))
    with pytest.raises(
        HawkError,
        match=r"renamed.*cannot be opened: open: .*libaerie_renamed\.\w+ states the name cpu, its manifest renamed",
    ):
        ask(backends.serving("host"), tmp_path)


def test_a_library_of_another_door_version_is_refused_by_name_with_its_folder(
    tmp_path, searched
):
    other = fixture_library("abi1/libaerie_abi1")
    searched(copied(tmp_path, "oldabi", library=other))
    with pytest.raises(
        HawkError,
        match=r"oldabi.*cannot be opened: open: the library speaks backend door 1, this binding speaks \d+; install the backend of this binding's release",
    ):
        ask(backends.serving("host"), tmp_path)


def test_a_library_without_the_entry_symbol_is_refused_by_name_with_its_folder_and_the_symbol(
    tmp_path, searched
):
    other = fixture_library("libfixture_unit")
    searched(copied(tmp_path, "nosymbol", library=other))
    with pytest.raises(HawkError, match=r"nosymbol.*aerie_v1"):
        ask(backends.serving("host"), tmp_path)


def test_the_machine_of_a_library_is_the_same_with_the_other_library_in_the_search_list_or_not(
    tmp_path, searched
):
    folders = real_folders()
    searched(folders["cpu"])
    alone = ask(backends.serving("host"), tmp_path)
    searched(folders["cuda"], folders["cpu"])
    assert ask(backends.serving("host"), tmp_path) == alone
    assert (
        backends.serving("host").folder == folders["cpu"]
        and backends.serving("cuda").folder == folders["cuda"]
    )


def test_a_distribution_adding_a_target_changes_neither_the_other_targets_nor_the_key_of_a_build_for_them(
    tmp_path, searched, monkeypatch
):
    import _deployable as D

    folders = real_folders()
    searched(folders["cpu"])
    before = (list(backends.targets()), build_key([D.axpb], targets=("host",)))
    third = copied(tmp_path, "tpu_aerie")
    manifest = json.loads((third / "aerie.json").read_text())
    manifest["targets"] = [TPU_ROW]
    (third / "aerie.json").write_text(json.dumps(manifest))
    point = SimpleNamespace(
        value="x", dist=SimpleNamespace(locate_file=lambda value: third)
    )
    monkeypatch.setattr(
        backends.metadata,
        "entry_points",
        lambda group: [point] if group == backends.ENTRY_POINT_GROUP else [],
    )
    backends.forget()
    assert sorted(backends.targets()) == sorted([*before[0], "tpu"])
    assert build_key([D.axpb], targets=("host",)) == before[1]
    assert (
        backends.serving("tpu").folder == third
        and backends.serving("host").folder == folders["cpu"]
    )


def test_a_host_only_search_list_builds_and_refuses_the_device_target_by_name(
    tmp_path, searched
):
    import _deployable as D

    searched(real_folders()["cpu"])
    assert list(backends.targets()) == ["host"]
    bundle = hawk.build([D.axpb], tmp_path / "out", options=None)
    assert [a.name for a in bundle.artifacts] == ["axpb"]
    with pytest.raises(HawkError, match="target 'cuda' is served by no backend found"):
        hawk.build([D.axpb], tmp_path / "device", targets=("cuda",))


def test_a_broken_folder_in_the_search_list_never_breaks_a_call_for_a_library_that_is_fine(
    tmp_path, searched
):
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "aerie.json").write_text("{not json")
    searched(real_folders()["cpu"], tmp_path / "broken")
    assert ask(backends.serving("host"), tmp_path)["stated"]


def test_a_target_row_that_states_a_cut_is_refused_naming_the_member(
    tmp_path, searched
):
    """No target leads or follows another in a build of several: a row stating ``cut`` states a member no row has."""
    folder = copied(tmp_path, "cutting")
    manifest = json.loads((folder / "aerie.json").read_text())
    manifest["targets"][0]["cut"] = "leads"
    (folder / "aerie.json").write_text(json.dumps(manifest))
    searched(folder)
    assert re.search(
        r"cutting/aerie\.json: a target row states 'cut' \(the members are",
        next(iter(backends.refused().values()), ""),
    )


def test_an_unknown_manifest_key_is_refused_naming_the_key_and_the_file(
    tmp_path, searched
):
    folder = copied(tmp_path, "extra")
    manifest = json.loads((folder / "aerie.json").read_text())
    manifest["overrides"] = ["x"]
    (folder / "aerie.json").write_text(json.dumps(manifest))
    searched(folder)
    assert re.search(
        r"'overrides'.*aerie\.json|aerie\.json.*'overrides'",
        next(iter(backends.refused().values()), ""),
    )


@pytest.mark.parametrize("bad", ["Toy-X!", "", "9lives", "9x", "_-_", "x.y"])
def test_a_target_id_outside_the_grammar_is_refused_naming_it(tmp_path, searched, bad):
    """The id rule: an id is lowercased with each run of whitespace, dashes and underscores written as one dash and none at
    either end, and must then be a letter followed by letters, digits and dashes; anything else is refused naming the member."""
    folder = copied(tmp_path, "oddid")
    manifest = json.loads((folder / "aerie.json").read_text())
    manifest["targets"][0]["request"] = bad
    (folder / "aerie.json").write_text(json.dumps(manifest))
    searched(folder)
    assert re.search("request", next(iter(backends.refused().values()), ""))


@pytest.mark.parametrize("spelled", ["CUDA", " Cuda ", "cuda"])
def test_a_target_id_in_any_spelling_resolves_to_its_canonical_id(
    tmp_path, searched, spelled
):
    folder = copied(tmp_path, "spelt")
    manifest = json.loads((folder / "aerie.json").read_text())
    manifest["targets"] = [{**manifest["targets"][0], "request": spelled}]
    (folder / "aerie.json").write_text(json.dumps(manifest))
    searched(folder)
    assert list(backends.targets()) == ["cuda"]
    assert backends.serving(spelled).name == "spelt"
    assert backends.serving("CUDA") is backends.serving(" cuda ")


def test_a_caller_names_a_target_in_any_spelling_and_a_bad_name_is_refused_by_name(
    searched,
):
    searched(real_folders()["cpu"])
    assert backends.target_id(" HoSt ") == "host"
    assert (
        backends.target_id("Embedded_C")
        == backends.target_id(" embedded--c ")
        == "embedded-c"
    )
    assert backends.target_id("embeddedc") == "embeddedc"
    from hawk.targets import TARGETS, machine

    assert TARGETS["HOST"].id == "host" and " Host " in TARGETS
    assert machine("Host") == machine("host")
    with pytest.raises(HawkError, match="'9x' is not a target id"):
        backends.target_id("9x")


@pytest.mark.parametrize("second", ["cuda", "CUDA"])
def test_a_manifest_stating_one_target_id_in_two_rows_is_refused_naming_the_id_and_the_folder(
    tmp_path, searched, second
):
    folder = copied(tmp_path, "twice")
    manifest = json.loads((folder / "aerie.json").read_text())
    manifest["targets"] = [
        {**manifest["targets"][0], "request": "cuda"},
        {**manifest["targets"][0], "request": second},
    ]
    (folder / "aerie.json").write_text(json.dumps(manifest))
    searched(folder)
    assert not backends.found()
    assert re.search(
        r"twice/aerie\.json.*'cuda'.*more than one row", backends.refused()[str(folder)]
    )


def test_two_folders_whose_ids_share_a_canonical_form_are_refused_by_name(
    tmp_path, searched
):
    first = copied(tmp_path, "first")
    second = copied(tmp_path, "second")
    for folder, spelled in ((first, "cuda"), (second, "CUDA")):
        manifest = json.loads((folder / "aerie.json").read_text())
        manifest["targets"][0]["request"] = spelled
        (folder / "aerie.json").write_text(json.dumps(manifest))
    searched(first, second)
    with pytest.raises(
        HawkError, match=r"target 'cuda' is served by both 'first' and 'second'"
    ):
        backends.found()


def test_a_folder_that_is_refused_is_listed_with_its_reason_and_named_when_a_target_it_would_serve_is_asked_for(
    tmp_path, searched
):
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "aerie.json").write_text("{not json")
    searched(real_folders()["cpu"], tmp_path / "broken")
    assert list(backends.found()) == ["cpu"]
    assert list(backends.refused()) == [str(tmp_path / "broken")]
    with pytest.raises(
        HawkError,
        match=r"target 'tpu' is served by no backend.*refused: .*broken/aerie\.json: no readable",
    ):
        backends.serving("tpu")


def test_a_found_backend_shows_its_name_beside_the_target_ids_it_serves():
    """The listing of :func:`hawk.backends.found` pairs each package with what a user writes as a target."""
    host = backends.host()
    assert f"name={host.name!r}" in repr(host)
    assert "targets=('host',)" in repr(backends.found()[host.name])


def test_found_names_each_backend_by_the_word_a_user_reads_and_never_by_its_machine_name(
    searched,
):
    """The embedded backend's machine name (its folder and library file) is ``embedded_c``; a user reads ``embedded-c``."""
    if "embedded_c" not in real_folders():
        pytest.skip("the backend that serves embedded-c is not installed here")
    searched(real_folders()["embedded_c"])
    assert list(backends.found()) == ["embedded-c"]
    assert backends.found()["embedded-c"] is backends.serving("embedded-c")
    assert backends.serving("embedded-c").name == "embedded-c"
