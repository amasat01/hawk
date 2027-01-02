# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``hawk.artifact.reset`` removes what the store wrote and refuses a root it did not mark, through the backends' store door."""

from __future__ import annotations

import pytest

import hawk.artifact as artifact
from hawk.errors import HawkError

MARKER = '{"format":"aerie-store","version":1}'


def test_a_root_without_the_store_marker_is_refused_by_name_and_left_as_it_was(tmp_path):
    (tmp_path / "deploy" / "abc").mkdir(parents=True)
    (tmp_path / "deploy" / "abc" / "unit.so").write_text("kept")
    with pytest.raises(HawkError, match=r"holds no store\.json.*nothing was removed; delete an old cache folder by hand"):
        artifact.reset(tmp_path)
    assert (tmp_path / "deploy" / "abc" / "unit.so").read_text() == "kept"


def test_a_marked_root_loses_the_folders_of_the_store_and_keeps_every_other_file(tmp_path):
    (tmp_path / "store.json").write_text(MARKER)
    (tmp_path / "builds" / "key").mkdir(parents=True)
    (tmp_path / "builds" / "key" / "published.json").write_text("{}")
    (tmp_path / "notes.txt").write_text("mine")
    artifact.reset(tmp_path)
    assert not (tmp_path / "builds").exists()
    assert (tmp_path / "notes.txt").read_text() == "mine"


def test_a_root_that_does_not_exist_is_reset_without_being_made(tmp_path):
    artifact.reset(tmp_path / "absent")
    assert not (tmp_path / "absent").exists()
