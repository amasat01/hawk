# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The page ``docs/content/reference/build-settings.md``: the committed file is what ``docs/generate/gen_build_settings.py``
writes, it names every field of ``BuildSettings``, and the description keys it lists are the keys a backend states: every key a
live description holds is on the page, the keys of a plain kernel are the ones the page marks, and where the description schema
file is at hand the page lists exactly its members. A key added to the code or by a backend turns a test here red."""

from __future__ import annotations

import dataclasses
import importlib
import json
import os
import pathlib
import sys

import pytest

import hawk
from hawk import Mutable, Param, Scalar
from hawk.artifact import describe
from hawk.build_settings import BuildSettings

REPO = pathlib.Path(__file__).resolve().parents[1]
GENERATE = REPO / "docs" / "generate"
PAGE = REPO / "docs" / "content" / "reference" / "build-settings.md"

# A copy of the suite without the docs folder (a run from the installed package) has no generator to compare with.
if not (GENERATE / "gen_build_settings.py").is_file():
    pytest.skip("needs the repository's docs/generate scripts", allow_module_level=True)

sys.path.insert(0, str(GENERATE))
gen_build_settings = importlib.import_module("gen_build_settings")


def _rows(section: str) -> list[list[str]]:
    """The cells of each table row under the heading ``section`` of the committed page."""
    text = PAGE.read_text().split(f"## {section}\n", 1)[1].split("\n## ", 1)[0]
    return [
        [cell.strip() for cell in line.strip("|").split(" | ")]
        for line in text.splitlines()
        if line.startswith("| `")
    ]


def _keys(section: str) -> set[str]:
    """The keys in the first column of the table under ``section``."""
    return {row[0].strip("`") for row in _rows(section)}


@hawk.kernel
def _plain(x: Scalar, a: Param, y: Mutable[Scalar]):
    y = a * x


def _described(kernel) -> dict:
    return describe([kernel], targets=("host",))[kernel.name]


def test_the_committed_page_is_what_the_generator_writes():
    assert PAGE.read_text() == gen_build_settings.build(), (
        "docs/content/reference/build-settings.md is stale; regenerate it with: python docs/generate/gen_build_settings.py"
    )


def test_the_page_lists_every_field_of_build_settings():
    assert _keys("Build settings") == {
        f.name for f in dataclasses.fields(BuildSettings)
    }


def test_every_key_of_a_live_description_is_on_the_page():
    kernels = [
        _plain,
        hawk.Kernel("plain_vjp", hawk.diff.vjp(_plain, wrt=("x",))),
        hawk.Kernel("plain_jvp", hawk.diff.jvp(_plain, wrt=("x",))),
    ]
    listed = _keys("The description of a unit")
    for kernel in kernels:
        missing = set(_described(kernel)) - listed
        assert not missing, (
            f"the description of {kernel.name} has keys the page does not list: {sorted(missing)}"
        )


def test_the_keys_a_plain_kernel_states_are_the_ones_the_page_marks():
    marked = {
        row[0].strip("`")
        for row in _rows("The description of a unit")
        if row[1] == "yes"
    }
    assert set(_described(_plain)) == marked


def test_every_key_of_a_target_record_is_on_the_page():
    record = _described(_plain)["targets"]["host"]
    assert set(record) <= _keys("The record of one target")


def _schema() -> dict:
    named = os.environ.get("HAWK_SIDECAR_SCHEMA")
    path = (
        pathlib.Path(named)
        if named
        else pathlib.Path(os.environ.get("HAWK_RAPTOR_SRC", ""))
        / "docs/schemas/description-v2.schema.json"
    )
    if not path.is_file():
        pytest.skip(
            f"the description schema file {path} is absent: no raptor source tree ($HAWK_RAPTOR_SRC)"
        )
    return json.loads(path.read_text())


def test_the_page_lists_exactly_the_members_of_the_description_schema():
    schema = _schema()
    assert _keys("The description of a unit") == set(schema["properties"]) - {
        "schema_version"
    }
    assert _keys("The record of one target") == set(
        schema["$defs"]["target"]["properties"]
    )
