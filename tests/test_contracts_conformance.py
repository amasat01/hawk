# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
"""The constants hawk keeps as its own copies (``hawk._contracts``) against every other home of the same values that exists.

hawk never imports the IR repository or the runtime for them, so the copies are checked here, at test time, by reading the
sources as text: the IR declaration (``rs/core/data/core.json`` of the IR checkout, named by ``HAWK_RAPTOR_SRC``) and the
runtime's C++ headers (``plugin/`` of the checkout named by ``HAWK_EAGLE_INCLUDE``). The by-value mirror sizes are also pinned
against what the built extension reports, in ``test_core_selfcheck.py``. A missing checkout fails the test: a skipped row proves
nothing.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

from hawk import _contracts

# reads the sibling checkouts beside the repository, which a wheel install does not carry
pytestmark = pytest.mark.repo_local


def _checkout(variable: str) -> Path:
    """The sibling checkout the environment names; the test fails, never skips, without it."""
    root = os.environ.get(variable)
    if not root or not Path(root).is_dir():
        pytest.fail(f"{variable} must name the sibling checkout this test reads (got {root!r})")
    return Path(root)


@pytest.fixture(scope="module")
def declared() -> dict:
    """The constants of the IR declaration."""
    path = _checkout("HAWK_RAPTOR_SRC") / "rs" / "core" / "data" / "core.json"
    return json.loads(path.read_text())["consts"]


def _header(name: str) -> str:
    return (_checkout("HAWK_EAGLE_INCLUDE") / "plugin" / name).read_text()


def _the(pattern: str, text: str, what: str) -> str:
    found = re.search(pattern, text)
    assert found, f"{what} is not in the runtime's headers"
    return found.group(1)


def test_the_schema_floor_is_the_declaration_s_and_the_runtime_s():
    roles = _header("roles.h")
    assert _contracts.SCHEMA_VERSION == int(_the(r"kPluginSchemaVersion = (\d+);", roles, "kPluginSchemaVersion"))


def test_the_schema_ceiling_hawk_writes_is_the_declaration_s_and_the_runtime_s(declared):
    roles = _header("roles.h")
    assert _contracts.MAX_SCHEMA_VERSION == declared["schema.MAX_SCHEMA_VERSION"]
    assert _contracts.MAX_SCHEMA_VERSION == int(_the(r"kPluginMaxSchemaVersion = (\d+);", roles, "kPluginMaxSchemaVersion"))


def test_the_schema_floor_is_the_declaration_s(declared):
    assert _contracts.SCHEMA_VERSION == declared["schema.SCHEMA_VERSION"]


def test_the_abi_tag_hawk_stamps_is_the_declaration_s_and_the_runtime_s(declared):
    assert _contracts.AETHER_ABI_VERSION == declared["schema.AETHER_ABI_V2"]
    assert _contracts.AETHER_ABI_VERSION == _the(r'#define EAGLE_AETHER_ABI_V2 "([^"]+)"', _header("gref_abi.h"), "EAGLE_AETHER_ABI_V2")


@pytest.mark.parametrize(
    ("name", "struct"),
    [
        ("GREF_MIRROR_SIZE", "GRefMirror"),
        ("SCALAR_HANDLE_SIZE", "ScalarHandle"),
        ("INT_HANDLE_SIZE", "IntHandle"),
        ("PARTITION_TRIPLE_SIZE", "PartitionTriple"),
    ],
)
def test_each_mirror_size_is_the_one_the_runtime_asserts(name, struct):
    asserted = _the(rf"static_assert\(sizeof\({struct}\) == (\d+),", _header("gref_layout.h"), f"sizeof({struct})")
    assert getattr(_contracts, name) == int(asserted)


def test_the_recognized_patterns_of_the_declaration_are_the_runtime_s(declared):
    block = _the(r"kRecognizedPatterns\[\] = \{([^}]*)\}", _header("roles.h"), "kRecognizedPatterns")
    runtime = set(re.findall(r'"([^"]+)"', block))
    assert runtime == set(declared["schema.BASE_PATTERNS"]) | {declared["schema.GRAPH_BLOCK_PATTERN"]}
