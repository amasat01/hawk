# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``hawk.frameworks.BRIDGES``: the list of certified bridges is true to the tree it is read from."""

from __future__ import annotations

import pkgutil
from pathlib import Path

import pytest

import hawk.frameworks as frameworks

TESTS = Path(__file__).parent


def test_every_certified_bridge_has_its_evidence_files_in_the_tree():
    for name, bridge in frameworks.BRIDGES.items():
        if bridge.state == "certified":
            assert bridge.evidence, f"{name} is certified and names no evidence"
            for file in bridge.evidence:
                assert (TESTS / file).is_file(), f"{name}: {file} is not in tests/"
        else:
            assert bridge.state == "foreseen" and not bridge.evidence, name


def test_every_bridge_module_is_in_the_list_as_certified():
    modules = {
        module.name
        for module in pkgutil.iter_modules(frameworks.__path__)
        if not module.name.startswith("_")
    }
    assert modules <= set(frameworks.BRIDGES)
    assert all(frameworks.BRIDGES[name].state == "certified" for name in modules)


def test_the_list_cannot_be_changed_by_a_caller():
    with pytest.raises(TypeError):
        frameworks.BRIDGES["numpy"] = frameworks.Bridge("certified", ())
