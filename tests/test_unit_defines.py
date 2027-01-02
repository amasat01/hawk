# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The defines a unit needs are the library's to state per target, and the build hands each target's request its own.

The libraries lower for real and no compiler runs: the build call of every backend is replaced by one that records its request.
"""

from __future__ import annotations

import importlib

import pytest
from _unit_sidecar import lowered_job
from test_host_interchange import oscillator

from hawk import backends
from hawk.build_settings import BuildSettings

build = importlib.import_module("hawk.artifact.build")
pytest.importorskip("_aerie")
try:
    backends.serving("host")
    backends.serving("cuda")
except Exception as why:  # a library of the build is not at hand
    pytest.skip(
        f"the host and device backends are not available: {why}", allow_module_level=True
    )

#: The define the device library states for an until-done kernel built with fast entries.
FAST_ENTRIES = "HAWK_FAST_ENTRIES=1"


def asks_of_a_build(monkeypatch, tmp_path, targets):
    """``{target id: the build ask the merge made for it}`` for ``oscillator`` built with fast entries and the user's define
    ``USER=1``."""
    seen = {}

    def record(self, ask, root):
        seen[ask["key"]] = ask
        return {
            "key": "k",
            "hit": True,
            "seconds": 0.0,
            "artifact": "a",
            "source": "s",
            "format": "f",
        }

    monkeypatch.setattr(backends.Backend, "build", record)
    job, answers = lowered_job(
        oscillator,
        targets=targets,
        root=tmp_path,
        defines=("USER=1",),
        settings=BuildSettings(fast_entries=True),
    )
    build._run_builds(job, answers)
    return seen


@pytest.mark.parametrize("targets", [("host", "cuda"), ("cuda",)])
def test_the_device_build_ask_carries_the_define_the_lowering_states_after_the_users(
    monkeypatch, tmp_path, targets
):
    seen = asks_of_a_build(monkeypatch, tmp_path, targets)
    assert seen["cuda"]["defines"] == ["USER=1", FAST_ENTRIES]


def test_the_host_build_ask_of_a_host_and_device_build_carries_only_the_users_defines(
    monkeypatch, tmp_path
):
    seen = asks_of_a_build(monkeypatch, tmp_path, ("host", "cuda"))
    assert seen["host"]["defines"] == ["USER=1"]
