# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The builds of a unit's targets overlap, and a failure is raised in target order after every started build has finished.

The libraries lower for real and no compiler runs: the build call of every backend is replaced by one that waits or fails.
"""

from __future__ import annotations

import importlib
import threading

import pytest
from _unit_sidecar import lowered_job
from test_host_interchange import oscillator

from hawk import HawkError, backends

pytest.importorskip("_aerie")
try:
    backends.serving("host")
    backends.serving("cuda")
except Exception as why:  # a library of the build is not at hand
    pytest.skip(
        f"the host and device backends are not available: {why}", allow_module_level=True
    )

TARGETS = ("host", "cuda")
ANSWER = {
    "key": "k",
    "hit": True,
    "seconds": 0.0,
    "artifact": "a",
    "source": "s",
    "format": "f",
}


def build_all(tmp_path):
    """Lower ``oscillator`` for both targets and run the builds its merged answer asks for."""
    build = importlib.import_module("hawk.artifact.build")
    job, answers = lowered_job(oscillator, targets=TARGETS, root=tmp_path)
    return build._run_builds(job, answers)


def test_the_builds_of_the_two_targets_overlap(monkeypatch, tmp_path):
    meeting = threading.Barrier(2, timeout=10)

    def wait_for_the_other(self, ask, root):
        meeting.wait()  # a sequential build never lets the second start: the wait breaks
        return ANSWER

    monkeypatch.setattr(backends.Backend, "build", wait_for_the_other)
    assert len(build_all(tmp_path)) == 2


def test_the_first_failing_target_is_raised_after_both_builds_finished(
    monkeypatch, tmp_path
):
    finished = []

    def fail_on_the_host(self, ask, root):
        finished.append(self.name)
        if self.name == "cpu":
            raise HawkError("cpu: the compile failed")
        return ANSWER

    monkeypatch.setattr(backends.Backend, "build", fail_on_the_host)
    with pytest.raises(HawkError, match="^cpu: the compile failed"):
        build_all(tmp_path)
    assert len(finished) == 2
