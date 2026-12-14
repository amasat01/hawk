# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``BoundPlan.entry_reports()``: the figures the library reports for a plan's device function. A host plan has no device
function, so every figure is zero; a device plan reports what the driver gave the compiled entry."""

from __future__ import annotations

import numpy as np
import pytest

import hawk
from hawk import HawkError, Mutable, Scalar
from hawk.artifact import build_bundle

FIGURES = {
    "flags",
    "regs",
    "max_threads",
    "persist_regs",
    "persist_max_threads",
    "local_bytes",
    "shared_bytes",
    "const_bytes",
}


def _scale(x: Scalar, y: Mutable[Scalar]):
    y = 2.0 * x


def _plan(tmp_path, cache_dir, target):
    kernel = hawk.kernel(_scale)
    bundle = build_bundle(
        [kernel],
        tmp_path,
        targets=(target,),
        cache_dir=cache_dir,
        options={"host.profile": "native"},
    )
    loaded = hawk.load(bundle.directory, kernel.name)
    return hawk.plan(loaded, hawk.DeviceKernel if target == "cuda" else hawk.HostTeam)


def test_a_host_plan_reports_every_figure_as_zero(tmp_path, cache_dir):
    bound = _plan(tmp_path, cache_dir, "host").bind(x=np.zeros(4), y=np.zeros(4))
    assert bound.entry_reports() == dict.fromkeys(FIGURES, 0)


def test_the_report_is_a_copy_the_caller_may_change(tmp_path, cache_dir):
    bound = _plan(tmp_path, cache_dir, "host").bind(x=np.zeros(4), y=np.zeros(4))
    bound.entry_reports()["regs"] = 99
    assert bound.entry_reports()["regs"] == 0


def test_a_closed_plan_refuses_the_report(tmp_path, cache_dir):
    bound = _plan(tmp_path, cache_dir, "host").bind(x=np.zeros(4), y=np.zeros(4))
    bound.close()
    with pytest.raises(HawkError, match=r"this plan is closed"):
        bound.entry_reports()


@pytest.mark.gpu
def test_a_device_plan_reports_the_registers_and_threads_of_its_entry(
    tmp_path, cache_dir
):
    x = hawk.asarray(np.arange(8.0), device="cuda:0")
    y = hawk.zeros(8, device="cuda:0")
    report = _plan(tmp_path, cache_dir, "cuda").bind(x=x, y=y).entry_reports()
    assert set(report) == FIGURES
    assert report["flags"] & 1 and report["regs"] > 0 and report["max_threads"] > 0
