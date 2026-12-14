# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A plane the kernel declares but never uses (pruned from the compiled kernel, ``unused_planes`` in the sidecar) is accepted
and ignored on every path that binds it; a name the kernel never declared is refused by name."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import sidecar_of

import hawk
import hawk.runtime as rt
from hawk import HawkError, Mutable, Param, Scalar, Terminated
from hawk.artifact import build_bundle

N = 8


@hawk.kernel
def drops_a_plane(x: Scalar, spare: Scalar, y: Mutable[Scalar]):
    y = x + 1.0


@hawk.kernel
def counts_down(limit: Param, spare: Scalar, terminated: Terminated, x: Mutable[Scalar]):
    x = x + 1.0
    terminated = x >= limit


def _loaded(tmp_path):
    bundle = build_bundle([drops_a_plane], tmp_path, targets=("host",), options={"host.profile": "native"})
    meta = sidecar_of(bundle, drops_a_plane.name)
    return rt.load(bundle.directory, drops_a_plane.name, meta), meta


def test_the_sidecar_lists_the_declared_but_unused_plane(tmp_path):
    _loaded_kernel, meta = _loaded(tmp_path)
    assert meta["unused_planes"] == ["spare"]


def test_a_declared_unused_plane_is_ignored_and_an_undeclared_name_is_refused(tmp_path):
    kernel, _meta = _loaded(tmp_path)
    x, y, y_without = np.arange(float(N)), np.zeros(N), np.zeros(N)
    rt.run(kernel, x=x, spare=np.zeros(N), y=y)
    rt.run(kernel, x=x, y=y_without)
    np.testing.assert_array_equal(y, y_without)
    np.testing.assert_array_equal(y, x + 1.0)
    with pytest.raises(HawkError, match=r"\['grams'\] are not planes it declares"):
        rt.run(kernel, x=x, grams=np.zeros(N), y=y)
    with pytest.raises(HawkError, match=r"\['grams'\] are not planes it declares"):
        rt.run(kernel, x=x, spare=np.zeros(N), grams=np.zeros(N), y=y)


def test_a_declared_unused_plane_is_ignored_by_a_plan_a_bound_plan_and_a_graph_member():
    x = np.arange(float(N))
    wanted = x + 1.0
    deployed = hawk.deploy(drops_a_plane)
    y = np.zeros(N)
    deployed.run(x=x, spare=np.zeros(N), y=y)
    np.testing.assert_array_equal(y, wanted)
    y = np.zeros(N)
    bound = deployed.bind(x=x, spare=np.zeros(N), y=y)
    bound.launch()
    bound.wait()
    np.testing.assert_array_equal(y, wanted)
    y = np.zeros(N)
    graph = hawk.Graph().add(deployed.bind(x=x, spare=np.zeros(N), y=y), name="step").build()
    graph.launch()
    graph.synchronize()
    np.testing.assert_array_equal(y, wanted)
    with pytest.raises(HawkError, match=r"\['grams'\] are not planes it declares"):
        deployed.bind(x=x, grams=np.zeros(N), y=np.zeros(N))


def test_a_declared_unused_plane_is_ignored_by_simulate():
    runs = [hawk.simulate(hawk.deploy(counts_down), max_steps=10, limit=4.0, x=np.zeros(N), **extra) for extra in ({}, {"spare": np.zeros(N)})]
    np.testing.assert_array_equal(runs[1].x, runs[0].x)
    np.testing.assert_array_equal(runs[0].x, np.full(N, 4.0))
