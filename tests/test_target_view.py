# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A unit as each target of its build sees it: the caller surface at the top of the description, overlaid by the members the
target's own plan states. A values-only eigen solve of 32 rows in float32 runs on a device as stages worked by teams and on the
host as one unit; each target's stage list is read from its own plan, and the host loads, binds and runs the unit by the host's
facts whatever the device states. Every row here is answered with no device and no device compiler."""

from __future__ import annotations

import numpy as np
from _linalg_kernels import eigh_values_kernel

import hawk
from hawk import _ir
from hawk import runtime as rt
from hawk._place import as_target
from hawk.artifact import build_bundle, describe

N = 32
LANES = 8
CTX = _ir.new_context()
KERNEL = eigh_values_kernel(CTX, N)


def _both() -> dict:
    """The description a build of the kernel for the host and the device states, in float32."""
    return describe([KERNEL], targets=("host", "cuda"), mode="float32")[KERNEL.name]


def test_the_device_reads_its_stages_from_its_own_plan_and_the_host_from_its_own():
    """Oracle: the device splits a values-only solve of at most 32 rows into a copy team, a solve team and a per-lane read; the
    host solves it in one unit."""
    both = _both()
    device = as_target(both, "cuda")
    assert [stage["kernel"] for stage in device["stages"]] == [
        KERNEL.name,
        f"{KERNEL.name}_2",
        f"{KERNEL.name}_3",
    ]
    assert ["team" in stage for stage in device["stages"]] == [True, True, False]
    assert device["source"]["name"] != KERNEL.name
    assert not as_target(both, "host").get("stages")
    assert not both.get("stages")


def test_what_a_caller_binds_is_the_surface_whatever_the_target():
    """Oracle: the surface at the top of the description, which the merge proves equal for every target."""
    both = _both()
    surface = sorted(name for _role, name in both["arg_spec"])
    assert surface == ["A", "info", "w"]
    assert (
        sorted(name for _role, name in as_target(both, "host")["arg_spec"]) == surface
    )


def test_a_bind_on_the_host_is_neither_refused_nor_staged_by_the_stages_of_the_device(
    tmp_path,
):
    """Oracle: ``numpy.linalg.eigvalsh`` in float64 of the float32 matrices; the bound is 4 N roundings of float32 of the
    largest eigenvalue's magnitude, the backward error of a Jacobi solve."""
    bundle = build_bundle([KERNEL], tmp_path, targets=("host",), mode="float32")
    kernel = rt.load(bundle.directory, KERNEL.name, _both())
    assert not kernel.sidecar.get("stages")
    assert kernel.program.general is None
    rng = np.random.default_rng(3)
    a = rng.standard_normal((LANES, N, N)).astype(np.float32)
    a = (a + a.transpose(0, 2, 1)) / 2
    w = np.zeros((N, LANES), np.float32)
    info = np.zeros(LANES, np.int32)
    hawk.run(kernel, A=np.ascontiguousarray(a.reshape(LANES, -1).T), w=w, info=info)
    want = np.linalg.eigvalsh(a.astype(np.float64))
    bound = 4 * N * np.finfo(np.float32).eps * np.abs(want).max()
    assert (info == 0).all()
    np.testing.assert_allclose(np.sort(w.T, axis=1), want, rtol=0, atol=bound)


@hawk.kernel
def standard(
    x: hawk.Scalar,
    mu: hawk.Mutable[hawk.Scalar],
    z: hawk.Mutable[hawk.Scalar],
    t: hawk.Mutable[hawk.Scalar],
):
    mu = hawk.mean(x)
    v = hawk.mean((x - mu) * (x - mu))
    z = (x - mu) / hawk.math.sqrt(v)
    t = hawk.sum(z * z)


def test_a_published_build_keeps_every_member_the_lowering_states_for_its_target(
    tmp_path,
):
    """Oracle: the target's record stated before any build (``describe``: its entry, box, facts and plan, and its ``block``
    and ``team`` where the target states them); publishing adds the build's figures beside them and changes none."""
    planned = describe([standard], targets=("host",))["standard"]["targets"]["host"]
    bundle = build_bundle([standard], tmp_path, targets=("host",))
    published = next(a.description for a in bundle.artifacts if a.name == "standard")
    record = published["targets"]["host"]
    assert "plan" in planned
    assert {key: record.get(key) for key in planned} == planned
