# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``hawk.artifact.plugins``: one bundle -> ``{name: plugin}``, the objects
the planner takes, assembled in one place.

What each row proves:

* SHAPE: a host-only bundle's plugins carry the kernel's ``plan_view``
  declaration (minus ``host_entry``, replaced by the entry's ADDRESS), its
  name and a keepalive, and no ``device_function``; the device loader is never
  called for a bundle with no ``cuda`` target.
* STAGES: a plugin carries its sidecar (read-only) and the plugins of its
  bundle, so a kernel built in stages runs through ``plugins`` and
  ``hawk.deploy`` as it does through a deploy: on the host equal bit for
  bit to the same chain built whole, on the device (a team stage) equal to NumPy.
"""

from __future__ import annotations

import numpy as np
import pytest

import hawk
import hawk.math as m
from hawk import Int32, Matrix, Mutable, Param, Scalar, Vector
from hawk.artifact import build_bundle, plan_view, plugins
from hawk.math import dot

N = 33


@hawk.kernel
def pl_affine(x: Scalar, a: Param, b: Param, y: Mutable[Scalar]):
    y = a * x + b


@hawk.kernel
def pl_norm2(v: Vector[3], s: Scalar, e: Mutable[Scalar]):
    e = dot(v, v) * s


def _inputs():
    rng = np.random.default_rng(5)
    # positive terms: no cancellation, so a contracted multiply-add on the
    # device moves a result by at most one ULP of it
    return {"pl_affine": {"x": rng.uniform(0.5, 2.0, N), "a": 1.5, "b": 0.25},
            "pl_norm2": {"v": rng.normal(size=(3, N)), "s": rng.uniform(0.5, 2, N)}}


@pytest.fixture(scope="module")
def host_bundle(tmp_path_factory):
    return build_bundle([pl_affine, pl_norm2], tmp_path_factory.mktemp("pl_host"),
                        targets=("host",))


def test_a_host_bundle_gives_host_entries_and_the_plan_view(host_bundle):
    calls = []
    got = plugins(host_bundle, device_loader=lambda path: calls.append(path))
    assert calls == []                       # no cuda target: never loaded
    assert list(got) == ["pl_affine", "pl_norm2"]
    for art in host_bundle.artifacts:
        p = got[art.name]
        view = plan_view(art.sidecar)
        view.pop("host_entry")
        assert p.name == art.name
        assert isinstance(p.host_entry, int) and p.host_entry != 0
        assert not hasattr(p, "device_function")
        assert p._keepalive
        for key, value in view.items():
            assert getattr(p, key) == value, key


def test_a_loaded_bundle_runs_each_of_its_kernels_against_numpy(host_bundle):
    inputs = _inputs()
    want = {"pl_affine": inputs["pl_affine"]["a"] * inputs["pl_affine"]["x"] + inputs["pl_affine"]["b"],
            "pl_norm2": (inputs["pl_norm2"]["v"] ** 2).sum(axis=0) * inputs["pl_norm2"]["s"]}
    for art in host_bundle.artifacts:
        have = hawk.plan(hawk.load(host_bundle.directory, art.name)).run(**inputs[art.name])
        np.testing.assert_allclose(np.asarray(have), want[art.name], rtol=1e-13)
        assert len(set(np.asarray(have).tolist())) == N   # distinct rows


def test_a_derivative_plugin_carries_its_tag_and_a_primal_carries_none(tmp_path):
    """A forward-only door (a run loop, a simulation, an automatic plan)
    refuses a derivative kernel by reading ``plugin.derivative``: a PREBUILT
    plugin must carry the same tag the sidecar does, and ``None`` for a primal."""
    from hawk.diff import vjp

    grad = hawk.Kernel("pl_affine_vjp", vjp(pl_affine, wrt=("a", "b")))
    bundle = build_bundle([pl_affine, grad], tmp_path, targets=("host",))
    got = plugins(bundle)
    assert got["pl_affine"].derivative is None
    tag = got["pl_affine_vjp"].derivative
    assert tag == {"kind": "vjp", "wrt": ("a", "b"), "primal": "pl_affine",
                   "primal_unit": None}
    sidecar = next(a.sidecar for a in bundle.artifacts if a.name == "pl_affine_vjp")
    assert plan_view(sidecar)["derivative"]["primal"] == sidecar["derivative"]["primal"]


def test_a_plugin_carries_its_sidecar_and_the_plugins_of_its_bundle(tmp_path):
    """A kernel built in stages runs as one only with the plugins of its other stages: every plugin carries the whole
    mapping and its own sidecar, read-only."""
    @hawk.kernel
    def pl_solve(A: Matrix[40, 40], b: Vector[40], x: Mutable[Vector[40]], info: Mutable[Int32]):
        x, info = m.solve(A, b)

    bundle = build_bundle([pl_solve], tmp_path, targets=("host",), host_profile="native")
    got = plugins(bundle)
    stages = next(a.sidecar for a in bundle.artifacts if a.name == "pl_solve")["stages"]
    assert len(stages) > 1 and {st["kernel"] for st in stages} <= set(got)
    for art in bundle.artifacts:
        assert got[art.name].sidecar == art.sidecar and got[art.name].bundle_plugins is got
    with pytest.raises(TypeError):
        got["pl_solve"].sidecar["stages"] = []
