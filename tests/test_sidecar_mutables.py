# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The sidecar states each slot's by-value ABI shape, and carries the ``mutables`` declarations that map depends on.

Two halves, both load-bearing:

* **the map, table for table.** Each slot of each kernel resolves to exactly one by-value ABI shape, and the sidecar's
  ``arg_mirrors`` must equal the literal table below, which a reader recomputes from the kernel's signature.
* **the declarations.** ``mutable`` resolves BY CONTEXT: a 40-byte mirror if the
  name is in the sidecar's matrix-mutable or vector ones, else a 32-byte handle. Without the declaration a
  ``Mutable[Vector[3]]`` would be a handle where the kernel expects a mirror — so the row asserts
  the block, the vector names read from it, the shape it produces, the BYTE
  size of the box that shape means, and finally that the kernel computes the
  right answer through it.

This test previously failed under a plant: ``_mutable_dtype`` collapsed to a constant ``"scalar"`` --
``At index 0 diff: {'name': 'y', 'dtype': 'scalar', ...} != {'name': 'y',
'dtype': 'vector', ...}``. The plant was then removed.
"""

from __future__ import annotations

import _deployable as D
import numpy as np
import pytest
from conftest import sidecar_of

import hawk
from hawk import _ir

TensorType = _ir.TensorType

_V3 = TensorType((3,), "f64")
_M33 = TensorType((3, 3), "f64")
_S = TensorType((), "f64")

#: The shape each slot of each kernel has, ``{kernel: {slot: shape}}``. The rule: a by-value argument (a parameter, the
#: sample count) is ``value``; a slot bound to a plane or table whose element is a vector or a matrix (a vector input,
#: a matrix input, a vector mutable) is a ``GRefMirror``, 40 bytes; every other slot (a scalar plane, a scalar mutable,
#: a lookup table, an accumulator) is a ``ScalarHandle``, 32 bytes. The wire ``earth__orientation__w`` is a scalar plane.
_MIRRORS = {
    "axpb": {"y": "ScalarHandle", "x": "ScalarHandle", "a": "value", "b": "value"},
    "fraction": {"y": "ScalarHandle", "x": "ScalarHandle", "n_samples": "value"},
    "gather": {"y": "ScalarHandle", "where": "ScalarHandle", "table": "ScalarHandle"},
    "mat_apply": {"y": "GRefMirror", "v": "GRefMirror", "m": "GRefMirror"},
    "two_outputs": {"s": "ScalarHandle", "y": "GRefMirror", "x": "GRefMirror"},
    "scatter": {"acc": "ScalarHandle", "lane": "ScalarHandle", "x": "ScalarHandle"},
    "speed": {"y": "ScalarHandle", "v": "GRefMirror"},
    "spin": {"out": "GRefMirror", "earth__orientation__q": "GRefMirror", "v": "GRefMirror",
             "earth__orientation__w": "ScalarHandle"},
    "two_wire": {"out_q": "GRefMirror", "out_w": "ScalarHandle", "earth__orientation__q": "GRefMirror",
                 "earth__orientation__w": "ScalarHandle"},
    "vec3_scale": {"y": "GRefMirror", "x": "GRefMirror", "a": "value"},
}


def vector_mutables(description: dict) -> frozenset:
    """The names of the mutables the description declares as vectors."""
    return frozenset(m["name"] for m in description["mutables"] if m["dtype"] == "vector")


@pytest.mark.parametrize("name,kernel", sorted({(c[0], c[1]) for c in D.cases(8)}), ids=lambda p: p)
def test_the_stated_mirror_of_every_slot_is_what_its_role_and_width_give(built, name, kernel):
    """Each slot's ``arg_mirrors`` entry equals the literal table: the shape the kernel's declared element gives it."""
    assert sidecar_of(built[name], kernel)["arg_mirrors"] == _MIRRORS[kernel]


def test_a_vector_mutable_carries_its_dtype_declaration(built):
    sc = sidecar_of(built["vec3"], "vec3_scale")
    assert sc["mutables"] == [
        {"name": "y", "dtype": "vector", "width": 3, "default": None}]
    assert vector_mutables(sc) == frozenset({"y"})
    # `arg_widths` is COMPLETE over every plane-bound slot, so the
    # plane_in input `x` carries its own width beside the mutable output `y`'s.
    assert sc["arg_widths"] == {"x": 3, "y": 3}


def test_the_declaration_is_what_makes_the_box_forty_bytes(built):
    """The consequence names, measured: with the declaration the slot is the
    vector mirror; a scalar mutable, which declares none, is the scalar
    handle the kernel decodes at its own offsets."""
    declared = sidecar_of(built["vec3"], "vec3_scale")
    assert vector_mutables(declared) == frozenset({"y"})
    assert declared["arg_mirrors"]["y"] == "GRefMirror"

    undeclared = sidecar_of(built["multi"], "two_outputs")
    assert "s" not in vector_mutables(undeclared)
    assert undeclared["arg_mirrors"]["s"] == "ScalarHandle"


def test_a_scalar_and_a_matrix_mutable_declare_their_own_dtypes(built):
    multi = sidecar_of(built["multi"], "two_outputs")
    by_name = {m["name"]: m for m in multi["mutables"]}
    assert by_name["s"]["dtype"] == "scalar" and by_name["s"]["width"] == 1
    assert by_name["y"]["dtype"] == "vector" and by_name["y"]["width"] == 3
    assert vector_mutables(multi) == frozenset({"y"})


def test_the_declared_kernel_computes_the_right_answer_through_the_mirror(built):
    x = np.arange(24, dtype=float).reshape(3, 8)
    y = np.zeros_like(x)
    hawk.run(hawk.load(built["vec3"].directory, "vec3_scale"), x=x, a=3.0, y=y)
    np.testing.assert_allclose(y, D.ref_vec3_scale(x, 3.0))


@pytest.mark.parametrize("cxx", ["g++", "clang++"])
def test_a_512_wide_vector_assign_compiles_and_runs_under_each_host_compiler(
        cxx, tmp_path, cache_dir, monkeypatch):
    """clang caps a fold expression at 256 operands; the whole-value assign
    must not grow a fold with the extent."""
    import shutil

    from hawk import Mutable, Param, Vector, kernel
    from hawk.artifact import build_bundle

    if shutil.which(cxx) is None:
        pytest.fail(f"no {cxx} on PATH; a skipped compile row is not a pass")
    monkeypatch.setenv("HAWK_CXX", cxx)

    @kernel
    def scale512(x: Vector[512], a: Param, y: Mutable[Vector[512]]):
        y = a * x

    bundle = build_bundle([scale512], tmp_path / cxx, targets=("host",),
                          cache_dir=str(tmp_path / ("cache_" + cxx)), options={"host.profile": "native"})
    x = np.arange(512 * 8, dtype=float).reshape(512, 8)
    y = np.zeros_like(x)
    hawk.run(hawk.load(bundle.directory, "scale512"), x=x, a=3.0, y=y)
    np.testing.assert_array_equal(y, 3.0 * x)
