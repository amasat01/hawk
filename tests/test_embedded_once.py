# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A value stored once per run, on the C target: the unit that stores it runs after the caller has folded the row cells of the unit
before it.

A kernel that reads a value reduced over samples exports as several units, run in sequence. The first writes the row cells of its
sums (the caller folds them: one cell per row of 32 samples, plus a compensation cell); the unit of a per-run value takes the folded
cells as one-cell lookup planes and writes its one-cell plane, called as ``<name>_c(args)``. Every unit builds under
``-std=c11 -Wall -Wextra -Werror -pedantic``. NumPy over the same values is the independent oracle, and the host build must agree
within the bound of re-associating N positive terms: each sum is within N * eps (relative) of NumPy's, and no expression below
amplifies that by more than a factor of four.
"""

from __future__ import annotations

import _embedded as E
import numpy as np
import pytest

import hawk
import hawk.math as m
from hawk import HawkError, Matrix, Mutable, Param, Scalar, UInt32, Vector
from hawk.embedded import export

N = 81
ROWS = -(-N // 32)
BOUND = 4 * N * np.finfo(np.float64).eps


@hawk.kernel
def counted(r: Scalar, tol: Param, f: Mutable[UInt32]):
    f = m.uint32(hawk.sum(m.abs(r) > tol))


@hawk.kernel
def shifted(x: Scalar, f: Mutable[Scalar]):
    f = hawk.sum(x) + 1.0


@hawk.kernel
def magnitude(x: Scalar, f: Mutable[Scalar]):
    f = m.abs(hawk.sum(x) - 100.0)


@hawk.kernel
def ratio(x: Scalar, y: Scalar, f: Mutable[Scalar]):
    f = hawk.sum(x) / hawk.sum(y)


@hawk.kernel
def scaled(x: Scalar, gain: Param, f: Mutable[Scalar]):
    f = gain * hawk.sum(x)


@hawk.kernel
def chosen(x: Scalar, f: Mutable[Scalar]):
    f = m.where(hawk.sum(x) > 40.0, hawk.sum(x), -1.0)


@hawk.kernel
def both(x: Scalar, f: Mutable[Scalar], y: Mutable[Scalar]):
    total = hawk.sum(x) * 0.5 + 1.0
    f = total
    y = x * total


@hawk.kernel
def shifted_vector(v: Vector[3], f: Mutable[Vector[3]]):
    f = hawk.sum(v) * 2.0 + 1.0


@hawk.kernel
def mean_direction(v: Vector[3], w: Scalar, f: Mutable[Vector[3]]):
    f = hawk.sum(v) / hawk.sum(w)


@hawk.kernel
def shifted_matrix(a: Matrix[2, 2], f: Mutable[Matrix[2, 2]]):
    f = hawk.sum(a) * 2.0


def _x():
    return np.random.default_rng(3).uniform(0.0, 1.0, N)


def _y():
    return np.random.default_rng(4).uniform(1.0, 2.0, N)


def _folded(held, cell):
    """The caller's fold of one sum cell of the first unit: its row cells and their compensation cells, added."""
    return held[f"wout_{cell}"][:ROWS].sum() + held[f"wout_{cell}_comp"][:ROWS].sum()


def _own(unit, uniforms):
    """The uniforms of ``uniforms`` that ``unit`` takes."""
    fields = {row["field"] for row in unit.report["interface"]}
    return {name: value for name, value in (uniforms or {}).items() if name in fields}


def _run_staged(kernel, directory, cache_dir, *, rows, cells, uniforms=None):
    """The one-cell output ``f`` of ``kernel`` run as the caller runs it: the first unit over ``rows`` (its planes by field name),
    the caller's fold of ``cells`` into one-cell lookup planes, then the unit that stores the value. A uniform goes to the unit
    that has it."""
    artifact = export(kernel, directory / "c", cache_dir=cache_dir)
    first, second = artifact, artifact.later[0]
    status, held = E.run_c(first, directory, N, strict=True, uniforms=_own(first, uniforms), **rows)
    assert status == 0
    lookups = {f"lut_{cell}": np.array([_folded(held, cell)]) for cell in cells}
    status, out = E.run_c(second, directory, 1, strict=True, once=True, uniforms=_own(second, uniforms), **lookups)
    assert status == 0
    return out["wout_f"]


def _host_value(kernel, dtype=np.float64, **planes):
    """The one-cell output ``f`` of the host build of ``kernel``."""
    out = np.zeros(1, dtype=dtype)
    hawk.deploy(kernel).run(**planes, f=out)
    return out[0]


# (kernel, its input planes by name, the sum cells it reads, its uniforms by field, the value by NumPy)
CASES = {
    "shifted": (shifted, dict(x=_x()), ["cut0"], None, lambda: _x().sum() + 1.0),
    "magnitude": (magnitude, dict(x=_x()), ["cut0"], None, lambda: abs(_x().sum() - 100.0)),
    "ratio": (ratio, dict(x=_x(), y=_y()), ["cut0", "cut1"], None, lambda: _x().sum() / _y().sum()),
    "scaled": (scaled, dict(x=_x(), gain=3.0), ["cut0"], {"uni_gain": 3.0}, lambda: 3.0 * _x().sum()),
    "chosen": (chosen, dict(x=_x()), ["cut0", "cut1"], None, lambda: _x().sum()),
}


@pytest.mark.parametrize("name", CASES)
def test_a_per_run_value_on_the_c_target_is_numpys_and_the_host_builds_to_the_bound_of_the_sums(name, tmp_path, cache_dir):
    kernel, planes, cells, uniforms, want = CASES[name]
    rows = {f"psc_{k}": v for k, v in planes.items() if k != "gain"}
    out = _run_staged(kernel, tmp_path, cache_dir, rows=rows, cells=cells, uniforms=uniforms)
    assert out[0] == pytest.approx(want(), rel=BOUND, abs=0.0)
    assert out[0] == pytest.approx(_host_value(kernel, **planes), rel=BOUND, abs=0.0)


def test_a_count_around_a_sum_is_an_exact_integer_in_a_one_cell_plane(tmp_path, cache_dir):
    r = _x()
    out = _run_staged(counted, tmp_path, cache_dir, rows={"psc_r": r}, cells=["cut0"], uniforms={"uni_tol": 0.5})
    assert out.dtype == np.uint32
    assert out[0] == (np.abs(r) > 0.5).sum() == _host_value(counted, np.uint32, r=r, tol=0.5)


def test_a_later_launch_reads_the_cell_and_the_per_run_value_in_the_same_run(tmp_path, cache_dir):
    """``y = x * total`` is a third unit that reads the folded cell as a lookup plane, as the two-launch idiom does."""
    x = _x()
    artifact = export(both, tmp_path / "c", cache_dir=cache_dir)
    first, stored, per_sample = artifact, artifact.later[0], artifact.later[1]
    status, held = E.run_c(first, tmp_path, N, strict=True, psc_x=x)
    assert status == 0
    cell = {"lut_cut0": np.array([_folded(held, "cut0")])}
    status, f = E.run_c(stored, tmp_path, 1, strict=True, once=True, **cell)
    assert status == 0
    status, y = E.run_c(per_sample, tmp_path, N, strict=True, psc_x=x, **cell)
    assert status == 0
    total = x.sum() * 0.5 + 1.0
    assert f["wout_f"][0] == pytest.approx(total, rel=BOUND)
    assert y["mut_y"] == pytest.approx(x * total, rel=BOUND)
    host_f, host_y = np.zeros(1), np.zeros(N)
    hawk.deploy(both).run(x=x, f=host_f, y=host_y)
    assert f["wout_f"][0] == pytest.approx(host_f[0], rel=BOUND)
    assert y["mut_y"] == pytest.approx(host_y, rel=BOUND)


def test_every_unit_of_a_kernel_with_a_per_run_value_builds_strictly_as_c11(tmp_path, cache_dir):
    artifact = export(both, tmp_path / "c", cache_dir=cache_dir)
    for unit in (artifact, *artifact.later):
        assert E.cc_shared(unit, tmp_path, strict=True).is_file()


def _vectors():
    return np.random.default_rng(5).uniform(0.0, 1.0, (3, N))


def _run_staged_vector(kernel, directory, cache_dir, *, rows):
    """The three-component output ``f`` of ``kernel`` run as :func:`_run_staged` runs a scalar one: one fold per component cell."""
    artifact = export(kernel, directory / "c", cache_dir=cache_dir)
    first, second = artifact, artifact.later[0]
    status, held = E.run_c(first, directory, N, strict=True, **rows)
    assert status == 0
    cells = [row["field"].removeprefix("lut_") for row in second.report["interface"] if row["role"] == "lookup"]
    lookups = {f"lut_{cell}": np.array([_folded(held, cell)]) for cell in cells}
    status, out = E.run_c(second, directory, 1, strict=True, once=True, **lookups)
    assert status == 0
    return out["wout_f"].ravel()


def test_a_vector_value_around_a_sum_is_one_cell_of_each_component_on_the_c_target(tmp_path, cache_dir):
    v = _vectors()
    out = _run_staged_vector(shifted_vector, tmp_path, cache_dir, rows={"vin_v": v})
    assert out.shape == (3,)
    assert out == pytest.approx(2.0 * v.sum(axis=1) + 1.0, rel=BOUND)
    host = np.zeros(3)
    hawk.deploy(shifted_vector).run(v=v, f=host)
    assert out == pytest.approx(host, rel=BOUND)


def test_a_vector_divided_by_a_run_wide_scalar_is_numpys_on_the_c_target(tmp_path, cache_dir):
    v, w = _vectors(), _y()
    out = _run_staged_vector(mean_direction, tmp_path, cache_dir, rows={"vin_v": v, "psc_w": w})
    assert out == pytest.approx(v.sum(axis=1) / w.sum(), rel=BOUND)
    host = np.zeros(3)
    hawk.deploy(mean_direction).run(v=v, w=w, f=host)
    assert out == pytest.approx(host, rel=BOUND)


def test_a_matrix_value_around_a_sum_is_refused_by_name_on_the_c_target(tmp_path, cache_dir):
    with pytest.raises(HawkError, match="a matrix or higher-rank value reduced over samples is not read back whole"):
        export(shifted_matrix, tmp_path, cache_dir=cache_dir)
