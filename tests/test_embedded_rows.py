# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Rows read from a plane on the C target.

The unit is held to NumPy indexing as the independent oracle.
"""

from __future__ import annotations

import _embedded as E
import numpy as np

import hawk
from hawk import Index, Mutable, Table, Vector
from hawk.embedded import export

N = 23


ROWS = 5


@hawk.kernel
def rows(table: Table[Vector[3]], where: Index, y: Mutable[Vector[3]]):
    y = table.at(where)


@hawk.kernel
def grid(table: Table[Vector[3], "row":4, "col":5], i: Index, k: Index, y: Mutable[Vector[3]]):  # noqa: F821 axis labels are slice names
    y = table.at(i, k)


def test_a_row_of_a_table_is_read_as_its_components_under_the_clamp_rule(tmp_path, cache_dir):
    rng = np.random.default_rng(4)
    table, where = rng.normal(size=(3, ROWS)), rng.integers(-2, ROWS + 2, size=N).astype(np.int32)
    art = export(rows, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, lut_table=table, psc_where=where)
    assert status == 0
    assert np.array_equal(held["mut_y"], table[:, np.clip(where, 0, ROWS - 1)])


def test_a_row_of_a_table_with_axes_is_read_at_both_indices(tmp_path, cache_dir):
    rng = np.random.default_rng(5)
    table = rng.normal(size=(3, 4, 5))
    i, k = rng.integers(-1, 6, size=N).astype(np.int32), rng.integers(-1, 7, size=N).astype(np.int32)
    art = export(grid, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, lut_table=table.reshape(3, 20), psc_i=i, psc_k=k)
    assert status == 0
    assert np.array_equal(held["mut_y"], table[:, np.clip(i, 0, 3), np.clip(k, 0, 4)])



@hawk.kernel
def widened(x: hawk.Scalar, v: hawk.Vector[3], w: hawk.WideOut[hawk.Vector[3]]):
    w = v * x


def test_a_wide_output_holds_the_samples_components_in_its_own_column_like_the_host_build(tmp_path, cache_dir):
    n = 17
    rng = np.random.default_rng(41)
    x, v = rng.normal(size=n), rng.normal(size=(3, n))
    art = export(widened, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, n, psc_x=x, vin_v=v)
    assert status == 0
    field = next(row["field"] for row in art.report["interface"] if row["role"] == "plane_out")
    assert np.array_equal(held[field], v * x)  # a product of two reals is exact to one rounding: NumPy's is the oracle


@hawk.kernel
def first_component(x: hawk.Scalar, v: Vector[3], y: Mutable[hawk.Scalar]):
    y = x * v[0] + 1.0


def test_a_vector_input_of_which_one_component_is_read_compiles_clean_and_gives_that_component(tmp_path, cache_dir):
    rng = np.random.default_rng(5)
    x, v = rng.normal(size=N), rng.normal(size=(3, N))
    art = export(first_component, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, psc_x=x, vin_v=v)
    assert status == 0
    assert np.allclose(held["mut_y"], x * v[0] + 1.0, rtol=1e-15, atol=0.0)
    # the two components nothing reads are not loaded
    assert "args->vin_v[(1 * n_samples)" not in art.c_path.read_text()
