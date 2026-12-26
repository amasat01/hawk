# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Sums, maxima and minima over samples on the C target: rows of 32 samples folded pairwise, one cell per row.

The unit writes the row cells of the sink's plane (and its compensation plane for a sum) in the pairwise order of the host's row sum; the
caller folds the rows. The host's runtime folds them itself and shows one cell, so the sum is held to the bound of re-associating N terms
and a maximum is exact; NumPy is the independent oracle.
"""

from __future__ import annotations

import _embedded as E
import _oracle as O
import numpy as np
import pytest

import hawk
from hawk import Mutable, Scalar, Vector
from hawk.embedded import export
from hawk.math import dot

N = 77  # two full rows and a cut third one
ROWS = -(-N // 32)


@hawk.kernel
def energy(v: Vector[3], total: Mutable[Scalar]):
    total = hawk.sum(dot(v, v))


@hawk.kernel
def widest(x: Scalar, high: Mutable[Scalar]):
    high = hawk.max(x)


def _host_cells(kernel, given, directory, cache_dir):
    """The host build's one cell per column of ``kernel`` over ``given``."""
    hawk.build([kernel], directory, targets=("host",), options={"host.profile": "native"}, cache_dir=cache_dir)
    host = O.load(directory, kernel.name)
    cells = {name: np.zeros(1) for _, name in host.arg_spec if name in ("total", "high")}
    bound = O.planes(host, N, {**given, **cells})
    bound.pop("total_comp", None)  # the runtime makes the compensation plane itself
    hawk.run(host, base=0, count=N, n_samples=N, **bound)
    return {name: bound[name][0] for name in cells}


def test_the_row_cells_of_a_sum_hold_its_value_to_the_bound_of_the_pairwise_order(tmp_path, cache_dir):
    rng = np.random.default_rng(31)
    v = rng.normal(size=(3, N))
    art = export(energy, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, vin_v=v)
    assert status == 0
    cells, comps = held["wout_total"][:ROWS], held["wout_total_comp"][:ROWS]
    value = cells.sum() + comps.sum()
    magnitude = (v**2).sum()
    # NumPy's sum is the oracle; both sides round, each within n * eps of the sum of the magnitudes
    assert abs(value - magnitude) <= 2 * N * np.finfo(np.float64).eps * magnitude
    host = _host_cells(energy, {"v": v}, tmp_path / "h", cache_dir)
    assert abs(value - host["total"]) <= 2 * N * np.finfo(np.float64).eps * magnitude
    assert held["wout_total"][ROWS:].max() == 0.0  # no cell past the last row is written


def test_the_row_cells_of_a_maximum_are_exact(tmp_path, cache_dir):
    x = np.random.default_rng(32).normal(size=N)
    art = export(widest, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, psc_x=x)
    assert status == 0
    assert held["wout_high"][:ROWS].max() == x.max() == _host_cells(widest, {"x": x}, tmp_path / "h", cache_dir)["high"]


@hawk.kernel
def both_ends(x: Scalar, high: Mutable[Scalar], high_at: Mutable[Scalar], low: Mutable[Scalar], low_at: Mutable[Scalar]):
    high, high_at = hawk.max(x, with_index=True)
    low, low_at = hawk.min(x, with_index=True)


def _row_winners(x, pick):
    """The (value, sample) of every row of 32 samples by NumPy: the NaN-ignoring extreme, the lowest sample among equals, and a row of
    NaNs holding no winner (NaN, sample N)."""
    values, samples = [], []
    for first in range(0, N, 32):
        row = x[first : first + 32]
        if np.isnan(row).all():
            values.append(np.nan)
            samples.append(N)
        else:
            values.append(row[pick(row)])
            samples.append(first + pick(row))
    return np.array(values), np.array(samples)


def test_the_row_cells_of_the_positions_of_an_extreme_are_numpys_winners_with_the_lowest_sample_on_a_tie(tmp_path, cache_dir):
    x = np.random.default_rng(33).normal(size=N)
    x[5] = x[9] = x.max() + 1.0  # a tie for the maximum of the first row
    x[40] = x[41] = x.min() - 1.0  # a tie for the minimum of the second row
    x[64:77] = np.nan  # the third row holds no winner
    art = export(both_ends, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, psc_x=x)
    assert status == 0
    for name, pick in (("high", np.nanargmax), ("low", np.nanargmin)):
        values, samples = _row_winners(x, pick)
        assert np.array_equal(held[f"wout_{name}"][:ROWS], values, equal_nan=True)
        # the sample of a column's row winner is in the companion plane of the sink; the position sink repeats the pair
        assert np.array_equal(held[f"wout_{name}_comp"][:ROWS], samples)
        assert np.array_equal(held[f"wout_{name}_at"][:ROWS], values, equal_nan=True)
        assert np.array_equal(held[f"wout_{name}_at_comp"][:ROWS], samples)


@pytest.mark.parametrize("kernel", [energy, widest, both_ends], ids=lambda k: k.name)
def test_the_row_folds_of_sums_extremes_and_their_positions_build_strictly_as_c11(kernel, tmp_path, cache_dir):
    """The text of each row fold compiles under ``-std=c11 -Wall -Wextra -Werror -pedantic``; the compiler is the oracle."""
    art = export(kernel, tmp_path / "c", cache_dir=cache_dir)
    assert E.cc_shared(art, tmp_path, strict=True).is_file()
