# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Indexed reads of tables and of other samples' planes on the C target, under the clamp rule an author's read has.

The unit is compared with hawk's host build byte for byte and with NumPy indexing as the independent oracle.
"""

from __future__ import annotations

import _embedded as E
import _oracle as O
import numpy as np
import pytest

import hawk
from hawk import Index, Int32, Mutable, Scalar, Table
from hawk.embedded import export

N = 19
ROWS = 5


@hawk.kernel
def flat(table: Table[Scalar], where: Index, y: Mutable[Scalar]):
    y = table.at(where) * 2.0


@hawk.kernel
def grid(tab: Table["row":ROWS, "col":2], x: Scalar, k: Index, y: Mutable[Scalar]):  # noqa: F821 axis labels are slice names
    y = tab.at(row=k, col=1) * x + tab.at(row=0, col=0)


def test_a_table_of_run_time_length_is_read_at_a_per_sample_index_like_the_host_build(tmp_path, cache_dir):
    rng = np.random.default_rng(21)
    table, where = rng.normal(size=ROWS + 3), rng.integers(-4, ROWS + 8, size=N).astype(np.int32)

    art = export(flat, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, lut_table=table, psc_where=where)
    hawk.build([flat], tmp_path / "h", targets=("host",), options={"host.profile": "native"}, cache_dir=cache_dir)
    y = O.run(tmp_path / "h", "flat", N, table=table, where=where)
    assert status == 0
    assert held["mut_y"].tobytes() == np.asarray(y).tobytes()
    assert np.array_equal(held["mut_y"], table[np.clip(where, 0, len(table) - 1)] * 2.0)
    assert art.report["budgets"]["ops"]["gathers"] == 1


def test_a_table_of_stated_axes_is_read_row_major_like_the_host_build(tmp_path, cache_dir):
    rng = np.random.default_rng(22)
    table, x, k = rng.normal(size=(ROWS, 2)), rng.normal(size=N), rng.integers(-2, ROWS + 3, size=N).astype(np.int32)

    art = export(grid, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, lut_tab=table, psc_x=x, psc_k=k)
    hawk.build([grid], tmp_path / "h", targets=("host",), options={"host.profile": "native"}, cache_dir=cache_dir)
    y = O.run(tmp_path / "h", "grid", N, tab=table, x=x, k=k)
    assert status == 0
    assert held["mut_y"].tobytes() == np.asarray(y).tobytes()
    assert np.array_equal(held["mut_y"], table[np.clip(k, 0, ROWS - 1), 1] * x + table[0, 0])


@hawk.kernel
def scatter(x: Scalar, sample: Index, acc: Mutable[Scalar]):
    hawk.scatter(acc, contract="plain")[sample] += x


def test_a_scattered_accumulate_adds_in_sample_order_into_a_plane_of_run_time_length(tmp_path, cache_dir):
    rng = np.random.default_rng(23)
    x, sample = rng.normal(size=N), rng.integers(-1, 6, size=N).astype(np.int32)
    art = export(scatter, tmp_path / "c", cache_dir=cache_dir)
    cells = np.zeros(4)
    status, held = E.run_c(art, tmp_path, N, psc_x=x, psc_sample=sample, wout_acc=cells)
    assert status == 0
    reference = np.zeros(4)
    for term, key in zip(x, sample, strict=True):
        if 0 <= key < 4:  # a scattered write outside the plane is dropped
            reference[key] += term
    assert np.array_equal(cells, reference)
    # the host adds the terms of one key in runs, so its rounding may differ from the serial order: it is held to the bound of
    # re-associating m terms, m * eps * sum |x|
    hawk.build([scatter], tmp_path / "h", targets=("host",), options={"host.profile": "native"}, cache_dir=cache_dir)
    host = np.zeros(4)
    O.run(tmp_path / "h", "scatter", N, x=x, sample=sample, acc=host)
    magnitude = np.zeros(4)
    for term, key in zip(np.abs(x), sample, strict=True):
        if 0 <= key < 4:
            magnitude[key] += term
    assert np.all(np.abs(cells - host) <= N * np.finfo(np.float64).eps * magnitude)


@hawk.kernel
def lowest(x: Scalar, sample: Index, acc: Mutable[Scalar]):
    hawk.scatter(acc)[sample].min(x)


@hawk.kernel
def highest(x: Scalar, sample: Index, acc: Mutable[Scalar]):
    hawk.scatter(acc)[sample].max(x)


@hawk.kernel
def raised(bits: Int32, word: Index, mask: Mutable[Int32]):
    hawk.scatter(mask)[word] |= bits


def _folded(kernel, name, ufunc, tmp_path, cache_dir):
    """The C unit's plane and the host build's, both started from one plane, with a NaN among the terms and keys outside."""
    rng = np.random.default_rng(24)
    x, sample = rng.normal(size=N), rng.integers(-2, N + 3, size=N).astype(np.int32)
    x[3] = np.nan
    start = rng.normal(size=N)
    art = export(kernel, tmp_path / "c", cache_dir=cache_dir)
    cells = start.copy()
    status, _ = E.run_c(art, tmp_path, N, psc_x=x, psc_sample=sample, wout_acc=cells)
    hawk.build([kernel], tmp_path / "h", targets=("host",), options={"host.profile": "native"}, cache_dir=cache_dir)
    host = start.copy()
    O.run(tmp_path / "h", name, N, x=x, sample=sample, acc=host)
    reference = start.copy()
    inside = (sample >= 0) & (sample < N)
    # The row feeds a NaN on purpose; NumPy may flag it as an invalid operation while it computes the reference.
    with np.errstate(invalid="ignore"):
        ufunc.at(reference, sample[inside], x[inside])
    return status, cells, host, reference


@pytest.mark.parametrize(("kernel", "name", "ufunc"), [(lowest, "lowest", np.minimum), (highest, "highest", np.maximum)])
def test_a_scattered_extreme_is_exact_and_a_nan_absorbs_like_the_host_build_and_numpy(kernel, name, ufunc, tmp_path, cache_dir):
    status, cells, host, reference = _folded(kernel, name, ufunc, tmp_path, cache_dir)
    assert status == 0
    assert cells.tobytes() == np.asarray(host).tobytes()
    assert np.array_equal(cells, reference, equal_nan=True) and np.isnan(cells).any()


def test_a_scattered_bit_or_sets_the_bits_of_an_integer_plane_like_numpys_bitwise_or_at(tmp_path, cache_dir):
    rng = np.random.default_rng(25)
    bits, word = rng.integers(-(2**31), 2**31 - 1, size=N).astype(np.int32), rng.integers(-1, 6, size=N).astype(np.int32)
    art = export(raised, tmp_path / "c", cache_dir=cache_dir)
    mask = np.zeros(N, dtype=np.int32)
    status, _ = E.run_c(art, tmp_path, N, psc_bits=bits, psc_word=word, wout_mask=mask)
    reference = np.zeros(N, dtype=np.int32)
    np.bitwise_or.at(reference, word[word >= 0], bits[word >= 0])
    assert status == 0 and np.array_equal(mask, reference) and reference.any()
