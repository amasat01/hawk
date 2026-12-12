# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A scatter of the ordered contract on the C target: the plain left fold in sample order.

A C unit runs its samples one after another in sample order, which is the lane order the ordered contract states, so the unit adds
each value into its cell in that order. Both builds add the values themselves and nothing else (no product, so no fused
multiply-add can differ between them), one chunk per cell, so the host build's ordered result and the C unit's are the same
additions in the same order and are compared bit for bit; a left fold written here in Python is the independent oracle.
"""

from __future__ import annotations

import _embedded as E
import numpy as np

import hawk
from hawk import Index, Mutable, Scalar
from hawk.embedded import export

N = 77
CELLS = 40  # as many cells as the samples allow one chunk each, so the host's ordered scatter is one left fold per cell


@hawk.kernel
def ordered_bins(key: Index, value: Scalar, bins: Mutable[Scalar]):
    hawk.scatter(bins, contract="ordered")[key] += value


def _inputs():
    rng = np.random.default_rng(20261212)
    # values of both signs and of very different size, so that the order of the additions changes the bits
    value = rng.normal(size=N) * 10.0 ** rng.integers(-8, 8, N)
    return value, rng.integers(0, 5, N).astype(np.int32)


def _left_fold(key, value):
    bins = np.zeros(CELLS)
    for cell, term in zip(key, value, strict=True):
        bins[cell] = bins[cell] + term
    return bins


def test_an_ordered_scatter_is_written_strictly_and_equals_a_left_fold_and_the_host_build_bit_for_bit(tmp_path, cache_dir):
    value, key = _inputs()
    art = export(ordered_bins, tmp_path / "c", cache_dir=cache_dir)
    cells = np.zeros(CELLS)
    status, _ = E.run_c(art, tmp_path, N, strict=True, psc_key=key, psc_value=value, wout_bins=cells)
    assert status == 0
    reference = _left_fold(key, value)
    # the inputs are chosen so that the order of the additions shows in the bits: the reverse order gives other cells
    assert reference.tobytes() != _left_fold(key[::-1], value[::-1]).tobytes()
    assert cells.tobytes() == reference.tobytes()
    host = np.zeros(CELLS)
    hawk.deploy(ordered_bins, targets=("host",), cache_dir=cache_dir).run(key=key, value=value, bins=host)
    assert cells.tobytes() == host.tobytes()
