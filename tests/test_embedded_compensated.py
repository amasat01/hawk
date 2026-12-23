# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A compensated accumulate on the C target keeps the rounding error of each add in the correction plane.

The oracle is the exact integer sum of the terms (and math.fsum for the rounded total).
"""

from __future__ import annotations

import math

import _deployable as D
import _embedded as E
import numpy as np

import hawk
from hawk import Index, Mutable, Scalar
from hawk.embedded import export

N = 64


def test_a_compensated_scatter_recovers_the_exact_sum_the_plain_one_loses(tmp_path, cache_dir):
    # one huge term and many small ones: the plain running sum drops every small term
    x = np.full(N, 1.0)
    x[0] = 2.0**60
    sample = np.zeros(N, dtype=np.int32)
    art = export(D.scatter_c, tmp_path / "c", kind=D.COMPENSATED, cache_dir=cache_dir)
    cells, comp = np.zeros(1), np.zeros(1)
    status, _ = E.run_c(art, tmp_path, N, psc_x=x, psc_sample=sample, wout_acc=cells, wout_acc_c=comp)
    assert status == 0
    # the rounded sum cannot hold the 63 small terms (below half an ulp of 2**60 each); the correction does, exactly
    assert cells[0] == 2.0**60 and comp[0] == N - 1.0
    assert cells[0] + comp[0] == math.fsum(x)


@hawk.kernel
def tally_c(x: Scalar, sample: Index, total_c: Mutable[Scalar]):
    """A kernel and a plane whose own names end where a correction plane's name ends."""
    hawk.scatter(total_c, contract="compensated")[sample] += x


def test_a_plane_whose_own_name_ends_like_a_correction_plane_keeps_its_correction_in_the_plane_the_walk_states(tmp_path, cache_dir):
    x = np.full(N, 1.0)
    x[0] = 2.0**60
    sample = np.zeros(N, dtype=np.int32)
    art = export(tally_c, tmp_path / "c", cache_dir=cache_dir)
    cells, comp = np.zeros(1), np.zeros(1)
    status, _ = E.run_c(art, tmp_path, N, psc_x=x, psc_sample=sample, wout_total_c=cells, wout_total_c_c=comp)
    assert status == 0
    # the plane `total_c` is the target and `total_c_c` its correction: the sum is exact only if the correction landed there
    assert cells[0] == 2.0**60 and comp[0] == N - 1.0
    assert cells[0] + comp[0] == math.fsum(x)
