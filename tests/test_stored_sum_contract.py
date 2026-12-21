# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A sum of every sample stored to a cell gives the contract its author states, or is refused by name.

``auto`` and ``compensated`` add the samples of a row of 32 pairwise with the rounding error of each addition carried along, and
the rows are folded in a fixed order: one value to within the compensated bound of the exact sum, the same bits whichever of the two
is stated. ``ordered`` states a left fold in sample order, which that text does not give, so the host text and the embedded C text
refuse it by name instead of adding in another order. ``math.fsum`` is the exact reference of the bound; NumPy's sequential loop
is the reference of the left fold the refusal stands for.
"""

from __future__ import annotations

import math

import _embedded as E
import numpy as np
import pytest

import hawk
from hawk import Mutable, Scalar, kernel
from hawk.embedded import export

N = 5000
ROWS = -(-N // 32)
DTYPES = ("float64", "float32")


def _kernel(contract):
    @kernel
    def total(x: Scalar, t: Mutable[Scalar]):
        t = hawk.sum(x, contract=contract)

    return total


def _data(dtype):
    """Large cancellations: values of magnitudes 1e-3 to 1e3 and the same values negated, shuffled, then one small term each."""
    rng = np.random.default_rng(20261213)
    half = rng.normal(size=N // 2) * 10.0 ** rng.integers(-3, 4, N // 2)
    x = np.concatenate([half, -half]).astype(dtype)
    rng.shuffle(x)
    x[::7] += np.asarray(1e-3, dtype)
    return x


def _bound(x, dtype):
    """The compensated bound of a sum of ``x``: one rounding of the exact sum plus ``(n u)^2 sum|x|`` (Ogita, Rump, Oishi)."""
    eps = float(np.finfo(dtype).eps)
    exact = math.fsum(x.astype(np.float64))
    return eps * abs(exact) + (N * eps) ** 2 * float(np.abs(x.astype(np.float64)).sum())


def _host(contract, dtype, x):
    cell = np.zeros(1, dtype)
    hawk.deploy(_kernel(contract), targets="host", precision=dtype).bind(
        x=x.copy(), t=cell
    ).launch()
    return float(cell[0])


def _c(contract, dtype, x, tmp_path, cache_dir):
    """The value the C unit's row cells hold together: each row's sum and its correction, added exactly by ``math.fsum``."""
    art = export(
        _kernel(contract), tmp_path / "c", precision=dtype, cache_dir=cache_dir
    )
    status, held = E.run_c(art, tmp_path, N, psc_x=x)
    assert status == 0
    cells = held["wout_t"][:ROWS].astype(np.float64)
    comps = held["wout_t_comp"][:ROWS].astype(np.float64)
    return math.fsum(np.concatenate([cells, comps]))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("contract", ["auto", "compensated"])
def test_a_host_sum_stored_to_a_cell_is_within_the_compensated_bound_of_the_exact_sum(
    contract, dtype
):
    x = _data(dtype)
    got = _host(contract, dtype, x)
    assert abs(got - math.fsum(x.astype(np.float64))) <= _bound(x, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_the_host_auto_and_compensated_sums_stored_to_a_cell_have_the_same_bits(dtype):
    x = _data(dtype)
    assert _host("auto", dtype, x) == _host("compensated", dtype, x)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("contract", ["auto", "compensated"])
def test_the_c_row_cells_of_a_sum_stored_to_a_cell_hold_it_to_the_compensated_bound(
    contract, dtype, tmp_path, cache_dir
):
    x = _data(dtype)
    got = _c(contract, dtype, x, tmp_path, cache_dir)
    assert abs(got - math.fsum(x.astype(np.float64))) <= _bound(x, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_the_c_auto_and_compensated_sums_stored_to_a_cell_have_the_same_bits(
    dtype, tmp_path, cache_dir
):
    x = _data(dtype)
    assert _c("auto", dtype, x, tmp_path / "a", cache_dir) == _c(
        "compensated", dtype, x, tmp_path / "b", cache_dir
    )


def _left_fold(x):
    """What an ordered sum is: the values added one after another from the first, in the dtype of ``x``."""
    acc = x.dtype.type(0)
    for v in x:
        acc = acc + v
    return acc


@pytest.mark.parametrize("dtype", DTYPES)
def test_the_exact_sum_is_not_the_left_fold_of_the_data_so_the_refusal_is_not_a_difference_of_nothing(
    dtype,
):
    x = _data(dtype)
    assert float(_left_fold(x)) != math.fsum(x.astype(np.float64))


@pytest.mark.parametrize("dtype", DTYPES)
def test_a_host_sum_stored_to_a_cell_with_the_ordered_contract_is_refused_by_name(
    dtype,
):
    with pytest.raises(
        Exception,
        match=r"total: a sum of every sample stored to a cell with contract 'ordered' is not written for the host text",
    ):
        hawk.deploy(_kernel("ordered"), targets="host", precision=dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_a_c_sum_stored_to_a_cell_with_the_ordered_contract_is_refused_by_name(
    dtype, tmp_path, cache_dir
):
    with pytest.raises(
        Exception,
        match=r"total: a sum of every sample stored to a cell with contract 'ordered' is not written for the embedded C text",
    ):
        export(_kernel("ordered"), tmp_path / "c", precision=dtype, cache_dir=cache_dir)


def test_the_plain_contract_is_not_a_contract_of_a_sum():
    with pytest.raises(Exception, match=r"contract='plain' is not one of"):
        _kernel("plain")


def test_a_written_sum_stored_to_a_cell_states_each_contract_it_has_a_spelling_for():
    assert "aether::contract::ordered" in hawk.write_kernel(_kernel("ordered"))
    assert "aether::contract::compensated" in hawk.write_kernel(_kernel("compensated"))
    assert "aether::contract" not in hawk.write_kernel(_kernel("auto"))
