# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A sum over the samples and a scatter by key that fold in sample order, in both directions of the C++ door.

``hawk.raise_kernel`` raises each kernel from its C++ text to the digest of its authored twin, and ``hawk.write_kernel``
writes the twin as C++ that raises back to that digest. The values of a scatter are checked against a left fold in sample
order written here in NumPy: it adds one value at a time from the first, which is the ordered contract, where ``np.sum`` and
``math.fsum`` add in another order or exactly and are not its reference. An ordered scatter folds its sample chunks in order,
so its reference is a left fold only while the launch has one chunk per cell. A sum of every sample stored to a cell states
the same contract, and the host text does not add in sample order, so it is refused by name when built.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

import hawk
from hawk import Index, Mutable, Scalar, WideOut, _ir

SOURCES = pathlib.Path(__file__).parent / "data" / "raised"
BUILD = {
    "entry": str(SOURCES / "ordered_entry.cpp"),
    "roots": [str(SOURCES)],
    "include": [str(SOURCES)],
}
N = 64
#: The plane holds as many cells as there are samples, bar a few: the ordered scatter adds in as many sample chunks as
#: the samples per cell allow, which is one chunk here, so each cell's values are one left fold in sample order.
BINS = 40
KEYS_USED = 5
RNG = np.random.default_rng(20261207)
#: Values of both signs and of very different size, so that the order of the additions changes the bits.
X = RNG.normal(size=N) * 10.0 ** RNG.integers(-8, 8, N)
KEY = RNG.integers(0, KEYS_USED, N).astype(np.int32)


@hawk.kernel
def ordered_total(x: Scalar, y: Mutable[Scalar]):
    y = x + hawk.sum(x, contract="ordered")


@hawk.kernel
def ordered_bins(key: Index, value: Scalar, bins: WideOut[Scalar]):
    hawk.scatter(bins, contract="ordered", edge="unchecked")[key] += value


#: What building the ordered sum says: the contract it states is not one the text gives (the host text, or the device text first on a card machine).
REFUSED = r"a sum of every sample stored to a cell with contract 'ordered' is not written for the (host|device) text"


def _fold_bins(key: np.ndarray, value: np.ndarray) -> np.ndarray:
    """The reference of ``ordered_bins``: each bin is the left fold of its values in sample order."""
    bins = np.zeros(BINS)
    for k, v in zip(key, value):
        bins[k] = bins[k] + v
    return bins


def _raised(name: str):
    return hawk.raise_kernel(BUILD, f"tests::{name}")


def _raised_from_text(text: str, name: str, folder: pathlib.Path):
    """Raise ``name`` from a header holding ``text``, through an entry file that includes it."""
    (folder / "written.h").write_text(text)
    (folder / "entry.cpp").write_text('#include "written.h"\n')
    build = {
        "entry": str(folder / "entry.cpp"),
        "roots": [str(folder)],
        "include": [str(folder)],
    }
    return hawk.raise_kernel(build, name)


def test_a_raised_ordered_sum_has_the_digest_of_its_twin_and_is_refused_by_name_when_built():
    raised = _raised("orderedTotal")
    assert _ir.digest(raised.walk) == _ir.digest(ordered_total.walk)
    with pytest.raises(Exception, match=REFUSED):
        raised(x=X, y=np.zeros(N))
    with pytest.raises(Exception, match=REFUSED):
        ordered_total(x=X, y=np.zeros(N))


def test_a_raised_ordered_scatter_has_the_digest_of_its_twin_and_the_values_of_a_left_fold():
    raised = _raised("orderedBins")
    assert _ir.digest(raised.walk) == _ir.digest(ordered_bins.walk)
    value = X
    got, twin = np.zeros(BINS), np.zeros(BINS)
    raised(key=KEY, value=value, bins=got)
    ordered_bins(key=KEY, value=value, bins=twin)
    assert np.array_equal(got, twin)
    assert np.array_equal(got, _fold_bins(KEY, value))


def test_a_written_ordered_sum_states_its_contract_and_raises_to_the_digest_of_its_kernel(
    tmp_path,
):
    text = hawk.write_kernel(ordered_total)
    assert "aether::contract::ordered" in text
    again = _raised_from_text(text, ordered_total.name, tmp_path)
    assert _ir.digest(again.walk) == _ir.digest(ordered_total.walk)
    with pytest.raises(Exception, match=REFUSED):
        again(x=X, y=np.zeros(N))


def test_a_written_ordered_scatter_states_its_contract_and_raises_to_the_digest_of_its_kernel(
    tmp_path,
):
    text = hawk.write_kernel(ordered_bins)
    assert "aether::contract::ordered" in text
    again = _raised_from_text(text, ordered_bins.name, tmp_path)
    assert _ir.digest(again.walk) == _ir.digest(ordered_bins.walk)
    got = np.zeros(BINS)
    again(key=KEY, value=X, bins=got)
    assert np.array_equal(got, _fold_bins(KEY, X))
