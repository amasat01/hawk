# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The per-key and per-run stores on a card: the stage that ranges over the keys or over the run runs on the device.

The kernels are those of ``test_per_key_store`` and ``test_embedded_once``; the oracle is NumPy over the same values, as there; the first
row also pins the device result equal to the host library's bit for bit.
"""

from __future__ import annotations

import numpy as np
import pytest

import hawk
import test_embedded_once as once
import test_per_key_store as keyed

pytestmark = pytest.mark.gpu


def _on_card(kernel, out, name="v", **planes):
    """Run ``kernel`` over ``planes`` on the card into ``out`` (the plane called ``name``), and read it back."""
    cupy = pytest.importorskip("cupy")
    result = cupy.asarray(out)
    given = {key: cupy.asarray(value) if isinstance(value, np.ndarray) else value for key, value in planes.items()}
    hawk.deploy(kernel)(**given, **{name: result})
    return cupy.asnumpy(result)


def test_a_value_around_a_keyed_sum_is_stored_once_per_key_on_the_card_as_on_the_host():
    x = keyed._x()
    np.testing.assert_array_equal(_on_card(keyed.shifted, np.zeros(keyed.KEYS), x=x), keyed._host(keyed.shifted, np.zeros(keyed.KEYS), x=x))


def test_a_ratio_of_two_keyed_sums_is_stored_once_per_key_on_the_card():
    x, y = keyed._x(seed=1), keyed._x(seed=2) + 1.0
    got = _on_card(keyed.ratio, np.zeros(keyed.KEYS), x=x, y=y)
    want = x.reshape(keyed.KEYS, keyed.SAMPLES).sum(axis=1) / y.reshape(keyed.KEYS, keyed.SAMPLES).sum(axis=1)
    np.testing.assert_allclose(got, want, rtol=2 * keyed.BOUND, atol=0.0)


def test_a_keyed_sum_over_a_whole_run_sum_is_stored_once_per_key_on_the_card():
    x = keyed._x()
    got = _on_card(keyed.over_run, np.zeros(keyed.KEYS), x=x)
    np.testing.assert_allclose(got, x.reshape(keyed.KEYS, keyed.SAMPLES).sum(axis=1) / x.sum(), rtol=2 * keyed.BOUND, atol=0.0)


def test_a_count_around_a_keyed_sum_is_an_exact_integer_per_key_on_the_card():
    r = np.random.default_rng(3).uniform(0.0, 1.0, keyed.KEYS * keyed.SAMPLES)
    got = _on_card(keyed.counted, np.zeros(keyed.KEYS, np.uint32), r=r, tol=0.5)
    assert got.dtype == np.uint32
    assert np.array_equal(got, (np.abs(r) > 0.5).reshape(keyed.KEYS, keyed.SAMPLES).sum(axis=1))


def test_a_key_that_receives_no_live_sample_stores_the_value_of_the_identity_on_the_card():
    x = keyed._x()
    live = np.ones(keyed.KEYS * keyed.SAMPLES)
    live.reshape(keyed.KEYS, keyed.SAMPLES)[2] = 0.0
    got = _on_card(keyed.masked, np.full(keyed.KEYS, -1.0), x=x, live=live)
    want = np.where(live.reshape(keyed.KEYS, keyed.SAMPLES) > 0.5, x.reshape(keyed.KEYS, keyed.SAMPLES), 0.0).sum(axis=1) + 1.0
    assert got[2] == 1.0
    np.testing.assert_allclose(got, want, rtol=keyed.BOUND, atol=0.0)


def test_one_key_is_stored_on_the_card():
    x = keyed._x(keys=1)
    np.testing.assert_allclose(_on_card(keyed.shifted, np.zeros(1), x=x), [x.sum() + 1.0], rtol=keyed.BOUND, atol=0.0)


def test_two_kept_axes_that_are_not_adjacent_are_stored_at_their_own_coordinates_on_the_card():
    x = np.random.default_rng(4).uniform(0.0, 1.0, 5 * 3 * 4)
    got = _on_card(keyed.two_kept, np.zeros((5, 4)), x=x)
    np.testing.assert_allclose(got, 2.0 * x.reshape(5, 3, 4).sum(axis=1), rtol=keyed.BOUND, atol=0.0)


def test_a_per_run_value_around_a_sum_is_stored_once_on_the_card():
    x, y = once._x(), once._y()
    np.testing.assert_allclose(_on_card(once.shifted, np.zeros(1), "f", x=x), [x.sum() + 1.0], rtol=once.BOUND, atol=0.0)
    np.testing.assert_allclose(_on_card(once.ratio, np.zeros(1), "f", x=x, y=y), [x.sum() / y.sum()], rtol=once.BOUND, atol=0.0)
    np.testing.assert_allclose(_on_card(once.scaled, np.zeros(1), "f", x=x, gain=3.0), [3.0 * x.sum()], rtol=once.BOUND, atol=0.0)


def test_a_per_run_vector_value_is_one_cell_of_each_component_on_the_card():
    v, w = once._vectors(), once._y()
    np.testing.assert_allclose(_on_card(once.shifted_vector, np.zeros(3), "f", v=v), 2.0 * v.sum(axis=1) + 1.0, rtol=once.BOUND, atol=0.0)
    np.testing.assert_allclose(_on_card(once.mean_direction, np.zeros(3), "f", v=v, w=w), v.sum(axis=1) / w.sum(), rtol=once.BOUND, atol=0.0)
