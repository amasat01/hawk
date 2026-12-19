# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The array makers ``hawk.zeros``, ``hawk.empty`` and ``hawk.pinned`` and the dtype words ``"float64"``, ``"int64"`` and
``"bool"``. Shapes, dtypes and cells are held against NumPy's own arrays; a device row needs a card."""

from __future__ import annotations

import numpy as np
import pytest

import hawk
from hawk import HawkError


@pytest.mark.parametrize("make", [hawk.zeros, hawk.empty])
@pytest.mark.parametrize("shape", [5, (5,), (3, 4), (2, 3, 4), (0,), (3, 0)])
@pytest.mark.parametrize(
    "dtype", ["float64", "float32", "int64", "int32", "uint32", "bool"]
)
def test_a_host_maker_returns_a_numpy_array_of_the_stated_shape_and_dtype_with_zero_cells(
    make, shape, dtype
):
    made = make(shape, dtype)
    reference = np.zeros(shape, dtype=dtype)
    assert isinstance(made, np.ndarray)
    assert made.shape == reference.shape and made.dtype == reference.dtype
    assert np.array_equal(made, reference)


@pytest.mark.parametrize("make", [hawk.zeros, hawk.empty])
def test_the_dtype_defaults_to_float(make):
    assert make(4).dtype == np.float64


@pytest.mark.parametrize("make", [hawk.zeros, hawk.empty])
def test_a_made_array_is_writable_and_independent_of_the_next_one(make):
    first, second = make((3,), "int64"), make((3,), "int64")
    first[:] = [1, 2, 3]
    assert np.array_equal(first, [1, 2, 3]) and np.array_equal(
        second, np.zeros(3, dtype=np.int64)
    )


def test_empty_equals_zeros_in_shape_and_dtype():
    a, b = hawk.empty((2, 5), "bool"), hawk.zeros((2, 5), "bool")
    assert a.shape == b.shape and a.dtype == b.dtype


def test_empty_holds_zeros():
    assert np.array_equal(hawk.empty((2, 5), "float32"), np.zeros((2, 5), dtype=np.float32))


def test_an_unknown_dtype_is_refused_by_name():
    with pytest.raises(HawkError, match=r"the dtype 'complex128' has no DLPack form"):
        hawk.zeros(3, "complex128")


def test_a_device_that_is_no_target_is_refused_by_name():
    with pytest.raises(
        HawkError,
        match=r"hawk.zeros: serving: the place 'nowhere:0' is not '<target>:<ordinal>' of a device target \(cuda\)",
    ):
        hawk.zeros(3, device="nowhere:0")


@pytest.mark.gpu
@pytest.mark.parametrize("make", [hawk.zeros, hawk.empty])
def test_a_device_maker_returns_a_zeroed_array_in_device_memory(make):
    made = make((3, 4), "float64", device="cuda:0")
    kind, _ = made.__dlpack_device__()
    assert kind not in (1, 3)
    assert np.array_equal(hawk.to_numpy(made), np.zeros((3, 4)))


@pytest.mark.gpu
@pytest.mark.parametrize("make", [hawk.zeros, hawk.empty])
@pytest.mark.parametrize("shape", [5, (5,), (3, 4), (2, 3, 4), (0,), (3, 0)])
@pytest.mark.parametrize("dtype", ["float64", "float32", "int64", "int32", "uint32", "bool"])
def test_a_device_maker_returns_an_array_of_the_stated_shape_and_dtype_with_zero_cells(make, shape, dtype):
    made = make(shape, dtype, device="cuda:0")
    kind, _ = made.__dlpack_device__()
    reference = np.zeros(shape, dtype=dtype)
    read_back = hawk.to_numpy(made)
    assert kind not in (1, 3)
    assert read_back.shape == reference.shape and read_back.dtype == reference.dtype
    assert np.array_equal(read_back, reference)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["float64", "float32", "int64", "int32", "uint32", "bool"])
def test_an_array_taken_to_the_device_reads_back_equal_and_a_copy_between_device_arrays_is_independent(dtype):
    source = (np.arange(12).reshape(3, 4) % 5).astype(dtype)
    on_device = hawk.asarray(source, device="cuda:0")
    assert on_device.__dlpack_device__()[0] not in (1, 3)
    np.testing.assert_array_equal(hawk.to_numpy(on_device), source)
    other = hawk.zeros(source.shape, dtype, device="cuda:0")
    hawk.copy(on_device, other)
    hawk.synchronize()
    np.testing.assert_array_equal(hawk.to_numpy(other), source)
    source[:] = 0
    np.testing.assert_array_equal(hawk.to_numpy(on_device), (np.arange(12).reshape(3, 4) % 5).astype(dtype))  # the device copy is its own memory


@pytest.mark.parametrize("shape", [4, (3, 5)])
def test_a_pinned_array_without_a_device_is_a_plain_numpy_array_of_zeros(shape):
    made = hawk.pinned(shape, "int64")
    reference = np.zeros(shape, dtype=np.int64)
    assert (
        isinstance(made, np.ndarray)
        and made.shape == reference.shape
        and made.dtype == reference.dtype
    )
    assert np.array_equal(made, reference)


def test_a_host_only_context_refuses_pinned_memory_by_the_librarys_reason():
    from hawk import _place
    from hawk.runtime import through_door

    with pytest.raises(HawkError, match=r"PINNED memory on a host-only context"):
        through_door(_place.Maker.at(_place.HOST).pinned, (3,), "float64")


def test_a_pinned_array_of_a_device_that_is_no_target_is_refused_by_name():
    with pytest.raises(
        HawkError,
        match=r"hawk.pinned: serving: the place 'nowhere:0' is not '<target>:<ordinal>' of a device target \(cuda\)",
    ):
        hawk.pinned(3, device="nowhere:0")


@pytest.mark.gpu
def test_a_pinned_array_is_numpy_memory_a_device_copy_fills_and_numpy_views_without_a_copy():
    held = hawk.pinned((3, 8), "float64", device="cuda:0")
    source = np.arange(24, dtype=np.float64).reshape(3, 8)
    on_device = hawk.asarray(source, device="cuda:0")
    hawk.copy(on_device, held)
    hawk.synchronize()
    assert np.array_equal(held, source)
    assert np.shares_memory(held, np.asarray(held))


@pytest.mark.parametrize("dtype", [np.float64, np.dtype("int64"), np.float32])
def test_a_numpy_dtype_is_taken_as_its_word(dtype):
    """Reference: NumPy's own zeros of the same dtype."""
    got = hawk.zeros((2, 3), dtype)
    want = np.zeros((2, 3), dtype)
    assert got.dtype == want.dtype and np.array_equal(got, want)


@pytest.mark.parametrize("make", [hawk.zeros, hawk.empty])
@pytest.mark.parametrize(
    "dtype", ["bool", bool, np.bool_, np.dtype(bool), "float64", float, np.float64, np.dtype("float64")]
)
def test_a_maker_takes_a_dtype_as_a_word_a_scalar_type_or_a_numpy_dtype(make, dtype):
    made = make((2, 3), dtype)
    reference = np.zeros((2, 3), dtype=dtype)
    assert hawk.to_numpy(made).dtype == reference.dtype
    assert np.array_equal(hawk.to_numpy(made), reference)
