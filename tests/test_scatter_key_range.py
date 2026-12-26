"""A keyed write whose key lies outside the plane: dropped by default, clamped or unchecked when the kernel says so."""
import numpy as np
import pytest

import hawk
from hawk import Index, Mutable, Scalar
from hawk.errors import HawkError

ROWS = 4
#: The key of the middle sample: inside, one past the last row, below zero, far past the plane.
KEYS = (1, ROWS, -1, 1_000_000_000)


@hawk.kernel
def key_add(x: Scalar, key: Index, acc: Mutable[Scalar]):
    hawk.scatter(acc)[key] += x


@hawk.kernel
def key_set(x: Scalar, key: Index, acc: Mutable[Scalar]):
    hawk.scatter(acc)[key] = x


@hawk.kernel
def key_add_clamped(x: Scalar, key: Index, acc: Mutable[Scalar]):
    hawk.scatter(acc, edge="clamp")[key] += x


def _run(kernel, middle_key):
    """The plane and the memory around it after three samples write at keys 0, ``middle_key`` and 3."""
    around = np.full(4096, 7.0)
    acc = around[2048:2048 + ROWS]
    acc[:] = 0.0
    keys = np.array([0, middle_key, 3], dtype=np.int32)
    hawk.Graph().add(hawk.deploy(kernel).bind(x=np.array([1.0, 2.0, 4.0]), key=keys, acc=acc)).build().launch()
    return acc.copy(), np.delete(around, range(2048, 2048 + ROWS))


@pytest.mark.parametrize("kernel", [key_add, key_set])
@pytest.mark.parametrize("middle_key", KEYS)
def test_a_key_outside_the_plane_writes_nothing(kernel, middle_key):
    acc, outside = _run(kernel, middle_key)
    # reference: the same writes in NumPy, keeping only the keys inside the plane
    expected = np.zeros(ROWS)
    for key, value in zip((0, middle_key, 3), (1.0, 2.0, 4.0)):
        if 0 <= key < ROWS:
            expected[key] = value
    assert np.array_equal(acc, expected)
    assert np.all(outside == 7.0)


@pytest.mark.parametrize("middle_key", KEYS)
def test_a_clamped_key_writes_at_the_nearest_row(middle_key):
    acc, outside = _run(key_add_clamped, middle_key)
    # reference: np.add.at at the keys clipped to the plane
    expected = np.zeros(ROWS)
    np.add.at(expected, np.clip([0, middle_key, 3], 0, ROWS - 1), [1.0, 2.0, 4.0])
    assert np.array_equal(acc, expected)
    assert np.all(outside == 7.0)


def test_an_update_that_returns_the_old_value_states_its_edge_rule():
    with pytest.raises(HawkError, match="no old value to return"):
        @hawk.kernel
        def swap(x: Scalar, key: Index, y: Mutable[Scalar], seen: Mutable[Scalar]):
            seen = hawk.scatter(y)[key].exchange(x)


def test_an_unknown_edge_rule_is_refused_by_name():
    with pytest.raises(HawkError, match="edge is one of"):
        @hawk.kernel
        def wrapped(x: Scalar, key: Index, acc: Mutable[Scalar]):
            hawk.scatter(acc, edge="wrap")[key] += x
