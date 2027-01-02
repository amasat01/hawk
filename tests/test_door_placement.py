# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""hawk asks the binding which library serves an array and keeps no table of doors of its own."""

from __future__ import annotations

import _aerie

from hawk import _place, backends


def test_hawk_holds_no_door_table_and_two_asks_for_host_memory_give_one_door():
    """The doors of a library belong to the binding: a backend object holds no dict or collection of doors, and the door
    it lists as made is the one every ask for host memory returns."""
    door = _place.door_of(_place.HOST)
    backend = backends.host()
    held = [value for value in vars(backend).values() if isinstance(value, (dict, list, tuple, set))]
    assert not [value for value in held if any(isinstance(item, _aerie.Door) for item in _items(value))]
    assert _place.door_of(_place.HOST) is door
    assert backend._runtime_door() is door
    assert door in backend._open_doors()


def _items(collection):
    """The values a dict holds, or the members of any other collection."""
    return collection.values() if isinstance(collection, dict) else collection


def test_a_plane_the_runtime_cannot_make_is_refused_as_a_hawk_error():
    """An output plane is asked of the runtime while a call's arguments are placed: its refusal reaches the caller as hawk's
    own error with the runtime's sentence, never as the binding's exception."""
    import pytest

    from hawk import _place
    from hawk.errors import HawkError

    door = _place.door_of(_place.HOST)
    with pytest.raises(HawkError):
        _place.zeroed(door, _place.HOST, (2**61,), _place.dlpack_dtype("float64"))

