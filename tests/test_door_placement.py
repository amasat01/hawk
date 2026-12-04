# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""hawk asks the binding which library serves an array and keeps no table of doors of its own."""

from __future__ import annotations

import _aerie

from hawk import _place, backends
from hawk.targets import host_target


def test_hawk_holds_no_door_table_and_two_asks_for_host_memory_give_one_door():
    """The doors of a library belong to the binding: a backend object holds no dict or collection of doors, and the door
    it lists as made is the one every ask for host memory returns."""
    door = _place.door_of(_place.HOST)
    backend = backends.serving(host_target().id)
    held = [value for value in vars(backend).values() if isinstance(value, (dict, list, tuple, set))]
    assert not [value for value in held if any(isinstance(item, _aerie.Door) for item in _items(value))]
    assert _place.door_of(_place.HOST) is door
    assert backend.runtime_door() is door
    assert door in backend.open_doors()


def _items(collection):
    """The values a dict holds, or the members of any other collection."""
    return collection.values() if isinstance(collection, dict) else collection
