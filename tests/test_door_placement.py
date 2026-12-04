# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""hawk asks the binding which library serves an array and keeps no table of doors of its own."""

from __future__ import annotations

import _osprey

from hawk import _place, ospreys
from hawk.targets import host_target


def test_hawk_holds_no_door_table_and_two_asks_for_host_memory_give_one_door():
    """The doors of a library belong to the binding: an OSPREY object holds no dict or collection of doors, and the door
    it lists as made is the one every ask for host memory returns."""
    door = _place.door_of(_place.HOST)
    osprey = ospreys.serving(host_target().id)
    held = [value for value in vars(osprey).values() if isinstance(value, (dict, list, tuple, set))]
    assert not [value for value in held if any(isinstance(item, _osprey.Door) for item in _items(value))]
    assert _place.door_of(_place.HOST) is door
    assert osprey.runtime_door() is door
    assert door in osprey.open_doors()


def _items(collection):
    """The values a dict holds, or the members of any other collection."""
    return collection.values() if isinstance(collection, dict) else collection
