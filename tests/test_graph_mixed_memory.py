# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A graph over host, pinned and device memory: which door a graph takes, which launches it refuses, and the copy that moves data
between the memories. The door's choice is proven here with stand-in doors; the device-host-device chain needs a device and its
rows carry the ``gpu`` marker."""

from __future__ import annotations

import numpy as np
import pytest

import hawk
from hawk import HawkError
from hawk.graph import GraphPipeline


class _Door:
    """A stand-in door: it states whether it has a stream, as a device door does and the host door does not."""

    def __init__(self, stream):
        self._stream = stream

    def ctx_info(self):
        return {"stream": self._stream}


class _Array:
    """An array that exports DLPack over host memory and states the memory ``kind`` it is in."""

    def __init__(self, kind, array=None):
        self._array = np.zeros(4) if array is None else array
        self._kind = kind

    def __dlpack__(self, **kwargs):
        return self._array.__dlpack__(**kwargs)

    def __dlpack_device__(self):
        return (self._kind, 0)


HOST_DOOR, DEVICE_DOOR, OTHER_DEVICE_DOOR = _Door(-1), _Door(7), _Door(8)


def test_a_graph_moves_to_the_device_door_when_device_work_comes_after_host_work():
    graph = GraphPipeline()
    graph._store_over(HOST_DOOR)
    graph._store_over(DEVICE_DOOR)
    assert graph._door is DEVICE_DOOR


def test_host_work_joins_a_device_graph_and_the_graph_keeps_its_door():
    graph = GraphPipeline()
    store = graph._store_over(DEVICE_DOOR, launch=True)
    assert graph._store_over(HOST_DOOR) is store and graph._door is DEVICE_DOOR


@pytest.mark.parametrize("first", [HOST_DOOR, DEVICE_DOOR])
def test_a_kernel_launch_on_the_other_memory_is_refused_by_name(first):
    other = DEVICE_DOOR if first is HOST_DOOR else HOST_DOOR
    graph = GraphPipeline()
    graph._store_over(first, launch=True)
    with pytest.raises(
        HawkError,
        match=r"GraphPipeline: a graph runs on one door.*host_step.*hawk.copy and hawk.pinned",
    ):
        graph._store_over(other, launch=True)


def test_a_device_item_after_a_host_kernel_is_refused_and_two_devices_are_refused():
    graph = GraphPipeline()
    graph._store_over(HOST_DOOR, launch=True)
    with pytest.raises(HawkError, match="a host kernel in a device graph"):
        graph._store_over(DEVICE_DOOR)
    graph = GraphPipeline()
    graph._store_over(DEVICE_DOOR)
    with pytest.raises(HawkError, match="planes in two devices"):
        graph._store_over(OTHER_DEVICE_DOOR)


def test_a_copy_between_host_and_device_in_a_graph_refuses_a_pageable_host_array_by_name():
    pageable, device = np.zeros(4), _Array(2)

    @hawk.Graph.builder
    def to_device() -> hawk.Graph:
        g = hawk.Graph()
        hawk.copy(pageable, device)
        return g

    with pytest.raises(
        HawkError,
        match=r"hawk.copy: inside a graph, the host side .* pinned memory; make it with hawk.pinned",
    ):
        to_device()


def test_a_copy_between_two_arrays_of_one_memory_in_a_graph_needs_no_pinned_memory(place):
    src, dst = place.array(np.arange(4.0)), place.zeros(4)

    @hawk.Graph.builder
    def same_memory_copy(a, b) -> hawk.Graph:
        g = hawk.Graph()
        hawk.copy(a, b)
        g.result = b
        return g

    np.testing.assert_array_equal(place.host(same_memory_copy(src, dst)()), place.host(src))


@pytest.mark.gpu
def test_a_device_host_device_chain_through_pinned_memory_equals_the_one_device_chain():
    cupy = pytest.importorskip("cupy")
    n = 32
    x = cupy.arange(n, dtype=cupy.float64)
    staged, y = hawk.pinned((n,), "float64", device="cuda:0"), cupy.zeros(n)

    @hawk.host_step
    def double(a: hawk.Mutable[hawk.Scalar]):
        a[:] = a * 2.0

    @hawk.Graph.builder
    def chain(x, staged, y) -> hawk.Graph:
        g = hawk.Graph()
        hawk.copy(x, staged)
        double(a=staged)
        hawk.copy(staged, y)
        g.result = y
        return g

    np.testing.assert_array_equal(
        cupy.asnumpy(chain(x, staged, y)()), 2.0 * cupy.asnumpy(x)
    )
