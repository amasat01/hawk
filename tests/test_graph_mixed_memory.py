# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A graph over host, pinned and device memory: which door a graph takes, the kernel over host arrays that runs inside a graph of
a device, and the copy that moves data between the memories. A step runs where its arrays live; the hand-offs are the user's
(``hawk.copy``, ``hawk.pinned``).

A machine with no device proves what hawk owns with two stand-ins, which these rows say where they are used. ``_Door`` and
``_Array`` state a door's stream and an array's memory kind; they decide which door a graph takes. ``_StandInDevice`` is a second
context over the host library whose door states a stream: a graph over it is recorded and replayed by the library as any graph,
so the rows show that hawk makes a kernel over host arrays again through the graph's door, records it in order with the copies
and reads its results. They cannot show a stream, a captured copy, a driver host node or a thread: the rows that need a card
carry the ``gpu`` marker, each with the property as its sentence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import hawk
from hawk import HawkError, Mutable, Param, Scalar, Terminated, _place, backends
from hawk.runtime import PlaneStore

N = 13
X = np.linspace(0.5, 2.5, N)


@hawk.kernel
def twice(x: Scalar, y: Mutable[Scalar]):
    y = x * 2.0


@hawk.kernel
def plus3(x: Scalar, y: Mutable[Scalar]):
    y = x + 3.0


@hawk.kernel
def grow(x: Scalar, y: Mutable[Scalar]):
    y = y + x


@hawk.kernel
def ramp(rate: Scalar, goal: Param, terminated: Terminated, x: Mutable[Scalar]):
    xn = x + rate
    x = xn
    terminated = xn >= goal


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

    def __dlpack__(self, stream=None, **kwargs):
        # the bytes are host memory, which no stream orders: the stream a consumer names for its kind is not passed on
        return self._array.__dlpack__(**kwargs)

    def __dlpack_device__(self):
        return (self._kind, 0)


class _StandInDevice:
    """A second context over the host library, whose door states a stream: to the graph it is a device's door, to the library
    a door like any other. It is the one door of the graph a row moves to, so a kernel made through it is a kernel made again."""

    #: the ordinal a device's door states of itself
    device = 0

    def __init__(self):
        host = backends.host()
        manifest = next(
            m for m in backends._roster()[1]["aeries"] if m["shown"] == host.name
        )
        self._backend = backends.Backend(Path(manifest["folder"]), manifest)
        self._door = self._backend._runtime_door()

    def __getattr__(self, name):
        return getattr(self._door, name)

    def ctx_info(self):
        return {**self._door.ctx_info(), "stream": 7}

    @property
    def real(self):
        """The library's own door under the stand-in."""
        return self._door


HOST_DOOR, DEVICE_DOOR, OTHER_DEVICE_DOOR = _Door(-1), _Door(7), _Door(8)
TWICE, PLUS3 = hawk.deploy(twice), hawk.deploy(plus3)


@pytest.fixture
def device():
    """The stand-in for a device's door."""
    return _StandInDevice()


def test_a_graph_moves_to_the_device_door_when_device_work_comes_after_host_work():
    graph = hawk.GraphPipeline()
    graph._store_over(HOST_DOOR)
    graph._store_over(DEVICE_DOOR)
    assert graph._door is DEVICE_DOOR


def test_host_work_joins_a_device_graph_and_the_graph_keeps_its_door():
    graph = hawk.GraphPipeline()
    store = graph._store_over(DEVICE_DOOR)
    assert graph._store_over(HOST_DOOR) is store and graph._door is DEVICE_DOOR


@pytest.mark.parametrize("first", [HOST_DOOR, DEVICE_DOOR])
def test_a_graph_of_host_and_device_memory_takes_the_device_door_whichever_comes_first(
    first,
):
    other = DEVICE_DOOR if first is HOST_DOOR else HOST_DOOR
    graph = hawk.GraphPipeline()
    graph._store_over(first)
    store = graph._store_over(other)
    assert graph._door is DEVICE_DOOR and graph._store_over(DEVICE_DOOR) is store


def test_planes_in_two_devices_are_refused_by_name():
    graph = hawk.GraphPipeline()
    graph._store_over(DEVICE_DOOR)
    with pytest.raises(
        HawkError,
        match=r"a graph runs on one runtime.*second device's memory.*hawk.copy",
    ):
        graph._store_over(OTHER_DEVICE_DOOR)


def test_a_launch_with_planes_in_host_and_device_memory_is_refused_naming_the_copy():
    with pytest.raises(
        HawkError, match=r"live in one place.*put a hawk.copy before the launch"
    ):
        TWICE.bind(x=np.zeros(4), y=_Array(2))


@pytest.fixture
def device_memory(monkeypatch, device):
    """The stand-in as the runtime of every device's memory: an ``_Array`` of a device kind is a plane of the stand-in."""
    host_door = _place.door_of
    monkeypatch.setattr(
        _place,
        "door_of",
        lambda where: host_door(where) if where == _place.HOST else device,
    )
    return device


@pytest.mark.parametrize("toward", ["device", "host"])
def test_a_copy_between_a_device_and_plain_host_memory_in_a_graph_of_a_device_is_recorded(
    device_memory, toward
):
    """Oracle: the copy itself, read back at three replays on a changing source. The library of a card stages such a copy through
    pinned memory the graph owns; the stand-in shows that hawk records it as the one copy node of the graph."""
    plain, on_device = np.zeros(N), _Array(2, np.zeros(N))
    src, dst = (plain, on_device) if toward == "device" else (on_device, plain)
    source = src if src is plain else on_device._array

    @hawk.Graph.builder
    def moved(src, dst) -> hawk.Graph:
        g = hawk.Graph()
        hawk.copy(src, dst)
        return g

    graph = moved(src, dst)
    assert graph._door is device_memory and graph.node_kinds() == ["copy"]
    target = dst if dst is plain else on_device._array
    for scale in (1.0, -3.0, 0.25):
        source[:] = scale * X
        graph.launch()
        graph.synchronize()
        np.testing.assert_array_equal(target, scale * X)


def test_a_copy_between_two_arrays_of_one_memory_in_a_graph_needs_no_pinned_memory(
    place,
):
    src, dst = place.array(np.arange(4.0)), place.zeros(4)

    @hawk.Graph.builder
    def same_memory_copy(a, b) -> hawk.Graph:
        g = hawk.Graph()
        hawk.copy(a, b)
        g.result = b
        return g

    np.testing.assert_array_equal(
        place.host(same_memory_copy(src, dst)()), place.host(src)
    )


def test_a_kernel_over_host_arrays_is_made_again_through_the_door_it_joins(device):
    """Oracle: NumPy. The plan runs through the stand-in's own context after the join, and not before it."""
    x, y = X.copy(), np.zeros(N)
    bound = TWICE.bind(x=x, y=y)
    first = bound._door
    bound.join(PlaneStore(device))
    assert first is not device.real and bound._door is device
    bound.launch()
    bound.wait()
    np.testing.assert_array_equal(y, 2.0 * X)


def _chain(arrays, where=None, *, after_first=False):
    """The built graph of ``twice``, a copy, ``plus3``, a copy over ``arrays`` ``(x, a, b, c, z)``; ``where`` is the door the
    graph is moved to, before the first kernel or after it."""

    @hawk.Graph.builder
    def chain(x, a, b, c, z):
        g = hawk.Graph()
        if where is not None and not after_first:
            g._store_over(where)
        TWICE(x, y=a)
        if where is not None and after_first:
            g._store_over(where)
        hawk.copy(a, b)
        PLUS3(b, y=c)
        hawk.copy(c, z)
        g.result = z
        return g

    return chain(*arrays)


def _fresh():
    """``(x, a, b, c, z)``: the chain's input and its four zeroed arrays."""
    return (X.copy(), *(np.zeros(N) for _ in range(4)))


@pytest.mark.parametrize(
    "after_first",
    [False, True],
    ids=["device_door_first", "device_door_after_the_host_kernel"],
)
def test_a_host_kernel_between_copies_in_a_graph_of_a_device_equals_the_host_only_graph_and_numpy(
    device, after_first
):
    """Oracles: the same builder with no device, and NumPy's ``2 x + 3``; three replays on a changing input."""
    plain, moved = _fresh(), _fresh()
    host_graph = _chain(plain)
    device_graph = _chain(moved, device, after_first=after_first)
    assert (
        device_graph._door is device
        and host_graph.node_kinds() == device_graph.node_kinds()
    )
    assert device_graph.node_kinds() == ["launch", "copy", "launch", "copy"]
    for scale in (1.0, -3.0, 0.25):
        for arrays in (plain, moved):
            arrays[0][:] = scale * X
        host_result, device_result = host_graph(), device_graph()
        np.testing.assert_array_equal(device_result, host_result)
        np.testing.assert_array_equal(device_result, 2.0 * (scale * X) + 3.0)


def test_a_hand_made_graph_of_host_kernels_takes_the_device_door_and_runs_there(device):
    """Oracle: NumPy. The graph is moved to the stand-in between its two kernels, so the first is made again at the build."""
    x, h, z = X.copy(), np.zeros(N), np.zeros(N)
    first, second = TWICE.bind(x=x, y=h), PLUS3.bind(x=h, y=z)
    graph = hawk.GraphPipeline().add(first)
    graph._store_over(device)
    graph.add(second).build()
    assert first._door is device and second._door is device
    for _ in range(2):
        graph.launch()
        graph.synchronize()
        np.testing.assert_array_equal(z, 2.0 * X + 3.0)


@hawk.Graph.builder
def arm_and_loop(g: hawk.Graph, flag, trips, arm, body):
    """``arm`` where ``flag`` is nonzero, then ``body`` as many times as ``trips`` says, both read at every replay."""
    if flag:
        g.add(arm)
    for _ in range(trips):
        g.add(body)


def test_a_host_kernel_in_a_conditional_arm_or_a_loop_body_of_a_device_graph_is_not_refused_by_hawk(
    device,
):
    """Oracle: NumPy. The library of a card decides whether its driver takes such a node; hawk records the arm and the body."""
    flag, trips = np.array([1], dtype=np.uint32), np.array([3], dtype=np.uint32)
    x, y, w = X.copy(), np.zeros(N), np.zeros(N)
    graph = hawk.Graph()
    graph._store_over(device)
    arm_and_loop(
        graph, flag, trips, TWICE.bind(x=x, y=y), hawk.deploy(grow).bind(x=x, y=w)
    )
    graph.build()
    for take, loops in ((1, 3), (0, 2), (1, 0)):
        flag[0], trips[0], y[:], w[:] = take, loops, 0.0, 0.0
        graph.launch()
        graph.synchronize()
        np.testing.assert_array_equal(y, 2.0 * X if take else 0.0 * X)
        np.testing.assert_array_equal(w, loops * X)


def test_a_graph_kept_for_reverse_with_a_host_kernel_in_a_graph_of_a_device_is_refused_by_name(
    device,
):
    x, y = X.copy(), np.zeros(N)
    graph = hawk.Graph(record=True)
    graph._store_over(device)
    graph.add(TWICE.bind(x=x, y=y))
    with pytest.raises(
        HawkError,
        match=r"a kernel over host arrays in a graph of a device cannot be reversed yet.*pre-release",
    ):
        graph.build()


def test_a_runner_over_host_arrays_is_refused_by_name_in_a_graph_of_a_device(device):
    runner = hawk.until_done(
        ramp, max_steps=50, rate=np.linspace(0.2, 1.0, N), goal=3.0, x=np.zeros(N)
    )
    graph = hawk.Graph()
    graph._store_over(device)
    graph.add(runner)
    with pytest.raises(
        HawkError, match="a runner runs through the runtime of its own memory"
    ):
        graph.build()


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


@pytest.mark.gpu
def test_a_host_kernel_between_two_device_launches_through_pinned_memory_equals_the_host_only_graph():
    """On a card: the chain of device launch, copy to pinned host memory, host kernel, copy back, device launch gives, bit for
    bit, what the same builder gives over host arrays, at two replays on a changing device input."""
    cupy = pytest.importorskip("cupy")
    probe, flags = (
        hawk.pinned((N,), "float64", device="cuda:0"),
        hawk.pinned((N,), "float64", device="cuda:0"),
    )
    x, a, y = cupy.asarray(X), cupy.zeros(N), cupy.zeros(N)

    @hawk.Graph.builder
    def mixed(x, a, probe, flags, y):
        g = hawk.Graph()
        TWICE(x, y=a)  # a device launch
        hawk.copy(a, probe)
        PLUS3(probe, y=flags)  # a host launch over the pinned arrays
        hawk.copy(flags, y)
        TWICE(y, y=a)  # a device launch over what the host kernel wrote
        g.result = a
        return g

    graph = mixed(x, a, probe, flags, y)
    assert "launch" in graph.node_kinds() and graph.backend is not None
    for scale in (1.0, -2.0):
        x[:] = cupy.asarray(scale * X)
        np.testing.assert_array_equal(
            cupy.asnumpy(graph()), 2.0 * (2.0 * (scale * X) + 3.0)
        )


@pytest.mark.gpu
def test_the_host_kernel_sees_the_copy_in_of_its_own_replay_and_the_next_device_launch_sees_its_result():
    """On a card: the pinned buffers are poisoned between two replays; the host kernel still reads the device value of its own
    replay, and the device launch after it reads the host kernel's output of that replay."""
    cupy = pytest.importorskip("cupy")
    probe, flags = (
        hawk.pinned((N,), "float64", device="cuda:0"),
        hawk.pinned((N,), "float64", device="cuda:0"),
    )
    x, a, y = cupy.asarray(X), cupy.zeros(N), cupy.zeros(N)

    @hawk.Graph.builder
    def mixed(x, a, probe, flags, y):
        g = hawk.Graph()
        TWICE(x, y=a)
        hawk.copy(a, probe)
        PLUS3(probe, y=flags)
        hawk.copy(flags, y)
        g.result = y
        return g

    graph = mixed(x, a, probe, flags, y)
    for scale in (1.0, 5.0):
        probe[:], flags[:] = np.nan, np.nan
        x[:] = cupy.asarray(scale * X)
        np.testing.assert_array_equal(cupy.asnumpy(graph()), 2.0 * (scale * X) + 3.0)


BODY_REFUSAL = "a host step cannot be a node of the body graph of a conditional or a loop (a limit of CUDA graphs); move the step out of the body, or run the loop on the host"


@pytest.mark.gpu
def test_a_host_kernel_in_a_conditional_arm_of_a_device_graph_is_refused_by_the_door_by_name():
    """On a card: a host kernel over pinned arrays in the arm of an `if` is refused when the graph is built, in the door's words
    (the driver takes no host function node in the body graph of a conditional)."""
    cupy = pytest.importorskip("cupy")
    flag = cupy.asarray(np.array([1], dtype=np.uint32))
    staged, out = (
        hawk.pinned((N,), "float64", device="cuda:0"),
        hawk.pinned((N,), "float64", device="cuda:0"),
    )
    device_step = TWICE.bind(
        x=cupy.asarray(X), y=cupy.zeros(N)
    )  # the device launch that makes the graph a device's
    graph = hawk.Graph().add(device_step)
    arm_and_loop(
        graph,
        flag,
        cupy.asarray(np.array([0], dtype=np.uint32)),
        TWICE.bind(x=staged, y=out),
        device_step,
    )
    with pytest.raises(
        HawkError,
        match="inside a conditional arm or a WHILE body of a device recording",
    ) as refusal:
        graph.build()
    assert BODY_REFUSAL in str(refusal.value)


@pytest.mark.gpu
def test_a_host_kernel_in_a_while_body_of_a_device_graph_is_refused_by_the_door_by_name():
    """On a card: a host kernel over pinned arrays in a loop body is refused when the graph is built, in the door's words."""
    cupy = pytest.importorskip("cupy")
    trips = cupy.asarray(np.array([3], dtype=np.uint32))
    staged, total = (
        hawk.pinned((N,), "float64", device="cuda:0"),
        hawk.pinned((N,), "float64", device="cuda:0"),
    )
    device_step = TWICE.bind(
        x=cupy.asarray(X), y=cupy.zeros(N)
    )  # the device launch that makes the graph a device's
    graph = hawk.Graph().add(device_step)
    arm_and_loop(
        graph,
        cupy.asarray(np.array([0], dtype=np.uint32)),
        trips,
        device_step,
        hawk.deploy(grow).bind(x=staged, y=total),
    )
    with pytest.raises(
        HawkError,
        match="inside a conditional arm or a WHILE body of a device recording",
    ) as refusal:
        graph.build()
    assert BODY_REFUSAL in str(refusal.value)


@pytest.mark.gpu
def test_a_plan_over_device_arrays_states_the_device_backend_and_one_over_host_arrays_the_host_backend():
    cupy = pytest.importorskip("cupy")
    on_device = TWICE.bind(x=cupy.asarray(X), y=cupy.zeros(N))
    on_host = TWICE.bind(x=X.copy(), y=np.zeros(N))
    assert on_device.backend != on_host.backend
    assert (
        on_device.backend in backends.found()
        and on_host.backend == backends.host().name
    )
    assert on_device._door in backends.found()[on_device.backend]._open_doors()
