# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The code a run over device memory shares with a run over host memory, proven on the host door.

Arrays cross by DLPack; a plan runs on the door of the memory its arrays are in; an output the caller leaves out is made by that
door and read back by the protocol; the one-call forms wait and ``hawk.synchronize`` waits on every open door. Whether a device
runs here is the device library's own answer, so the rows that need a machine without one skip on a machine with one.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

import hawk
from hawk import HawkError, Mutable, Param, Scalar
from hawk import _place as place
from hawk import backends, host_steps, runtime
from hawk.targets import TARGETS, runs_here

N = 16


@hawk.kernel
def axpb(x: Scalar, a: Param, b: Param, y: Mutable[Scalar]):
    y = a * x + b


class _Elsewhere:
    """An array that exports DLPack over host memory and states a device nothing here serves."""

    def __init__(self, array, device=(2, 0)):
        self._array, self._device = array, device

    def __dlpack__(self, **kwargs):
        return self._array.__dlpack__(**kwargs)

    def __dlpack_device__(self):
        return self._device


def _no_device_runs_here() -> bool:
    return not any(runs_here(t.id)[0] for t in TARGETS.values() if t.entry == "device")


@pytest.fixture(scope="module")
def plan(cache_dir):
    return hawk.deploy(axpb, targets=("host",), cache_dir=cache_dir)


def test_an_output_left_out_is_made_by_the_door_and_comes_back_as_a_numpy_array(plan):
    x = np.arange(N, dtype=np.float64)
    first = plan(x=x, a=2.0, b=1.0)
    second = plan(x=x, a=3.0, b=0.0)
    assert isinstance(first, np.ndarray) and first.dtype == np.float64 and first.shape == (N,)
    np.testing.assert_array_equal(first, 2.0 * x + 1.0)
    np.testing.assert_array_equal(second, 3.0 * x)          # each call made its own memory
    assert not np.shares_memory(first, second)


def test_a_made_array_is_writable_zeroed_memory_of_the_hosts_door():
    made = place.Maker.at(place.HOST).zeros((3, 4), "float32")
    assert made.shape == (3, 4) and made.dtype == np.float32 and not made.any()
    made[1, 2] = 5.0
    assert made.sum() == 5.0
    assert place.Maker.at(place.HOST).zeros((2,), "bool").dtype == np.bool_


def test_a_made_array_is_read_once_and_the_dtype_words_are_the_sidecars():
    assert [place.dlpack_dtype(w) for w in ("float64", "float32", "int64", "uint32", "bool")] == [
        (2, 64), (2, 32), (0, 64), (1, 32), (6, 8)]
    with pytest.raises(HawkError, match="has no DLPack form"):
        place.dlpack_dtype("complex128")


def test_planes_of_one_launch_in_two_places_are_refused_naming_both(plan):
    x = np.arange(N, dtype=np.float64)
    with pytest.raises(HawkError, match=r"live in one place; 'x' is on the DLPack device \(1, 0\) and 'y' is on \(2, 0\)"):
        plan.bind(x=x, y=_Elsewhere(np.zeros(N)), a=1.0, b=0.0)


@pytest.mark.skipif(not _no_device_runs_here(), reason="a device runs here")
def test_the_place_of_a_launch_is_its_device_and_the_first_array_there():
    here, there = np.zeros(3), _Elsewhere(np.zeros(3))
    assert place.place_of({"a": 1.0, "x": here}, "k") == (place.HOST, here)
    device, array = place.place_of({"x": there}, "k")
    assert device == (2, 0) and array is there
    assert place.place_of({"a": 1.0}, "k") is None


class _StreamDoor:
    """A door that states a stream, answers whether a capture holds it, and keeps what ``plane_wrap`` was given."""

    def __init__(self, blocked=False):
        self.wrapped, self._blocked = [], blocked

    def ctx_info(self):
        return {"stream": 7}

    def stream_blocked(self):
        return self._blocked

    def plane_wrap(self, array, **keywords):
        self.wrapped.append(keywords)


def test_only_an_array_in_device_memory_is_wrapped_behind_the_doors_stream():
    door = _StreamDoor()
    place.wrap(door, np.zeros(3))
    place.wrap(door, _Elsewhere(np.zeros(3)))
    assert door.wrapped == [{}, {"stream": 7}]


class _Asked(_Elsewhere):
    """A device array that keeps the stream each export was asked to order against."""

    def __init__(self, array):
        super().__init__(array)
        self.streams = []

    def __dlpack__(self, *, stream=None, **kwargs):
        self.streams.append(stream)
        return self._array.__dlpack__(**kwargs)


def test_a_launch_orders_itself_behind_its_producers_on_the_doors_stream():
    producer = _Asked(np.zeros(3))
    place.order_behind(_StreamDoor(), (producer,))
    assert producer.streams == [7]


def test_while_a_capture_holds_the_doors_stream_no_producer_is_asked_to_order_against_it():
    # ordering against a stream under capture would end the caller's capture: a wrap asks for no ordering and a launch asks no
    # producer at all, so the door's own refusal of the launch is the one the caller reads
    door, producer = _StreamDoor(blocked=True), _Asked(np.zeros(3))
    place.wrap(door, producer)
    place.order_behind(door, (producer,))
    assert door.wrapped == [{"stream": -1}] and producer.streams == []


#: The stream states the door answers (``stream_blocked()``), with the bool an older binding answers for the first two.
_STATES = {
    "free": place.STREAM_FREE,
    "blocked": place.STREAM_BLOCKED,
    "captured": place.STREAM_CAPTURED,
    "beside a capture": place.STREAM_BESIDE_CAPTURE,
    "free, as a bool": False,
    "blocked, as a bool": True,
}

#: What a hand-over (a wrap, a bind) asks a device producer for in each state: the door's stream only while no capture is near.
_HANDED_OVER = {
    "free": 7,
    "blocked": -1,
    "captured": -1,
    "beside a capture": -1,
    "free, as a bool": 7,
    "blocked, as a bool": -1,
}

#: How state 3's refusal of a launch with another library's producers begins.
_BESIDE_REFUSAL = "a launch over another library's device arrays is refused while a stream capture holds the default stream"


class _LayoutDoor(_StreamDoor):
    """A stream door whose ``array_layout`` exports its argument as the binding does: the stream it is given, the newest capsule form."""

    def array_layout(self, array, stream=None):
        stated = {} if stream is None else {"stream": stream}
        array.__dlpack__(max_version=(1, 0), **stated)
        return {}


class _Stepped(host_steps.BoundHostStep):
    """A host step bound on a device ``door`` with no function: only its hand-back after the function runs is asked."""

    def __init__(self, door):
        self._door, self._device = door, (2, 0)
        self._stream = place.stream_of(door)


@pytest.mark.parametrize("state", _STATES)
def test_a_wrap_asks_a_device_producer_for_the_doors_stream_only_while_no_capture_is_near(
    state,
):
    door = _StreamDoor(blocked=_STATES[state])
    place.wrap(door, _Asked(np.zeros(3)))
    assert door.wrapped == [{"stream": _HANDED_OVER[state]}]


@pytest.mark.parametrize("state", _STATES)
def test_a_bind_hands_the_runtime_the_stream_a_wrap_asks_for(state):
    # the runtime's plan_bind and bind_arrays export each array with the stream they are given
    _, stream = runtime._offered(
        _StreamDoor(blocked=_STATES[state]), [_Asked(np.zeros(3))], (2, 0)
    )
    assert stream == _HANDED_OVER[state]


@pytest.mark.parametrize("state", _STATES)
def test_a_look_at_a_device_arrays_layout_asks_for_no_ordering_in_every_state(state):
    producer = _Asked(np.zeros(3))
    place.layout(_LayoutDoor(blocked=_STATES[state]), producer)
    assert producer.streams == [-1]


@pytest.mark.parametrize("state", _STATES)
def test_host_memory_is_asked_no_stream_by_a_look_a_wrap_or_a_bind(state):
    door, host = _LayoutDoor(blocked=_STATES[state]), _Asked(np.zeros(3))
    host._device = place.HOST
    place.layout(door, host)
    place.wrap(door, host)
    assert host.streams == [None] and door.wrapped == [{}]
    assert runtime._offered(door, [host], place.HOST)[1] is None


#: What an ordering before a launch asks a device producer for in each state; no stream: it is not asked.
_ORDERED = {
    "free": [7],
    "blocked": [],
    "captured": [],
    "free, as a bool": [7],
    "blocked, as a bool": [],
}


@pytest.mark.parametrize("state", _ORDERED)
def test_a_launch_orders_behind_its_producers_only_while_no_capture_is_near(state):
    # blocked: the door refuses the launch with its own sentence; captured: the capture records the launch and orders it
    producer = _Asked(np.zeros(3))
    place.order_behind(_StreamDoor(blocked=_STATES[state]), (producer,))
    assert producer.streams == _ORDERED[state]


class _InCallback(_StreamDoor):
    """A door inside the callback of a host node, as the runtime is there: after ``enter`` every call of it is refused."""

    inside = False

    def enter(self):
        self.inside = True

    def _refuse(self):
        if self.inside:
            raise AssertionError("the door was called from inside a host node's callback")

    def ctx_info(self):
        self._refuse()
        return super().ctx_info()

    def stream_blocked(self):
        self._refuse()
        return super().stream_blocked()


@pytest.mark.parametrize("state", _ORDERED)
def test_a_host_steps_hand_back_orders_on_the_stream_read_at_its_bind_and_calls_no_door(state):
    # the runtime takes no call from inside a host node's callback, and it accepted the launch before the step began
    producer = _Asked(np.zeros(3))
    door = _InCallback(blocked=_STATES[state])
    step = _Stepped(door)
    door.enter()
    step._hand_back({"x": producer})
    assert producer.streams == [7]


def test_beside_a_capture_a_launch_with_another_librarys_producers_is_refused_before_any_export():
    producer = _Asked(np.zeros(3))
    with pytest.raises(HawkError, match=re.escape(_BESIDE_REFUSAL)) as refusal:
        place.order_behind(
            _StreamDoor(blocked=place.STREAM_BESIDE_CAPTURE), (producer,)
        )
    assert (
        "captured stream in scope (hawk.Stream), or end the capture first"
        in str(refusal.value)
    )
    assert producer.streams == []


def test_beside_a_capture_a_launch_with_no_foreign_producer_goes_on():
    place.order_behind(_StreamDoor(blocked=place.STREAM_BESIDE_CAPTURE), ())


@pytest.mark.parametrize("answer", [4, -1, None, "1", 2.0])
def test_a_stream_state_the_runtime_answers_that_hawk_does_not_know_is_refused_by_name(answer):
    said = re.escape(f"the runtime answered the stream state {answer!r}, which this hawk does not know")
    with pytest.raises(HawkError, match=said):
        place.wrap(_StreamDoor(blocked=answer), _Asked(np.zeros(3)))


def test_an_array_on_a_device_no_library_runs_on_is_refused_with_each_librarys_reason(plan):
    # DLPack device type 7 (Vulkan) is one no library serves, whatever the machine holds; each reason is led by the library's own
    # name, or by its position when it could not state one (a library that does not run here)
    with pytest.raises(HawkError, match=r"no library serves the DLPack device \(7, 0\): (library \d+|\w+): ."):
        plan(x=_Elsewhere(np.arange(N, dtype=np.float64), device=(7, 0)), a=1.0, b=0.0)


def test_synchronize_waits_on_the_host_door_once_it_is_open(plan):
    plan(x=np.arange(N, dtype=np.float64), a=1.0, b=0.0)
    from hawk import backends

    assert any(backend._open_doors() for backend in backends.found().values())
    assert hawk.synchronize() is None


def test_a_launch_is_waited_for_by_the_plan_and_by_the_one_call_forms(plan):
    x, out = np.arange(N, dtype=np.float64), np.zeros(N)
    bound = plan.bind(x=x, a=2.0, b=0.0, y=out)
    bound.launch()
    bound.wait()
    np.testing.assert_array_equal(out, 2.0 * x)


@pytest.mark.skipif(runs_here("cuda")[0], reason="a device runs here")
def test_deploy_for_a_stated_device_target_carries_the_librarys_reason_unchanged(cache_dir):
    why = runs_here("cuda")[1]
    with pytest.raises(HawkError) as refusal:
        hawk.deploy(axpb, targets=("host", "cuda"), cache_dir=cache_dir)
    assert why in str(refusal.value) and "does not run here" in str(refusal.value)


def test_deploy_without_targets_builds_the_targets_that_run_here(cache_dir):
    plan = hawk.deploy(axpb, cache_dir=cache_dir)
    alone = {row["target"] for row in backends._plan(tuple(TARGETS))["alone"]}
    assert plan._deployed.settings["targets"] == tuple(t for t in TARGETS if t not in alone and runs_here(t)[0])


@pytest.mark.skipif(not _no_device_runs_here(), reason="a device runs here")
def test_asarray_onto_a_device_that_does_not_run_here_carries_the_reason():
    device = next(t.id for t in TARGETS.values() if t.entry == "device")
    with pytest.raises(HawkError, match=re.escape(runs_here(device)[1])):
        hawk.asarray(np.arange(3.0), device=f"{device}:0")


@pytest.mark.parametrize(
    "device, refused_by",
    [("host:0", "serving: "), ("nowhere:0", "serving: "), ("cuda:x", "serving: "), ("embedded-c", "")],
)
def test_asarray_names_the_form_of_a_device(device, refused_by):
    """The binding reads the place and its refusal is passed on as it arrives, its entry's name first: an ordinal on a target no
    device enters, an unserved target, an ordinal that is no number. A target the binding states no ordinal for is no device
    place, which hawk says in the same words."""
    with pytest.raises(
        HawkError, match=rf"hawk.asarray: {refused_by}the place '{device}' is not '<target>:<ordinal>' of a device target"
    ):
        hawk.asarray(np.arange(3.0), device=device)


@pytest.mark.parametrize("device", ["cuda:1", "cuda"])
def test_a_device_place_is_read_by_the_binding_with_its_ordinal(device):
    backend, target, ordinal = backends.device(device)
    assert (backend.name, target, ordinal) == ("cuda", "cuda", int(device.partition(":")[2] or 0))


class _Viewable:
    """An array of another library, over host memory: it exports DLPack, is no NumPy array, and has the ``reshape`` and slicing
    every array library has, each giving another such array over the same memory (a view)."""

    def __init__(self, array):
        self._array = array
        self.shape, self.dtype = array.shape, array.dtype

    def __dlpack__(self, **kwargs):
        return self._array.__dlpack__(**kwargs)

    def __dlpack_device__(self):
        return self._array.__dlpack_device__()

    def reshape(self, *shape):
        return _Viewable(self._array.reshape(*shape))

    def __getitem__(self, key):
        return _Viewable(self._array[key])


@hawk.kernel
def column_sums(v: hawk.Vector[6], t: Mutable[hawk.Vector[6]]):
    t = hawk.sum(v)


def test_a_cell_of_several_columns_in_another_library_is_viewed_per_column_by_its_own_slicing(cache_dir):
    v = np.random.default_rng(3).uniform(-2.0, 2.0, (6, N))
    cell = np.full(6, np.nan)
    hawk.deploy(column_sums, targets=("host",), cache_dir=cache_dir)(v=v, t=_Viewable(cell))
    np.testing.assert_allclose(cell, v.sum(axis=1), rtol=1e-13)


def test_a_cell_with_the_wrong_number_of_values_or_no_slicing_is_refused_by_name(cache_dir):
    v = np.random.default_rng(3).uniform(-2.0, 2.0, (6, N))
    plan = hawk.deploy(column_sums, targets=("host",), cache_dir=cache_dir)
    with pytest.raises(HawkError, match=r"the cell 't' holds 3 value\(s\); it is one value per column, 6 here"):
        plan(v=v, t=_Viewable(np.zeros(3)))
    with pytest.raises(HawkError, match=r"the cell 't' \(_Elsewhere\) cannot be viewed per column"):
        plan(v=v, t=_Elsewhere(np.zeros(6), device=(1, 0)))


@hawk.kernel
def matrix_doubled(a: hawk.Matrix[2, 3], y: Mutable[hawk.Matrix[2, 3]]):
    y = a + a


def test_a_matrix_plane_of_another_library_given_component_major_is_viewed_by_its_own_reshape(cache_dir):
    a, y = np.random.default_rng(5).uniform(-2.0, 2.0, (6, N)), np.zeros((6, N))
    hawk.deploy(matrix_doubled, targets=("host",), cache_dir=cache_dir)(a=_Viewable(a), y=_Viewable(y))
    np.testing.assert_array_equal(y, 2.0 * a)


@hawk.kernel
def sample_doubled(sample: hawk.Grid["u", "v":4], x: Scalar) -> Scalar:  # noqa: F821 axis labels
    return x + x


def test_a_sample_shaped_plane_of_another_library_is_flattened_by_its_own_reshape(cache_dir):
    x, out = np.random.default_rng(9).uniform(-2.0, 2.0, (3, 4)), np.zeros((3, 4))
    hawk.deploy(sample_doubled, targets=("host",), cache_dir=cache_dir)(x=_Viewable(x), out=_Viewable(out))
    np.testing.assert_array_equal(out, 2.0 * x)
