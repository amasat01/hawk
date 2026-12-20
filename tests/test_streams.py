# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``hawk.Stream``: the scope that puts launches on a stream, and the refusals of a host context and of a recording.

The host rows prove what hawk itself decides (the arguments, the refusal inside a recording, that the scope reaches the door
and shows its reason). A host context is one queue, so the rows that need a real stream are marked ``gpu`` and run on a machine
with a card; their oracle is NumPy and the same call made with no stream.
"""

from __future__ import annotations

import contextvars
import ctypes
import sys
import threading

import _aerie
import numpy as np
import pytest

import hawk
from hawk import HawkError, Mutable, Scalar, Terminated, Vector, _place, streams

RNG = np.random.default_rng(20261126)


@hawk.kernel
def double_v(x: Vector[3], y: Mutable[Vector[3]]):
    y = x * 2.0


@hawk.kernel
def double(x: Scalar, y: Mutable[Scalar]):
    y = x * 2.0


@hawk.kernel(steps=1)
def count_to(stop: Scalar, terminated: Terminated, k: Mutable[Scalar]):
    kn = k + 1.0
    k = kn
    terminated = kn >= stop


# ---- host rows ----


def test_a_stream_made_on_a_host_context_is_refused_with_the_librarys_reason(
    monkeypatch,
):
    """The host door is what answers a stream made on a host-only context: its reason reaches the caller as it gave it."""
    monkeypatch.setattr(
        streams, "_door_of_device", lambda device: _place.door_of(_place.HOST)
    )
    with pytest.raises(
        HawkError, match=r"eg_stream_new: host-only context: it has one queue"
    ):
        hawk.Stream(device="cuda:0")


def test_a_device_this_machine_does_not_run_is_refused_by_name():
    # No machine has this ordinal: without a card the library does not run here, with one it has no door for the ordinal.
    with pytest.raises(
        HawkError,
        match=r"cuda library does not run here|cuda backend at .* has no runtime door for device 4096",
    ):
        hawk.Stream(device="cuda:4096")


def test_a_device_text_that_names_no_device_target_is_refused_by_name():
    with pytest.raises(
        HawkError, match=r"the place 'nowhere:0' is not '<target>:<ordinal>'"
    ):
        hawk.Stream(device="nowhere:0")


@pytest.mark.parametrize("arguments", [{}, {"theirs": 3, "device": "cuda:0"}])
def test_a_stream_is_either_adopted_or_made_never_both_and_never_neither(arguments):
    theirs = arguments.pop("theirs", None)
    with pytest.raises(HawkError, match="theirs .* or device="):
        hawk.Stream(theirs, **arguments)


def test_a_stream_handle_is_a_raw_integer_or_an_object_with_cuda_stream():
    class Theirs:
        def __cuda_stream__(self):
            return (0, 0)

    assert hawk.Stream(0)._handle == 0
    assert hawk.Stream(Theirs())._handle == 0
    with pytest.raises(HawkError, match="neither a raw stream handle"):
        hawk.Stream("a stream")


def test_a_stream_states_the_protocol_version_and_its_raw_handle():
    assert hawk.Stream(7).__cuda_stream__() == (0, 7)


def test_an_adopted_stream_is_synchronized_by_its_own_library_and_refused_by_name():
    with pytest.raises(
        HawkError, match="an adopted stream is waited for by the library that made it"
    ):
        hawk.Stream(0).synchronize()


def test_a_scope_inside_a_recording_is_refused_by_name_with_parallel_as_the_way():
    def build(x) -> hawk.Graph:
        g = hawk.Graph()
        with hawk.Stream(0):
            g.y = double_v(x)
        return g

    with pytest.raises(HawkError, match=r"inside a recording.*parallel\(\)"):
        hawk.Graph.builder(build)(RNG.normal(size=(3, 6)))


def test_a_scope_reaches_the_door_of_a_launch_and_leaving_it_leaves_the_door_alone():
    """A host door has no stream to put work on: inside a scope of a raw stream the door's own refusal of ``eg_stream_use`` is
    shown, and the same call outside the scope runs and equals NumPy."""
    x = RNG.normal(size=(3, 6))
    with hawk.Stream(5):
        with pytest.raises(HawkError, match="eg_stream_use"):
            hawk.reduce(x, "sum")
    np.testing.assert_allclose(hawk.reduce(x, "sum"), x.sum(axis=1), rtol=1e-14)


def test_the_outer_scope_is_back_after_an_exception_inside_a_nested_one():
    """The host door refuses every stream, so a launch inside a scope shows that the scope is in force: after the nested one
    raised, the outer is the scope again, and after both a launch runs and equals NumPy."""
    x = RNG.normal(size=(3, 6))
    with hawk.Stream(7) as outer:
        with pytest.raises(RuntimeError, match="inside"):
            with hawk.Stream(8):
                raise RuntimeError("inside")
        assert streams._SCOPE.get()[0] is outer
        with pytest.raises(HawkError, match="eg_stream_use"):
            hawk.reduce(x, "sum")
    assert streams._SCOPE.get() is None
    np.testing.assert_allclose(hawk.reduce(x, "sum"), x.sum(axis=1), rtol=1e-14)


def test_closing_an_adopted_stream_frees_nothing_and_closing_twice_is_harmless():
    stream = hawk.Stream(0)
    stream.close()
    stream.close()


def _count_stream_use(monkeypatch):
    """Replace the binding call of ``streams`` with a recorder of ``(thread, door, handle)``; the doors of the rows are fakes."""
    calls = []

    def record(function, *arguments):
        calls.append((threading.get_ident(), function, arguments[0]))

    monkeypatch.setattr(streams, "through_door", record)
    return calls


class _FakeDoor:
    """A door of the rows that need no library: ``apply`` only names its ``stream_use`` to the (replaced) binding call."""

    stream_use = "stream_use"


def test_two_threads_each_in_their_own_scope_launch_on_their_own_stream(monkeypatch):
    """The scope is read on the calling thread at call time: each thread's launch states its own stream to the door."""
    calls = _count_stream_use(monkeypatch)
    door = _FakeDoor()
    barrier = threading.Barrier(2)
    idents = {}

    def run(handle):
        idents[handle] = threading.get_ident()
        with hawk.Stream(handle):
            barrier.wait()  # both threads are inside their own scope before either launches
            streams.apply(door)

    threads = [threading.Thread(target=run, args=(h,)) for h in (11, 12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    launches = [
        (thread, handle) for thread, _, handle in calls if handle != 0
    ]  # not the puts back
    assert sorted(launches) == sorted((idents[h], h) for h in (11, 12))


def test_a_thread_started_inside_a_scope_follows_the_interpreters_rule_for_the_context(
    monkeypatch,
):
    """A scope is a context variable, so a new thread follows the interpreter's own rule. Where threads start
    with an empty context (``sys.flags.thread_inherit_context`` is 0) the thread is in no scope and launches on the
    default stream; where they start with a copy of the starter's context (the flag is 1, the default of a
    free-threaded build) it is in the starter's scope. A thread that runs inside a copy of the starter's context is in
    the starter's scope either way and states that stream on itself."""
    calls = _count_stream_use(monkeypatch)
    door = _FakeDoor()
    seen = []

    def launch():
        seen.append(streams._SCOPE.get())
        streams.apply(door)

    # An interpreter older than the flag starts every thread with an empty context.
    inherits = bool(getattr(sys.flags, "thread_inherit_context", 0))
    with hawk.Stream(21) as starter:
        plain = threading.Thread(target=launch)
        plain.start()
        plain.join()
        shared = threading.Thread(target=contextvars.copy_context().run, args=(launch,))
        shared.start()
        shared.join()
    assert (seen[0] is not None and seen[0][0] is starter) == inherits
    assert seen[1][0] is starter
    assert [handle for _, _, handle in calls] == [21] * (2 if inherits else 1)
    assert all(thread != threading.get_ident() for thread, _, _ in calls)


def test_a_scope_puts_back_only_the_doors_its_own_thread_stated(monkeypatch):
    """Leaving a scope restores the doors of the leaving thread: the other thread's door is on its own, never touched here."""
    calls = _count_stream_use(monkeypatch)
    stream = hawk.Stream(41)

    def other_thread_launches():
        with stream:
            streams.apply(_FakeDoor())

    with stream:
        thread = threading.Thread(target=other_thread_launches)
        thread.start()
        thread.join()
        streams.apply(_FakeDoor())
    leaving = [handle for ident, _, handle in calls if ident == threading.get_ident()]
    assert leaving == [41, 0]


def test_a_scope_left_by_its_starter_is_withdrawn_on_a_thread_that_inherited_it(
    monkeypatch,
):
    """A thread running in a copy of the starter's context states the starter's stream while the starter is in the scope. Once
    the starter has left it (and may free the stream), that thread's next launch states the stream no more: the door is put
    back on the thread, never made to name the stream again."""
    calls = _count_stream_use(monkeypatch)
    door = _FakeDoor()
    inside = threading.Event()
    left = threading.Event()
    worker_ident = []

    def worker():
        worker_ident.append(threading.get_ident())
        streams.apply(door)
        inside.set()
        left.wait()
        streams.apply(door)

    with hawk.Stream(61):
        thread = threading.Thread(target=contextvars.copy_context().run, args=(worker,))
        thread.start()
        inside.wait()
    left.set()
    thread.join()
    stated = [handle for ident, _, handle in calls if ident == worker_ident[0]]
    assert stated == [61, 0]


# ---- device rows (run on a machine with a card) ----


def _on_card_0(cupy, values):
    """``values`` as a CuPy array on card 0, the card the rows make their streams on, whatever card is current."""
    with cupy.cuda.Device(0):
        return cupy.asarray(values)


@pytest.mark.gpu
def test_a_stream_the_library_owns_runs_a_collective_with_the_values_of_numpy():
    cupy = pytest.importorskip("cupy")
    x = RNG.normal(size=(3, 50))
    stream = hawk.Stream(device="cuda:0")
    with stream:
        got = hawk.reduce(_on_card_0(cupy, x), "sum")
    stream.synchronize()
    np.testing.assert_allclose(cupy.asnumpy(got), x.sum(axis=1), rtol=1e-13)
    np.testing.assert_allclose(
        cupy.asnumpy(got), cupy.asnumpy(hawk.reduce(_on_card_0(cupy, x), "sum")), rtol=0
    )
    stream.close()


@pytest.mark.gpu
def test_a_kernel_call_on_a_stream_equals_the_call_on_the_default_stream_and_numpy():
    cupy = pytest.importorskip("cupy")
    x = RNG.normal(size=(3, 6))
    plain = double_v(_on_card_0(cupy, x))
    stream = hawk.Stream(device="cuda:0")
    with stream:
        queued = double_v(_on_card_0(cupy, x))
    stream.synchronize()
    np.testing.assert_array_equal(cupy.asnumpy(queued), cupy.asnumpy(plain))
    np.testing.assert_array_equal(cupy.asnumpy(queued), 2.0 * x)
    stream.close()


@pytest.mark.gpu
def test_a_graph_replay_on_a_stream_equals_the_replay_on_the_default_stream_and_numpy():
    cupy = pytest.importorskip("cupy")
    x = _on_card_0(cupy, RNG.normal(size=(3, 6)))

    def build(x) -> hawk.Graph:
        g = hawk.Graph()
        g.y = double_v(x)
        return g

    graph = hawk.Graph.builder(build)(x)
    graph.launch()
    graph.synchronize()
    plain = cupy.asnumpy(graph.y)
    stream = hawk.Stream(device="cuda:0")
    with stream:
        graph.launch()
    stream.synchronize()
    np.testing.assert_array_equal(cupy.asnumpy(graph.y), plain)
    np.testing.assert_array_equal(plain, 2.0 * cupy.asnumpy(x))
    graph.close()
    stream.close()


@pytest.mark.gpu
def test_nested_scopes_of_adopted_streams_restore_the_outer_stream_also_after_an_exception():
    """Oracle: the values of NumPy from a launch in each region, and the outer stream's work ordered by its own synchronize."""
    cupy = pytest.importorskip("cupy")
    x = RNG.normal(size=(3, 50))
    outer, inner = cupy.cuda.Stream(), cupy.cuda.Stream()
    with hawk.Stream(outer):
        with pytest.raises(RuntimeError, match="inside"):
            with hawk.Stream(inner):
                first = hawk.reduce(cupy.asarray(x), "sum")
                raise RuntimeError("inside")
        second = hawk.reduce(cupy.asarray(x), "sum")
    third = hawk.reduce(cupy.asarray(x), "sum")
    for got in (first, second, third):
        np.testing.assert_allclose(cupy.asnumpy(got), x.sum(axis=1), rtol=1e-13)
    assert streams._SCOPE.get() is None
    del (
        first,
        second,
        third,
        got,
    )  # the results were made while the streams were in scope: they go before the streams do


@pytest.mark.gpu
def test_a_stream_of_the_library_is_freed_when_closed_and_a_second_close_is_harmless():
    stream = hawk.Stream(device="cuda:0")
    stream.synchronize()
    stream.close()
    stream.close()


@pytest.mark.gpu
def test_a_closed_stream_of_the_library_is_refused_by_name_and_states_no_word():
    stream = hawk.Stream(device="cuda:0")
    # the binding hands out no raw word of a stream it made: whether it should is an open question of its public names
    with pytest.raises(
        HawkError, match="the stream's word is not exposed by this binding"
    ):
        stream.__cuda_stream__()
    stream.close()
    for call in (stream.synchronize, stream.__enter__):
        with pytest.raises(HawkError, match="the stream is closed"):
            call()


def _write_late(cupy, stream, plane, values):
    """Queue on ``stream`` a half-second pause and then the write of ``values`` into ``plane``; the write is still pending on
    return, with the card idle, so only work ordered behind it on that stream sees it. The pause is the C library's
    ``usleep`` run as a host function: a Python one would wait for the interpreter lock that a launch may hold."""
    late = cupy.asarray(values)
    cupy.cuda.Device().synchronize()
    pause = ctypes.cast(ctypes.CDLL(None).usleep, ctypes.c_void_p)
    with stream:
        queued = ctypes.CDLL("libcuda.so.1").cuLaunchHostFunc(
            ctypes.c_void_p(stream.ptr), pause, ctypes.c_void_p(500_000)
        )
        assert queued == 0
        plane[:] = late
    assert not stream.done


def _counting_loop(cupy):
    """A loop that counts each sample up to its stop (1 as bound), with the arrays it counts in."""
    stop, k, done = cupy.ones(64), cupy.zeros(64), cupy.zeros(64, dtype=bool)
    runner = hawk.until_done(count_to, max_steps=20, stop=stop, k=k, terminated=done)
    return runner, stop, k, done


@pytest.mark.gpu
@pytest.mark.parametrize("queue", ["adopted", "driver default"])
def test_a_loop_in_a_stream_scope_runs_behind_the_work_queued_on_that_stream(queue):
    """Oracle: every sample counts up to the stop that the work queued ahead of the run writes."""
    cupy = pytest.importorskip("cupy")
    stops = RNG.integers(2, 12, size=64).astype(float)
    runner, stop, k, done = _counting_loop(cupy)
    runner.run()  # the loop is captured now, so the run below only queues and reads back
    runner.reset()
    k[:] = 0.0
    if queue == "adopted":
        producer = cupy.cuda.Stream()
        scope = hawk.Stream(producer)
    else:
        producer = cupy.cuda.Stream.null
        scope = hawk.Stream(_aerie.EG_STREAM_DRIVER_DEFAULT)
    _write_late(cupy, producer, stop, stops)
    with scope:
        report = runner.run()
    producer.synchronize()
    assert report.done
    np.testing.assert_array_equal(cupy.asnumpy(k), stops)
    runner.close()


@pytest.mark.gpu
def test_a_loop_reset_in_a_stream_scope_runs_behind_the_work_queued_on_that_stream():
    """Oracle: a reset ordered behind a write that marks every sample done leaves every sample live."""
    cupy = pytest.importorskip("cupy")
    runner, _, _, done = _counting_loop(cupy)
    runner.run()
    producer = cupy.cuda.Stream()
    _write_late(cupy, producer, done, np.ones(64, dtype=bool))
    with hawk.Stream(producer):
        runner.reset()
    producer.synchronize()
    cupy.cuda.Device().synchronize()
    assert not cupy.asnumpy(done).any()
    runner.close()
