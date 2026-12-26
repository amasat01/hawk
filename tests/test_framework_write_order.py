# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A write made through a framework after a bind is ordered before the next launch, and nothing waits for it.

The arrays are CuPy's: a write queues on CuPy's stream and returns, so the launch that follows has to be ordered behind it by
hawk, not by a synchronisation of the caller. Each row binds, synchronises once, queues a long chain of writes with no wait and
enters at once; a launch that read before the chain finished reads a lesser value than the chain's last. The kernel call is the
control: it wraps its arrays at the call, so it was ordered before the bound entries were. The runner and ``set_count`` rows
write and enter on a CuPy stream of their own (on CuPy's default stream the door's blocking calls order behind the write
anyway), and hold that stream with one spinning thread before the write, so an entry that is not ordered behind it reads early on
every run, not only under load.
"""

from __future__ import annotations

import pytest

import hawk
from hawk import Mutable, Param, Scalar, Terminated
from hawk.ext import IndexSet, Kind

pytestmark = pytest.mark.gpu

#: elements per array, and the writes in the chain: long enough for the chain to still be queued when the entry is made
N = 30_000_000
WRITES = 60


@hawk.kernel
def copy(x: Scalar, y: Mutable[Scalar]):
    y = x


@hawk.kernel
def ramp(rate: Scalar, goal: Param, terminated: Terminated, xx: Mutable[Scalar]):
    xn = xx + rate
    xx = xn
    terminated = xn >= goal


@hawk.kernel(kind=Kind("prefix", samples=IndexSet(prefix=True)))
def counted(x: Scalar, y: Mutable[Scalar]):
    y = x + 1.0


@pytest.fixture(name="cupy")
def _cupy():
    return pytest.importorskip("cupy")


def _queue_writes(array, value: float) -> None:
    """Zero ``array`` and add ``value`` to it ``WRITES`` times, on CuPy's stream, with no wait after."""
    array[:] = 0.0
    for _ in range(WRITES):
        array += value


def _settled(cupy, array, want: float) -> None:
    """Wait for everything queued and require every element of ``array`` to be ``want``."""
    cupy.cuda.Device().synchronize()
    assert float(array.min()) == want
    assert float(array.max()) == want


def test_the_kernel_call_reads_a_write_queued_before_it(cupy):
    x, y = cupy.zeros(N), cupy.zeros(N)
    _queue_writes(x, 1.0)
    copy(x, y=y)
    _settled(cupy, y, WRITES)


def test_a_bound_plan_launch_reads_a_write_queued_after_the_bind(cupy):
    x, y = cupy.zeros(N), cupy.zeros(N)
    plan = hawk.deploy(copy).bind(x=x, y=y)
    cupy.cuda.Device().synchronize()
    _queue_writes(x, 1.0)
    plan.launch()
    _settled(cupy, y, WRITES)


def test_a_graph_replay_reads_a_write_queued_after_the_build(cupy):
    x, y = cupy.zeros(N), cupy.zeros(N)
    graph = hawk.Graph().add(hawk.deploy(copy).bind(x=x, y=y)).build()
    cupy.cuda.Device().synchronize()
    _queue_writes(x, 1.0)
    graph.launch()
    _settled(cupy, y, WRITES)


#: the runner rows: the samples (the automatic step loop that runs a batch this small is the one the door writes) and the steps
#: one run takes
SAMPLES = 100
STEPS = 4
#: clock cycles the holding kernel spins: a launch that is not ordered behind the caller's stream runs long before it ends
HOLD_CYCLES = 1_000_000_000
#: streams the ``set_count`` and ``clear`` rows enter on, one after the other
STREAMS = 4

_SPIN = r"""
extern "C" __global__ void hold(long long cycles) {
    long long start = clock64();
    while (clock64() - start < cycles) {}
}
"""


def _ramp_runner(cupy, rate, xx):
    runner = hawk.until_done(ramp, max_steps=STEPS, rate=rate, goal=1e9, xx=xx)
    cupy.cuda.Device().synchronize()
    return runner


def _held_write(cupy, array, value: float) -> None:
    """Hold CuPy's current stream with one spinning thread, then fill ``array`` with ``value`` behind it, with no wait after: the
    write lands only once the hold ends, so a launch that reads ``array`` sooner was not ordered behind the stream."""
    cupy.RawKernel(_SPIN, "hold")((1,), (1,), (cupy.int64(HOLD_CYCLES),))
    array.fill(value)


def test_a_runner_run_reads_a_write_queued_after_the_build(cupy):
    rate, xx = cupy.zeros(SAMPLES), cupy.zeros(SAMPLES)
    runner = _ramp_runner(cupy, rate, xx)
    with cupy.cuda.Stream(non_blocking=True):
        _held_write(cupy, rate, 1.0)
        runner.run()
    _settled(cupy, xx, STEPS)


def test_a_second_runner_run_reads_a_write_queued_after_the_first(cupy):
    rate, xx = cupy.zeros(SAMPLES), cupy.zeros(SAMPLES)
    runner = _ramp_runner(cupy, rate, xx)
    runner.run()
    cupy.cuda.Device().synchronize()
    with cupy.cuda.Stream(non_blocking=True):
        _held_write(cupy, rate, 1.0)
        runner.run()
    _settled(cupy, xx, STEPS)  # the first run read a zero rate



def test_a_runner_reset_then_run_advances_the_state(cupy):
    rate, xx = cupy.ones(SAMPLES), cupy.zeros(SAMPLES)
    runner = _ramp_runner(cupy, rate, xx)
    runner.run()
    cupy.cuda.Device().synchronize()
    xx[:] = 0.0
    runner.reset()
    runner.run()
    _settled(cupy, xx, 4.0)


def test_a_runner_reset_and_run_read_a_write_queued_after_the_reset(cupy):
    rate, xx = cupy.zeros(SAMPLES), cupy.zeros(SAMPLES)
    runner = _ramp_runner(cupy, rate, xx)
    runner.run()
    cupy.cuda.Device().synchronize()
    xx[:] = 0.0
    with cupy.cuda.Stream(non_blocking=True):
        runner.reset()
        _held_write(cupy, rate, 1.0)
        runner.run()
    _settled(cupy, xx, STEPS)


def _after_a_held_write(cupy, array, value: float, enter) -> list:
    """What ``array`` holds after ``enter()`` was called behind a held write of ``value``, on each of ``STREAMS`` streams that live
    together. The driver maps streams to a few hardware queues, and work of two streams on one queue runs in order by luck; the
    streams of this many cannot all share the queue of the library's own."""
    streams = [cupy.cuda.Stream(non_blocking=True) for _ in range(STREAMS)]
    found = []
    for stream in streams:
        with stream:
            _held_write(cupy, array, value)
            enter()
        cupy.cuda.Device().synchronize()
        found.append(float(array[0]))
    return found


def test_set_count_lands_after_a_write_queued_to_the_count_plane(cupy):
    x, y = cupy.arange(SAMPLES, dtype=cupy.float64), cupy.zeros(SAMPLES)
    count = cupy.full(1, SAMPLES, dtype=cupy.uint32)
    plan = hawk.deploy(counted).bind(x=x, y=y, active_count=count)
    cupy.cuda.Device().synchronize()
    found = _after_a_held_write(cupy, count, SAMPLES, lambda: plan.set_count(4))
    assert found == [4.0] * STREAMS


def test_clear_lands_after_a_write_queued_to_the_plane_it_zeroes(cupy):
    x, y = cupy.zeros(SAMPLES), cupy.zeros(SAMPLES)
    plan = hawk.deploy(copy).bind(x=x, y=y)
    cupy.cuda.Device().synchronize()
    found = _after_a_held_write(cupy, y, 7.0, lambda: plan.clear("y"))
    assert found == [0.0] * STREAMS
