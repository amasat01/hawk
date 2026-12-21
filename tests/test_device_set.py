# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Where an array is placed: ``hawk.asarray(x, device=...)`` names the member, the library answers, a call follows its planes.

hawk passes the member on and decides nothing about it. The first rows assert on what the door is given and on a library's
reason reaching the caller as a ``HawkError``. The rows marked ``gpu`` run the work: a row of :data:`PLACES` makes it on one device
while another, or the same, is the array library's current one, and its values are checked against NumPy or the host library. The
pair on device 0 alone runs on one card; the other pairs, and every refusal across two devices, are skipped below two devices.
"""

from __future__ import annotations

import math
import re

import numpy as np
import pytest
from conftest import refuse_device_row

import hawk
from hawk import HawkError, Mutable, Param, Scalar, Terminated
from hawk import _place as place
from hawk.ext import Guard, Kind
from hawk.targets import TARGETS, runs_here

N = 4096


def _cards() -> int:
    try:
        import cupy

        return cupy.cuda.runtime.getDeviceCount()
    except Exception:
        return 0


ONE_CARD = pytest.mark.skipif(_cards() < 1, reason="needs a CUDA device and cupy")
TWO_CARDS = pytest.mark.skipif(
    _cards() < 2, reason=f"needs two CUDA devices (>= 2 devices; {_cards()} visible)"
)
#: ``(device of the arrays, device current while the work runs)``.
PLACES = [
    pytest.param(0, 0, id="on0-current0", marks=ONE_CARD),
    pytest.param(1, 0, id="on1-current0", marks=TWO_CARDS),
    pytest.param(0, 1, id="on0-current1", marks=TWO_CARDS),
]


@hawk.kernel
def affine(x: Scalar, a: Param, y: Mutable[Scalar]):
    y = a * x + 1.0


def climb_step(rate: Scalar, goal: Param, terminated: Terminated, x: Mutable[Scalar]):
    xn = x + rate
    x = xn
    terminated = xn >= goal


climb = hawk.steps(
    hawk.kernel(climb_step, kind=Kind("device_set_rows", guard=Guard(active_set=True))),
    1,
)


@pytest.fixture
def cp():
    """cupy, with device 0 current again after the row."""
    refuse_device_row()
    import cupy

    yield cupy
    cupy.cuda.Device(0).use()


@pytest.fixture(scope="module")
def affine_plan():
    """One deployed plan, used by every row on whatever device its planes are."""
    return hawk.deploy(affine)


def _there(cp, device, host):
    """The NumPy array ``host`` in the memory of device ``device``."""
    with cp.cuda.Device(device):
        there = cp.asarray(host)
        cp.cuda.Device().synchronize()
        return there


def _read(cp, array):
    """The values of ``array`` (cupy's, or hawk's export of a device plane), read with its own device current."""
    here = cp.from_dlpack(array)
    with here.device:
        here.device.synchronize()
        return cp.asnumpy(here)


def _zero(cp, array):
    with array.device:
        array[...] = 0
        array.device.synchronize()


class _Door:
    """A door that records the plane it is asked to make and stops there."""

    def __init__(self):
        self.asked = []

    def array_layout(self, array):
        """The shape as a door reads it: through the array's DLPack export, never its attributes."""
        return {"shape": np.from_dlpack(array).shape, "dtype": (2, 64, 1)}

    def plane_wrap(self, array, stream=None):
        return "source"

    def plane_new(self, shape, code, bits, **kwargs):
        self.asked.append(kwargs)
        raise HawkError("recorded")

    def plane_free(self, plane):
        pass


def test_a_plane_made_for_a_device_states_the_member_of_its_place():
    """The maker of device ``(2, 1)`` asks its door for a plane on member 1; the host maker states no member."""
    door = _Door()
    with pytest.raises(HawkError, match="recorded"):
        place.Maker(door, (2, 1)).copy_of(np.zeros(3))
    with pytest.raises(HawkError, match="recorded"):
        place.Maker(door, (2, 1)).zeros((3,), "float64")
    with pytest.raises(HawkError, match="recorded"):
        place.Maker(door, place.HOST).zeros((3,), "float64")
    assert [asked["device"] for asked in door.asked] == [
        1,
        1,
        place._aerie.EG_DEVICE_DEFAULT,
    ]


@pytest.mark.skipif(
    any(runs_here(t.id)[0] for t in TARGETS.values() if t.entry == "device"),
    reason="a device runs here",
)
def test_a_call_follows_its_planes_and_the_library_answers_for_a_member_that_does_not_run_here():
    class Elsewhere:
        """An array that exports DLPack over host memory and states member 1 of a device."""

        def __init__(self, array):
            self._array = array

        def __dlpack__(self, **kwargs):
            return self._array.__dlpack__(**kwargs)

        def __dlpack_device__(self):
            return (2, 1)

    # the library answers: the device the planes state, and each backend's reason (a device library built here has no runtime)
    with pytest.raises(
        HawkError,
        match=r"no library serves the DLPack device \(2, 1\): .*states no runtime",
    ):
        hawk.reduce(Elsewhere(np.zeros((3, 6))), "sum")


def test_a_copy_between_host_planes_is_the_one_member_copy():
    src, dst = np.arange(6.0), np.zeros(6)
    assert hawk.copy(src, dst) is dst
    np.testing.assert_array_equal(dst, src)


@pytest.mark.gpu
@ONE_CARD
def test_a_device_past_the_last_is_refused_with_the_librarys_count(cp):
    count = cp.cuda.runtime.getDeviceCount()
    past = f"cuda:{count}"
    for ask in (
        lambda: hawk.asarray(np.zeros(3), device=past),
        lambda: hawk.device_props(past),
        lambda: hawk.Stream(device=past),
    ):
        with pytest.raises(
            HawkError, match=re.escape(f"the driver sees {count} device(s)")
        ):
            ask()


@pytest.mark.gpu
@pytest.mark.parametrize("at, current", PLACES)
def test_a_selected_device_is_the_one_the_array_and_the_properties_are_of(
    cp, at, current
):
    cp.cuda.Device(current).use()
    made = hawk.asarray(np.arange(8.0), device=f"cuda:{at}")
    assert tuple(made.__dlpack_device__()) == (2, at)
    assert hawk.asarray(made, device=f"cuda:{at}") is made
    np.testing.assert_array_equal(hawk.to_numpy(made), np.arange(8.0))
    props, theirs = hawk.device_props(f"cuda:{at}"), cp.cuda.Device(at)
    attributes = theirs.attributes
    assert (
        props["sm_count"],
        props["clock_rate_khz"],
        f"{props['cc_major']}{props['cc_minor']}",
    ) == (
        attributes["MultiProcessorCount"],
        attributes["ClockRate"],
        theirs.compute_capability,
    )
    assert cp.cuda.runtime.getDevice() == current


@pytest.mark.gpu
@pytest.mark.parametrize("at, current", PLACES)
def test_a_launch_runs_where_its_planes_are_whatever_is_current(
    cp, affine_plan, at, current
):
    """A call, a bound launch, a stream of the planes' device and a graph, after the same plan ran on the current device."""
    host = np.arange(float(N))
    affine_plan.run(x=_there(cp, current, host), a=1.0)
    x, y = _there(cp, at, host), _there(cp, at, np.zeros(N))
    cp.cuda.Device(current).use()
    made = affine_plan.run(x=x, a=2.0)
    assert made.device.id == at and cp.cuda.runtime.getDevice() == current
    np.testing.assert_array_equal(_read(cp, made), affine_plan.run(x=host, a=2.0))
    np.testing.assert_array_equal(_read(cp, made), 2.0 * host + 1.0)

    cp.cuda.Device(current).use()
    bound = affine_plan.bind(x=x, y=y, a=3.0)
    bound.launch()
    bound.wait()
    np.testing.assert_array_equal(_read(cp, y), 3.0 * host + 1.0)

    _zero(cp, y)
    cp.cuda.Device(current).use()
    stream = hawk.Stream(device=f"cuda:{at}")
    with stream:
        bound.launch()
    stream.synchronize()
    np.testing.assert_array_equal(_read(cp, y), 3.0 * host + 1.0)

    cp.cuda.Device(current).use()
    graph = hawk.Graph().add(bound).build()
    for _ in range(2):
        _zero(cp, y)
        cp.cuda.Device(current).use()
        graph.launch()
        hawk.synchronize()
        np.testing.assert_array_equal(_read(cp, y), 3.0 * host + 1.0)


@pytest.mark.gpu
@pytest.mark.parametrize("at, current", PLACES)
def test_whole_plane_operations_run_where_their_planes_are(cp, at, current):
    rng = np.random.default_rng(3)
    values = rng.integers(-500, 500, N).astype(np.float64)
    keys = rng.integers(0, 7, N).astype(np.int32)
    keep = rng.random(N) < 0.4
    left, right = np.arange(6.0).reshape(2, 3), np.arange(6.0, 12.0).reshape(3, 2)
    v, k, b = _there(cp, at, values), _there(cp, at, keys), _there(cp, at, keep)
    a0, a1 = _there(cp, at, left), _there(cp, at, right)
    cp.cuda.Device(current).use()

    total = hawk.reduce(v, "sum")
    assert total.device.id == at
    assert _read(cp, total)[0] == math.fsum(values)
    cp.cuda.Device(current).use()
    kept, count = hawk.compact(b)
    hawk.synchronize()
    live = np.flatnonzero(keep)
    assert _read(cp, count)[0] == live.size
    np.testing.assert_array_equal(_read(cp, kept)[: live.size], live)
    cp.cuda.Device(current).use()
    order, _starts = hawk.sort(k, bound=7)
    hawk.reorder([v], order)
    hawk.synchronize()
    np.testing.assert_array_equal(_read(cp, v), values[np.argsort(keys, kind="stable")])
    cp.cuda.Device(current).use()
    product = hawk.matmul(a0, a1)
    hawk.synchronize()
    assert product.device.id == at
    np.testing.assert_array_equal(_read(cp, product), left @ right)


@pytest.mark.gpu
@pytest.mark.parametrize("at, current", PLACES)
def test_a_run_until_done_compacts_resets_and_reruns_where_its_planes_are(
    cp, at, current
):
    rate = (
        np.random.default_rng(5).integers(2, 33, 6000) / 64.0
    )  # sums of multiples of 1/64 are exact
    want = np.ceil(10.0 / rate) * rate
    r, x = _there(cp, at, rate), _there(cp, at, np.zeros(rate.size))
    cp.cuda.Device(current).use()
    runner = hawk.until_done(
        hawk.deploy(climb),
        max_steps=1000,
        active=hawk.ActiveSet(every=8, reorder=0.5),
        rate=r,
        goal=10.0,
        x=x,
    )
    for run in range(2):
        if run:
            runner.reset()
            _zero(cp, x)
        cp.cuda.Device(current).use()
        report = runner.run()
        assert report.done and report.compactions > 0 and report.reorders > 0
        np.testing.assert_array_equal(_read(cp, x), want)
    runner.close()


@pytest.mark.gpu
@pytest.mark.parametrize("at, current", PLACES)
def test_a_host_step_of_a_graph_runs_with_its_planes_device_current(
    cp, affine_plan, at, current
):
    host = np.arange(float(N))
    x, mid, y = (
        _there(cp, at, host),
        _there(cp, at, np.zeros(N)),
        _there(cp, at, np.zeros(N)),
    )
    seen = []

    @hawk.host_step
    def doubled(mid, y: hawk.Mutable):
        seen.append((cp.cuda.runtime.getDevice(), mid.device.id))
        y[...] = 2.0 * mid

    cp.cuda.Device(current).use()
    # the launches hold both of the step's planes before the recording reaches the step
    graph = (
        hawk.Graph()
        .add(affine_plan.bind(x=x, y=y, a=1.0))
        .add(affine_plan.bind(x=y, y=mid, a=0.0))
    )
    graph = graph.add(doubled(mid=mid, y=y)).build()
    for _ in range(2):
        _zero(cp, y)
        cp.cuda.Device(current).use()
        graph.launch()
        hawk.synchronize()
        np.testing.assert_array_equal(_read(cp, y), 2.0 * np.ones(N))
    assert seen == [(at, at)] * 2


def _two_devices(cp):
    """``x`` and a zeroed ``y`` on device 0, the same pair on device 1, device 0 current."""
    host = np.arange(float(N))
    pairs = [(_there(cp, d, host), _there(cp, d, np.zeros(N))) for d in (0, 1)]
    cp.cuda.Device(0).use()
    return pairs


@pytest.mark.gpu
@TWO_CARDS
def test_planes_of_two_devices_are_refused_naming_both_and_nothing_is_written(
    cp, affine_plan
):
    (x0, _y0), (_x1, y1) = _two_devices(cp)
    named = re.escape("'x' is on the DLPack device (2, 0) and 'y' is on (2, 1)")
    for ask in (
        lambda: affine_plan.run(x=x0, y=y1, a=2.0),
        lambda: affine_plan.bind(x=x0, y=y1, a=2.0),
    ):
        with pytest.raises(HawkError, match=named):
            ask()
    assert not _read(cp, y1).any()


@pytest.mark.gpu
@TWO_CARDS
def test_a_graph_refuses_a_launch_over_another_devices_planes(cp, affine_plan):
    (x0, y0), (x1, y1) = _two_devices(cp)
    graph = hawk.Graph().add(affine_plan.bind(x=x0, y=y0, a=2.0))
    other = affine_plan.bind(x=x1, y=y1, a=2.0)
    with pytest.raises(
        HawkError,
        match="a graph runs on one runtime, and this item's planes are in a second device's memory",
    ):
        graph.add(other)
    assert not _read(cp, y0).any() and not _read(cp, y1).any()


@pytest.mark.gpu
@TWO_CARDS
def test_an_adopted_stream_of_another_device_is_refused_by_the_planes_door(
    cp, affine_plan
):
    _first, (x1, y1) = _two_devices(cp)
    theirs = cp.cuda.Stream(non_blocking=True)  # of device 0
    with pytest.raises(
        HawkError,
        match="the stream belongs to another context than device 1's primary context",
    ):
        with hawk.Stream(theirs):
            affine_plan.run(x=x1, y=y1, a=2.0)
    assert not _read(cp, y1).any()


@pytest.mark.gpu
@TWO_CARDS
def test_an_operation_given_a_plane_of_another_device_is_refused_naming_both(cp):
    (x0, y0), (x1, _y1) = _two_devices(cp)
    a0, a1 = _there(cp, 1, np.ones((2, 3))), _there(cp, 1, np.ones((3, 2)))
    out = _there(cp, 0, np.zeros((2, 2)))
    cp.cuda.Device(0).use()
    named = "a kDLCUDA plane of device 0 on the context of device 1"
    for ask in (lambda: hawk.matmul(a0, a1, out=out), lambda: hawk.copy(x1, y0)):
        with pytest.raises(HawkError, match=named):
            ask()
    assert not _read(cp, out).any() and not _read(cp, y0).any()
    with pytest.raises(
        HawkError,
        match=re.escape("the array is on the DLPack device (2, 1), not on 'cuda:0'"),
    ):
        hawk.asarray(x1, device="cuda:0")
