# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A read of a device result after a launch that nothing waited for: hawk's host read and another library's import see the
finished values. The oracle is the same kernel run on the host. The kernel is long enough that its launch is still running
when the read starts."""

from __future__ import annotations

import contextlib

import numpy as np
import pytest

import hawk
import hawk.math
from hawk import HawkError, Mutable, Scalar, _place
from hawk.artifact import build_bundle

LANES = 1_000_000


@hawk.kernel
def churn(x: Scalar, y: Mutable[Scalar]):
    v = x
    for _ in range(40):
        v = v + hawk.math.sin(v) * hawk.math.exp(-v * v)
    y = v


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    directory = tmp_path_factory.mktemp("export_order")
    host = build_bundle([churn], directory / "host", targets=("host",))
    card = build_bundle([churn], directory / "card", targets=("cuda",))
    x = np.linspace(0.1, 1.0, LANES)
    want = np.zeros(LANES)
    hawk.plan(hawk.load(host.directory, "churn"), hawk.HostSerial).bind(
        x=x, y=want
    ).launch()
    return hawk.plan(hawk.load(card.directory, "churn"), hawk.DeviceKernel), x, want


def _bound(built):
    """A launch bound over fresh device arrays, with nothing queued behind it, its output array and the host's values."""
    plan, x, want = built
    there = hawk.asarray(x, device="cuda:0")
    out = hawk.asarray(np.zeros(LANES), device="cuda:0")
    bound = plan.bind(x=there, y=out)
    hawk.synchronize()
    return bound, out, want


def _agrees(got, want):
    # the card's sin and exp differ from the host's by a few ulp per pass; a value that was not written is 0, at least 0.1 away
    np.testing.assert_allclose(np.asarray(got), want, rtol=1e-12, atol=0)


class _Counting:
    """A door that counts the waits asked of it and passes every call on."""

    def __init__(self, door):
        self.door, self.waits = door, 0

    def sync(self):
        self.waits += 1
        self.door.sync()

    def __getattr__(self, name):
        return getattr(self.door, name)


@pytest.mark.gpu
@pytest.mark.parametrize("stream", ("none", "made"))
def test_a_host_read_after_an_unwaited_launch_sees_its_values(built, stream):
    bound, out, want = _bound(built)
    scope = (
        contextlib.nullcontext() if stream == "none" else hawk.Stream(device="cuda:0")
    )
    with scope:
        bound.launch()
    _agrees(hawk.to_numpy(out), want)


@pytest.mark.gpu
@pytest.mark.parametrize("stream", ("none", "made"))
def test_a_warp_import_after_an_unwaited_launch_sees_its_values(built, stream):
    wp = pytest.importorskip("warp")
    wp.init()
    bound, out, want = _bound(built)
    scope = (
        contextlib.nullcontext() if stream == "none" else hawk.Stream(device="cuda:0")
    )
    with scope:
        bound.launch()
    _agrees(wp.from_dlpack(out).numpy(), want)


@pytest.mark.gpu
def test_a_read_inside_the_scope_of_a_callers_stream_waits_for_it(built):
    """A read after the scope has ended is the caller's to order. Whether Warp's import waits by itself for such a stream is
    not established; no row relies on it."""
    wp = pytest.importorskip("warp")
    wp.init()
    bound, out, want = _bound(built)
    theirs = wp.Stream("cuda:0")
    with hawk.Stream(theirs):
        bound.launch()
        _agrees(hawk.to_numpy(out), want)


@pytest.mark.gpu
def test_an_export_waits_for_every_consumer_but_one_that_asks_not_to_and_a_bind_asks_for_no_wait(
    built,
):
    """No wait counter is exposed by the library, so the door the array holds is stood in for and its waits counted."""
    plan, x, _ = built
    there = hawk.asarray(x, device="cuda:0")
    out = hawk.asarray(np.zeros(LANES), device="cuda:0")
    counting = [_Counting(array._door) for array in (there, out)]
    for array, door in zip((there, out), counting):
        array._door = door
    plan.bind(x=there, y=out)
    _place.layout(counting[1].door, out)
    assert [door.waits for door in counting] == [0, 0]
    out.__dlpack__(max_version=(1, 0), stream=-1)
    assert counting[1].waits == 0
    for asked in ({}, {"stream": None}, {"stream": 1}):
        out.__dlpack__(max_version=(1, 0), **asked)
    assert counting[1].waits == 3


@pytest.mark.gpu
def test_an_export_inside_a_recording_is_refused_by_name_with_the_ways_out():
    out = hawk.asarray(np.zeros(4), device="cuda:0")
    door = out._door
    door.record_begin()
    try:
        with pytest.raises(
            HawkError, match=r"capture cannot wait.*before the capture.*stream=-1"
        ):
            out.__dlpack__(max_version=(1, 0))
        out.__dlpack__(max_version=(1, 0), stream=-1)
    finally:
        door.record_abort()
