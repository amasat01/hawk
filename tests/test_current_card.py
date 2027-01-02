# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""hawk's own work on a caller's device arrays runs on the card that holds them, whatever card the caller has current, and the
caller's card is current again after it.

Each row puts its arrays on card 0, makes card 1 current and calls one kind of place where hawk works on the caller's arrays
through their own library: the counters a stepping kernel adds into, an array wrapped as a plane, a bound plan's launch
ordered behind the arrays' producer, and a host step's function. The rows need two cards; their oracle is NumPy (the wide
corpus row: the corpus's own reference) and the current card read after the call.
"""

from __future__ import annotations

import numpy as np
import pytest

import hawk
from hawk import Mutable, Vector

import _wide_kernels as W

pytestmark = pytest.mark.gpu

RNG = np.random.default_rng(20261220)


@hawk.kernel
def double_v(x: Vector[3], y: Mutable[Vector[3]]):
    y = x * 2.0


@pytest.fixture
def cupy():
    """CuPy, with two cards: the rows place arrays on the first while the second is current."""
    library = pytest.importorskip("cupy")
    if library.cuda.runtime.getDeviceCount() < 2:
        pytest.skip("needs two CUDA devices")
    return library


@pytest.fixture
def card_1_current(cupy):
    """Card 1 current while the row runs, the card current before it again after it."""
    before = cupy.cuda.runtime.getDevice()
    cupy.cuda.runtime.setDevice(1)
    yield
    cupy.cuda.runtime.setDevice(before)


def _torch(cupy):
    """torch with CUDA, or a skip naming what is missing."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("torch has no CUDA here")
    return torch


# CuPy warns when it computes on the current card over an array of another (through peer access, which may also fault):
# the warning is that work on the wrong card, so the row refuses it.
@pytest.mark.filterwarnings("error:The device where the array resides")
def test_a_stepping_kernel_adds_its_counters_on_the_card_of_its_planes(
    cupy, card_1_current, tmp_path
):
    got = W.run_device("steps_fill_k1", "float32", 4096, cache_dir=tmp_path, repeats=1)
    assert cupy.cuda.runtime.getDevice() == 1
    assert np.array_equal(got["out"], got["want"])


def test_a_call_on_tensors_of_one_card_wraps_them_whatever_card_is_current(
    cupy, card_1_current
):
    torch = _torch(cupy)
    x = RNG.normal(size=(3, 6))
    y = torch.zeros((3, 6), dtype=torch.float64, device="cuda:0")
    double_v(torch.from_numpy(x).to("cuda:0"), y=y)
    hawk.synchronize()
    assert cupy.cuda.runtime.getDevice() == 1
    np.testing.assert_array_equal(y.cpu().numpy(), 2.0 * x)


def test_a_bound_plan_of_tensors_of_one_card_launches_whatever_card_is_current(
    cupy, card_1_current, tmp_path
):
    torch = _torch(cupy)
    x = RNG.normal(size=(3, 6))
    y = torch.zeros((3, 6), dtype=torch.float64, device="cuda:0")
    plan = hawk.deploy(double_v, targets=("cuda",), cache_dir=str(tmp_path))
    bound = plan.bind(x=torch.from_numpy(x).to("cuda:0"), y=y)
    bound.launch()
    hawk.synchronize()
    assert cupy.cuda.runtime.getDevice() == 1
    np.testing.assert_array_equal(y.cpu().numpy(), 2.0 * x)


def test_a_bound_plan_rebinds_tensors_of_its_card_whatever_card_is_current(
    cupy, card_1_current, tmp_path
):
    torch = _torch(cupy)
    x = RNG.normal(size=(3, 6))
    first = torch.zeros((3, 6), dtype=torch.float64, device="cuda:0")
    second = torch.zeros((3, 6), dtype=torch.float64, device="cuda:0")
    plan = hawk.deploy(double_v, targets=("cuda",), cache_dir=str(tmp_path))
    bound = plan.bind(x=torch.from_numpy(x).to("cuda:0"), y=first)
    bound.rebind(y=second).launch()
    hawk.synchronize()
    assert cupy.cuda.runtime.getDevice() == 1
    np.testing.assert_array_equal(second.cpu().numpy(), 2.0 * x)
    np.testing.assert_array_equal(first.cpu().numpy(), np.zeros((3, 6)))


@pytest.mark.parametrize("library", ["cupy", "torch"])
def test_a_host_step_runs_with_the_card_of_its_arrays_current(
    cupy, card_1_current, library
):
    x = RNG.normal(size=9)
    with cupy.cuda.Device(0):
        xs, ys = cupy.asarray(x), cupy.zeros(9)
    if library == "torch":
        torch = _torch(cupy)
        xs, ys = torch.from_dlpack(xs), torch.from_dlpack(ys)
    seen = []

    @hawk.host_step
    def mirrored(x, y: Mutable):
        seen.append(cupy.cuda.runtime.getDevice())
        y[...] = 2.0 * x

    graph = hawk.Graph()
    graph.add(mirrored(x=xs, y=ys))
    graph.build().launch()
    hawk.synchronize()
    assert seen == [0]
    assert cupy.cuda.runtime.getDevice() == 1
    np.testing.assert_array_equal(
        np.asarray(cupy.asnumpy(cupy.from_dlpack(ys))), 2.0 * x
    )
