# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The small queries: device properties, host thread control, the bound plan's ``names`` and ``n``, and ``hawk.to_numpy`` of the
result of a call, of a run and of a stepping run. A figure is held against the library's own answer; a conversion against NumPy."""

from __future__ import annotations

import numpy as np
import pytest

import hawk
from hawk import HawkError, Mutable, Param, Scalar, Terminated
from hawk import plans as plans_module
from hawk.targets import TARGETS

PROPS = dict(
    name="Test Device",
    cc_major=8,
    cc_minor=6,
    sm_count=16,
    clock_rate_khz=1500000,
    memory_clock_rate_khz=5000000,
    memory_bus_width_bits=256,
    shared_mem_per_block=49152,
    shared_mem_per_sm=102400,
    regs_per_block=65536,
    regs_per_sm=65536,
    warp_size=32,
    peak_bytes_per_s=3.2e11,
    peak_flops_sp=1.2e13,
    peak_flops_dp=1.9e11,
    fp64_ratio=0.0156,
    ridge_flops_per_byte_sp=37.5,
    ridge_flops_per_byte_dp=0.59,
)


class _Door:
    """A door that answers ``device_props`` with a fixed dict, as the library's door does for a device it sees."""

    def device_props(self, ordinal):
        assert ordinal == 1
        return dict(PROPS)


def test_device_props_hands_over_exactly_what_the_door_states_as_a_read_only_mapping(
    monkeypatch,
):
    served = next(t.id for t in TARGETS.values() if t.entry == "device")
    monkeypatch.setattr(
        plans_module._place, "open_door", lambda target, ordinal: _Door()
    )
    props = hawk.device_props(f"{served}:1")
    assert dict(props) == PROPS
    with pytest.raises(TypeError):
        props["name"] = "other"
    assert not hasattr(props, "ridge_flops_per_byte")


def test_device_props_keeps_the_members_of_a_backend_that_states_other_keys(
    monkeypatch,
):
    stated = {"name": "card", "lanes_per_group": 64}

    class Door:
        def device_props(self, ordinal):
            return dict(stated)

    served = next(t.id for t in TARGETS.values() if t.entry == "device")
    monkeypatch.setattr(
        plans_module._place, "open_door", lambda target, ordinal: Door()
    )
    assert dict(hawk.device_props(f"{served}:0")) == stated


def test_device_props_refuses_a_device_that_is_not_a_served_device_target_by_name():
    with pytest.raises(
        HawkError,
        match=r"hawk.device_props: serving: the place 'nowhere:0' is not '<target>:<ordinal>' of a device target \(cuda\)",
    ):
        hawk.device_props("nowhere:0")


def test_the_host_thread_count_is_set_read_back_and_restored():
    before = hawk.host_threads()
    try:
        hawk.set_host_threads(2)
        assert hawk.host_threads() == 2
        hawk.set_host_threads(None)
        assert hawk.host_threads() == before
    finally:
        hawk.set_host_threads(None)


def test_a_thread_count_that_is_not_a_whole_number_or_that_the_library_refuses_is_refused():
    with pytest.raises(HawkError, match="takes a whole number of threads or None"):
        hawk.set_host_threads(2.5)
    with pytest.raises(HawkError, match="takes a whole number of threads or None"):
        hawk.set_host_threads(True)
    with pytest.raises(HawkError):
        hawk.set_host_threads(-1)


@hawk.kernel
def affine(x: Scalar, a: Param, y: Mutable[Scalar]):
    y = a * x


def test_a_bound_plan_states_its_names_in_declared_order_and_its_sample_count():
    x, y = np.arange(7.0), np.zeros(7)
    bound = hawk.deploy(affine).bind(x=x, a=2.0, y=y)
    assert bound.n == 7
    assert bound.names == tuple(name for _role, name in bound.kernel.arg_spec)
    assert sorted(bound.names) == ["a", "x", "y"]
    bound.close()


def test_to_numpy_of_a_call_converts_every_array():
    x = np.arange(5.0)
    plan = hawk.deploy(affine)
    out = hawk.to_numpy(plan(x, a=3.0))
    assert isinstance(out, np.ndarray)
    np.testing.assert_array_equal(out, 3.0 * x)
    np.testing.assert_array_equal(
        hawk.to_numpy(affine(x, a=3.0)), 3.0 * x
    )  # the direct call is the plan's


@hawk.kernel
def split(x: Scalar, p: Mutable[Scalar], q: Mutable[Scalar]):
    p = 2.0 * x
    q = 3.0 * x


@hawk.kernel
def named_returns(x: Scalar, returns: Mutable[Scalar]):
    returns = 2.0 * x


def ramp(rate: Scalar, goal: Param, terminated: Terminated, x: Mutable[Scalar]):
    xn = x + rate
    x = xn
    terminated = xn >= goal


def test_to_numpy_of_a_simulation_converts_its_state_and_leaves_its_report():
    rate = np.linspace(0.2, 1.0, 9)
    kernel = hawk.steps(hawk.kernel(ramp), 1)
    result = hawk.simulate(kernel, max_steps=40, rate=rate, goal=3.0, x=np.zeros(9))
    converted = hawk.to_numpy(result)
    assert all(isinstance(v, np.ndarray) for v in converted.state.values())
    assert (
        np.shares_memory(converted.state["x"], result.state["x"])
        and converted.report is result.report
    )
    steps = np.ceil(3.0 / rate)
    np.testing.assert_allclose(converted.x, steps * rate, rtol=1e-12)


def test_to_numpy_of_a_whole_result_equals_the_conversion_of_each_array():
    x = np.arange(5.0)
    whole = {"y": x + 1.0, "pair": (x, [x * 2.0, None, 3]), "report": "kept"}
    got = hawk.to_numpy(whole)
    assert got is whole  # nothing in it needed converting
    assert type(got["pair"]) is tuple and type(got["pair"][1]) is list
    assert (
        got["pair"][1][1] is None and got["pair"][1][2] == 3 and got["report"] == "kept"
    )


def test_to_numpy_of_the_result_of_a_run_with_two_outputs_equals_each_conversion():
    x = np.arange(5.0)
    result = hawk.deploy(split).run(x=x)
    got = hawk.to_numpy(result)
    assert set(got) == {"p", "q"}
    for name, value in result.items():
        np.testing.assert_array_equal(got[name], hawk.to_numpy(value))
    np.testing.assert_array_equal(got["q"], 3.0 * x)


def test_a_lone_non_array_goes_through_to_numpy_as_it_is():
    for value in (3, 2.5, None, "report", [1, 2], {"n": 1}):
        assert hawk.to_numpy(value) is value


def test_to_numpy_of_an_array_that_is_already_numpy_is_the_same_object():
    x = np.arange(3.0)
    assert hawk.to_numpy(x) is x


def test_a_plane_named_returns_is_an_ordinary_plane():
    out = hawk.deploy(named_returns)(np.arange(4.0), returns=np.zeros(4))
    np.testing.assert_array_equal(out, 2.0 * np.arange(4.0))
