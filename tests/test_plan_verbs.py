# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The host verbs of a plan: ``hawk.plan``, ``Plan.bind`` / ``run``, ``BoundPlan.launch`` / ``rebind`` / ``counters``,
``hawk.deploy``, the array verbs and the banded pack. Every value is held against NumPy or a closed form, and the one-call
form ``hawk.run`` is the reference a plan's launch must equal."""

from __future__ import annotations

import os
import re
import shlex
import shutil
import threading

import numpy as np
import pytest
from conftest import _xp, refuse_device_row
from test_chain import _fan_in_oracle, fan_in

import hawk
from hawk import HawkError, Mutable, Param, Scalar, Terminated, Vector
from hawk.targets import runs_here

N = 37


@hawk.kernel
def axpb(x: Scalar, a: Param, b: Param, y: Mutable[Scalar]):
    y = a * x + b


@hawk.kernel
def two_outputs(x: Scalar, y: Mutable[Scalar], v: Mutable[Vector[3]]):
    y = x + x
    v = hawk.math.vec(x, x * 2.0, x * 3.0)


@hawk.kernel
def total(x: Scalar, tot: Mutable[Scalar]):
    tot = hawk.sum(x)


@hawk.kernel
def share(x: Scalar, y: Mutable[Scalar]):
    y = x / hawk.sum(x)


@hawk.kernel
def tally(x: Scalar, sample: hawk.Index, acc: Mutable[Scalar]):
    hawk.scatter(acc, contract="plain")[sample] += x


@hawk.kernel
def ramp(rate: Scalar, goal: Param, terminated: Terminated, x: Mutable[Scalar]):
    xn = x + rate
    x = xn
    terminated = xn >= goal


@pytest.fixture(scope="module")
def loaded(tmp_path_factory, cache_dir):
    """``{kernel name: loaded kernel}``: one host bundle, and a second for the kernel that writes across samples (a bundle
    declares one execution axis)."""
    out = {}
    for kernels in ([axpb, two_outputs, total, ramp, share], [tally]):
        bundle = hawk.build(
            kernels,
            tmp_path_factory.mktemp("plan_verbs"),
            targets=("host",),
            cache_dir=cache_dir,
        )
        out |= {k.name: hawk.load(bundle.directory, k.name) for k in kernels}
    return out


def _axpb_planes():
    return {"x": np.arange(N, dtype=np.float64), "a": 3.0, "b": -2.0, "y": np.zeros(N)}


def _by_run(kernel) -> np.ndarray:
    planes = _axpb_planes()
    hawk.run(kernel, **planes)
    return planes["y"]


def test_a_plan_bound_and_launched_equals_hawk_run_bit_for_bit(loaded):
    planes = _axpb_planes()
    hawk.plan(loaded["axpb"], hawk.HostSerial).bind(**planes).launch()
    assert planes["y"].tobytes() == _by_run(loaded["axpb"]).tobytes()


def test_a_launch_writes_the_callers_own_memory_and_sees_a_changed_input(loaded):
    planes = _axpb_planes()
    bound = hawk.plan(loaded["axpb"]).bind(**planes)
    bound.launch()
    np.testing.assert_array_equal(planes["y"], 3.0 * planes["x"] - 2.0)
    planes["x"] += 1.0
    bound.launch()
    np.testing.assert_array_equal(planes["y"], 3.0 * (np.arange(N) + 1.0) - 2.0)


@pytest.mark.parametrize(
    "structure", [hawk.HostTeam, hawk.HostSerial], ids=["team", "serial"]
)
def test_every_host_structure_gives_the_values_of_the_closed_form(loaded, structure):
    planes = _axpb_planes()
    hawk.plan(loaded["axpb"], structure).bind(**planes).launch()
    np.testing.assert_array_equal(planes["y"], 3.0 * np.arange(N) - 2.0)


def test_the_team_and_the_serial_structure_give_equal_values(loaded):
    team, serial = _axpb_planes(), _axpb_planes()
    hawk.plan(loaded["axpb"], hawk.HostTeam).bind(**team).launch()
    hawk.plan(loaded["axpb"], hawk.HostSerial).bind(**serial).launch()
    assert team["y"].tobytes() == serial["y"].tobytes()


@pytest.mark.parametrize("parts", [1, 3, 5, N, N + 4])
def test_npartitions_gives_the_values_of_the_whole_range(loaded, parts):
    planes = _axpb_planes()
    hawk.plan(loaded["axpb"], hawk.HostSerial, npartitions=parts).bind(
        **planes
    ).launch()
    assert planes["y"].tobytes() == _by_run(loaded["axpb"]).tobytes()


def test_explicit_partitions_that_cover_the_range_give_the_values_of_the_whole_range(
    loaded,
):
    planes = _axpb_planes()
    cut = [
        hawk.Partition(0, 10, N),
        hawk.Partition(10, 20, N),
        hawk.Partition(30, N - 30, N),
    ]
    hawk.plan(loaded["axpb"], hawk.HostSerial, partitions=cut).bind(**planes).launch()
    assert planes["y"].tobytes() == _by_run(loaded["axpb"]).tobytes()


def test_one_partition_alone_writes_only_its_samples(loaded):
    planes = _axpb_planes()
    hawk.plan(
        loaded["axpb"], hawk.HostSerial, partitions=[hawk.Partition(5, 7, N)]
    ).bind(**planes).launch()
    want = np.zeros(N)
    want[5:12] = 3.0 * np.arange(5, 12) - 2.0
    np.testing.assert_array_equal(planes["y"], want)


def test_a_partition_outside_the_range_is_refused_by_name(loaded):
    with pytest.raises(HawkError, match=r"partition 1 .*leaves the range \[0, 37\)"):
        hawk.plan(
            loaded["axpb"],
            partitions=[hawk.Partition(0, 10, N), hawk.Partition(10, N, N)],
        ).bind(**_axpb_planes())


def test_partitions_over_another_sample_count_than_the_planes_hold_are_refused(loaded):
    with pytest.raises(
        HawkError, match=r"partitions are over n_samples=10, the arrays hold 37"
    ):
        hawk.plan(loaded["axpb"], partitions=[hawk.Partition.whole(10)]).bind(
            **_axpb_planes()
        )


def test_partitions_and_npartitions_together_are_refused(loaded):
    with pytest.raises(HawkError, match="two ways to partition"):
        hawk.plan(loaded["axpb"], npartitions=2, partitions=[hawk.Partition.whole(N)])


@pytest.mark.parametrize("bad", [0, -1, 2.5])
def test_an_npartitions_that_is_not_a_positive_integer_is_refused(loaded, bad):
    with pytest.raises(HawkError, match="npartitions must be a positive integer"):
        hawk.plan(loaded["axpb"], npartitions=bad)


def test_the_whole_partition_is_the_whole_range():
    assert hawk.Partition.whole(9) == hawk.Partition(0, 9, 9)


def test_launch_returns_the_host_tiles_it_ran(loaded):
    planes = _axpb_planes()
    assert hawk.plan(loaded["axpb"], hawk.HostSerial).bind(**planes).launch() == 1
    big = {**planes, "x": np.arange(1 << 20, dtype=np.float64), "y": np.zeros(1 << 20)}
    assert hawk.plan(loaded["axpb"], hawk.HostTeam).bind(**big).launch() >= 1


def test_rebind_moves_one_plane_and_keeps_the_others(loaded):
    planes = _axpb_planes()
    bound = hawk.plan(loaded["axpb"]).bind(**planes)
    other = np.zeros(N)
    assert bound.rebind(y=other) is bound
    bound.launch()
    np.testing.assert_array_equal(other, 3.0 * np.arange(N) - 2.0)
    np.testing.assert_array_equal(planes["y"], np.zeros(N))
    assert bound.arrays["y"] is other and bound.arrays["x"] is planes["x"]


def test_rebind_changes_a_uniform_and_checks_what_it_is_given(loaded):
    planes = _axpb_planes()
    bound = hawk.plan(loaded["axpb"]).bind(**planes)
    bound.rebind(a=5.0).launch()
    np.testing.assert_array_equal(planes["y"], 5.0 * np.arange(N) - 2.0)
    with pytest.raises(HawkError, match="'x'"):
        bound.rebind(x=np.zeros(N, dtype=np.float32))


def test_a_rebind_refuses_a_name_the_kernel_does_not_declare(loaded):
    bound = hawk.plan(loaded["axpb"]).bind(**_axpb_planes())
    with pytest.raises(
        HawkError,
        match=re.escape(
            "['zzz'] are not arrays it declares (declared: ['a', 'b', 'x', 'y'])"
        ),
    ):
        bound.rebind(zzz=np.zeros(N))


def test_a_plan_launched_while_another_thread_rebinds_reads_one_whole_argument_set(
    loaded,
):
    """Two threads share one bound plan: one launches, the other moves it between ``(xa, a=2)`` and ``(xb, a=-3)``. Every
    launch must equal ``a * x + b`` of one of the two sets (NumPy); a plane of one set with the uniform of the other is a tear.
    The calls into the library are serialised, so this holds by construction; the row fails if a launch ever sees half a
    rebind, but a tear that needs a narrow window may pass on any one run."""
    xa, xb = np.arange(1, N + 1, dtype=np.float64), 100.0 + 2.0 * np.arange(N)
    sets = [(xa, 2.0), (xb, -3.0)]
    wants = [a * x - 2.0 for x, a in sets]
    y = np.zeros(N)
    bound = hawk.plan(loaded["axpb"]).bind(x=xa, a=2.0, b=-2.0, y=y)
    done, failures = threading.Event(), []

    def rebinder():
        i = 0
        try:
            while not done.is_set():
                x, a = sets[i & 1]
                bound.rebind(x=x, a=a)
                i += 1
        except HawkError as refusal:
            failures.append(str(refusal))

    thread = threading.Thread(target=rebinder)
    thread.start()
    torn = 0
    try:
        for _ in range(2000):
            bound.launch()
            torn += not any(np.array_equal(y, want) for want in wants)
    finally:
        done.set()
        thread.join()
    assert failures == []
    assert torn == 0, (
        f"{torn} of 2000 launches read planes of one argument set with the uniform of the other"
    )


def test_a_rebind_cannot_change_the_sample_count(loaded):
    bound = hawk.plan(loaded["axpb"]).bind(**_axpb_planes())
    with pytest.raises(
        HawkError, match="rebind cannot change the sample count, bound for 37, got 8"
    ):
        bound.rebind(x=np.zeros(8), y=np.zeros(8))


def test_the_planes_of_a_bound_plan_are_read_only(loaded):
    bound = hawk.plan(loaded["axpb"]).bind(**_axpb_planes())
    with pytest.raises(TypeError):
        bound.arrays["x"] = np.zeros(N)


def test_a_closed_plan_refuses_to_launch_and_closing_twice_is_harmless(loaded):
    bound = hawk.plan(loaded["axpb"]).bind(**_axpb_planes())
    bound.close()
    bound.close()
    with pytest.raises(HawkError, match="this plan is closed"):
        bound.launch()


def test_the_counters_of_a_plan_state_the_finished_count_after_a_launch(loaded):
    n = 16
    rate = np.where(np.arange(n) < 6, 2.0, 0.5)
    planes = {
        "rate": rate,
        "goal": 1.0,
        "terminated": np.zeros(n, dtype=bool),
        "x": np.zeros(n),
    }
    bound = hawk.plan(loaded["ramp"]).bind(**planes)
    assert bound.counters()["finished"] in (None, 0)
    bound.launch()
    assert (
        bound.counters()["finished"] == int(np.count_nonzero(planes["terminated"])) == 6
    )
    assert set(bound.counters()) == {"finished", "steps", "mix"}


def test_a_finished_counter_the_caller_binds_is_filled_after_every_launch(loaded):
    n = 16
    planes = {
        "rate": np.full(n, 2.0),
        "goal": 1.0,
        "terminated": np.zeros(n, dtype=bool),
        "x": np.zeros(n),
        "finished_count": np.zeros(1, dtype=np.uint32),
    }
    bound = hawk.plan(loaded["ramp"]).bind(**planes)
    bound.launch()
    assert int(planes["finished_count"][0]) == n


def test_a_call_returns_the_plane_itself_for_one_output(loaded):
    x = np.arange(N, dtype=np.float64)
    y = hawk.plan(loaded["axpb"])(x=x, a=3.0, b=-2.0)
    assert isinstance(y, np.ndarray) and y.shape == (N,)
    np.testing.assert_array_equal(y, 3.0 * x - 2.0)


def test_a_call_returns_a_dict_by_name_for_several_outputs(loaded):
    x = np.arange(N, dtype=np.float64)
    got = hawk.plan(loaded["two_outputs"])(x=x)
    assert sorted(got) == ["v", "y"]
    np.testing.assert_array_equal(got["y"], 2.0 * x)
    np.testing.assert_array_equal(got["v"], np.stack([x, 2.0 * x, 3.0 * x]))


def test_a_call_makes_a_vector_output_of_a_batch_as_wide_as_itself(loaded):
    got = hawk.plan(loaded["two_outputs"])(x=np.arange(3.0))
    np.testing.assert_array_equal(
        got["v"], np.array([[0, 1, 2], [0, 2, 4], [0, 3, 6.0]])
    )


def test_a_call_writes_an_output_the_caller_binds_in_place_and_returns_it_as_given(
    loaded,
):
    x, y = np.arange(N, dtype=np.float64), np.zeros(N)
    got = hawk.plan(loaded["axpb"])(x=x, a=3.0, b=-2.0, y=y)
    assert got is y
    np.testing.assert_array_equal(y, 3.0 * x - 2.0)


def test_a_call_returns_the_cell_of_a_sum_over_samples(loaded):
    x = np.arange(N, dtype=np.float64)
    got = hawk.plan(loaded["total"])(x=x)
    assert got.shape == (1,) and got[0] == x.sum()


def test_a_call_makes_a_scatter_target_as_long_as_the_samples(loaded):
    x = np.arange(12, dtype=np.float64)
    sample = (np.arange(12) % 5).astype(np.int32)
    got = hawk.plan(loaded["tally"], hawk.HostSerial)(x=x, sample=sample)
    np.testing.assert_array_equal(got, np.bincount(sample, weights=x, minlength=12))


@pytest.mark.parametrize(
    "structure", [hawk.HostSerial, hawk.HostTeam], ids=["serial", "team"]
)
def test_every_launch_of_a_split_kernel_equals_the_oracle_and_a_fresh_bind(
    loaded, structure
):
    """``share`` divides by a sum over every sample, so it runs as stages around a cell the caller never binds. The cell
    the plan keeps between launches must not leak: each launch, and the launch after a rebind, equals ``x / sum(x)`` for
    the inputs of that launch and equals a fresh bind, bit for bit."""
    assert loaded["share"].sidecar.get("stages")
    plan = hawk.plan(loaded["share"], structure)
    x, y = np.arange(1, N + 1, dtype=np.float64), np.zeros(N)
    bound = plan.bind(x=x, y=y)
    launches = [x, x, x * 3.0]
    for i, inputs in enumerate(launches):
        if i == 2:
            bound.rebind(x=inputs)
        bound.launch()
        fresh = np.zeros(N)
        plan.bind(x=inputs, y=fresh).launch()
        np.testing.assert_array_equal(y, inputs / inputs.sum())
        assert y.tobytes() == fresh.tobytes()


def test_to_numpy_of_a_run_hands_numpy_arrays_back(loaded):
    got = hawk.to_numpy(
        hawk.plan(loaded["two_outputs"])(x=np.arange(N, dtype=np.float64))
    )
    assert all(type(value) is np.ndarray for value in got.values())


def test_a_call_refuses_an_input_the_caller_leaves_out_by_name(loaded):
    with pytest.raises(HawkError, match="argument 'x'"):
        hawk.plan(loaded["axpb"])(a=1.0, b=0.0, n_samples=4)


def test_a_plan_over_a_plan_is_refused_by_name(loaded):
    with pytest.raises(HawkError, match="already carries its structure"):
        hawk.plan(hawk.plan(loaded["axpb"]), structure=hawk.HostSerial)


def test_a_plan_over_something_that_is_not_a_loaded_kernel_is_refused_by_name():
    with pytest.raises(HawkError, match="takes a loaded kernel"):
        hawk.plan(axpb)


def test_the_device_structure_over_host_arrays_is_refused_by_the_door(loaded):
    plan = hawk.plan(loaded["axpb"], hawk.DeviceKernel)
    with pytest.raises(HawkError):
        plan.bind(x=np.arange(N, dtype=np.float64), a=1.0, b=0.0, y=np.zeros(N))


def test_a_structure_that_is_no_marker_is_refused_by_name(loaded):
    with pytest.raises(
        HawkError, match="is none of hawk.HostTeam, hawk.HostSerial, hawk.DeviceKernel"
    ):
        hawk.plan(loaded["axpb"], "host_team")


# -- deploy ------------------------------------------------------------------------------------------------------------
def test_a_loaded_and_a_deployed_plan_take_one_call_with_n_samples_and_give_the_closed_form(
    loaded, cache_dir
):
    x = np.arange(N, dtype=np.float64)
    for plan in (hawk.plan(loaded["axpb"]), hawk.deploy(axpb, cache_dir=cache_dir)):
        np.testing.assert_array_equal(
            plan(x=x, a=3.0, b=-2.0, n_samples=N), 3.0 * x - 2.0
        )


def test_deploy_of_one_kernel_returns_a_plan_that_runs_it(cache_dir):
    plan = hawk.deploy(axpb, cache_dir=cache_dir)
    x = np.arange(N, dtype=np.float64)
    np.testing.assert_array_equal(plan(x=x, a=3.0, b=-2.0), 3.0 * x - 2.0)


def test_deploy_of_a_list_returns_a_tuple_of_plans_in_order(cache_dir):
    plans = hawk.deploy([total, axpb, two_outputs], cache_dir=cache_dir)
    assert isinstance(plans, tuple)
    assert [plan.kernel.sidecar["kernel"] for plan in plans] == [
        "total",
        "axpb",
        "two_outputs",
    ]
    x = np.arange(N, dtype=np.float64)
    assert plans[0](x=x)[0] == x.sum()
    np.testing.assert_array_equal(plans[2](x=x)["y"], 2.0 * x)


def test_a_second_deploy_of_the_same_kernel_reuses_the_bundle(cache_dir):
    first = hawk.deploy(axpb, cache_dir=cache_dir)
    second = hawk.deploy(axpb, cache_dir=cache_dir)
    assert first.kernel.path == second.kernel.path


def _counting_compiler(folder):
    """A compiler in ``folder`` that appends a line to ``folder/runs`` for each invocation that writes an output file, then runs
    the real one: the count of compiler runs, kept by something the build does not control."""
    real = shutil.which(
        shlex.split(os.environ.get("HAWK_CXX") or os.environ.get("CXX") or "c++")[0]
    )
    wrapper = folder / "counting_cxx"
    wrapper.write_text(
        f'#!/bin/sh\ncase " $* " in *" -o "*) echo run >> "{folder}/runs" ;; esac\nexec "{real}" "$@"\n'
    )
    wrapper.chmod(0o755)
    return wrapper, folder / "runs"


def test_a_second_build_of_the_same_set_runs_no_compiler(tmp_path, monkeypatch):
    """Oracle: the compiler's own invocation count, from a wrapper around it; the first build of the set runs it, the second
    of the same set into another folder runs it no more."""
    wrapper, runs = _counting_compiler(tmp_path)
    monkeypatch.setenv("HAWK_CXX", str(wrapper))
    cache = str(tmp_path / "cache")
    first = hawk.build(
        [axpb, two_outputs], tmp_path / "first", targets=("host",), cache_dir=cache
    )
    after_first = len(runs.read_text().split())
    assert after_first > 0 and len(first.artifacts) == 2
    again = hawk.build(
        [axpb, two_outputs], tmp_path / "second", targets=("host",), cache_dir=cache
    )
    assert len(runs.read_text().split()) == after_first


def test_a_deployed_plan_takes_no_structure(cache_dir):
    with pytest.raises(TypeError, match="structure"):
        hawk.deploy(axpb, cache_dir=cache_dir, structure=hawk.HostSerial)
    with pytest.raises(HawkError, match="already carries its structure"):
        hawk.plan(hawk.deploy(axpb, cache_dir=cache_dir), structure=hawk.HostSerial)


@pytest.mark.parametrize(
    "structure", [hawk.HostTeam, hawk.HostSerial], ids=["team", "serial"]
)
def test_a_deployed_cut_chain_equals_its_uncut_oracle(cache_dir, structure):
    """Ten members of one chain, which the host cuts into stages, run as the one kernel the chain is: ``out`` equals the
    long-double evaluation of the members one after the other, within a few ulp of the scalar type."""
    width, n_members = 16, 10
    chain = hawk.chain(*fan_in(n_members, width), name="cut")
    plan = hawk.deploy(
        chain, targets=("host",), cache_dir=cache_dir
    )  # a build with a device takes the device's cut
    assert plan.kernel.sidecar["stages"], (
        "the host cuts this chain; the test needs the stages"
    )
    x = np.random.default_rng(3).uniform(0.1, 2.0, N)
    planes = {
        name: x.copy() if name == "x" else np.zeros((width, N))
        for _, name in chain.arg_spec
    }
    hawk.plan(plan.kernel, structure).bind(**planes).launch()
    want = _fan_in_oracle(x, n_members, width)
    error = np.max(np.abs(planes["out"].astype(np.longdouble) - want))
    assert error <= 16 * np.finfo(np.float64).eps * np.max(np.abs(want))


def test_deploy_for_a_device_target_that_does_not_run_here_is_refused_with_the_librarys_reason(
    cache_dir,
):
    runs, why = runs_here("cuda")
    if runs:
        pytest.skip("a device runs here")
    with pytest.raises(
        HawkError, match=f"target 'cuda' does not run here: {re.escape(why)}"
    ):
        hawk.deploy(axpb, targets=("cuda",), cache_dir=cache_dir)


def test_deploy_in_the_banded_type_is_refused_on_the_host(cache_dir):
    with pytest.raises(HawkError, match="emulated runs on device execution paths"):
        hawk.deploy(axpb, precision="emulated", cache_dir=cache_dir)


# -- arrays ------------------------------------------------------------------------------------------------------------
class _HostCapsule:
    """An array that exports DLPack and nothing else, over host memory."""

    def __init__(self, array):
        self._array = array

    def __dlpack__(self, **kwargs):
        return self._array.__dlpack__(**kwargs)

    def __dlpack_device__(self):
        return self._array.__dlpack_device__()


class _Foreign(_HostCapsule):
    """An array of another library: it exports the buffer protocol AND DLPack, and its ``reshape`` is not NumPy's."""

    def __buffer__(self, flags):
        return memoryview(self._array)

    def reshape(self, *, shape):
        raise AssertionError(
            "an array that is not a NumPy array is handed over as it is: NumPy's reshape is never called on it"
        )


class _OnADevice(_HostCapsule):
    def __dlpack_device__(self):
        return (2, 0)


def test_an_array_of_another_library_that_exports_both_protocols_runs_through_dlpack(
    loaded,
):
    base = np.arange(N, dtype=np.float64)
    y = np.zeros(N)
    hawk.run(loaded["axpb"], x=_Foreign(base), a=3.0, b=-2.0, y=_Foreign(y))
    np.testing.assert_array_equal(y, 3.0 * base - 2.0)
    out = np.zeros(N)
    hawk.plan(loaded["axpb"]).bind(
        x=_Foreign(base), a=3.0, b=-2.0, y=_Foreign(out)
    ).launch()
    np.testing.assert_array_equal(out, 3.0 * base - 2.0)


def test_a_plain_buffer_is_refused_by_name(loaded):
    import array

    with pytest.raises(
        HawkError, match=r"a plain buffer — wrap it in numpy.asarray\(x"
    ):
        hawk.run(
            loaded["axpb"], x=array.array("d", [1.0, 2.0]), a=1.0, b=0.0, y=np.zeros(2)
        )


@pytest.mark.gpu
def test_a_device_array_hawk_made_is_described_wrapped_and_read_any_number_of_times(
    cache_dir,
):
    """One array ``hawk.asarray`` made on the device is bound twice as an input and as the output of a launch, then read by an
    independent consumer, the device array library, twice: every read is the exact value."""
    refuse_device_row()
    xp = _xp("cuda")
    values = np.linspace(-3.0, 5.0, N)
    x = hawk.asarray(values, device="cuda:0")
    y = hawk.asarray(np.zeros(N), device="cuda:0")
    doubled = hawk.deploy(axpb, cache_dir=cache_dir, targets=("cuda", "host"))
    for scale in (2.0, 4.0):
        bound = doubled.bind(x=x, a=scale, b=0.0, y=y)
        bound.launch()
        bound.wait()
        first, second = xp.from_dlpack(y), xp.from_dlpack(y)
        del bound
        np.testing.assert_array_equal(first.get(), scale * values)
        np.testing.assert_array_equal(second.get(), scale * values)
    np.testing.assert_array_equal(xp.from_dlpack(x).get(), values)
    np.testing.assert_array_equal(hawk.to_numpy(x), values)


@pytest.mark.gpu
def test_a_run_over_device_arrays_hawk_made_makes_its_omitted_output_in_that_memory(
    cache_dir,
):
    """With no array library of the caller's own, the output a run makes is the object that exports it, on the device of the
    inputs; the independent consumer reads the exact value."""
    refuse_device_row()
    xp = _xp("cuda")
    values = np.linspace(-3.0, 5.0, N)
    x = hawk.asarray(values, device="cuda:0")
    out = hawk.deploy(axpb, cache_dir=cache_dir, targets=("cuda", "host"))(
        x=x, a=2.0, b=0.0
    )
    assert out.__dlpack_device__() == x.__dlpack_device__()
    np.testing.assert_array_equal(xp.from_dlpack(out).get(), 2.0 * values)


def test_asarray_shares_the_memory_of_an_array_and_copies_a_sequence():
    base = np.arange(4.0)
    assert hawk.asarray(base) is base
    made = hawk.asarray([1.0, 2.0])
    np.testing.assert_array_equal(made, [1.0, 2.0])


def test_to_numpy_reads_an_array_that_exports_only_dlpack_without_a_copy():
    base = np.arange(5.0)
    view = hawk.to_numpy(_HostCapsule(base))
    base[2] = 99.0
    assert view[2] == 99.0 and np.shares_memory(view, base)


def test_to_numpy_refuses_an_array_on_a_device_no_library_runs_on_by_name():
    if runs_here("cuda")[0]:
        pytest.skip("a device runs here")
    with pytest.raises(
        HawkError, match=r"no library serves the DLPack device \(2, 0\)"
    ):
        hawk.to_numpy(_OnADevice(np.arange(2.0)))


def test_synchronize_returns_with_nothing_pending():
    assert hawk.synchronize() is None


@pytest.mark.parametrize("shape", [(), (7,), (3, 4)])
def test_emulated_unpack_of_emulated_pack_returns_the_float32_exact_values_in_their_shape(
    shape,
):
    rng = np.random.default_rng(5)
    values = rng.uniform(-8.0, 8.0, shape).astype(np.float32).astype(np.float64)
    cells = hawk.emulated_pack(values)
    assert cells.dtype == np.uint64 and cells.shape == shape
    back = hawk.emulated_unpack(cells)
    assert back.dtype == np.float64 and back.shape == shape
    np.testing.assert_array_equal(back, values)


def _mix_after(plan_dir, words, preload):
    """The mix plane of the one-trip-per-word walker after one launch per word, over a plane preloaded with ``preload``."""
    from test_dispatch_mix_and_guard import K
    from test_dispatch_mix_and_guard import N as samples

    rng = np.random.default_rng(12)
    classes = rng.integers(0, K, samples).astype(np.int32)
    mix = np.full(K, preload, dtype=np.uint32)
    word = np.zeros(1, dtype=np.int32)  # the steps word of a kernel of 32-bit index
    bound = hawk.plan(hawk.load(plan_dir, "walker")).bind(
        k=classes,
        bs=rng.uniform(0.5, 1.0, (K, samples)),
        terminated=np.zeros(samples, dtype=bool),
        x=np.zeros(samples),
        finished_count=np.zeros(1, dtype=np.uint32),
        fused_steps=word,
        dispatch0_mix=mix,
    )
    for w in words:
        word[0] = w
        bound.launch()
    return mix, np.bincount(classes, minlength=K)


@pytest.fixture(scope="module")
def walker_dir(tmp_path_factory, cache_dir):
    from test_dispatch_mix_and_guard import walker

    return hawk.build(
        [walker],
        tmp_path_factory.mktemp("walker_mix"),
        targets=("host",),
        cache_dir=cache_dir,
    ).directory


@pytest.mark.parametrize("preload", [0, 5])
def test_the_mix_plane_adds_what_every_launch_counted_to_its_preload(
    walker_dir, preload
):
    one, hist = _mix_after(walker_dir, [7], preload)
    seven, _ = _mix_after(walker_dir, [1] * 7, preload)
    np.testing.assert_array_equal(
        one, preload + 7 * hist
    )  # oracle: the classes' bincount, once per trip
    np.testing.assert_array_equal(seven, one)
