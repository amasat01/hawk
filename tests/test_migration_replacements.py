# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The spellings of the 0.7 line that are refused, each held against the spelling that replaces it: the replacement gives the
value the old one gave (against NumPy or a closed form), and the old spelling is refused by a sentence that names the
replacement."""

from __future__ import annotations


import numpy as np
import pytest
from _event_models import GRAVITY, fall

import hawk
from hawk.artifact import read_published
import hawk.math as hm
from hawk import HawkError, Int32, Kernel, Mutable, Param, Scalar, Terminated
from hawk.diff import tape, vjp

N = 9
X = 0.5 + 0.3 * np.arange(N)
W = 1.7 + 0.1 * np.arange(N)


@hawk.kernel
def scale(x: Scalar, w: Scalar, y: Mutable[Scalar]):
    y = w * x


@hawk.kernel
def square(y: Scalar, z: Mutable[Scalar]):
    z = y * y


@hawk.kernel
def double(x: Scalar, y: Mutable[Scalar]):
    y = 2.0 * x


@hawk.kernel
def negate(x: Scalar, y: Mutable[Scalar]):
    y = -x


@hawk.kernel
def square_with_flag(x: Scalar, y: Mutable[Scalar], flag: Mutable[Int32]):
    y = x * x
    flag = hm.int32(hm.where(x > 1.0, 1.0, 0.0))


@hawk.kernel(steps=1)
def ramp(rate: Scalar, goal: Param, terminated: Terminated, x: Mutable[Scalar]):
    xn = x + rate
    x = xn
    terminated = xn >= goal


@hawk.kernel(time="t", time_step="dt")
def horizon(dt: Param, limit: Scalar, terminated: Terminated, t: Mutable[Scalar]):
    tn = t + dt
    t = tn
    terminated = tn > limit


# b. buffer= labels: the array is made, passed as the plane, and its name keys the gradient

@hawk.Graph.builder
def chain(x, w, y, z) -> hawk.Graph:
    g = hawk.Graph(record=True)
    scale(x, w, y=y)
    square(y, z=z)
    return g


@hawk.Graph.builder
def tail(y, z) -> hawk.Graph:
    g = hawk.Graph(record=True)
    square(y, z=z)
    return g


def test_buffer_label_is_refused_and_the_sentence_names_the_array_passed_as_the_plane():
    @hawk.Graph.builder
    def labelled(x, w) -> hawk.Graph:
        g = hawk.Graph()
        scale(x, w, buffer="y")
        return g

    with pytest.raises(HawkError, match=r"\['buffer'\] are not planes it declares.*make the array and pass it as the plane"):
        labelled(X, W)


def test_a_made_array_passed_as_the_plane_is_read_after_the_run_and_keys_the_gradient_by_its_name():
    """Oracle: z = (w x)^2, so dz/dx = 2 w^2 x and dz/dw = 2 w x^2."""
    y, z = np.zeros(N), np.zeros(N)
    graph = chain(X, W, y, z)
    graph()
    np.testing.assert_allclose(y, W * X, rtol=1e-14)
    gradients = hawk.reverse(graph.record, {"z": np.ones(N)})
    assert sorted(gradients) == ["w", "x"]
    np.testing.assert_allclose(gradients["x"], 2.0 * W * W * X, rtol=1e-12)
    np.testing.assert_allclose(gradients["w"], 2.0 * W * X * X, rtol=1e-12)


def test_the_cotangent_at_an_intermediate_array_is_the_gradient_of_the_graph_that_starts_at_it():
    """Oracle: z = y^2, so the cotangent arriving at y is 2 y: the graph that writes y gives it, and equals the graph of the
    launches after that plane, which takes it as an input."""
    graph = chain(X, W, np.zeros(N), np.zeros(N))
    graph()
    y = W * X
    at_y = hawk.reverse(graph.record, {"z": np.ones(N)}, wrt="y")["y"]
    np.testing.assert_allclose(at_y, 2.0 * y, rtol=1e-12)
    second = tail(y, np.zeros(N))
    second()
    np.testing.assert_array_equal(np.asarray(at_y), np.asarray(hawk.reverse(second.record, {"z": np.ones(N)}, wrt="y")["y"]))


def test_a_kernel_parameter_named_buffer_is_refused_without_calling_buffer_a_call_keyword():
    with pytest.raises(HawkError, match="`buffer` is a reserved parameter name; rename the parameter") as refused:
        @hawk.kernel
        def bad(x: Scalar, buffer: Mutable[Scalar]):
            buffer = x

    assert "keyword" not in str(refused.value)


# c. bar_info: an integer output has no cotangent plane

def test_a_cotangent_for_an_integer_output_is_refused_by_a_sentence_that_says_to_omit_it():
    gradient = Kernel("square_with_flag_vjp", vjp(square_with_flag, wrt=("x",)))
    with pytest.raises(HawkError, match=r"\['bar_flag'\] are not planes it declares.*omit \['bar_flag'\] for an integer output"):
        gradient(x=X, bar_y=np.ones(N), bar_flag=np.zeros(N, np.int32))


def test_the_gradient_of_a_kernel_with_an_integer_output_is_the_closed_form_without_that_cotangent():
    """Oracle: y = x^2, so the gradient with respect to x is 2 x."""
    gradient = Kernel("square_with_flag_vjp", vjp(square_with_flag, wrt=("x",)))
    np.testing.assert_allclose(np.asarray(gradient(x=X, bar_y=np.ones(N))), 2.0 * X, rtol=1e-14)


# g. the finished mask: the terminated plane, read on the result

MAX_STEPS = 5
RATE = np.linspace(0.25, 1.0, 8)
GOAL = 3.0
#: a sample finishes within MAX_STEPS steps when its rate reaches GOAL by then (no rate sits on the boundary)
RAMP_MASK = RATE * MAX_STEPS >= GOAL


def test_simulate_gives_the_per_sample_mask_on_the_result_and_the_count_is_its_sum():
    res = hawk.simulate(ramp, max_steps=MAX_STEPS, rate=RATE, goal=GOAL, x=np.zeros(8))
    np.testing.assert_array_equal(res.terminated, RAMP_MASK)
    assert res.finished == RAMP_MASK.sum() and not res.done


def test_the_mask_a_caller_binds_is_the_one_the_result_reads_and_it_is_filled_in_place():
    own = np.zeros(8, dtype=bool)
    res = hawk.simulate(ramp, max_steps=MAX_STEPS, rate=RATE, goal=GOAL, x=np.zeros(8), terminated=own)
    np.testing.assert_array_equal(own, RAMP_MASK)
    assert np.shares_memory(res.terminated, own)


def test_the_mask_of_a_result_converted_by_to_numpy_is_a_numpy_array():
    res = hawk.to_numpy(hawk.simulate(ramp, max_steps=MAX_STEPS, rate=RATE, goal=GOAL, x=np.zeros(8)))
    assert isinstance(res.terminated, np.ndarray)
    np.testing.assert_array_equal(res.terminated, RAMP_MASK)


def test_a_runner_made_by_until_done_holds_the_mask_it_made_among_its_planes():
    runner = hawk.until_done(ramp, max_steps=MAX_STEPS, rate=RATE, goal=GOAL, x=np.zeros(8))
    report = runner.run()
    np.testing.assert_array_equal(runner.planes["terminated"], RAMP_MASK)
    assert report.finished == RAMP_MASK.sum()
    runner.close()


def test_a_refined_run_gives_the_mask_of_the_samples_whose_crossing_fell_in_the_steps_taken():
    """Oracle: free fall from y0 crosses the ground at t* = sqrt(2 y0 / g); with steps of 0.1 s the crossing is in step
    ceil(t* / 0.1), taken when that is within max_steps."""
    y0 = np.array([1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 20.0])
    res = hawk.simulate(fall, dt=0.1, g=GRAVITY, y=y0.copy(), v=np.zeros(8), t=np.zeros(8), max_steps=10, events="refine",
                         on_no_event="zero")
    want = np.ceil(np.sqrt(2.0 * y0 / GRAVITY) / 0.1) <= 10
    np.testing.assert_array_equal(res.terminated, want)
    assert res.finished == want.sum() and 0 < res.finished < 8


# f. the launches by steps per launch, binned by powers of two

@hawk.kernel(steps=10)
def ramp_ten(rate: Scalar, goal: Param, terminated: Terminated, x: Mutable[Scalar]):
    xn = x + rate
    x = xn
    terminated = xn >= goal


@hawk.kernel(steps="auto")
def ramp_auto(rate: Scalar, goal: Param, terminated: Terminated, x: Mutable[Scalar]):
    xn = x + rate
    x = xn
    terminated = xn >= goal


def test_a_fixed_steps_run_counts_all_its_launches_under_the_bin_of_its_steps_per_launch():
    """Oracle: ten steps per launch sit in the bin [8, 16), keyed 8; every launch runs ten steps while any sample is live."""
    runner = hawk.until_done(ramp_ten, max_steps=200, rate=RATE, goal=GOAL, x=np.zeros(8))
    report = runner.run()
    assert report.launches > 0 and report.launches_by_k == {8: report.launches}
    runner.close()


def test_an_automatic_run_counts_its_launches_by_power_of_two_bins_that_sum_to_the_launches():
    runner = hawk.until_done(ramp_auto, max_steps=1000, rate=RATE, goal=GOAL, x=np.zeros(8))
    report = runner.run()
    assert report.launches_by_k and sum(report.launches_by_k.values()) == report.launches
    assert all(k & (k - 1) == 0 and count > 0 for k, count in report.launches_by_k.items())
    assert sum(k * count for k, count in report.launches_by_k.items()) <= report.steps
    runner.close()


# the 0.7 report members of an automatic dispatch group: {group: (policy, mix, gain)} and the sorts a split run made

def test_the_report_states_the_decided_group_as_0_7_did():
    @hawk.kernel(steps=1)
    def pick(k: hawk.Index, bs: hawk.Vector[2], limit: Param, terminated: Terminated, y: Mutable[Scalar]):
        total = y + hm.dispatch(k, [bs[0], bs[1] * 2.0], strategy="auto")
        y = total
        terminated = total >= limit

    classes = np.arange(8, dtype=np.int32) % 2
    report = hawk.simulate(pick, max_steps=50, k=classes, bs=np.ones((2, 8)), limit=5.0, y=np.zeros(8)).report
    (group, (policy, mix, gain, entries, leaves)), = report.dispatch.items()
    assert (group, policy, mix) == ("dispatch0", "switch", (4, 4)) and isinstance(gain, float) and report.class_sorts == 0


# i. the refined tape is named <kernel>_tape_refine

def test_the_refined_tape_has_its_own_name_and_the_old_name_is_refused_with_the_built_names(tmp_path):
    stepped, refined = tape(horizon, 4), tape(horizon, 4, events="refine")
    assert (stepped.name, refined.name) == ("horizon_tape", "horizon_tape_refine")
    hawk.build([refined], tmp_path, targets=("host",))
    assert hawk.load(tmp_path, refined.name) is not None
    with pytest.raises(HawkError, match=r"no built kernel 'horizon_tape' \(built: \['horizon_tape_refine'\]\).*_tape_refine"):
        hawk.load(tmp_path, "horizon_tape")
    # the stored build names the unit by the tape's own name (record.md 3.7)
    assert [a.name for a in read_published(tmp_path).artifacts] == ["horizon_tape_refine"]


# j. a derivative kernel reads the primal's input

def test_a_derivative_kernel_called_without_its_primal_input_is_refused_by_the_input_name():
    gradient = Kernel("square_with_flag_vjp", vjp(square_with_flag, wrt=("x",)))
    with pytest.raises(HawkError, match="argument 'x': .*but no value was bound"):
        gradient(bar_y=np.ones(N))


# k. a name assigned from a call in an if arm: make the array first, both arms write it in place

@hawk.Graph.builder
def arms(x, flag, y) -> hawk.Graph:
    g = hawk.Graph()
    if flag:
        double(x, y=y)
    else:
        negate(x, y=y)
    g.result = y
    return g


def test_an_if_arm_that_writes_a_made_array_gives_the_arm_that_ran_after_it():
    flag, y = np.array([1], np.uint32), np.zeros(N)
    graph = arms(X, flag, y)
    for value, want in ((1, 2.0 * X), (0, -X), (1, 2.0 * X)):
        flag[0] = value
        np.testing.assert_array_equal(graph(), want)
    graph.close()


def test_a_name_assigned_from_a_call_in_an_arm_is_refused_and_the_sentence_gives_the_in_place_call():
    @hawk.Graph.builder
    def reassigned(x, flag) -> hawk.Graph:
        g = hawk.Graph()
        if flag:
            x = double(x)
        g.result = x
        return g

    with pytest.raises(HawkError, match=r"x is assigned from a kernel call inside graph control flow.*`k\(x, y=y\)`"):
        reassigned(X, np.array([1], np.uint32))


# l. a read-only array for a plane the kernel writes: a writable copy

def test_a_read_only_array_for_a_written_plane_is_refused_and_a_writable_copy_runs():
    frozen = np.zeros(N)
    frozen.flags.writeable = False
    with pytest.raises(HawkError, match=r"must be writable, got a read-only array.*np\.array\(y\)"):
        double(x=X, y=frozen)
    own = np.array(frozen)
    double(x=X, y=own)
    np.testing.assert_array_equal(own, 2.0 * X)


# m. a strided array: a contiguous copy

def test_a_strided_array_is_refused_and_its_contiguous_copy_runs_to_the_same_values():
    wide = np.arange(1.0, 2 * N + 1)
    with pytest.raises(HawkError, match=r"must be C-contiguous.*np\.ascontiguousarray\(x\)"):
        double(x=wide[::2], y=np.zeros(N))
    y = np.zeros(N)
    double(x=np.ascontiguousarray(wide[::2]), y=y)
    np.testing.assert_array_equal(y, 2.0 * wide[::2])
