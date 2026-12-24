# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Graphs that mix host and device work: the form a kernel over host arrays runs in inside a graph of a device, the mixed shapes
that run and the ones refused by name, and no whole-array operation queued while another library's stream capture is open.

A kernel bound over host arrays keeps the form of the target it was bound for when a graph of a device makes it again through
the device's runtime: that runtime holds one kernel per form, and every stage of a kernel cut into stages takes the same form.
A machine with no device proves this with the stand-ins of ``test_graph_mixed_memory``: ``_DeviceNamed`` is a second context
over the host library whose door says it is the device backend's, and a description given a device target whose form that
library cannot load shows which form a re-made kernel took. The shapes that need a card carry the ``gpu`` marker, each with its
property as its sentence, and NumPy as the reference."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import test_graph_mixed_memory as mixed
import test_subgraph
from test_chain import fan_in
from test_graph_mixed_memory import (
    BODY_REFUSAL,
    N,
    PLUS3,
    TWICE,
    X,
    _Array,
    _StandInDevice,
)
from test_subgraph import CAPTURE_OPEN, _Door, _torch

import hawk
from hawk import HawkError
from hawk.runtime import LoadedKernel, PlaneStore

# the fixtures of the stand-ins, shared with the rows they come from
device, device_memory, libraries = (
    mixed.device,
    mixed.device_memory,
    test_subgraph.libraries,
)

#: the refusal of a Python step over memory a copy to or from a device reaches
STEP_OVER_STAGED = (
    "hawk.host_step: inside a device graph a step's array that a copy to or from a device reaches is pinned memory; make it "
    "with hawk.pinned(shape, dtype)"
)
#: the refusal of a copy of plain host memory in a conditional arm or a loop body of a device graph
COPY_IN_BODY = (
    "hawk.copy: inside a conditional arm or a loop body of a device graph, the host side of a copy to or from a device is "
    "pinned memory; make it with hawk.pinned(shape, dtype)"
)
DEVICE_TARGET = "cuda"


class _DeviceNamed(_StandInDevice):
    """The stand-in device whose door says it is the device backend's runtime: the target it serves is the build's device
    target, so a kernel made again through it takes that target's form unless it is given another."""

    backend = DEVICE_TARGET


def _equal_form(host: dict) -> dict:
    """A device form that is the host form itself: the host library loads it."""
    return copy.deepcopy(host)


def _unloadable_form(host: dict) -> dict:
    """A device form whose units no host library holds: a kernel made in it is refused at its load."""
    return {"plan": {**(host.get("plan") or {}), "digest": "00" * 32}}


def _with_device_form(kernel: LoadedKernel, form) -> LoadedKernel:
    """``kernel`` loaded again from a description, and units, that state a device target of form ``form(host record)``."""

    def stated(description: dict) -> dict:
        widened = copy.deepcopy(description)
        if "host" in widened["targets"]:
            widened["targets"][DEVICE_TARGET] = form(widened["targets"]["host"])
        return widened

    return LoadedKernel(
        kernel.path,
        stated(kernel._stated),
        {name: stated(unit) for name, unit in kernel._described.items()},
    )


# -- one kernel per runtime and form ------------------------------------------------------------------------------------------- #
def test_a_runtime_holds_one_kernel_per_form_and_a_form_asked_twice_is_one_kernel():
    two = _with_device_form(TWICE.kernel, _equal_form)
    named = _DeviceNamed()
    served = named_twice = two._on_runtime(named)
    assert served.target == DEVICE_TARGET and two._on_runtime(named) is named_twice
    assert two._on_runtime(named, DEVICE_TARGET) is served
    host_form = two._on_runtime(named, "host")
    assert host_form is not served and host_form.target == "host"
    assert two._on_runtime(named, "host") is host_form
    assert two._on_runtime(two._door) is two and two.target == "host"


def test_a_kernel_bound_over_host_arrays_keeps_its_host_form_through_every_stage_when_made_again_through_a_device_runtime():
    """Oracle: the same kernel launched by the host runtime alone, bit for bit (one compiled code). The device form of every unit
    is one the stand-in's library cannot load, so a stage made in the device's form would be refused at its load."""
    chained = hawk.deploy(
        hawk.chain(*fan_in(10), name="fan"), targets=("host",)
    ).kernel  # a build for a device too is one unit
    assert [stage["kernel"] for stage in chained.sidecar["stages"]] == ["fan", "fan_2"]
    two = _with_device_form(chained, _unloadable_form)
    x, out, alone = np.linspace(0.1, 1.0, N), np.zeros((8, N)), np.zeros((8, N))
    reference = hawk.plan(chained).bind(x=x, out=alone)
    reference.launch()
    reference.wait()
    bound = hawk.plan(two).bind(x=x, out=out)
    named = _DeviceNamed()
    bound.join(PlaneStore(named))
    assert bound._door is named and bound.kernel.target == "host"
    assert [stage.target for stage in bound.kernel._stages] == ["host"]
    bound.launch()
    bound.wait()
    np.testing.assert_array_equal(out, alone)


# -- the mixed shapes a stand-in reaches -------------------------------------------------------------------------------------- #
@hawk.host_step
def double(a: hawk.Mutable[hawk.Scalar]):
    a[:] = a * 2.0


def test_a_python_step_after_a_copy_into_plain_host_memory_is_refused_at_add_naming_pinned_memory(
    device_memory,
):
    """The step's array is one the copy writes."""
    plain, on_device = np.zeros(N), _Array(2, np.zeros(N))

    @hawk.Graph.builder
    def step_after(src, dst) -> hawk.Graph:
        g = hawk.Graph()
        hawk.copy(src, dst)
        double(a=dst)
        return g

    with pytest.raises(HawkError) as refusal:
        step_after(on_device, plain)
    assert str(refusal.value) == STEP_OVER_STAGED


def test_a_copy_out_of_plain_host_memory_a_python_step_wrote_is_refused_at_add_naming_pinned_memory(
    device_memory,
):
    """The other order: the copy reads a view of the array the step wrote."""
    plain, on_device = np.zeros(N), _Array(2, np.zeros(N - 1))

    @hawk.Graph.builder
    def copy_after(src, dst) -> hawk.Graph:
        g = hawk.Graph()
        double(a=src)
        hawk.copy(src[1:], dst)
        return g

    with pytest.raises(HawkError) as refusal:
        copy_after(plain, on_device)
    assert str(refusal.value) == STEP_OVER_STAGED


def test_a_host_kernel_after_a_copy_into_plain_host_memory_is_recorded_and_equals_numpy(
    device_memory,
):
    """Oracle: NumPy's ``x + 3`` at three replays on a changing device input. On a card the copy is staged through pinned
    memory the graph owns (the gpu row below); here hawk's side is shown: nothing is refused and the kernel reads the copy."""
    on_device, plain, z = _Array(2, np.zeros(N)), np.zeros(N), np.zeros(N)

    @hawk.Graph.builder
    def kernel_after(src, mid, out) -> hawk.Graph:
        g = hawk.Graph()
        hawk.copy(src, mid)
        PLUS3(mid, y=out)
        g.result = out
        return g

    graph = kernel_after(on_device, plain, z)
    assert graph._door is device_memory
    assert graph.node_kinds() == ["copy", "launch"]
    for scale in (1.0, -3.0, 0.25):
        on_device._array[:] = scale * X
        np.testing.assert_array_equal(graph(), scale * X + 3.0)


def _in_a_fork(device, src, dst) -> hawk.Graph:
    """A built graph of the stand-in device whose one fork branch copies ``src`` into ``dst``."""

    @hawk.Graph.builder
    def forked(src, dst) -> hawk.Graph:
        g = hawk.Graph()
        g._store_over(device)
        with g.parallel() as fork, fork.branch():
            hawk.copy(src, dst)
        return g

    return forked(src, dst)


def test_a_python_step_after_a_built_graph_whose_fork_branch_copies_into_plain_memory_is_refused_at_add(
    device_memory,
):
    plain, on_device = np.zeros(N), _Array(2, np.zeros(N))
    inner = _in_a_fork(device_memory, on_device, plain)
    graph = hawk.Graph().add(inner)
    with pytest.raises(HawkError) as refusal:
        graph.add(double(a=plain))
    assert str(refusal.value) == STEP_OVER_STAGED


def test_a_built_graph_whose_fork_branch_copies_out_of_plain_memory_a_python_step_wrote_is_refused_at_add(
    device_memory,
):
    plain, on_device = np.zeros(N), _Array(2, np.zeros(N))
    inner = _in_a_fork(device_memory, plain, on_device)
    graph = hawk.Graph()
    graph._store_over(device_memory)
    graph.add(double(a=plain))
    with pytest.raises(HawkError) as refusal:
        graph.add(inner)
    assert str(refusal.value) == STEP_OVER_STAGED


def test_a_built_graph_whose_loop_holds_a_fork_with_a_python_step_over_copied_plain_memory_is_refused_at_add(
    device_memory,
):
    plain, on_device = np.zeros(N), _Array(2, np.zeros(N))
    trips = np.array([2], dtype=np.uint32)

    @hawk.Graph.builder
    def looped(trips, a) -> hawk.Graph:
        g = hawk.Graph()
        for _ in range(trips):
            with g.parallel() as fork, fork.branch():
                double(a=a)
        return g

    inner = looped(trips, plain)

    @hawk.Graph.builder
    def copy_then(src, dst) -> hawk.Graph:
        g = hawk.Graph()
        hawk.copy(src, dst)
        g.add(inner)
        return g

    with pytest.raises(HawkError) as refusal:
        copy_then(on_device, plain)
    assert str(refusal.value) == STEP_OVER_STAGED


class _HostExport:
    """An object that is no NumPy array and exports ``array``'s host memory by DLPack."""

    def __init__(self, array):
        self._array = array

    def __dlpack__(self, **kwargs):
        return self._array.__dlpack__(**kwargs)

    def __dlpack_device__(self):
        return self._array.__dlpack_device__()


@pytest.mark.parametrize("over", ["the_array", "a_view"])
def test_a_python_step_over_host_memory_another_object_exports_to_a_copy_from_a_device_is_refused_at_add(
    device_memory, over
):
    """The copy writes the host memory through an object that is no NumPy array; the step names that memory as NumPy."""
    plain, on_device = np.zeros(N), _Array(2, np.zeros(N))
    stepped = plain if over == "the_array" else plain[2:]

    @hawk.Graph.builder
    def step_after(src, dst, a) -> hawk.Graph:
        g = hawk.Graph()
        hawk.copy(src, dst)
        double(a=a)
        return g

    with pytest.raises(HawkError) as refusal:
        step_after(on_device, _HostExport(plain), stepped)
    assert str(refusal.value) == STEP_OVER_STAGED


@hawk.Graph.builder
def _copy_in_arm(g: hawk.Graph, flag, src, dst):
    """A copy of ``src`` into ``dst`` in the arm of an ``if`` on ``flag``."""
    if flag:
        hawk.copy(src, dst)


@hawk.Graph.builder
def _copy_in_body(g: hawk.Graph, trips, src, dst):
    """A copy of ``src`` into ``dst`` in a loop body run ``trips`` times."""
    for _ in range(trips):
        hawk.copy(src, dst)


@pytest.mark.parametrize(
    "where", [_copy_in_arm, _copy_in_body], ids=["if_arm", "loop_body"]
)
@pytest.mark.parametrize("toward", ["device", "host"])
def test_a_copy_of_plain_host_memory_in_a_conditional_arm_or_a_loop_body_of_a_device_graph_is_refused_at_add(
    device_memory, where, toward
):
    """The driver takes no host node in the body of a conditional, and a copy of plain memory needs one: refused when the
    conditional is added, never at the build or a replay."""
    cell = np.array([1], dtype=np.uint32)
    plain, on_device = np.zeros(N), _Array(2, np.zeros(N))
    src, dst = (plain, on_device) if toward == "device" else (on_device, plain)
    graph = hawk.Graph()
    graph._store_over(device_memory)
    with pytest.raises(HawkError) as refusal:
        where(graph, cell, src, dst)
    assert str(refusal.value) == COPY_IN_BODY


# -- no whole-array operation queued while a capture is open ----------------------------------------------------------------- #
EAGER = {
    "reduce": lambda: hawk.reduce(np.arange(8.0), "sum"),
    "scan": lambda: hawk.scan(np.arange(8.0), "sum"),
    "compact": lambda: hawk.compact(np.array([True, False] * 4)),
    "sort": lambda: hawk.sort(np.array([1, 0, 1, 0], dtype=np.int32), 2),
    "reorder": lambda: hawk.reorder(
        [np.arange(4.0)], np.array([3, 2, 1, 0], dtype=np.int32)
    ),
    "copy": lambda: hawk.copy(np.arange(4.0), np.zeros(4)),
    "matmul": lambda: hawk.matmul(np.eye(2), np.eye(2)),
    "fft": lambda: hawk.fft.c2c(np.zeros((8, 2))),
}


class _Counted(_Door):
    """The stand-in device that keeps the name of every method asked of it, beside the stream state the capture check reads."""

    def __init__(self):
        super().__init__()
        self.called = []

    def __getattr__(self, name):
        found = super().__getattr__(name)
        if callable(found):
            self.called.append(name)
        return found


@pytest.fixture
def captured_door(monkeypatch):
    """The counting stand-in device with no recording of its own as the runtime of every array, NumPy's included."""
    door = _Counted()
    monkeypatch.setattr(hawk._place, "door_of", lambda where: door)
    return door


@pytest.mark.parametrize("name", sorted(EAGER))
def test_an_eager_whole_array_operation_is_refused_while_a_capture_is_open_before_anything_is_asked_of_the_door_and_runs_after_it(
    captured_door, libraries, name
):
    libraries(torch=_torch(True))
    with pytest.raises(HawkError) as refusal:
        EAGER[name]()
    assert str(refusal.value) == CAPTURE_OPEN.format(who=" (torch)")
    assert captured_door.called == []
    libraries(torch=_torch(False))
    EAGER[name]()


def test_an_array_copied_into_device_memory_is_refused_while_a_capture_is_open_before_anything_is_asked_of_the_door(
    libraries,
):
    door = _Counted()
    libraries(torch=_torch(True))
    with pytest.raises(HawkError) as refusal:
        hawk._place.Maker(door, (2, 0), None).copy_of(np.arange(4.0))
    assert str(refusal.value) == CAPTURE_OPEN.format(who=" (torch)")
    assert door.called == []


# -- rows that need a card: not run on a machine with none ---------------------------------------------------------------------- #
def _cupy():
    return pytest.importorskip("cupy")


def _pinned_like(array):
    """A pinned host array holding ``array``'s values."""
    held = hawk.pinned(array.shape, str(array.dtype), device="cuda:0")
    held[...] = array
    return held


def _equal_in_a_device_graph(
    kernel,
    planes: dict,
    out: str,
    shape,
    want,
    tmp_path,
    *,
    unit: str | None = None,
    targets: tuple = ("host", "cuda"),
    before: float = np.nan,
    launches: int = 1,
    **kind,
):
    """``kernel`` built for ``targets``, bound over pinned host arrays, between a copy of every input from the card and a copy
    of its output to the card, in one graph of the device: three replays, each equal to ``want``. ``unit`` is the name it is
    loaded by (its own), ``before`` what the output holds when a replay starts (a kernel that adds to its output or skips
    samples is asked over zeros) and ``launches`` how often the graph launches it."""
    cupy = _cupy()
    bundle = hawk.build([kernel], tmp_path / kernel.name, targets=targets, **kind)
    loaded = hawk.load(bundle.directory, unit or kernel.name)
    on_card = {
        name: cupy.asarray(np.ascontiguousarray(value))
        for name, value in planes.items()
    }
    staged = {
        name: _pinned_like(np.zeros_like(value)) for name, value in planes.items()
    }
    result = hawk.pinned(shape, str(want.dtype), device="cuda:0")
    back = cupy.zeros(shape, dtype=result.dtype)
    bound = hawk.plan(loaded).bind(**staged, **{out: result})
    graph = _staged_graph(on_card, staged, bound, result, back, launches)
    for _ in range(3):
        result[...] = before
        graph.launch()
        graph.synchronize()
        np.testing.assert_array_equal(cupy.asnumpy(back), want)
    return bound


def _staged_graph(on_card, staged, bound, result, back, launches: int):
    """The built graph: a copy of each array of ``on_card`` into its pinned twin, ``launches`` launches of ``bound``, a copy of
    ``result`` to ``back``."""

    @hawk.Graph.builder
    def chain() -> hawk.Graph:
        g = hawk.Graph()
        for name, array in on_card.items():
            hawk.copy(array, staged[name])
        for _ in range(launches):
            g.add(bound)
        hawk.copy(result, back)
        return g

    return chain()


def _corpus():
    import _wide_kernels as W

    return W


_SURVEY = (
    "fill_mask",
    "matvec_in",
    "rt_write",
    "dot_norm",
    "matvec_computed",
    "masked_sum",
    "wide51",
    "steps_fill_k1",
    "steps_fill_k8",
    "steps_early_k8",
    "steps_matvec_k1",
    "steps_matvec_k8",
    "narrow4",
    "narrow8",
    "narrow16",
    "rotate16",
    "fill_mask_vjp",
    "fill_mask_jvp",
    "matvec_in_vjp",
    "matvec_in_jvp",
    "steps_acc_jvp_k8",
)


@pytest.mark.gpu
@pytest.mark.parametrize("entry", _SURVEY)
def test_a_corpus_kernel_built_for_the_host_and_the_device_runs_over_pinned_arrays_in_a_device_graph_equal_to_numpy(
    entry, tmp_path
):
    """The 21 corpus kernels with no kind: each, over pinned host arrays after the card's copies, runs its host form."""
    W = _corpus()
    corpus, n = W.CORPUS[entry], W.SAMPLES_HOST
    planes = corpus.planes(np.random.default_rng(7), np.float64, n, True)
    _equal_in_a_device_graph(
        corpus.kernel,
        planes,
        corpus.out,
        corpus.shape(n),
        corpus.want(np.float64, planes, n),
        tmp_path,
        before=0.0 if entry == "steps_acc_jvp_k8" else np.nan,
    )


@pytest.mark.gpu
def test_a_kernel_in_two_stages_over_pinned_arrays_in_a_device_graph_runs_its_host_stages_from_the_loaded_library(
    tmp_path,
):
    """Oracle: the same build launched by the host runtime alone; it is for the host only, a build for a device too being one
    unit. The stage units of the host form are the ones the device's
    runtime loads, from the one library of the bundle."""
    chained = hawk.chain(*fan_in(10), name="fan")
    x = np.linspace(0.1, 1.0, 64)
    bundle = hawk.build([chained], tmp_path / "alone", targets=("host",))
    loaded = hawk.load(bundle.directory, "fan")
    alone = np.zeros((8, 64))
    hawk.plan(loaded).bind(x=x, out=alone).launch()
    hawk.synchronize()
    bound = _equal_in_a_device_graph(
        chained, {"x": x}, "out", (8, 64), alone, tmp_path, targets=("host",)
    )
    assert bound.kernel.target == "host" and bound.kernel._stages
    assert all(
        stage.target == "host" and stage.path == bound.kernel.path
        for stage in bound.kernel._stages
    )


@pytest.mark.gpu
@pytest.mark.parametrize(
    "entry", ["fill_mask_seg", "index_set"], ids=["segmented", "sample_set"]
)
def test_a_segmented_kernel_and_one_on_a_sample_set_run_over_pinned_arrays_in_a_device_graph_equal_to_numpy(
    entry, tmp_path
):
    W = _corpus()
    corpus, n = W.CORPUS[entry], W.SAMPLES_HOST
    kernel, unit, launches = corpus.kernel, None, 1
    if corpus.segmented:  # the group is loaded by its first unit, and the values are those of a run of its steps
        kernel, units = W.segmented_units(corpus.kernel)
        unit, launches = units[0], int(W.SEG_STEPS)
    kind = {} if corpus.kind is None else {"kind": corpus.kind}
    planes = corpus.planes(np.random.default_rng(7), np.float64, n, True)
    if corpus.segmented:
        planes["terminated"] = np.zeros(n, dtype=bool)
    _equal_in_a_device_graph(
        kernel,
        planes,
        corpus.out,
        corpus.shape(n),
        corpus.want(np.float64, planes, n),
        tmp_path,
        unit=unit,
        before=0.0,
        launches=launches,
        **kind,
    )


def _replays(graph, inputs, check):
    """Three replays of ``graph``, each after ``inputs(scale)`` changes the input, checked by ``check(scale)``."""
    for scale in (1.0, -3.0, 0.25):
        inputs(scale)
        graph.launch()
        graph.synchronize()
        check(scale)


@pytest.mark.gpu
def test_a_host_kernel_between_two_device_kernels_equals_numpy():
    cupy = _cupy()
    x, a, y = cupy.asarray(X), cupy.zeros(N), cupy.zeros(N)
    probe, flags = _pinned_like(np.zeros(N)), _pinned_like(np.zeros(N))

    @hawk.Graph.builder
    def chain(x, a, probe, flags, y) -> hawk.Graph:
        g = hawk.Graph()
        TWICE(x, y=a)
        hawk.copy(a, probe)
        PLUS3(probe, y=flags)
        hawk.copy(flags, y)
        TWICE(y, y=a)
        return g

    graph = chain(x, a, probe, flags, y)
    _replays(
        graph,
        lambda s: x.__setitem__(slice(None), cupy.asarray(s * X)),
        lambda s: np.testing.assert_array_equal(
            cupy.asnumpy(a), 2.0 * (2.0 * s * X + 3.0)
        ),
    )


@pytest.mark.gpu
def test_a_python_step_between_two_device_kernels_over_pinned_memory_equals_numpy():
    cupy = _cupy()
    x, a = cupy.asarray(X), cupy.zeros(N)
    staged = _pinned_like(np.zeros(N))

    @hawk.Graph.builder
    def chain(x, a, staged) -> hawk.Graph:
        g = hawk.Graph()
        TWICE(x, y=a)
        hawk.copy(a, staged)
        double(a=staged)
        hawk.copy(staged, a)
        TWICE(a, y=x)
        return g

    graph = chain(x, a, staged)
    held = {}

    def inputs(scale):
        held["x"] = scale * X
        x[:] = cupy.asarray(held["x"])

    _replays(
        graph,
        inputs,
        lambda s: np.testing.assert_array_equal(cupy.asnumpy(x), 8.0 * held["x"]),
    )


@pytest.mark.gpu
def test_a_host_kernel_over_plain_host_arrays_first_in_a_device_graph_equals_numpy():
    """The host kernel is the graph's first node and its arrays are plain NumPy memory: the kernel's own arrays are read by the CPU in
    its host node."""
    cupy = _cupy()
    x, h, y = X.copy(), np.zeros(N), cupy.zeros(N)
    staged = _pinned_like(np.zeros(N))

    @hawk.Graph.builder
    def chain(x, h, staged, y) -> hawk.Graph:
        g = hawk.Graph()
        TWICE(x, y=h)
        PLUS3(h, y=staged)
        hawk.copy(staged, y)
        return g

    graph = chain(x, h, staged, y)
    _replays(
        graph,
        lambda s: x.__setitem__(slice(None), s * X),
        lambda s: np.testing.assert_array_equal(cupy.asnumpy(y), 2.0 * s * X + 3.0),
    )


@pytest.mark.gpu
@pytest.mark.parametrize(
    "host_branches", [1, 2], ids=["one_host_branch", "two_host_branches"]
)
def test_a_fork_with_host_kernel_branches_equals_numpy(host_branches):
    cupy = _cupy()
    x = cupy.asarray(X)
    a, b = cupy.zeros(N), cupy.zeros(N)
    p, q = _pinned_like(X), _pinned_like(X)
    pout, qout = _pinned_like(np.zeros(N)), _pinned_like(np.zeros(N))
    graph = hawk.Graph().add(TWICE.bind(x=x, y=a))
    with graph.parallel() as fork:
        with fork.branch() as branch:
            branch.add(PLUS3.bind(x=p, y=pout))
        with fork.branch() as branch:
            branch.add(
                PLUS3.bind(x=q, y=qout) if host_branches == 2 else TWICE.bind(x=x, y=b)
            )
    graph.build()

    def inputs(scale):
        x[:] = cupy.asarray(scale * X)
        p[...], q[...] = scale * X, scale * X

    def check(scale):
        np.testing.assert_array_equal(cupy.asnumpy(a), 2.0 * scale * X)
        np.testing.assert_array_equal(pout, scale * X + 3.0)
        if host_branches == 2:
            np.testing.assert_array_equal(qout, scale * X + 3.0)
        else:
            np.testing.assert_array_equal(cupy.asnumpy(b), 2.0 * scale * X)

    _replays(graph, inputs, check)


@pytest.mark.gpu
def test_a_copy_to_pinned_memory_in_a_device_loop_equals_numpy():
    """The copy in the loop body is to page-locked memory: the driver takes a copy there, never a host node."""
    cupy = _cupy()
    trips = cupy.asarray(np.array([3], dtype=np.uint32))
    x, total = cupy.asarray(X), cupy.zeros(N)
    staged = _pinned_like(np.zeros(N))
    grow = hawk.deploy(_grow)

    @hawk.Graph.builder
    def chain(trips, x, total, staged) -> hawk.Graph:
        g = hawk.Graph()
        for _ in range(trips):
            grow(x, y=total)
            hawk.copy(total, staged)
        return g

    graph = chain(trips, x, total, staged)

    def inputs(scale):
        x[:] = cupy.asarray(scale * X)
        total[:] = 0.0

    _replays(
        graph,
        inputs,
        lambda s: np.testing.assert_array_equal(staged, s * X + s * X + s * X),
    )


@hawk.kernel
def _grow(x: hawk.Scalar, y: hawk.Mutable[hawk.Scalar]):
    y = y + x


@pytest.mark.gpu
def test_a_python_counted_loop_of_a_device_graph_with_a_pinned_check_equals_numpy():
    """A Python loop replays a device graph that copies its state to pinned memory, and Python reads the copy to stop."""
    cupy = _cupy()
    x, total = cupy.asarray(X), cupy.zeros(N)
    seen = _pinned_like(np.zeros(N))
    grow = hawk.deploy(_grow)

    @hawk.Graph.builder
    def step(x, total, seen) -> hawk.Graph:
        g = hawk.Graph()
        grow(x, y=total)
        hawk.copy(total, seen)
        return g

    graph = step(x, total, seen)
    turns = 0
    while seen[-1] < 4.0 * X[-1]:
        graph.launch()
        graph.synchronize()
        turns += 1
    assert turns == 4
    np.testing.assert_array_equal(seen, 4.0 * X)


@pytest.mark.gpu
@pytest.mark.parametrize("toward", ["host", "device"])
def test_a_host_kernel_after_a_copy_into_plain_numpy_memory_equals_numpy(toward):
    """The copy between the card and plain NumPy memory is staged through pinned memory the graph owns, in stream order: the host
    kernel reads the landed bytes, and the copy back to the card carries what it wrote."""
    cupy = _cupy()
    x, back = cupy.asarray(X), cupy.zeros(N)
    plain, out = np.zeros(N), np.zeros(N)

    @hawk.Graph.builder
    def chain(x, plain, out, back) -> hawk.Graph:
        g = hawk.Graph()
        hawk.copy(x, plain)
        PLUS3(plain, y=out)
        hawk.copy(out, back)
        return g

    graph = chain(x, plain, out, back)
    assert graph.node_kinds() == ["copy", "launch", "copy"]
    _replays(
        graph,
        lambda s: x.__setitem__(slice(None), cupy.asarray(s * X)),
        lambda s: np.testing.assert_array_equal(
            cupy.asnumpy(back) if toward == "device" else out, s * X + 3.0
        ),
    )


@pytest.mark.gpu
def test_a_python_step_in_a_fork_branch_of_a_device_graph_is_refused_by_the_door_by_name():
    cupy = _cupy()
    x, a = cupy.asarray(X), cupy.zeros(N)
    staged = _pinned_like(np.zeros(N))
    graph = hawk.Graph().add(TWICE.bind(x=x, y=a))
    with graph.parallel() as fork:
        with fork.branch() as branch:
            branch.add(double(a=staged))
        with fork.branch() as branch:
            branch.add(TWICE.bind(x=x, y=cupy.zeros(N)))
    with pytest.raises(
        HawkError,
        match="inside a conditional arm, a fork branch or a WHILE of a device recording",
    ):
        graph.build()


@pytest.mark.gpu
def test_a_host_kernel_in_a_device_loop_is_refused_by_the_door_by_name():
    cupy = _cupy()
    trips = cupy.asarray(np.array([2], dtype=np.uint32))
    staged, total = _pinned_like(X), _pinned_like(np.zeros(N))

    @hawk.Graph.builder
    def loop(g: hawk.Graph, trips, staged, total):
        for _ in range(trips):
            g.add(hawk.deploy(_grow).bind(x=staged, y=total))

    graph = hawk.Graph().add(TWICE.bind(x=cupy.asarray(X), y=cupy.zeros(N)))
    loop(graph, trips, staged, total)
    with pytest.raises(HawkError) as refusal:
        graph.build()
    assert BODY_REFUSAL in str(refusal.value)


@pytest.mark.gpu
def test_a_graph_holding_a_staged_copy_is_refused_as_the_step_graph_of_a_device_runner_by_name():
    """A staged copy holds a host node, which a device runner's step graph cannot hold."""

    @hawk.kernel(steps=1)
    def ramp(
        rate: hawk.Scalar,
        goal: hawk.Param,
        terminated: hawk.Terminated,
        x: hawk.Mutable[hawk.Scalar],
    ):
        x = x + rate
        terminated = x >= goal

    cupy = _cupy()
    x, plain = cupy.zeros(N), np.zeros(N)

    @hawk.Graph.builder
    def staged_copy(x, plain) -> hawk.Graph:
        g = hawk.Graph()
        hawk.copy(x, plain)
        return g

    with pytest.raises(HawkError, match="host"):
        hawk.until_done(
            [ramp, staged_copy(x, plain)],
            max_steps=50,
            rate=cupy.asarray(np.linspace(0.2, 1.0, N)),
            goal=3.0,
            x=x,
        ).run()
