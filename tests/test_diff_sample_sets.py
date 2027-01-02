# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A derivative of a kernel over a sample set (``Kind(..., samples=IndexSet())`` or ``IndexSet(prefix=True)``) runs that set.

Every truth is the closed form of the derivative on the listed samples, written here by hand; a sample outside the set does
not run, so an output keeps what it held there. A recorded graph over one reverses the samples that run; a recorded run over one is
refused by name. Rows run on the host and (``gpu`` mark) the device."""

from __future__ import annotations

import numpy as np
import pytest

import hawk
from hawk import Grid, HawkError, Index, Kernel, Mutable, Param, Scalar, Table, Terminated
from hawk.diff import jvp, param_planes, step_vjp, vjp
from hawk.ext import DEFAULT_KIND, IndexSet, Kind

SET = Kind("sample_set", samples=IndexSet())
PRE = Kind("prefix", samples=IndexSet(prefix=True))
KINDS = {"map": SET, "prefix": PRE}
#: The samples of four that run: the map lists samples 0 and 2, the prefix of count 2 is samples 0 and 1.
RUNS = {"map": np.array([True, False, True, False]), "prefix": np.array([True, True, False, False])}
TARGETS = ["host", pytest.param("cuda", marks=pytest.mark.gpu)]
FORMS = ["map", "prefix"]
SEED = np.array([1.0, 10.0, 100.0, 1000.0])
X = np.array([0.5, 0.6, 0.7, 0.8])
#: What a caller's output holds before a launch: a sample that does not run leaves it.
HELD = 7.0


def _square(x: Scalar, y: Mutable[Scalar]):
    y = x * x


def _scaled(rate: Param, x: Scalar, y: Mutable[Scalar]):
    y = rate * x


def _gather(table: Table[Scalar], key: Index, y: Mutable[Scalar]):
    y = 2.0 * table.at(key)


def _triple(x: Scalar, h: Mutable[Scalar]):
    h = 3.0 * x


def _sevenfold(h: Scalar, y: Mutable[Scalar]):
    y = 7.0 * h


def _decay(rate: Scalar, y: Mutable[Scalar]):
    y = y * rate


def _decay_until(rate: Scalar, terminated: Terminated, y: Mutable[Scalar]):
    y = y * rate
    terminated = y > 1.0e9


def _grid(sample: Grid["a", "b":2], x: Scalar) -> Scalar:  # noqa: F821  Grid axis labels, which ruff reads as names
    return 3.0 * x


def _array(target, value):
    if target == "host":
        return np.array(value)
    import cupy

    return cupy.asarray(value)


def _read(value):
    return np.asarray(value.get() if hasattr(value, "get") else value)


def _set_planes(target, form) -> dict:
    """The planes that name the set of ``RUNS[form]``."""
    count = _array(target, np.array([2], np.uint32))
    if form == "prefix":
        return {"active_count": count}
    return {"active_map": _array(target, np.array([0, 2, 0, 0], np.int32)), "active_count": count}


def _on_set(form, values, held=HELD):
    """``values`` on the samples that run, ``held`` on the others."""
    return np.where(RUNS[form], values, held)


def _launch(kernel, target, form, cache_dir, **planes) -> dict:
    """Deploy ``kernel``, launch it once over the set of ``form`` and return every plane afterwards."""
    bound = {name: _array(target, value) for name, value in planes.items()}
    plan = hawk.deploy(kernel, targets=(target,), cache_dir=cache_dir)
    plan.bind(**bound, **_set_planes(target, form)).launch()
    hawk.synchronize()
    return {name: _read(value) for name, value in bound.items()}


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("form", FORMS)
def test_the_vjp_of_a_kernel_over_a_sample_set_writes_the_gradient_of_the_listed_samples_only(form, target, cache_dir):
    adjoint = Kernel("square_vjp", vjp(hawk.kernel(_square, kind=KINDS[form])))
    got = _launch(adjoint, target, form, cache_dir, x=X, bar_y=SEED, bar_x=np.full(4, HELD))
    np.testing.assert_allclose(got["bar_x"], _on_set(form, 2.0 * X * SEED), rtol=1e-14)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("form", FORMS)
def test_the_jvp_of_a_kernel_over_a_sample_set_writes_the_tangent_of_the_listed_samples_only(form, target, cache_dir):
    tangent = Kernel("square_jvp", jvp(hawk.kernel(_square, kind=KINDS[form]), wrt=("x",)))
    got = _launch(tangent, target, form, cache_dir, x=X, dot_x=SEED, dot_y=np.full(4, HELD))
    np.testing.assert_allclose(got["dot_y"], _on_set(form, 2.0 * X * SEED), rtol=1e-14)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("form", FORMS)
def test_a_gradient_hawk_makes_holds_zero_outside_the_set(form, target, cache_dir):
    adjoint = Kernel("square_vjp", vjp(hawk.kernel(_square, kind=KINDS[form])))
    plan = hawk.deploy(adjoint, targets=(target,), cache_dir=cache_dir)
    got = plan(x=_array(target, X), bar_y=_array(target, SEED), **_set_planes(target, form))
    np.testing.assert_allclose(_read(got), _on_set(form, 2.0 * X * SEED, 0.0), rtol=1e-14)


#: ``bar_table[key[i]] += 2 * SEED[i]`` over the listed samples ``i``, with ``key = (1, 2, 3, 0)``.
TABLE_GRADIENT = {"map": [0.0, 2.0, 0.0, 200.0], "prefix": [0.0, 2.0, 20.0, 0.0]}


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("form", FORMS)
def test_a_sample_outside_the_set_adds_nothing_to_a_gradient_gathered_at_keys(form, target, cache_dir):
    adjoint = Kernel("gather_vjp", vjp(hawk.kernel(_gather, kind=KINDS[form]), wrt=("table",)))
    got = _launch(adjoint, target, form, cache_dir, key=np.array([1, 2, 3, 0], np.int32), bar_y=SEED, bar_table=np.zeros(4))
    np.testing.assert_allclose(got["bar_table"], TABLE_GRADIENT[form], rtol=1e-14)


def _shared_vjp(form):
    return Kernel("shared_vjp", vjp(param_planes(hawk.kernel(_scaled, kind=KINDS[form]))))


@pytest.mark.parametrize("form, target", [("map", "host"), ("prefix", "host"),
                                          pytest.param("prefix", "cuda", marks=pytest.mark.gpu)])
def test_a_shared_parameters_gradient_adds_the_listed_samples_only(form, target, cache_dir):
    got = _launch(_shared_vjp(form), target, form, cache_dir, rate=np.array([2.0]), x=X, bar_y=SEED,
                  bar_x=np.full(4, HELD), bar_rate=np.zeros(1))
    np.testing.assert_allclose(got["bar_rate"], [(SEED * X)[RUNS[form]].sum()], rtol=1e-14)
    np.testing.assert_allclose(got["bar_x"], _on_set(form, 2.0 * SEED), rtol=1e-14)


@pytest.mark.gpu
def test_a_shared_parameters_gradient_over_a_map_is_refused_by_name_on_the_device(cache_dir):
    with pytest.raises(HawkError, match=r"refuses 'shared_vjp': shared_vjp: a sum over samples with a mapped index set is not written"):
        hawk.deploy(_shared_vjp("map"), targets=("cuda",), cache_dir=cache_dir)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("form", FORMS)
def test_both_derivatives_of_a_chain_run_the_chains_sample_set(form, target, cache_dir):
    kind = KINDS[form]
    chain = hawk.chain(hawk.kernel(_triple, kind=kind), hawk.kernel(_sevenfold, kind=kind), name="chain")
    back = _launch(Kernel("chain_vjp", vjp(chain)), target, form, cache_dir, bar_y=SEED, bar_x=np.full(4, HELD))
    np.testing.assert_allclose(back["bar_x"], _on_set(form, 21.0 * SEED), rtol=1e-14)
    ahead = _launch(Kernel("chain_jvp", jvp(chain, wrt=("x",))), target, form, cache_dir, dot_x=SEED,
                    dot_y=np.full(4, HELD))
    np.testing.assert_allclose(ahead["dot_y"], _on_set(form, 21.0 * SEED), rtol=1e-14)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("form", FORMS)
def test_a_second_derivative_runs_the_same_sample_set(form, target, cache_dir):
    adjoint = Kernel("square_vjp", vjp(hawk.kernel(_square, kind=KINDS[form])))
    second = Kernel("square_vjp_jvp", jvp(adjoint, wrt=("x",)))
    got = _launch(second, target, form, cache_dir, bar_y=SEED, dot_x=np.ones(4), dot_bar_x=np.full(4, HELD))
    np.testing.assert_allclose(got["dot_bar_x"], _on_set(form, 2.0 * SEED), rtol=1e-14)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("form", FORMS)
def test_the_step_vjp_runs_the_steps_sample_set(form, target, cache_dir):
    adjoint = Kernel("decay_step_vjp", step_vjp(hawk.kernel(_decay, kind=KINDS[form])))
    got = _launch(adjoint, target, form, cache_dir, y=np.ones(4), rate=X, bar_y_next=SEED, bar_y=np.full(4, HELD),
                  bar_rate=np.full(4, HELD))
    np.testing.assert_allclose(got["bar_y"], _on_set(form, X * SEED), rtol=1e-14)
    np.testing.assert_allclose(got["bar_rate"], _on_set(form, SEED), rtol=1e-14)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("form", FORMS)
def test_the_fused_step_vjp_runs_the_steps_sample_set(form, target, cache_dir):
    twice = hawk.steps(hawk.kernel(_decay_until, kind=KINDS[form]), 2)
    adjoint = Kernel("decay_two_vjp", step_vjp(twice, steps_reverse="fused"))
    got = _launch(adjoint, target, form, cache_dir, y=np.ones(4), rate=np.full(4, 2.0), terminated=np.zeros(4, bool),
                  bar_y_next=SEED, bar_y=np.full(4, HELD), bar_rate=np.full(4, HELD))
    # two steps give y * rate**2
    np.testing.assert_allclose(got["bar_y"], _on_set(form, 4.0 * SEED), rtol=1e-14)
    np.testing.assert_allclose(got["bar_rate"], _on_set(form, 4.0 * SEED), rtol=1e-14)


#: ``x`` of shape (2, 1) over ``Grid["a", "b":2]``: its gradient is ``3 * sum over b`` of the seeds of the samples that run.
BROADCAST_GRADIENT = {"map": [[3.0], [300.0]], "prefix": [[33.0], [0.0]]}


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("form", FORMS)
def test_the_derivative_of_a_broadcast_input_runs_the_sample_set(form, target, cache_dir):
    adjoint = Kernel("grid_vjp", vjp(hawk.kernel(_grid, kind=KINDS[form])))
    plan = hawk.deploy(adjoint, targets=(target,), cache_dir=cache_dir)
    got = plan(x=_array(target, [[1.0], [2.0]]), bar_out=_array(target, [[1.0, 10.0], [100.0, 1000.0]]),
               **_set_planes(target, form))
    np.testing.assert_allclose(_read(got), BROADCAST_GRADIENT[form], rtol=1e-14)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("stated", [False, True], ids=["no_kind", "the_primals_kind"])
@pytest.mark.parametrize("form", FORMS)
def test_a_bundle_of_a_kernel_and_its_vjp_builds_the_vjp_over_the_same_set(form, stated, target, tmp_path, cache_dir):
    primal = hawk.kernel(_square, kind=KINDS[form])
    adjoint = Kernel("square_vjp", vjp(primal))
    bundle = hawk.build([primal, adjoint], tmp_path, targets=(target,), cache_dir=cache_dir,
                          kind=KINDS[form] if stated else None, derivative={"square_vjp": primal.name})
    structure = hawk.HostTeam if target == "host" else hawk.DeviceKernel
    planes = {"x": _array(target, X), "bar_y": _array(target, SEED), "bar_x": _array(target, np.full(4, HELD))}
    hawk.plan(hawk.load(bundle.directory, "square_vjp"), structure).bind(**planes, **_set_planes(target, form)).launch()
    hawk.synchronize()
    np.testing.assert_allclose(_read(planes["bar_x"]), _on_set(form, 2.0 * X * SEED), rtol=1e-14)


def test_a_derivative_states_the_samples_of_its_primal_and_nothing_else():
    assert Kernel("v", vjp(hawk.kernel(_square, kind=SET))).kind == Kind("default", samples=IndexSet())
    assert Kernel("j", jvp(hawk.kernel(_square, kind=PRE))).kind == Kind("default", samples=IndexSet(prefix=True))
    assert Kernel("v", vjp(hawk.kernel(_square))).kind is DEFAULT_KIND


def test_a_build_takes_a_kind_over_the_same_set_for_a_derivative(tmp_path, cache_dir):
    adjoint = Kernel("square_vjp", vjp(hawk.kernel(_square, kind=SET)))
    built = hawk.build(adjoint, tmp_path, targets=("host",), cache_dir=cache_dir, kind=SET).artifacts[0]
    assert built.description["launch"]["index_set"] == {"width": 32}


def _kernel_under(kind, tmp_path, cache_dir):
    return Kernel("derived", vjp(hawk.kernel(_square, kind=SET)), kind=kind)


def _build_under(kind, tmp_path, cache_dir):
    return hawk.build(Kernel("derived", jvp(hawk.kernel(_square, kind=SET))), tmp_path, targets=("host",),
                 cache_dir=cache_dir, kind=kind)


def _bundle_under(kind, tmp_path, cache_dir):
    primal = hawk.kernel(_square, kind=SET)
    return hawk.build([primal, Kernel("derived", vjp(primal))], tmp_path, targets=("host",), cache_dir=cache_dir,
                        kind=kind, derivative={"derived": primal.name})


@pytest.mark.parametrize("kind", [DEFAULT_KIND, Kind("dense"), PRE], ids=["default", "own_kind", "other_form"])
@pytest.mark.parametrize("door", [_kernel_under, _build_under, _bundle_under], ids=["kernel", "build", "bundle"])
def test_a_kind_that_does_not_run_the_set_is_refused_for_a_derivative(door, kind, tmp_path, cache_dir):
    with pytest.raises(HawkError, match=r"'derived' runs the samples of IndexSet\(\), as the kernel it differentiates does"):
        door(kind, tmp_path, cache_dir)


@pytest.mark.parametrize("target", TARGETS)
def test_the_forward_derivative_of_a_builder_runs_the_sample_set(target, cache_dir):
    square = hawk.deploy(hawk.kernel(_square, kind=SET), targets=(target,), cache_dir=cache_dir)

    @hawk.Graph.builder
    def program(x, y, active_map, active_count) -> hawk.Graph:
        graph = hawk.Graph()
        square(x=x, y=y, active_map=active_map, active_count=active_count)
        return graph

    x, y = _array(target, X), _array(target, np.zeros(4))
    tangents = {"x": _array(target, SEED), "y": _array(target, np.full(4, HELD))}
    graph = hawk.diff.jvp(program)(x, y, tangents=tangents, **_set_planes(target, "map"))
    graph.launch()
    hawk.synchronize()
    np.testing.assert_allclose(_read(tangents["y"]), _on_set("map", 2.0 * X * SEED), rtol=1e-14)


#: The door's refusal of a launch over a sample set in a recorded device graph.
DEVICE_GRAPH_REFUSAL = (r"eg_record_end: launch 0 \(unit '_square'\): an index set or an active set is not written in a DEVICE "
                        r"EG_RECORD_DIFF graph; launch the unit outside the recorded graph")


@pytest.mark.parametrize("form", FORMS)
def test_a_recorded_graph_over_a_sample_set_reverses_the_listed_samples_only(form, cache_dir):
    """Oracle: the closed form of ``y = x * x`` on the samples that run, ``2 x seed`` there and zero elsewhere."""
    square = hawk.deploy(hawk.kernel(_square, kind=KINDS[form]), targets=("host",), cache_dir=cache_dir, reverse=True)
    x, y = X.copy(), np.zeros(4)
    graph = hawk.Graph(record=True).add(square.bind(x=x, y=y, **_set_planes("host", form)), name="square")
    graph.build().launch()
    gradients = hawk.reverse(graph.record, {"y": SEED.copy()})
    np.testing.assert_allclose(y, np.where(RUNS[form], X * X, 0.0), rtol=1e-14)
    np.testing.assert_allclose(gradients["x"], np.where(RUNS[form], 2.0 * X * SEED, 0.0), rtol=1e-14)


@pytest.mark.gpu
@pytest.mark.parametrize("form", FORMS)
def test_a_recorded_device_graph_over_a_sample_set_is_refused_by_name(form, cache_dir):
    square = hawk.deploy(hawk.kernel(_square, kind=KINDS[form]), targets=("cuda",), cache_dir=cache_dir, reverse=True)
    bound = square.bind(x=_array("cuda", X), y=_array("cuda", np.zeros(4)), **_set_planes("cuda", form))
    graph = hawk.Graph(record=True).add(bound, name="square")
    with pytest.raises(HawkError, match=DEVICE_GRAPH_REFUSAL):
        graph.build()
        graph.launch()


def test_the_reverse_of_a_builder_over_a_sample_set_runs_the_listed_samples_only(cache_dir):
    square = hawk.deploy(hawk.kernel(_square, kind=SET), targets=("host",), cache_dir=cache_dir, reverse=True)

    @hawk.Graph.builder
    def program(x, y, active_map, active_count) -> hawk.Graph:
        graph = hawk.Graph(record=True)
        square(x=x, y=y, active_map=active_map, active_count=active_count)
        return graph

    gradients = hawk.diff.vjp(program)(X.copy(), np.zeros(4), cotangents={"y": SEED.copy()}, **_set_planes("host", "map"))
    np.testing.assert_allclose(gradients["x"], np.where(RUNS["map"], 2.0 * X * SEED, 0.0), rtol=1e-14)


#: The door's refusal of a recorded run over a sample set: on the host its taping twin, on a device its runner loop.
RUN_REFUSAL = {"host": r"_decay_until_tape\.derived\.links: twin slot \d+ \('active_count'\) has no link",
               "cuda": r"an index set inside a device runner loop is not written in this build of the door"}


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("form", FORMS)
def test_a_recorded_run_over_a_sample_set_is_refused_by_name(form, target, cache_dir):
    decay = hawk.kernel(_decay_until, kind=KINDS[form])
    plan = hawk.deploy(decay, targets=(target,), cache_dir=cache_dir, record=True)
    with pytest.raises(HawkError, match=RUN_REFUSAL[target]):
        hawk.simulate(plan, max_steps=2, record=True, rate=_array(target, X), y=_array(target, np.ones(4)),
                      **_set_planes(target, form))
