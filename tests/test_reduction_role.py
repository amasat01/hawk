# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A kind that states an output per sample (``Output(broadcast=...)``) and ``Kernel.reduces_over_samples``.

* **the property**: the truth table of nine kernels, each against the nodes its traced graph holds (``dump_text``);
* **the role**: ``v = hawk.sum(x)`` into a broadcast output fills every lane with the total (against NumPy), is the
  two-stage form ``v = 0.0 * v + hawk.sum(x)`` gives, and leaves a kernel traced without the role unchanged;
* **refused by name**: a keyed reduction into such an output, and a broadcast name that is no ``Mutable`` parameter;
* **the rule**: an output is one value per run exactly when every leaf its value depends on is a constant, a uniform or a
  whole-run reduction (an expression around a sum is stored once into a one-cell plane that does not vote on the sample
  count); one per-sample leaf anywhere keeps it per sample.
"""

from __future__ import annotations

import numpy as np
import pytest

import hawk
import hawk.math as m
from hawk import (
    Grid,
    HawkError,
    Index,
    Kernel,
    Matrix,
    Mutable,
    Param,
    Scalar,
    UInt32,
    Vector,
    kernel,
    runtime,
)
from hawk import _ir
from hawk.artifact import build_bundle, describe
from hawk.diff import jvp, vjp
from hawk.ext import IndexSet, Kind, Output
from hawk._place import as_target
from conftest import sidecar_of

PER_SAMPLE = Kind("per_sample", output=Output.named("v", broadcast=("v",)))
RETURNED = Kind(
    "returned_total", output=Output.returned(Scalar, slot="v", broadcast=True)
)
REDUCTIONS = ("ReduceSamples", "BlockSum", "SampleSum")
SIZES = (1, 31, 32, 33, 1000)


def _holds_a_reduction(k) -> bool:
    """Whether the traced graph names a reduction node: the property's independent reference."""
    text = _ir.dump_text(list(k.sinks))
    return any(name in text for name in REDUCTIONS)


def _table():
    """The nine kernels of the truth table, in the order of the expected answers."""

    @kernel
    def plain(x: Scalar, y: Mutable[Scalar]):
        y = x * 2.0

    @kernel
    def whole_sum(x: Scalar, t: Mutable[Scalar]):
        t = hawk.sum(x)

    @kernel
    def whole_max(x: Scalar, t: Mutable[Scalar]):
        t = hawk.max(x)

    @kernel
    def sum_in_body(x: Scalar, y: Mutable[Scalar]):
        y = x / hawk.sum(x)

    @kernel
    def keyed_scatter_add(x: Scalar, lane: Index, acc: Mutable[Scalar]):
        hawk.scatter(acc, contract="plain")[lane] += x

    @kernel
    def over_an_axis(lane: Grid["a", "b":4], x: Scalar) -> Scalar:  # noqa: F821  axis labels are strings the declaration resolves
        return hawk.sum(x, over="b")

    @kernel(kind=PER_SAMPLE)
    def broadcast_output(x: Scalar, v: Mutable[Scalar]):
        v = hawk.sum(x)

    @kernel
    def flag(x: Scalar, f: Mutable[hawk.UInt32]):
        f = hawk.math.uint32(hawk.sum(x > 1.0))

    @kernel
    def with_index(x: Scalar, low: Mutable[Scalar], at: Mutable[Scalar]):
        low, at = hawk.min(x, with_index=True)

    return [
        (plain, False),
        (whole_sum, True),
        (whole_max, True),
        (sum_in_body, True),
        (keyed_scatter_add, False),
        (over_an_axis, True),
        (broadcast_output, True),
        (flag, True),
        (with_index, True),
    ]


@pytest.mark.parametrize("index", range(9))
def test_reduces_over_samples_answers_the_truth_table(index):
    k, expected = _table()[index]
    assert k.reduces_over_samples is expected, k.name
    assert _holds_a_reduction(k) is expected, k.name


# -- the role ---------------------------------------------------------------------------------------------------------


def _total_kernel(kind, op="sum"):
    reduce = getattr(hawk, op)

    @kernel(kind=kind)
    def total(x: Scalar, v: Mutable[Scalar]):
        v = reduce(x)

    return total


def _run(kernels, tmp_path, cache_dir, mode, **planes):
    bundle = build_bundle(
        kernels,
        tmp_path,
        mode=mode,
        targets=("host",),
        cache_dir=cache_dir,
        options={"host.profile": "native"},
    )
    runtime.run(runtime.load(bundle.directory, kernels[0].name), **planes)
    return bundle


@pytest.mark.parametrize("mode", ["float64", "float32"])
@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("op", ["sum", "max", "min"])
def test_a_broadcast_output_holds_the_total_in_every_lane(
    tmp_path, cache_dir, mode, n, op
):
    """Oracle: NumPy over the same values; a sum within n * eps * sum|x|, a maximum and a minimum exact."""
    x = np.random.default_rng(n).uniform(0.5, 2.0, n).astype(mode)
    v = np.full(n, np.nan, dtype=mode)
    _run([_total_kernel(PER_SAMPLE, op)], tmp_path, cache_dir, mode, x=x, v=v)
    want = getattr(np, op)(x.astype(np.float64))
    if op == "sum":
        assert np.all(np.abs(v - want) <= n * np.finfo(mode).eps * np.abs(x).sum())
    else:
        assert np.all(v == want)


def test_a_returned_broadcast_slot_holds_the_total_in_every_lane(tmp_path, cache_dir):
    @kernel(kind=RETURNED)
    def total(x: Scalar):
        return hawk.sum(x)

    x = np.random.default_rng(1).uniform(0.5, 2.0, 100)
    v = np.zeros(100)
    _run([total], tmp_path, cache_dir, "float64", x=x, v=v)
    assert np.all(np.abs(v - x.sum()) <= 100 * np.finfo(np.float64).eps * x.sum())


@pytest.mark.parametrize("n", (1, 33, 1000))
def test_a_vector_total_is_repeated_per_component(tmp_path, cache_dir, n):
    """Oracle: NumPy sum of each component, within n * eps * sum|component|."""
    kind = Kind("vector_role", output=Output.named("v", broadcast=("v",)))

    @kernel(kind=kind)
    def pair(x: Scalar, v: Mutable[Vector[2]]):
        v = hawk.sum(m.vec(x, 3.0 * x))

    x = np.random.default_rng(n).uniform(0.5, 2.0, n)
    v = np.zeros((2, n))
    _run([pair], tmp_path, cache_dir, "float64", x=x, v=v)
    for component, scale in enumerate((1.0, 3.0)):
        bound = n * np.finfo(np.float64).eps * scale * x.sum()
        assert np.all(np.abs(v[component] - scale * x.sum()) <= bound)


def test_a_block_sum_total_is_repeated_in_every_lane(tmp_path, cache_dir):
    """The sum of a rank-two value over the samples, as a block form where the library takes one. Oracle: NumPy."""
    kind = Kind("block_role", output=Output.named("g", broadcast=("g",)))

    @kernel(kind=kind)
    def gram(j: Vector[40], g: Mutable[hawk.Matrix[40, 40]]):
        g = hawk.sum(m.outer(j, j))

    lanes = 64
    j = np.random.default_rng(5).uniform(0.5, 2.0, (40, lanes))
    g = np.zeros((1600, lanes))
    _run([gram], tmp_path, cache_dir, "float64", j=j, g=g)
    total = np.einsum("al,bl->ab", j, j).reshape(1600)
    bound = lanes * np.finfo(np.float64).eps * total
    assert np.all(np.abs(g - total[:, None]) <= bound[:, None])


def test_the_role_is_the_two_stage_form_the_idiom_gives(tmp_path, cache_dir):
    """The idiom ``v = 0.0 * v + hawk.sum(x)`` is the reference: same cells, stages and stage-two arguments, same values."""

    @kernel(kind=PER_SAMPLE)
    def role(x: Scalar, v: Mutable[Scalar]):
        v = hawk.sum(x)

    @kernel
    def idiom(x: Scalar, v: Mutable[Scalar]):
        v = 0.0 * v + hawk.sum(x)

    role_card = as_target(describe([role], targets=("host",))["role"], "host")
    idiom_card = as_target(describe([idiom], targets=("host",))["idiom"], "host")
    assert role_card["cells"] == idiom_card["cells"]
    assert [s["kernel"].replace("role", "k") for s in role_card["stages"]] == [
        s["kernel"].replace("idiom", "k") for s in idiom_card["stages"]
    ]
    assert (
        role_card["stages"][1]["description"]["arg_spec"]
        == idiom_card["stages"][1]["description"]["arg_spec"]
    )
    x = np.random.default_rng(2).uniform(0.5, 2.0, 100)
    got = {}
    for k in (role, idiom):
        got[k.name] = np.zeros(100)
        _run([k], tmp_path / k.name, cache_dir, "float64", x=x, v=got[k.name])
    assert np.array_equal(got["role"], got["idiom"])


# -- unchanged and refused --------------------------------------------------------------------------------------------


def test_a_kernel_traced_without_the_role_keeps_its_reduction_as_a_cell():
    @kernel
    def stored(x: Scalar, t: Mutable[Scalar]):
        t = hawk.sum(x)

    assert [s.cls for s in stored.sinks] == ["SampleSum"]
    assert list(describe([stored], targets=("host",))["stored"]["cells"]) == ["t"]


def test_a_keyed_reduction_into_a_broadcast_output_is_refused_by_name():
    with pytest.raises(
        HawkError, match=r"'v' is an output the kind keeps per sample.*over="
    ):

        @kernel(kind=PER_SAMPLE)
        def keyed(lane: Grid["a", "b":4], x: Scalar, v: Mutable[Scalar, "a"]):  # noqa: F821  axis labels are strings the declaration resolves
            v = hawk.sum(x, over="b")


def test_a_broadcast_name_that_is_no_mutable_parameter_is_refused_by_name():
    kind = Kind("missing_output", output=Output.named("w", broadcast=("w",)))
    with pytest.raises(
        HawkError, match=r"states 'w' as a broadcast output.*no Mutable parameter"
    ):

        @kernel(kind=kind)
        def other(x: Scalar, v: Mutable[Scalar]):
            v = x


def test_a_broadcast_name_outside_the_named_outputs_is_refused():
    with pytest.raises(
        HawkError, match="broadcast .* names outputs that are not among"
    ):
        Output.named("a", broadcast=("b",))


# -- the rule: an output is one value per run exactly when every leaf its value depends on is run-wide ---------------------

N = 81


def _run_kernels():
    """``(kernel, planes, NumPy value of its one-cell output)`` for each way of wrapping whole-run reductions."""

    @kernel
    def counted(r: Scalar, tol: Param, f: Mutable[UInt32]):
        f = m.uint32(hawk.sum(m.abs(r) > tol))

    @kernel
    def shifted(x: Scalar, f: Mutable[Scalar]):
        f = hawk.sum(x) + 1.0

    @kernel
    def magnitude(x: Scalar, f: Mutable[Scalar]):
        f = m.abs(hawk.sum(x) - 100.0)

    @kernel
    def ratio(x: Scalar, y: Scalar, f: Mutable[Scalar]):
        f = hawk.sum(x) / hawk.sum(y)

    @kernel
    def scaled(x: Scalar, gain: Param, f: Mutable[Scalar]):
        f = gain * hawk.sum(x)

    @kernel
    def chosen(x: Scalar, f: Mutable[Scalar]):
        f = m.where(hawk.sum(x) > 40.0, hawk.sum(x), -1.0)

    @kernel
    def spread(x: Scalar, f: Mutable[Scalar]):
        f = 2.0 * hawk.mean(x) + hawk.max(x) - hawk.min(x)

    x = np.random.default_rng(3).uniform(0.0, 1.0, N)
    y = np.random.default_rng(4).uniform(1.0, 2.0, N)
    return [
        (counted, dict(r=x, tol=0.5), np.uint32((np.abs(x) > 0.5).sum())),
        (shifted, dict(x=x), x.sum() + 1.0),
        (magnitude, dict(x=x), abs(x.sum() - 100.0)),
        (ratio, dict(x=x, y=y), x.sum() / y.sum()),
        (scaled, dict(x=x, gain=3.0), 3.0 * x.sum()),
        (chosen, dict(x=x), x.sum()),
        (spread, dict(x=x), 2.0 * x.mean() + x.max() - x.min()),
    ]


@pytest.mark.parametrize("index", range(7))
def test_an_expression_around_whole_run_reductions_is_stored_once_in_a_one_cell_plane(
    index,
):
    """Oracle: NumPy over the same values; the sums within n * eps * sum|x|, a count and an extremum exact."""
    k, planes, want = _run_kernels()[index]
    out = np.zeros(1, dtype=np.uint32 if k.name == "counted" else np.float64)
    hawk.deploy(k).run(**planes, f=out)
    assert ("plane_out", "f") in k.arg_spec, k.name
    assert out[0] == pytest.approx(want, rel=N * np.finfo(np.float64).eps, abs=0.0), (
        k.name
    )


def test_a_vector_value_around_whole_run_reductions_is_stored_once_one_cell_per_component():
    """Oracle: NumPy over the same values, within the bound of re-associating N positive terms. A per-run vector is bound as the
    ``(width,)`` array of its one element, whose components lie one after another."""

    @kernel
    def shifted(v: Vector[3], f: Mutable[Vector[3]]):
        f = hawk.sum(v) * 2.0 + 1.0

    @kernel
    def mean_direction(v: Vector[3], w: Scalar, f: Mutable[Vector[3]]):
        f = hawk.sum(v) / hawk.sum(w)

    v = np.random.default_rng(8).uniform(0.0, 1.0, (3, N))
    w = np.random.default_rng(9).uniform(1.0, 2.0, N)
    bound = 4 * N * np.finfo(np.float64).eps
    f = np.zeros(3)
    hawk.deploy(shifted).run(v=v, f=f)
    assert ("plane_out", "f") in shifted.arg_spec
    assert f == pytest.approx(2.0 * v.sum(axis=1) + 1.0, rel=bound)
    hawk.deploy(mean_direction).run(v=v, w=w, f=f)
    assert f == pytest.approx(v.sum(axis=1) / w.sum(), rel=bound)


def test_a_matrix_value_around_a_sum_is_refused_by_name():
    @kernel
    def shifted(a: Matrix[2, 2], f: Mutable[Matrix[2, 2]]):
        f = hawk.sum(a) * 2.0

    with pytest.raises(
        HawkError,
        match="a matrix or higher-rank value reduced over samples is not read back whole",
    ):
        hawk.deploy(shifted)


def test_the_reduction_inside_an_expression_has_the_bits_of_the_bare_form():
    """The bare ``t = hawk.sum(x * y)`` is the reference: the wrapped form adds one to exactly that sum."""

    @kernel
    def bare(x: Scalar, y: Scalar, t: Mutable[Scalar]):
        t = hawk.sum(x * y)

    @kernel
    def wrapped(x: Scalar, y: Scalar, f: Mutable[Scalar]):
        f = hawk.sum(x * y) + 1.0

    rng = np.random.default_rng(1)
    x, y = rng.normal(size=100003) * 1e3, rng.normal(size=100003)
    t, f = np.zeros(1), np.zeros(1)
    hawk.deploy(bare).run(x=x, y=y, t=t)
    hawk.deploy(wrapped).run(x=x, y=y, f=f)
    assert f[0] == t[0] + 1.0


def test_a_value_with_one_per_sample_leaf_stays_per_sample():
    """``x - hawk.mean(x)``, a plane read beside a sum and a uniform with no sum are one value per sample: the output keeps its role and length."""

    @kernel
    def centred(x: Scalar, c: Mutable[Scalar]):
        c = x - hawk.mean(x)

    @kernel
    def share(x: Scalar, c: Mutable[Scalar]):
        c = x / hawk.sum(x)

    @kernel
    def scaled_uniform(gain: Param, c: Mutable[Scalar]):
        c = gain * 2.0

    x = np.random.default_rng(5).uniform(0.5, 2.0, N)
    c = np.zeros(N)
    hawk.deploy(scaled_uniform).run(gain=1.5, c=c)
    assert ("mutable", "c") in scaled_uniform.arg_spec and np.all(c == 3.0)
    for k, want in ((centred, x - x.mean()), (share, x / x.sum())):
        c = np.zeros(N)
        hawk.deploy(k).run(x=x, c=c)
        assert ("mutable", "c") in k.arg_spec, k.name
        assert np.allclose(c, want, rtol=1e-12, atol=0.0), k.name


def test_an_expression_around_a_sum_over_some_lane_axes_is_not_a_per_run_value():
    """A value of one per key is stored once per key (tests/test_per_key_store.py), never once for the run: a plane with no axes
    takes it per lane, the read of the key."""

    @kernel
    def per_lane(lane: Grid["a", "b":4], x: Scalar, v: Mutable[Scalar]):  # noqa: F821  axis labels are strings the declaration resolves
        v = hawk.sum(x, over="b") + 1.0

    assert ("mutable", "v") in per_lane.arg_spec


def test_the_derivatives_of_an_expression_around_a_sum_follow_the_chain_rule():
    """Oracle: ``f = exp(0.1 * sum(x * x))``: the tangent is ``f * 0.2 * sum(x * v)`` and the gradient seeded with ``u`` is
    ``u * f * 0.2 * x``, every sample once."""

    @kernel
    def smooth(x: Scalar, f: Mutable[Scalar]):
        f = m.exp(hawk.sum(x * x) * 0.1)

    x = np.random.default_rng(0).normal(size=N)
    v = np.random.default_rng(1).normal(size=N)
    f = np.exp(0.1 * (x * x).sum())
    tangent = np.zeros(1)
    Kernel("smooth_jvp", jvp(smooth))(x=x, dot_x=v, dot_f=tangent)
    assert tangent[0] == pytest.approx(f * 0.2 * (x * v).sum(), rel=1e-12)
    gradient = Kernel("smooth_vjp", vjp(smooth))(x=x, bar_f=2.0)
    assert np.allclose(gradient, 2.0 * f * 0.2 * x, rtol=1e-12, atol=0.0)


def test_the_derivatives_of_a_ratio_of_two_sums_follow_the_quotient_rule():
    """Oracle: ``f = sum(x) / sum(y)``: the gradient in ``x`` is ``u / sum(y)``, in ``y`` it is ``-u * sum(x) / sum(y)**2``."""

    @kernel
    def ratio(x: Scalar, y: Scalar, f: Mutable[Scalar]):
        f = hawk.sum(x) / hawk.sum(y)

    rng = np.random.default_rng(2)
    x, y = rng.uniform(1.0, 2.0, N), rng.uniform(1.0, 2.0, N)
    grad = Kernel("ratio_vjp", vjp(ratio))(x=x, y=y, bar_f=1.5)
    assert np.allclose(grad["bar_x"], 1.5 / y.sum(), rtol=1e-12, atol=0.0)
    assert np.allclose(
        grad["bar_y"], -1.5 * x.sum() / y.sum() ** 2, rtol=1e-12, atol=0.0
    )


def test_a_scalar_taken_from_a_whole_run_block_sum_is_stored_once():
    """A rank-two sum over all samples the library keeps as one block, a scalar made of two of its entries. Oracle: NumPy."""

    @kernel
    def trace(j: Vector[40], f: Mutable[Scalar]):
        g = hawk.sum(m.outer(j, j))
        f = g[0, 0] + g[1, 1]

    j = np.random.default_rng(5).uniform(0.5, 2.0, (40, 64))
    f = np.zeros(1)
    hawk.deploy(trace).run(j=j, f=f)
    assert ("plane_out", "f") in trace.arg_spec
    assert f[0] == pytest.approx(
        (j[0] ** 2 + j[1] ** 2).sum(), rel=64 * np.finfo(np.float64).eps
    )


def _total_plus_one(x: Scalar, f: Mutable[Scalar]):
    f = hawk.sum(x) + 1.0


@pytest.mark.parametrize(
    "live", [np.array([7, 2, 5, 31, 12], np.int32), np.array([], np.int32)]
)
def test_the_value_is_stored_when_sample_zero_is_not_live_and_when_no_sample_is(
    tmp_path, cache_dir, live
):
    """Oracle: NumPy over the live lanes; with none live the sum holds its identity and the value is that plus one."""
    kind = Kind("lane_set", samples=IndexSet())
    k = hawk.kernel(_total_plus_one, kind=kind)
    bundle = build_bundle(
        [k],
        tmp_path,
        targets=("host",),
        cache_dir=cache_dir,
        options={"host.profile": "native"},
        kind=kind,
    )
    x = np.random.default_rng(6).uniform(1.0, 2.0, 40)
    out = np.full(1, -9.0)
    runtime.run(
        runtime.load(bundle.directory, k.name, sidecar_of(bundle, k.name)),
        x=x,
        f=out,
        n_samples=40,
        active_map=live,
        active_count=np.array([len(live)], np.uint32),
    )
    assert out[0] == pytest.approx(x[live].sum() + 1.0, rel=1e-13)


def test_a_later_stage_reads_the_value_with_the_bits_of_the_two_stage_idiom(
    tmp_path, cache_dir
):
    """The once value is also read by a per-sample output: that output equals the one the kernel without the commit gives."""

    @kernel
    def both(x: Scalar, f: Mutable[Scalar], y: Mutable[Scalar]):
        total = hawk.sum(x) * 0.5 + 1.0
        f = total
        y = x * total

    @kernel
    def idiom(x: Scalar, y: Mutable[Scalar]):
        y = x * (hawk.sum(x) * 0.5 + 1.0)

    x = np.random.default_rng(7).normal(size=1003)
    f, y, y_idiom = np.zeros(1), np.zeros_like(x), np.zeros_like(x)
    hawk.deploy(both).run(x=x, f=f, y=y)
    hawk.deploy(idiom).run(x=x, y=y_idiom)
    assert np.array_equal(y, y_idiom)
    assert f[0] == pytest.approx(
        x.sum() * 0.5 + 1.0, rel=1003 * np.finfo(np.float64).eps
    )


def test_the_gradients_of_a_run_wide_leaf_through_a_per_run_value_follow_the_closed_forms():
    """The gradient of the leaf is one cell the caller binds (its sum is the derivative). Oracle: ``f = gain * sum(x)``: d/dgain =
    sum(x) and d/dx = gain, the tangent ``dot_gain * sum(x) + gain * sum(dot_x)``;
    ``f = sum(x) / (gain + sum(y))`` by the quotient rule."""

    @kernel
    def scaled(x: Scalar, gain: Param, f: Mutable[Scalar]):
        f = gain * hawk.sum(x)

    @kernel
    def quotient(x: Scalar, y: Scalar, gain: Param, f: Mutable[Scalar]):
        f = hawk.sum(x) / (gain + hawk.sum(y))

    rng = np.random.default_rng(8)
    x, y, v = rng.uniform(1.0, 2.0, N), rng.uniform(1.0, 2.0, N), rng.normal(size=N)
    bar_gain = np.zeros(1)
    got = Kernel("scaled_vjp", vjp(scaled))(x=x, gain=3.0, bar_f=2.0, bar_gain=bar_gain)
    assert bar_gain.sum() == pytest.approx(2.0 * x.sum(), rel=1e-12)
    assert np.allclose(got["bar_x"], 2.0 * 3.0, rtol=1e-12, atol=0.0)
    tangent = np.zeros(1)
    Kernel("scaled_jvp", jvp(scaled))(
        x=x, gain=3.0, dot_x=v, dot_gain=0.5, dot_f=tangent
    )
    assert tangent[0] == pytest.approx(0.5 * x.sum() + 3.0 * v.sum(), rel=1e-12)
    bar_gain = np.zeros(1)
    got = Kernel("quotient_vjp", vjp(quotient))(
        x=x, y=y, gain=0.7, bar_f=1.5, bar_gain=bar_gain
    )
    denominator = 0.7 + y.sum()
    assert bar_gain.sum() == pytest.approx(-1.5 * x.sum() / denominator**2, rel=1e-12)
    assert np.allclose(got["bar_x"], 1.5 / denominator, rtol=1e-12, atol=0.0)
    assert np.allclose(
        got["bar_y"], -1.5 * x.sum() / denominator**2, rtol=1e-12, atol=0.0
    )


def test_a_param_read_per_sample_and_by_a_per_run_value_gets_both_gradients_added():
    """Oracle: ``f = gain * sum(x)`` and ``y = gain * x * x``: d/dgain = bar_f * sum(x) + sum(bar_y * x * x)."""

    @kernel
    def both(x: Scalar, gain: Param, f: Mutable[Scalar], y: Mutable[Scalar]):
        f = gain * hawk.sum(x)
        y = gain * x * x

    x = np.random.default_rng(9).uniform(1.0, 2.0, N)
    u = np.random.default_rng(10).normal(size=N)
    bar_gain = np.zeros(1)
    got = Kernel("both_vjp", vjp(both))(
        x=x, gain=3.0, bar_f=2.0, bar_y=u, bar_gain=bar_gain
    )
    assert bar_gain.sum() == pytest.approx(2.0 * x.sum() + (u * x * x).sum(), rel=1e-12)
    assert np.allclose(
        got["bar_x"], 2.0 * 3.0 + 2.0 * 3.0 * x * u, rtol=1e-12, atol=0.0
    )


def test_a_run_of_zero_samples_stores_the_value_of_the_identities():
    """With no sample every sum holds its identity, so the stored value is the expression of the identities: zero plus one."""
    out = np.full(1, -9.0)
    hawk.deploy(kernel(_total_plus_one)).run(x=np.zeros(0), f=out)
    assert out[0] == 1.0
