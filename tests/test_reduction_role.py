# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A kind that states an output per sample (``Output(broadcast=...)``) and ``Kernel.reduces_over_samples``.

* **the property**: the truth table of nine kernels, each against the nodes its traced graph holds (``dump_text``);
* **the role**: ``v = hawk.sum(x)`` into a broadcast output fills every lane with the total (against NumPy), is the
  two-stage form ``v = 0.0 * v + hawk.sum(x)`` gives, and leaves a kernel traced without the role unchanged;
* **refused by name**: a keyed reduction into such an output, and a broadcast name that is no ``Mutable`` parameter.
"""

from __future__ import annotations

import numpy as np
import pytest

import hawk
import hawk.math as m
from hawk import Grid, HawkError, Index, Mutable, Scalar, Vector, kernel, runtime
from hawk import _ir
from hawk.artifact import build_bundle, describe
from hawk.ext import Kind, Output

PER_SAMPLE = Kind("per_sample", output=Output.named("v", broadcast=("v",)))
RETURNED = Kind("returned_total", output=Output.returned(Scalar, slot="v", broadcast=True))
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

    return [(plain, False), (whole_sum, True), (whole_max, True), (sum_in_body, True), (keyed_scatter_add, False),
            (over_an_axis, True), (broadcast_output, True), (flag, True), (with_index, True)]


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
    bundle = build_bundle(kernels, tmp_path, mode=mode, targets=("host",), cache_dir=cache_dir, options={"host.profile": "native"})
    runtime.run(runtime.load(bundle.directory, kernels[0].name), **planes)
    return bundle


@pytest.mark.parametrize("mode", ["float64", "float32"])
@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("op", ["sum", "max", "min"])
def test_a_broadcast_output_holds_the_total_in_every_lane(tmp_path, cache_dir, mode, n, op):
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

    role_card = describe([role], targets=("host",))["role"]
    idiom_card = describe([idiom], targets=("host",))["idiom"]
    assert role_card["cells"] == idiom_card["cells"]
    assert [s["kernel"].replace("role", "k") for s in role_card["stages"]] == [
        s["kernel"].replace("idiom", "k") for s in idiom_card["stages"]]
    assert role_card["stages"][1]["sidecar"]["arg_spec"] == idiom_card["stages"][1]["sidecar"]["arg_spec"]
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
    with pytest.raises(HawkError, match=r"'v' is an output the kind keeps per sample.*over="):
        @kernel(kind=PER_SAMPLE)
        def keyed(lane: Grid["a", "b":4], x: Scalar, v: Mutable[Scalar, "a"]):  # noqa: F821  axis labels are strings the declaration resolves
            v = hawk.sum(x, over="b")


def test_a_broadcast_name_that_is_no_mutable_parameter_is_refused_by_name():
    kind = Kind("missing_output", output=Output.named("w", broadcast=("w",)))
    with pytest.raises(HawkError, match=r"states 'w' as a broadcast output.*no Mutable parameter"):
        @kernel(kind=kind)
        def other(x: Scalar, v: Mutable[Scalar]):
            v = x


def test_a_broadcast_name_outside_the_named_outputs_is_refused():
    with pytest.raises(HawkError, match="broadcast .* names outputs that are not among"):
        Output.named("a", broadcast=("b",))
