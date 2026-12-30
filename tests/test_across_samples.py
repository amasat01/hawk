# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Across samples: ``hawk.sum/max/min/mean(x, over=, where=, contract=)``,
``hawk.scatter(sink)[key] += / = v`` and ``u.at(i)``.

Each form equals the numpy oracle written on the whole arrays, on the host and
(``gpu`` mark) the device, float32 and float64; sums are checked against
``math.fsum`` in ULP (the contract: a plain bound that grows with the terms per slot, 8 at these
sizes; 1 compensated); the
order-free device forms are bitwise across launches; every refusal has one test
with the text that migrates the author.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from _eval import evaluate
from conftest import _xp, assert_within, sidecar_of, sum_bound

import hawk
import hawk.math as m
from hawk import (Grid, HawkError, Index, Kernel, Matrix, Mutable, Param, Scalar,
                  Table, Vector, kernel)
from hawk import _sample_bind as LB
from hawk.diff import jvp, vjp
from hawk import _ir


def key_run(sinks, sink, samples):
    """The key run of ``sink`` among ``sinks`` for ``samples`` = ``(run_max, block_run)``, the numbers a device build states."""
    return _ir.key_run(sinks, sink, *samples)

SIZES = (1, 31, 32, 33, 1000)
TOL = {"float32": 1e-6, "float64": 1e-13}
NB = 7
#: the sum contract: |error| / (eps(dtype) * sum|t_i|), plain and compensated
CONTRACT = {"auto": 8.0, "compensated": 1.0}


@kernel
def gather(x: Scalar, i: Index, d: Mutable[Scalar]):
    d = x.at(i)


@kernel
def vgather(v: Vector[3], i: Index, d: Mutable[Scalar]):
    d = v.at(i)[0] + v.at(i)[2]


@kernel
def positive(x: Scalar, s: Mutable[Scalar], c: Mutable[Scalar]):
    s = hawk.sum(x, where=x > 0.0)
    c = hawk.sum(x > 0.0)


@kernel
def positive_max(x: Scalar, top: Mutable[Scalar]):
    top = hawk.max(x, where=x > 0.0)


@kernel
def hist(sample: Index, u: Vector[3], bins: Mutable[Scalar], acc0: Mutable[Scalar],
         acc1: Mutable[Scalar], acc2: Mutable[Scalar]):
    hawk.scatter(bins)[sample] += 1.0
    hawk.scatter(acc0)[sample] += u[0]
    hawk.scatter(acc1)[sample] += u[1]
    hawk.scatter(acc2)[sample] += u[2]


@kernel
def store(sample: Index, x: Scalar, buf: Mutable[Scalar]):
    hawk.scatter(buf)[sample] = x


@kernel
def mstore(x: Scalar, y: Mutable[Scalar]):
    y = m.where(x > 0.0, 2.0 * x, x)


def _where_int(i: Index, y: Mutable[Index]):
    y = m.where(i == 0, 3, i - 1)


def _where_int_by_hand(i: Index, y: Mutable[Index]):
    y = m.where(i == 0, i - i + 3, i - 1)


def _where_int_f64(i: Index, x: Scalar, y: Mutable[Scalar]):
    y = m.where(i == 0, 3, x)


def _where_f64_int(i: Index, x: Scalar, y: Mutable[Scalar]):
    y = m.where(i == 0, 1.5, i - 1)


def _where_typed_int_f64(i: Index, x: Scalar, y: Mutable[Scalar]):
    y = m.where(i == 0, i, x)


def test_where_types_an_int_literal_by_company_and_refuses_the_rest():
    lit, hand = hawk.kernel(_where_int), hawk.kernel(_where_int_by_hand)
    for i in (0, 1, 7):
        assert evaluate(lit.sinks, {"i": i}) == evaluate(hand.sinks, {"i": i})
    assert evaluate(lit.sinks, {"i": 0})["y"] == 3 and evaluate(lit.sinks, {"i": 7})["y"] == 6
    assert _ir.type_of(hawk.kernel(_where_int_f64).sinks[0]).dtype == "f64"             # an int literal beside f64 was f64 already
    for bad in (_where_f64_int, _where_typed_int_f64):
        with pytest.raises(HawkError, match=r"branches disagree.*m\.float64"):
            hawk.kernel(bad)


@kernel
def vcell(v: Vector[3], mm: Matrix[2, 3], t: Mutable[Vector[3]], u: Mutable[Vector[3]]):
    t = hawk.sum(v)
    u = hawk.sum(mm.sum(axis="rows"))


@kernel
def rows(mm: Matrix[2, 3], i: Index, r: Mutable[Vector[3]], c: Mutable[Vector[2]]):
    r = mm.rows[i]
    c = mm.columns[i]


@kernel
def grad_gather(x: Scalar, i: Index, d: Mutable[Scalar]):
    d = x.at(i) * x.at(i) * x


# ---- the worked forms: contraction backward, FEM assembly, histogram, a per-sweep count

NO, NI, B, S = 3, 4, 64, 3


@kernel
def contract_bwd(grid: Grid["channel", "input":NI, "sample":B],
            feat: Table["slot":S, "input":NI, "sample":B],
            yb: Table["channel":NO, "sample":B]) -> Vector[S]:
    g = yb.at(channel=grid.channel, sample=grid.sample)
    f0 = feat.at(slot=0, input=grid.input, sample=grid.sample)
    f1 = feat.at(slot=1, input=grid.input, sample=grid.sample)
    f2 = feat.at(slot=2, input=grid.input, sample=grid.sample)
    return hawk.sum(m.vec(f0 * g, f1 * g, f2 * g), over="sample")


@kernel
def contract_bwd_static(grid: Grid["channel":NO, "input":NI, "sample":B],
                   feat: Table["slot":S, "input":NI, "sample":B],
                   yb: Table["channel":NO, "sample":B]) -> Vector[S]:
    g = yb.at(channel=grid.channel, sample=grid.sample)
    f0 = feat.at(slot=0, input=grid.input, sample=grid.sample)
    f1 = feat.at(slot=1, input=grid.input, sample=grid.sample)
    f2 = feat.at(slot=2, input=grid.input, sample=grid.sample)
    return hawk.sum(m.vec(f0 * g, f1 * g, f2 * g), over="sample")


NE, NN = 6, 9


@kernel
def assemble(sample: Grid["elem":NE, "qp":4], conn: Table[Index], shape: Table["qp":4, "vert":4],
             wdet: Table["elem":NE, "qp":4], f: Mutable["node":NN]):
    w = wdet.at(elem=sample.elem, qp=sample.qp)
    for a in range(4):
        hawk.scatter(f)[conn.at(sample.elem * 4 + a)] += w * shape.at(qp=sample.qp, vert=a)


@kernel
def histogram(sample: Grid["i"], x: Scalar, bins: Mutable["bin":256]):
    hawk.scatter(bins)[m.index(x * 256.0, 256)] += 1.0


MC = 500


@kernel(compact_by="mc")
def phobos(sample: Grid["sweep", "mc":MC], state: Vector[3], gm: Table["sweep":4],
           body: Param) -> dict:
    r = state - body
    d = m.norm(r)
    return {"accel": -gm.at(sweep=sample.sweep) * r / (d * d * d),
            "close": hawk.sum(m.where(d < 20.0, 1.0, 0.0), over="mc")}


@kernel
def kmean(sample: Grid["row":2, "col":4], x: Scalar) -> Scalar:
    return hawk.mean(x, over="col")


KP = 64


def _sum_over(contract):
    @kernel
    def ksum(grid: Grid["key", "sample":8192], x: Scalar) -> Scalar:
        return hawk.sum(x, over="sample", contract=contract)
    return ksum


AUTO, COMP = _sum_over("auto"), _sum_over("compensated")
AUTO_KERNEL = Kernel("ksum_a", AUTO.sinks, AUTO.arrays)
COMP_KERNEL = Kernel("ksum_c", COMP.sinks, COMP.arrays)

GROUPS = ((gather, vgather),
          (hist, store),
          (positive, positive_max, mstore, vcell, rows),
          (contract_bwd,), (assemble,), (histogram,), (phobos,), (kmean,),
          (AUTO_KERNEL,), (COMP_KERNEL,))


@pytest.fixture(scope="module", params=["float64", "float32"])
def built(request, tmp_path_factory, cache_dir):
    """``{kernel name: bundle}``: a bundle holds one access class."""
    root = tmp_path_factory.mktemp(f"across_{request.param}")
    out = {}
    for g, group in enumerate(GROUPS):
        bundle = hawk.build(list(group), root / str(g), precision=request.param,
                              targets=("cuda", "host"), cache_dir=cache_dir,
                              options={"host.profile": "native"})
        out.update({k.name: bundle for k in group})
    return out, request.param


def _launch(bundle, name, target, planes, **extent):
    bundle = bundle[name]
    if target == "host":
        return hawk.plan(hawk.load(bundle.directory, name)).bind(**extent, **planes)
    return hawk.plan(hawk.load(bundle.directory, name), hawk.DeviceKernel).bind(**extent, **planes)


def _run(bundle, name, target, ins, outs, **extent):
    xp = _xp(target)
    planes = {k: xp.asarray(v) for k, v in {**ins, **outs}.items()}
    bound = _launch(bundle, name, target, planes, **extent)
    bound.launch()
    bound.wait()                    # a launch over device memory is queued: the planes are read after the wait
    return ({k: np.array(planes[k].get() if hasattr(planes[k], "get") else planes[k])
             for k in outs}, bound, planes)


def _data(n, mode):
    rng = np.random.default_rng(n)
    return {"x": rng.uniform(-2, 2, n).astype(mode),
            "v": rng.uniform(-2, 2, (3, n)).astype(mode),
            "i": rng.integers(0, n, n).astype(np.int32),
            "sample": rng.integers(0, NB, n).astype(np.int32)}


def _empty(n, mode, **shapes):
    return {k: np.full(s, np.nan, dtype=mode) for k, s in shapes.items()}


def _ulp(got, exact, mode):
    """The error in ULP of the exactly rounded sum: a card number, not a gate
    (it grows with the sum's cancellation, not with the commit)."""
    exact = np.asarray(exact, dtype=np.float64)
    return float((np.abs(np.asarray(got, dtype=np.float64) - exact)
                  / np.spacing(exact.astype(mode)).astype(np.float64)).max())


def _scaled(got, exact, magnitude, mode):
    """The error over ``eps(dtype) * sum|t_i|``: the measure the contract bounds."""
    err = np.abs(np.asarray(got, dtype=np.float64) - np.asarray(exact, dtype=np.float64))
    return float((err / (np.finfo(mode).eps * np.asarray(magnitude))).max())


TARGETS = ["host", pytest.param("cuda", marks=pytest.mark.gpu)]


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("target", TARGETS)
def test_at_equals_take(built, target, n):
    bundle, mode = built
    d = _data(n, mode)
    x, i, v = d["x"], d["i"], d["v"]
    got, *_ = _run(bundle, "gather", target, {"x": x, "i": i}, _empty(n, mode, d=n))
    assert np.array_equal(got["d"], np.take(x, i))
    got, *_ = _run(bundle, "vgather", target, {"v": v, "i": i}, _empty(n, mode, d=n))
    vt = v.astype(np.float64)
    np.testing.assert_allclose(got["d"], vt[0][i] + vt[2][i], rtol=TOL[mode] * 10)


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("target", TARGETS)
def test_where_reduce_equals_numpy(built, target, n):
    bundle, mode = built
    x = _data(n, mode)["x"]
    got, *_ = _run(bundle, "positive", target, {"x": x}, _empty(n, mode, s=1, c=1))
    top, *_ = _run(bundle, "positive_max", target, {"x": x}, _empty(n, mode, top=1))
    xs = x.astype(np.float64)
    tol = TOL[mode] * 10 * max(1.0, np.abs(xs).sum())
    assert abs(float(got["s"][0]) - xs[xs > 0].sum()) <= tol
    assert float(got["c"][0]) == (xs > 0).sum()
    want = xs[xs > 0].max() if (xs > 0).any() else -np.inf
    assert top["top"].astype(np.float64).max() == want


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("target", TARGETS)
def test_scatter_add_equals_add_at(built, target, n):
    bundle, mode = built
    d = _data(n, mode)
    outs = {k: np.zeros(NB, mode) for k in ("bins", "acc0", "acc1", "acc2")}
    got, bound, planes = _run(bundle, "hist", target, {"sample": d["sample"], "u": d["v"]}, outs)
    want = np.zeros(NB)
    np.add.at(want, d["sample"], 1.0)
    np.testing.assert_array_equal(got["bins"], want)
    for k in range(3):
        wa = np.zeros(NB)
        np.add.at(wa, d["sample"], d["v"][k].astype(np.float64))
        bound = [sum_bound(d["v"][k][d["sample"] == b], mode) for b in range(NB)]
        assert_within(got[f"acc{k}"], wa, bound)


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("target", TARGETS)
def test_scatter_store_and_where(built, target, n):
    bundle, mode = built
    x = _data(n, mode)["x"]
    perm = np.random.default_rng(5).permutation(n).astype(np.int32)
    got, bound, planes = _run(bundle, "store", target, {"sample": perm, "x": x}, _empty(n, mode, buf=n))
    want = np.empty(n, mode)
    want[perm] = x
    assert np.array_equal(got["buf"], want)
    got, *_ = _run(bundle, "mstore", target, {"x": x}, _empty(n, mode, y=n))
    assert np.array_equal(got["y"], np.where(x > 0, np.asarray(2.0, mode) * x, x))


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("target", TARGETS)
def test_vector_and_matrix_cells_equal_columnwise_numpy(built, target, n):
    bundle, mode = built
    rng = np.random.default_rng(n + 1)
    v = rng.uniform(-2, 2, (3, n)).astype(mode)
    mm = rng.uniform(-2, 2, (2, 3, n)).astype(mode)
    # the library folds the rows into the cell: one value per column, bound under the cell's own name
    got, *_ = _run(bundle, "vcell", target, {"v": v, "mm": mm.reshape(6, n)}, _empty(n, mode, t=3, u=3))
    sidecar = sidecar_of(bundle["vcell"], "vcell")
    assert sidecar["cells"] == {"t": {"op": "sum", "columns": 3},
                                "u": {"op": "sum", "columns": 3}}
    for c, want in (("t", v.astype(np.float64).sum(axis=1)),
                    ("u", mm.astype(np.float64).sum(axis=(0, 2)))):
        cell = got[c].astype(np.float64)
        columns = (v, mm.transpose(1, 0, 2).reshape(3, -1))[c == "u"]
        bound = [sum_bound(column, mode) for column in columns]
        assert_within(cell, want, bound)


@pytest.mark.parametrize("target", TARGETS)
def test_contraction_backward_sums_over_the_sample_axis(built, target):
    """(a): one value per (channel, input), payload first: ``(S, n_out, n_in)``."""
    bundle, mode = built
    rng = np.random.default_rng(3)
    feat, yb = rng.random((S, NI, B)).astype(mode), rng.random((NO, B)).astype(mode)
    sidecar = sidecar_of(bundle["contract_bwd"], "contract_bwd")
    shape = LB.output_shape(sidecar, "out", 1, NO * NI * B)
    assert shape == (S, NO, NI)
    got, *_ = _run(bundle, "contract_bwd", target, {"feat": feat.ravel(), "yb": yb.ravel()},
                   {"out": np.zeros(shape, mode)}, channel=NO)
    want = np.einsum("kib,ob->koi", feat.astype(np.float64), yb.astype(np.float64))
    np.testing.assert_allclose(got["out"], want, rtol=TOL[mode] * 100)




NT_D, B_D, NC_D, W_D = 4, 64, 3, 2


@kernel
def deployed_sum(grid: Grid["channel", "term":NT_D, "sample":B_D],
                 feat: Table["slot":W_D, "term":NT_D, "sample":B_D],
                 resid: Table["channel":NC_D, "sample":B_D]) -> Vector[W_D]:
    g = resid.at(channel=grid.channel, sample=grid.sample)
    f = m.vec(feat.at(slot=0, term=grid.term, sample=grid.sample), feat.at(slot=1, term=grid.term, sample=grid.sample))
    return hawk.sum(f * g, over="sample")


@kernel
def deployed_sum_swapped(grid: Grid["channel", "term":NT_D, "sample":B_D],
                         feat: Table["slot":W_D, "term":NT_D, "sample":B_D],
                         resid: Table["channel":NC_D, "sample":B_D]) -> Vector[W_D]:
    g = resid.at(channel=grid.channel, sample=grid.sample)
    f = m.vec(feat.at(slot=0, term=grid.term, sample=grid.sample), feat.at(slot=1, term=grid.term, sample=grid.sample))
    return hawk.sum(g * f, over="sample")


@kernel
def deployed_sum_over_term(grid: Grid["channel", "term":NT_D, "sample":B_D],
                           feat: Table["slot":W_D, "term":NT_D, "sample":B_D],
                           resid: Table["channel":NC_D, "sample":B_D]) -> Vector[W_D]:
    g = resid.at(channel=grid.channel, sample=grid.sample)
    f = m.vec(feat.at(slot=0, term=grid.term, sample=grid.sample), feat.at(slot=1, term=grid.term, sample=grid.sample))
    return hawk.sum(f * g, over="term")


@kernel
def deployed_sum_matrix(grid: Grid["channel", "term":NT_D, "sample":B_D],
                        feat: Table["slot":W_D, "term":NT_D, "sample":B_D],
                        resid: Table["channel":NC_D, "sample":B_D]) -> Matrix[W_D, W_D]:
    g = resid.at(channel=grid.channel, sample=grid.sample)
    f = m.vec(feat.at(slot=0, term=grid.term, sample=grid.sample), feat.at(slot=1, term=grid.term, sample=grid.sample))
    return hawk.sum(m.outer(f, f) * g, over="sample")


@kernel
def deployed_sum_broadcast(grid: Grid["channel", "term":NT_D, "sample":B_D], w: Vector[W_D],
                           resid: Table["channel":NC_D, "sample":B_D]) -> Vector[W_D]:
    return hawk.sum(w * resid.at(channel=grid.channel, sample=grid.sample), over="sample")


@kernel
def deployed_sum_ordered(grid: Grid["channel", "term":NT_D, "sample":B_D],
                         feat: Table["slot":W_D, "term":NT_D, "sample":B_D],
                         resid: Table["channel":NC_D, "sample":B_D]) -> Vector[W_D]:
    g = resid.at(channel=grid.channel, sample=grid.sample)
    f = m.vec(feat.at(slot=0, term=grid.term, sample=grid.sample), feat.at(slot=1, term=grid.term, sample=grid.sample))
    return hawk.sum(f * g, over="sample", contract="ordered")


@kernel
def deployed_sum_ordered_over_term(grid: Grid["channel", "term":NT_D, "sample":B_D],
                                   feat: Table["slot":W_D, "term":NT_D, "sample":B_D],
                                   resid: Table["channel":NC_D, "sample":B_D]) -> Vector[W_D]:
    g = resid.at(channel=grid.channel, sample=grid.sample)
    f = m.vec(feat.at(slot=0, term=grid.term, sample=grid.sample), feat.at(slot=1, term=grid.term, sample=grid.sample))
    return hawk.sum(f * g, over="term", contract="ordered")


def _deployed(kern, cache_dir):
    return hawk.deploy(kern, targets=("host",), cache_dir=cache_dir)


def _feat_resid():
    rng = np.random.default_rng(3)
    return rng.random((W_D, NT_D, B_D)), rng.random((NC_D, B_D))


def test_a_deployed_vector_sum_over_samples_is_payload_first_and_reduced(cache_dir):
    """The made output plane of ``hawk.sum(vector, over=...)`` is ``(W_D, channel, term)``, the reduced result, not the sample grid."""
    feat, resid = _feat_resid()
    got = np.asarray(_deployed(deployed_sum, cache_dir)(feat=feat, resid=resid, channel=NC_D))
    assert got.shape == (W_D, NC_D, NT_D)
    np.testing.assert_allclose(got, np.einsum("ktb,cb->kct", feat, resid), rtol=1e-13)


def test_operand_order_of_the_product_does_not_change_the_deployed_sum(cache_dir):
    feat, resid = _feat_resid()
    got = np.asarray(_deployed(deployed_sum_swapped, cache_dir)(feat=feat, resid=resid, channel=NC_D))
    assert got.shape == (W_D, NC_D, NT_D)
    np.testing.assert_allclose(got, np.einsum("ktb,cb->kct", feat, resid), rtol=1e-13)


def test_a_deployed_vector_sum_over_one_axis_keeps_the_others(cache_dir):
    feat, resid = _feat_resid()
    got = np.asarray(_deployed(deployed_sum_over_term, cache_dir)(feat=feat, resid=resid, channel=NC_D))
    assert got.shape == (W_D, NC_D, B_D)
    np.testing.assert_allclose(got, np.einsum("ktb,cb->kcb", feat, resid), rtol=1e-13)


def test_an_ordered_deployed_vector_sum_is_reduced_and_replays_bitwise(cache_dir):
    """The ordered contract fixes the order of the adds, so two runs agree bit for bit; the value is the einsum to rounding."""
    feat, resid = _feat_resid()
    plan = _deployed(deployed_sum_ordered, cache_dir)
    first = np.asarray(plan(feat=feat, resid=resid, channel=NC_D)).copy()
    again = np.asarray(plan(feat=feat, resid=resid, channel=NC_D))
    assert first.shape == (W_D, NC_D, NT_D)
    np.testing.assert_array_equal(first, again)
    np.testing.assert_allclose(first, np.einsum("ktb,cb->kct", feat, resid), rtol=1e-13)


def test_an_ordered_deployed_vector_sum_over_one_axis_keeps_the_others(cache_dir):
    feat, resid = _feat_resid()
    got = np.asarray(_deployed(deployed_sum_ordered_over_term, cache_dir)(feat=feat, resid=resid, channel=NC_D))
    assert got.shape == (W_D, NC_D, B_D)
    np.testing.assert_allclose(got, np.einsum("ktb,cb->kcb", feat, resid), rtol=1e-13)


def test_a_deployed_matrix_sum_over_samples_is_payload_first(cache_dir):
    feat, resid = _feat_resid()
    got = np.asarray(_deployed(deployed_sum_matrix, cache_dir)(feat=feat, resid=resid, channel=NC_D))
    assert got.shape == (W_D, W_D, NC_D, NT_D)
    np.testing.assert_allclose(got, np.einsum("ktb,ltb,cb->klct", feat, feat, resid), rtol=1e-13)


def test_the_deployed_sum_of_a_broadcast_vector_input_is_reduced(cache_dir):
    """The broadcast twin of the kernel states the same output plane."""
    _, resid = _feat_resid()
    w = np.random.default_rng(5).random((W_D, 1, NT_D, 1))
    got = np.asarray(_deployed(deployed_sum_broadcast, cache_dir)(w=w, resid=resid, channel=NC_D))
    assert got.shape == (W_D, NC_D, NT_D)
    np.testing.assert_allclose(got, w[:, 0, :, 0][:, None, :] * resid.sum(axis=1)[None, :, None], rtol=1e-13)


def test_the_derivatives_of_a_deployed_vector_sum_are_the_einsums(cache_dir):
    """Forward: ``dout = sum_b dfeat * resid``; reverse: ``bar_feat = sum_c bar_out * resid`` (the sum is linear in feat)."""
    feat, resid = _feat_resid()
    rng = np.random.default_rng(6)
    tangent, seed = rng.random(feat.shape), rng.random((W_D, NC_D, NT_D))
    forward = _deployed(Kernel("sum_jvp", jvp(deployed_sum, wrt=("feat",))), cache_dir)
    got = np.asarray(forward(dot_feat=tangent, resid=resid, channel=NC_D))
    assert got.shape == (W_D, NC_D, NT_D)
    np.testing.assert_allclose(got, np.einsum("ktb,cb->kct", tangent, resid), rtol=1e-13)
    reverse = _deployed(Kernel("sum_vjp", vjp(deployed_sum, wrt=("feat",))), cache_dir)
    got = np.asarray(reverse(bar_out=seed, resid=resid, channel=NC_D))
    assert got.shape == feat.shape
    np.testing.assert_allclose(got, np.einsum("kct,cb->ktb", seed, resid), rtol=1e-13)


@pytest.mark.parametrize("target", TARGETS)
def test_fem_assembly_scatters_into_the_nodes(built, target):
    """(b): four vertex scatters per (element, quadrature point), one per
    iteration of a ``for`` unrolled while the body is traced."""
    bundle, mode = built
    rng = np.random.default_rng(4)
    conn = rng.integers(0, NN, (NE, 4)).astype(np.int32)
    shape, wdet = rng.random((4, 4)).astype(mode), rng.random((NE, 4)).astype(mode)
    got, *_ = _run(bundle, "assemble", target,
                   {"conn": conn.ravel(), "shape": shape.ravel(), "wdet": wdet.ravel()},
                   {"f": np.zeros(NN, mode)})
    want = np.zeros(NN)
    for e in range(NE):
        for q in range(4):
            for a in range(4):
                want[conn[e, a]] += float(wdet[e, q]) * float(shape[q, a])
    np.testing.assert_allclose(got["f"], want, rtol=TOL[mode] * 100)


@pytest.mark.parametrize("target", TARGETS)
def test_a_histogram_and_a_passed_sink_keeps_its_contents(built, target):
    """(d): the sink you pass keeps its contents; the adds land on top."""
    bundle, mode = built
    x = np.random.default_rng(6).random(5000).astype(mode)
    start = np.arange(256, dtype=mode)
    got, *_ = _run(bundle, "histogram", target, {"x": x}, {"bins": start.copy()}, i=len(x))
    want = np.bincount(np.clip((x.astype(np.float64) * 256).astype(int), 0, 255),
                       minlength=256)
    np.testing.assert_array_equal(got["bins"], start + want)


@pytest.mark.parametrize("target", TARGETS)
def test_a_count_per_sweep_beside_a_per_sample_output(built, target):
    """(e): ``over="mc"`` with ``compact_by="mc"``: one count per sweep."""
    bundle, mode = built
    rng = np.random.default_rng(7)
    sweeps = 4
    state = rng.uniform(-30, 30, (3, sweeps * MC)).astype(mode)
    gm = rng.random(sweeps).astype(mode)
    got, *_ = _run(bundle, "phobos", target, {"state": state, "gm": gm, "body": 1.0},
                   {"accel": np.zeros((3, sweeps * MC), mode), "close": np.zeros(sweeps, mode)},
                   sweep=sweeps)
    d = np.linalg.norm(state.astype(np.float64) - 1.0, axis=0).reshape(sweeps, MC)
    np.testing.assert_array_equal(got["close"], (d < 20.0).sum(axis=1))
    assert phobos.compact_by == MC


@pytest.mark.parametrize("target", TARGETS)
def test_the_mean_over_an_axis_divides_by_its_extent(built, target):
    bundle, mode = built
    x = np.arange(8.0, dtype=mode)
    got, *_ = _run(bundle, "kmean", target, {"x": x}, {"out": np.zeros(2, mode)})
    np.testing.assert_array_equal(got["out"], x.reshape(2, 4).mean(axis=1))


@pytest.mark.parametrize("contract", ("auto", "compensated"))
@pytest.mark.parametrize("target", TARGETS)
def test_a_sum_over_8192_samples_is_within_the_contract(built, target, contract):
    """Against ``math.fsum`` per key, scaled by ``eps * sum|t_i|``: at most 8
    plain, 1 compensated (the library folds the companion into the plane). The error in ULP is printed as a card line."""
    bundle, mode = built
    name = "ksum_a" if contract == "auto" else "ksum_c"
    x = np.random.default_rng(8).uniform(-1, 1, (KP, 8192)).astype(mode)
    # the library makes the companion plane and folds it into ``out``
    got, *_ = _run(bundle, name, target, {"x": x.ravel()}, {"out": np.zeros(KP, mode)}, key=KP)
    total = got["out"].astype(np.float64)
    terms = x.astype(np.float64)
    exact = [math.fsum(r) for r in terms]
    scaled = _scaled(total, exact, np.abs(terms).sum(axis=1), mode)
    print(f"card {target} {mode} {contract}: scaled {scaled:.3g}, "
          f"ulp {_ulp(total, exact, mode):.3g}")
    assert scaled <= CONTRACT[contract]


# ---- the IR: one record for both doors ----------------------------------------


def test_a_full_sum_is_the_cell_it_always_was():
    """``hawk.sum(v)`` over every axis is the cell: the same IR, so the same
    text, as the reduction stored directly."""
    @kernel
    def k(x: Scalar, t: Mutable[Scalar]):
        t = hawk.sum(x * x)

    x = k.sinks[0].operands[0]
    assert [s.cls for s in k.sinks] == ["SampleSum"]
    assert _ir.digest(Kernel("k", _ir.cells_stored(_ir.reduce_samples("sum", x), "t")).walk) == _ir.digest(k.walk)




@pytest.mark.parametrize("over", ("sample", -1, 2, ("sample",)))
def test_over_by_label_position_and_tuple_agree(over):
    @kernel
    def by(grid: Grid["channel":4, "input":8, "sample":32], x: Scalar) -> Scalar:
        return hawk.sum(x, over=over)

    @kernel
    def ref(grid: Grid["channel":4, "input":8, "sample":32], x: Scalar) -> Scalar:
        return hawk.sum(x, over="sample")

    assert _ir.digest(by.walk) == _ir.digest(ref.walk)
    assert list(by.arrays["out"].axes) == [("channel", 4), ("input", 8)]


def test_over_two_axes_keeps_one_and_over_every_axis_is_the_cell():
    @kernel
    def two(grid: Grid["channel":4, "input":8, "sample":32], x: Scalar) -> Scalar:
        return hawk.sum(x, over=("input", "sample"))

    @kernel
    def every(grid: Grid["channel":4, "input":8, "sample":32], x: Scalar) -> Scalar:
        return hawk.sum(x, over=(0, 1, 2))

    assert list(two.arrays["out"].axes) == [("channel", 4)]
    assert [s.cls for s in every.sinks] == ["SampleSum"]


@pytest.mark.parametrize("contract", ("auto", "compensated", "ordered"))
def test_every_contract_is_carried_by_the_record_of_a_full_sum(contract):
    @kernel
    def k(x: Scalar, t: Mutable[Scalar]):
        t = hawk.sum(x, contract=contract)

    assert [(s.cls, s.field_text("contract")) for s in k.sinks] == [("SampleSum", contract)]


def test_compensated_marks_the_sink_and_binds_its_companion():
    marked = [(s.field_text("op"), s.field_text("summation")) for s in COMP.sinks if s.field_text("name") == "out"]
    assert marked == [("add", "compensated")]
    assert ("plane_out", "out_c") in COMP.arg_spec
    assert ("plane_out", "out_c") not in AUTO.arg_spec

    @kernel
    def k(x: Scalar, key: Index, acc: Mutable[Scalar]):
        hawk.scatter(acc, contract="compensated")[key] += x

    assert [(s.field_text("name"), s.field_text("op"), s.field_text("summation")) for s in k.sinks] == [
        ("acc", "add", "compensated"),
        ("acc_c", "add", "auto"),
    ]


# ---- refusals: one named test each, the text that migrates the author ------


def test_refuses_an_unknown_contract():
    with pytest.raises(HawkError, match=r"contract='fast' is not one of \('auto', "
                                        r"'compensated', 'ordered'\)"):
        @kernel
        def k(x: Scalar, t: Mutable[Scalar]):
            t = hawk.sum(x, contract="fast")


def test_ordered_over_some_axes_is_a_block_sum_and_an_ordered_scatter_is_a_keyed_add():
    @kernel
    def ok(sample: Grid["a", "b":4], x: Scalar) -> Scalar:
        return hawk.sum(x, over="b", contract="ordered")

    assert ok.sinks[0].cls == "BlockSumWrite"

    @kernel
    def k2(x: Scalar, key: Index, acc: Mutable[Scalar]):
        hawk.scatter(acc, contract="ordered")[key] += x

    assert [(s.field_text("name"), s.field_text("op"), s.field_text("order")) for s in k2.sinks] == [("acc", "add", "sample")]
    @kernel
    def k3(x: Vector[3], key: Index, acc: Mutable[Vector[3], "bin":4]):
        hawk.scatter(acc, contract="ordered")[key] += x

    assert {s.field_text("order") for s in k3.sinks} == {"sample"} and len(k3.sinks) == 1


def test_refuses_a_contract_on_a_store():
    with pytest.raises(HawkError, match="a store has no sum contract"):
        @kernel
        def k(x: Scalar, key: Index, acc: Mutable[Scalar]):
            hawk.scatter(acc, contract="compensated")[key] = x


@pytest.mark.parametrize("op", ("max", "min"))
def test_refuses_max_and_min_over_some_axes_naming_what_works(op):
    with pytest.raises(HawkError, match=rf"a {op} over some of the sample axes is in the next "
                                        rf"release; hawk.{op}\(x\) \(one value for the run\)"):
        @kernel
        def k(sample: Grid["a", "b":4], x: Scalar) -> Scalar:
            return getattr(hawk, op)(x, over="b")


def test_refuses_a_reduction_inside_a_branch_or_a_for():
    with pytest.raises(HawkError, match="reduces over the samples, a collective"):
        @kernel
        def k(x: Scalar, t: Mutable[Scalar]):
            t = x
            if x > 0.0:
                t = hawk.sum(x)
    with pytest.raises(HawkError, match="reduces over the samples, a collective"):
        @kernel
        def k2(x: Scalar, t: Mutable[Scalar]):
            s = 0.0 * x
            for j in range(3):
                s = s + hawk.sum(x)
            t = s


def test_refuses_an_axis_the_grid_does_not_declare():
    with pytest.raises(HawkError, match=r"over='mc' names no sample axis; this kernel's Grid "
                                        r"declares \['a', 'b'\]"):
        @kernel
        def k(sample: Grid["a", "b":4], x: Scalar) -> Scalar:
            return hawk.sum(x, over="mc")
    with pytest.raises(HawkError, match=r"declares no Grid\[\.\.\.\], so its one axis is over=0"):
        @kernel
        def k2(x: Scalar) -> Scalar:
            return hawk.sum(x, over="sample")


def test_refuses_a_sink_whose_axes_are_not_the_kept_ones():
    with pytest.raises(HawkError, match=r"keeps the sample axes \[\"a\":2\], so 'tb' is declared "
                                        r"Mutable\[\.\.\., \"a\":2\]"):
        @kernel
        def k(sample: Grid["a":2, "b":4], x: Scalar, tb: Mutable["b":4]):
            tb = hawk.sum(x, over="b")


def test_refuses_an_at_of_an_output_or_a_computed_value():
    with pytest.raises(HawkError, match="only an array that existed before the launch"):
        @kernel
        def k(x: Scalar, i: Index, y: Mutable[Scalar]):
            y = y.at(i) + x
    with pytest.raises(HawkError, match="only an array that existed before the launch"):
        @kernel
        def k2(x: Scalar, i: Index, d: Mutable[Scalar]):
            d = (x * x).at(i)


def test_refuses_a_plane_at_two_extents():
    with pytest.raises(HawkError, match="one array has one extent"):
        @kernel
        def k(x: Scalar, sample: Index, y: Mutable[Scalar]):
            y = x
            hawk.scatter(y)[sample] += 1.0
    with pytest.raises(HawkError, match="one array has one extent"):
        @kernel
        def k2(x: Scalar, sample: Index, y: Mutable[Scalar]):
            hawk.scatter(y)[sample] += 1.0
            y = x


def test_refuses_an_index_on_a_locked_rank0_output():
    with pytest.raises(HawkError,
                       match=r"'bins'\[key\] indexes a component; a store by key is "
                             r"hawk.scatter\(bins\)\[key\]"):
        @kernel
        def k(sample: Index, x: Scalar, bins: Mutable[Scalar]):
            bins[sample] = x


def test_refuses_a_scatter_inside_a_branch_and_a_bare_scatter():
    with pytest.raises(HawkError, match="may not sit inside a branch"):
        @kernel
        def k(x: Scalar, sample: Index, y: Mutable[Scalar]):
            if x > 0.0:
                hawk.scatter(y)[sample] += 1.0
    with pytest.raises(HawkError, match=r"hawk.scatter\(y\) is the target of a store"):
        hawk.scatter(None)


def test_refuses_a_scatter_under_an_if_inside_a_for():
    with pytest.raises(HawkError, match="may not sit inside a branch"):
        @kernel
        def k(x: Scalar, sample: Index, y: Mutable[Scalar]):
            for a in range(3):
                if x > 0.0:
                    hawk.scatter(y)[sample + a] += 1.0


def test_a_scatter_in_a_for_is_one_commit_per_iteration():
    @kernel
    def looped(x: Scalar, sample: Index, y: Mutable[Scalar]):
        for a in range(3):
            hawk.scatter(y, contract="plain")[sample + a] += x * a

    @kernel
    def written(x: Scalar, sample: Index, y: Mutable[Scalar]):
        hawk.scatter(y, contract="plain")[sample + 0] += x * 0
        hawk.scatter(y, contract="plain")[sample + 1] += x * 1
        hawk.scatter(y, contract="plain")[sample + 2] += x * 2

    assert len(looped.sinks) == 3
    assert _ir.digest(looped.walk) == _ir.digest(written.walk)


def test_refuses_a_mask_as_a_key_naming_where():
    with pytest.raises(HawkError, match=r"a mask is not a key.*y = m.where\(mask, v, y\)"):
        @kernel
        def k(x: Scalar, y: Mutable[Scalar]):
            hawk.scatter(y)[x > 0.0] += x


def test_refuses_a_vector_by_key_into_a_flat_sink():
    with pytest.raises(HawkError, match="into a sink declared with named axes"):
        @kernel
        def k(sample: Index, u: Vector[3], acc: Mutable[Vector[3]]):
            hawk.scatter(acc)[sample] += u


def test_a_vector_by_key_into_a_named_axis_sink_is_payload_first():
    @kernel
    def k(sample: Index, u: Vector[3], acc: Mutable[Vector[3], "bin":4]):
        hawk.scatter(acc)[sample] += u

    entries = [s for s in k.sinks if s.field_text("name") == "acc"]
    assert len(entries) == 1 and _ir.is_accumulate(entries[0]) and len(entries[0].operands) == 2


def test_masked_mean_names_the_count():
    with pytest.raises(HawkError, match=r"hawk.sum\(x, where=mask\) / hawk.sum\(mask\)"):
        @kernel
        def k(x: Scalar, t: Mutable[Scalar]):
            t = hawk.mean(x, where=x > 0.0)


def test_table_subscript_is_at():
    @kernel
    def k(t: Table[Scalar], i: Index, y: Mutable[Scalar]):
        y = t[i]

    @kernel
    def k2(t: Table[Scalar], i: Index, y: Mutable[Scalar]):
        y = t.at(i)

    assert _ir.digest(k.walk) == _ir.digest(k2.walk)


def test_traced_rows_and_columns_equal_numpy():
    rng = np.random.default_rng(2)
    mm = rng.standard_normal((2, 3))
    for i in (0, 1):
        got = evaluate(rows.sinks, {"mm": mm, "i": i})
        np.testing.assert_allclose(got["r"], mm[i])
        np.testing.assert_allclose(got["c"], mm[:, i])


def test_at_adjoint_is_a_scatter_add_of_the_seed():
    """d[s] = x[i[s]]^2 * x[s]: the adjoint of x[j] sums the seeds of every
    sample that read j, plus the own term -- against central differences."""
    n = 6
    rng = np.random.default_rng(4)
    x, i, seed = rng.uniform(1, 2, n), rng.integers(0, n, n), rng.uniform(1, 2, n)
    want = np.zeros(n)
    np.add.at(want, i, seed * 2 * x[i] * x)
    want += seed * x[i] ** 2
    ref = np.zeros(n)
    for j in range(n):
        up, dn = x.copy(), x.copy()
        up[j] += 1e-6
        dn[j] -= 1e-6
        f = lambda a: (seed * a[i] ** 2 * a).sum()
        ref[j] = (f(up) - f(dn)) / 2e-6
    np.testing.assert_allclose(want, ref, rtol=1e-6)
    d = vjp(grad_gather, wrt=("x",))
    names = [k.cls + ":" + k.field_text("name") for k in d]
    assert any(nm.startswith("Update") for nm in names), names


@pytest.mark.gpu
@pytest.mark.parametrize("name", ("gather", "mstore", "store"))
def test_order_free_device_forms_are_bitwise_across_launches(built, name):
    bundle, mode = built
    n = 1000
    d = _data(n, mode)
    perm = np.random.default_rng(5).permutation(n).astype(np.int32)
    ins = {"gather": {"x": d["x"], "i": d["i"]}, "mstore": {"x": d["x"]},
           "store": {"sample": perm, "x": d["x"]}}[name]
    out = {"gather": "d", "mstore": "y", "store": "buf"}[name]
    first, bound, planes = _run(bundle, name, "cuda", ins, _empty(n, mode, **{out: n}))
    for _ in range(3):
        planes[out].fill(np.nan)
        bound.launch()
        bound.wait()
        assert planes[out].get().tobytes() == first[out].tobytes()


def test_contraction_backward_key_runs_along_the_sample_axis():
    """Every component's key is invariant along ``sample`` (64 samples): one commit
    per warp."""
    for s in contract_bwd_static.sinks:
        assert _ir.is_accumulate(s)
        run = key_run(contract_bwd_static.sinks, s, (32, 1024))
        assert run is not None and (run.form, run.width) == ("proven", 32)


def test_scatter_by_the_kept_coordinates_is_the_sum_over_the_rest():
    """``scatter(tb)[sample.channel, sample.input] += t`` and ``hawk.sum(t, over="sample")``
    commit the same keyed accumulate: the same operation, key and order. They differ in the summation
    alone (the sum leaves it to the library, the scatter states the plain add), which the identity keeps
    because the two are built differently."""
    @kernel
    def summed(grid: Grid["channel":4, "input":8, "sample":32], x: Scalar,
               tb: Mutable["channel":4, "input":8]):
        tb = hawk.sum(x * x, over="sample")

    @kernel
    def scattered(grid: Grid["channel":4, "input":8, "sample":32], x: Scalar,
                  tb: Mutable["channel":4, "input":8]):
        hawk.scatter(tb, contract="plain", edge="unchecked")[grid.channel, grid.input] += x * x

    (sink,), (other,) = summed.sinks, scattered.sinks
    assert _ir.is_accumulate(sink) and sink.field_text("summation") == "auto"
    assert other.field_text("summation") == "plain"
    for field in ("op", "order", "conflict", "edge"):
        assert sink.field_text(field) == other.field_text(field), field
    assert _ir.digest(summed.walk) != _ir.digest(scattered.walk)
    assert key_run(summed.sinks, sink, (32, 1024)).form == "proven"
