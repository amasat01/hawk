# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Reductions: a value's own axes, and ``hawk.sum(x)`` cells.

Rows (the ``cuda`` arm is marked ``gpu``):

* **own axes** — ``.sum/.max/.min/.mean(axis)``, ``hawk.math.sum/mean`` and the
  views ``.components / .rows / .columns`` on one sample's value equal numpy;
* **cells** — ``hawk.sum/max/min/mean(x)`` stored to a
  ``Mutable`` gives one row per 32 samples: sums within the sum contract,
  max and min exactly, for ragged and aligned ``n``, float32 and float64;
* **bitwise** — repeated device launches give the same bits;
* **identity** — a hand-written ``hawk.sum(bar_y * x)`` is the
  parameter gradient ``vjp`` derives: the same sidecar entry, the same rows;
* **derivative** — the sum over samples differentiates (a broadcast of its
  adjoint); a max or a min differentiates through its winning sample;
* **refusals** — one test each, with the text that migrates the author.
"""

from __future__ import annotations

import numpy as np
import pytest
from _eval import evaluate
from conftest import _launch, _xp, sidecar_of

import hawk
from hawk import HawkError, Kernel, Matrix, Mutable, Param, Scalar, Vector, kernel
from hawk.diff import jvp, param_planes, vjp
from hawk._place import as_target

SIZES = (1, 31, 32, 33, 1000, 65536)
TOL = {"float32": 1e-6, "float64": 1e-14}


@kernel
def own(v: Vector[3], m: Matrix[2, 3], x: Scalar, o: Mutable[Vector[3]], p: Mutable[Vector[2]],
        q: Mutable[Vector[3]], r: Mutable[Scalar]):
    o = hawk.math.vec(v.sum(), v.max(), v.min())
    p = m.sum(axis="columns")
    q = m.max(axis="rows")
    r = (v.mean() + hawk.math.sum(m) + hawk.math.mean(m, axis=None) + v.components[1]
         + m.rows[1].components[2] + m.columns[2].components[0]
         + v.sum(axis="components") + max(x, 0.5) + min(x, v[0]))


def test_own_axes_equal_numpy():
    rng = np.random.default_rng(3)
    v, m, x = rng.standard_normal(3), rng.standard_normal((2, 3)), 0.3
    got = evaluate(own.sinks, {"v": v, "m": m, "x": x})
    np.testing.assert_allclose(got["o"], [v.sum(), v.max(), v.min()], rtol=1e-14)
    np.testing.assert_allclose(got["p"], m.sum(axis=1), rtol=1e-14)
    np.testing.assert_allclose(got["q"], m.max(axis=0), rtol=1e-14)
    want = (v.mean() + m.sum() + m.mean() + v[1] + m[1, 2] + m[0, 2] + v.sum()
            + max(x, 0.5) + min(x, v[0]))
    np.testing.assert_allclose(got["r"], want, rtol=1e-13)


@kernel
def own_extrema(v: Vector[3], hi: Mutable[Scalar], lo: Mutable[Scalar]):
    hi = v.max()
    lo = v.min()


@pytest.mark.parametrize("target", ["host", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_own_max_min_keep_a_missing_value_in_any_position(tmp_path, cache_dir, target):
    # one sample per column: a missing value first, in the middle, last, and none
    v = np.array(
        [[np.nan, 1.0, 2.0, 1.0], [1.0, np.nan, -2.0, 3.0], [-1.0, 2.0, np.nan, -4.0]]
    )
    targets = ("host",) if target == "host" else ("cuda", "host")
    bundle = hawk.build([own_extrema], tmp_path, targets=targets, cache_dir=cache_dir)
    xp = _xp(target)
    planes = {"v": xp.asarray(v), "hi": xp.full(4, 0.0), "lo": xp.full(4, 0.0)}
    _ran(_launch(bundle, "own_extrema", target, planes))
    got = _read(planes)
    np.testing.assert_array_equal(got["hi"], np.max(v, axis=0))
    np.testing.assert_array_equal(got["lo"], np.min(v, axis=0))


def test_builtin_max_min_keep_python_numbers():
    @kernel
    def k(x: Scalar, y: Mutable[Scalar]):
        y = x * max(2, 3) + min(1.0, 4.0)

    np.testing.assert_allclose(evaluate(k.sinks, {"x": 2.0})["y"], 7.0)


def _cell(op):
    if op == "mean":
        @kernel
        def cell(x: Scalar, t: Mutable[Scalar]):
            t = hawk.mean(x * x)
    elif op == "max":
        @kernel
        def cell(x: Scalar, t: Mutable[Scalar]):
            t = hawk.max(x * 1.5)
    elif op == "min":
        @kernel
        def cell(x: Scalar, t: Mutable[Scalar]):
            t = hawk.min(x * 1.5)
    else:
        @kernel
        def cell(x: Scalar, t: Mutable[Scalar]):
            t = hawk.sum(x * x)
    return cell


OPS = ("sum", "mean", "max", "min")


@kernel
def kx(x: Scalar, k: Param, y: Mutable[Scalar]):
    y = k * x


@kernel
def user_grad(x: Scalar, bar_y: Scalar, bar_k: Mutable[Scalar]):
    bar_k = hawk.sum(bar_y * x)


KX = param_planes(kx)


@pytest.fixture(scope="module", params=["float64", "float32"])
def built(request, tmp_path_factory, cache_dir):
    root = tmp_path_factory.mktemp(f"reduce_{request.param}")
    kernels = [Kernel(f"cell_{op}", _cell(op).sinks) for op in OPS]
    kernels += [KX, Kernel("kx_vjp", vjp(KX, wrt=("k",))), user_grad]
    bundle = hawk.build(kernels, root, precision=request.param, targets=("cuda", "host"),
                          cache_dir=cache_dir, options={"host.profile": "native"})
    return bundle, request.param


def _x(n, mode):
    return np.random.default_rng(n).uniform(-2.0, 2.0, n).astype(mode)


def _ran(bound):
    """``bound`` after one launch that has run: a launch over device memory is queued, so the cell is read only after the wait."""
    bound.launch()
    bound.wait()
    return bound


def _read(planes):
    return {k: np.array(a.get() if hasattr(a, "get") else a) for k, a in planes.items()}


def _run_cell(bundle, op, target, n, mode):
    xp = _xp(target)
    # the library folds the rows of 32 samples into the one cell and owns the compensation plane
    planes = {"t": xp.full(1, np.nan, dtype=mode), "x": xp.asarray(_x(n, mode))}
    bound = _launch(bundle, f"cell_{op}", target, planes)
    _ran(bound)
    return _read(planes), (bound, planes)


def _terms(op, n, mode):
    x = _x(n, mode).astype(np.float64)
    return {"sum": x * x, "mean": x * x / n, "max": x * 1.5, "min": x * 1.5}[op]


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("target", ["host", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_cells_equal_the_float64_reference(built, target, op, n):
    bundle, mode = built
    got, _ = _run_cell(bundle, op, target, n, mode)
    t = _terms(op, n, mode)
    if op in ("sum", "mean"):
        total, scale = t.sum(keepdims=True), np.abs(t).sum(keepdims=True)
        assert np.all(np.isfinite(got["t"]))
        assert np.all(np.abs(got["t"].astype(np.float64) - total) <= TOL[mode] * scale + 1e-300)
    else:
        # the term is computed in the plane's precision
        terms = (_x(n, mode) * 1.5).astype(np.float64)
        ref = terms.max(keepdims=True) if op == "max" else terms.min(keepdims=True)
        assert np.array_equal(got["t"].astype(np.float64), ref)


def test_sidecar_lists_the_cells(built):
    bundle, _ = built
    assert sidecar_of(bundle, "cell_sum")["cells"] == {"t": {"op": "sum", "columns": 1}}
    assert sidecar_of(bundle, "cell_max")["cells"] == {"t": {"op": "max", "columns": 1}}
    assert all("sample_sums" not in sidecar_of(bundle, f"cell_{op}") for op in OPS)


@pytest.mark.gpu
@pytest.mark.parametrize("op", OPS)
def test_device_cells_are_bitwise_across_launches(built, op):
    bundle, mode = built
    first, (bound, planes) = _run_cell(bundle, op, "cuda", 65536 + 17, mode)
    first.pop("x")
    for _ in range(5):
        for k in first:
            planes[k].fill(np.nan)  # the rows only; ``first`` holds the outputs
        _ran(bound)
        again = _read(planes)
        for k in first:
            assert again[k].tobytes() == first[k].tobytes(), k


@pytest.mark.parametrize("target", ["host", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_a_written_sum_is_the_derived_parameter_gradient(built, target):
    bundle, mode = built
    n = 1000
    xp = _xp(target)
    rng = np.random.default_rng(1)
    x, gy = (xp.asarray(rng.standard_normal(n).astype(mode)) for _ in range(2))

    def planes(name):
        p = {"x": x, "bar_y": gy, "bar_k": xp.full(1, np.nan, dtype=mode)}
        _ran(_launch(bundle, name, target, p))
        return _read(p)

    a, b = planes("kx_vjp"), planes("user_grad")
    assert a["bar_k"].tobytes() == b["bar_k"].tobytes()


def test_a_sum_over_samples_has_a_broadcast_adjoint():
    d = vjp(_cell("sum"), wrt=("x",))
    sinks = Kernel("d", d).sinks
    assert [s.field_text("name") for s in sinks] == ["bar_x"]
    got = evaluate(sinks, {"x": 1.5, "bar_t": 2.0})
    np.testing.assert_allclose(got["bar_x"], 2.0 * 2 * 1.5)


@pytest.mark.parametrize("op", ("max", "min"))
def test_max_and_min_over_samples_differentiate_through_their_winner(op):
    """Both directions exist (their values are pinned in test_reduce_index.py): the adjoint plane and the tangent cell."""
    assert [s.field_text("name") for s in Kernel("d", vjp(_cell(op), wrt=("x",))).sinks] == ["bar_x"]
    assert [s.field_text("name") for s in Kernel("d", jvp(_cell(op), wrt=("x",))).sinks] == ["dot_t"]


def test_axis_samples_on_a_value_names_hawk_sum():
    with pytest.raises(HawkError, match=r"axis='samples'\) is gone.*hawk\.sum\(x\)"):
        @kernel
        def k(v: Vector[3], y: Mutable[Scalar]):
            y = v.sum(axis="samples")


def test_a_scalar_has_no_axis_to_fold():
    with pytest.raises(HawkError, match=r"over the samples is hawk\.sum\(x\)"):
        @kernel
        def k(x: Scalar, y: Mutable[Scalar]):
            y = x.sum()


def test_max_of_an_iterable_refuses():
    with pytest.raises(HawkError, match="not a hawk form"):
        @kernel
        def k(v: Vector[3], y: Mutable[Scalar]):
            y = max(v)


def test_a_reduced_value_read_later_is_a_launch_boundary(tmp_path, cache_dir):
    @kernel
    def k(x: Scalar, t: Mutable[Scalar], u: Mutable[Scalar]):
        t = hawk.sum(x)
        u = t + 1.0
    bundle = hawk.build([k], tmp_path, targets=("host",), cache_dir=cache_dir, options={"host.profile": "native"})
    first, second = as_target(sidecar_of(bundle, "k"), "host")["stages"]
    assert first["cells_out"] == ["t"] and second["cells_in"] == ["t"]


def test_arithmetic_on_a_sum_over_some_axes_is_stored_per_key_into_a_plane_with_those_axes():
    """The per-key store: a sum over some axes written to a plane with the axes it keeps is one store per key, not per sample."""

    @kernel
    def k2(sample: hawk.Grid["a", "b":4], x: Scalar, t: Mutable[Scalar, "a":2]):
        t = hawk.sum(x, over="b") * 2.0

    assert ("plane_out", "t") in k2.arg_spec


