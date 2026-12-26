# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The linear-algebra kinds lowered through ``aether::linalg`` and run on the host.

Every kind is read back against NumPy (and LAPACK's ``info`` for the failing
samples), at sizes 1, 5, 22 and 32 in both scalar modes. A sample that fails to
factor must come back as zeros with ``info`` set; the neighbouring samples must
not feel it. The tolerances are ``K n eps cond`` for solves and determinants,
``K n eps ||A||`` for factors and eigenvalues, with ``K = 100``.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pytest
from _linalg_kernels import K as RHS_COLUMNS
from _linalg_kernels import (
    chol_from_kernel,
    chol_kernel,
    eigh_kernel,
    eigh_values_kernel,
    lu_kernel,
)
from conftest import sidecar_of
from scipy.linalg import lapack

import hawk
from hawk.artifact import emit_source
from hawk import _ir
from hawk.trace.value import dispatch_node
from hawk.trace.kernel import Kernel

SIZES = (1, 5, 22, 32)
MODES = ("float64", "float32")
SAMPLES = 8
#: The context of the shared kernel builders.
CTX = _ir.new_context()
#: The sample every kernel is given a failing input in.
BAD = 3
FACTOR = 100.0

_DTYPE = {"float64": np.float64, "float32": np.float32}
_EPS = {"float64": np.finfo(np.float64).eps, "float32": np.finfo(np.float32).eps}


@pytest.fixture(scope="module")
def build(tmp_path_factory, cache_dir):
    root = tmp_path_factory.mktemp("la_artifacts")

    def make(kernel, mode):
        bundle = hawk.build(
            [kernel],
            pathlib.Path(root) / f"{kernel.name}_{mode}",
            targets=("host",),
            cache_dir=cache_dir,
            options={"host.profile": "native"},
            precision=mode,
        )
        return hawk.load(bundle.directory, kernel.name, sidecar_of(bundle, kernel.name))

    return make


def _rng(n, mode):
    return np.random.default_rng(1000 * n + (mode == "float32"))


def _plane(a):
    """``(SAMPLES, width)`` as the plane the kernel binds: ``(width, SAMPLES)``, flat for width 1."""
    plane = np.ascontiguousarray(a.T)
    return plane[0] if plane.shape[0] == 1 else plane


def _planes(mats, vecs, rhs, mode):
    """Per-sample arrays ``(SAMPLES, ...)`` as the sample-minor planes the kernels read."""
    dt = _DTYPE[mode]
    flat = lambda a: _plane(a.reshape(SAMPLES, -1).astype(dt))  # noqa: E731
    return {"A": flat(mats), "b": flat(vecs), "B": flat(rhs)}, mats.shape[-1]


def _run(kernel, planes, outs, mode):
    dt = _DTYPE[mode]
    sink = {
        name: np.zeros(
            SAMPLES if width == 1 else (width, SAMPLES),
            dtype=np.int32 if name == "info" else dt,
        )
        for name, width in outs.items()
    }
    declared = {name for _, name in kernel.arg_spec}
    hawk.run(kernel, **{k: v for k, v in planes.items() if k in declared}, **sink)
    return {name: plane.reshape(outs[name], SAMPLES).T for name, plane in sink.items()}


def _inputs(n, mode, matrices):
    rng = _rng(n, mode)
    mats = np.stack([matrices(rng, n, sample) for sample in range(SAMPLES)])
    dt = _DTYPE[mode]
    return (
        mats.astype(dt).astype(np.float64),
        rng.standard_normal((SAMPLES, n)).astype(dt).astype(np.float64),
        rng.standard_normal((SAMPLES, n, RHS_COLUMNS)).astype(dt).astype(np.float64),
    )


def _tol(mode, n, scale):
    return FACTOR * n * _EPS[mode] * scale


def _general(rng, n, sample):
    a = rng.standard_normal((n, n))
    if sample == BAD:
        a[min(1, n - 1)] = 0.0  # an exactly zero row: singular
    return a


def _spd(rng, n, sample):
    g = rng.standard_normal((n, n))
    a = g @ g.T + n * np.eye(n)
    if sample == BAD:
        a[n // 2, n // 2] = -1.0
    if sample == BAD + 1 and n > 1:
        a[np.tril_indices(n, -1)] += 0.3 * rng.standard_normal(
            n * (n - 1) // 2
        )  # not symmetric
    return a


def _built_factor(rng, n, sample):
    """A lower triangular factor with garbage above the diagonal; samples ``BAD`` to ``BAD + 3``
    carry a negative, a zero, an infinite and a NaN diagonal entry."""
    a = (
        np.tril(rng.standard_normal((n, n)), -1)
        + np.diag(1.0 + rng.random(n))
        + 0.5 * np.triu(rng.standard_normal((n, n)), 1)
    )
    if sample == BAD:
        a[n // 2, n // 2] = -1.0
    elif sample == BAD + 1:
        a[0, 0] = 0.0
    elif sample == BAD + 2:
        a[n - 1, n - 1] = np.inf
    elif sample == BAD + 3:
        a[n - 1, n - 1] = np.nan
    return a


def _symmetric(rng, n, sample):
    g = rng.standard_normal((n, n))
    return g if sample == BAD else (g + g.T) / 2  # sample BAD is not symmetric


# --- LU ---------------------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("n", SIZES)
def test_lu_solve_det_and_info_match_numpy_and_lapack(build, n, mode):
    mats, vecs, rhs = _inputs(n, mode, _general)
    planes, _ = _planes(mats, vecs, rhs, mode)
    out = _run(
        build(lu_kernel(CTX, n), mode),
        planes,
        {"x": n, "X": n * RHS_COLUMNS, "det": 1, "info": 1},
        mode,
    )
    for sample in range(SAMPLES):
        a = mats[sample]
        if sample == BAD:
            _, _, info = lapack.dgetrf(a)
            assert out["info"][sample, 0] == info > 0
            for name in ("x", "X", "det"):
                assert np.all(out[name][sample] == 0) and not np.any(
                    np.signbit(out[name][sample])
                )
            continue
        assert out["info"][sample, 0] == 0
        cond = np.linalg.cond(a)
        x = np.linalg.solve(a, vecs[sample])
        X = np.linalg.solve(a, rhs[sample])
        np.testing.assert_allclose(
            out["x"][sample],
            x,
            rtol=0,
            atol=_tol(mode, n, cond * max(1.0, np.abs(x).max())),
        )
        np.testing.assert_allclose(
            out["X"][sample].reshape(n, RHS_COLUMNS),
            X,
            rtol=0,
            atol=_tol(mode, n, cond * max(1.0, np.abs(X).max())),
        )
        det = np.linalg.det(a)
        assert abs(out["det"][sample, 0] - det) <= _tol(mode, n, cond) * abs(det)


# --- Cholesky ---------------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("n", SIZES)
def test_cholesky_factor_solve_and_info_match_numpy_and_lapack(build, n, mode):
    mats, vecs, rhs = _inputs(n, mode, _spd)
    planes, _ = _planes(mats, vecs, rhs, mode)
    out = _run(
        build(chol_kernel(CTX, n), mode),
        planes,
        {"x": n, "X": n * RHS_COLUMNS, "L": n * n, "info": 1},
        mode,
    )
    for sample in range(SAMPLES):
        a = mats[sample]
        if sample == BAD:
            _, info = lapack.dpotrf(a, lower=1, clean=1)
            assert out["info"][sample, 0] == info > 0
            for name in ("x", "X", "L"):
                assert np.all(out[name][sample] == 0) and not np.any(
                    np.signbit(out[name][sample])
                )
            continue
        assert out["info"][sample, 0] == 0
        s = (a + a.T) / 2
        cond = np.linalg.cond(s)
        np.testing.assert_allclose(
            out["L"][sample].reshape(n, n),
            np.linalg.cholesky(s),
            rtol=0,
            atol=_tol(mode, n, np.abs(s).max()),
        )
        x = np.linalg.solve(s, vecs[sample])
        X = np.linalg.solve(s, rhs[sample])
        np.testing.assert_allclose(
            out["x"][sample],
            x,
            rtol=0,
            atol=_tol(mode, n, cond * max(1.0, np.abs(x).max())),
        )
        np.testing.assert_allclose(
            out["X"][sample].reshape(n, RHS_COLUMNS),
            X,
            rtol=0,
            atol=_tol(mode, n, cond * max(1.0, np.abs(X).max())),
        )
        assert np.all(np.triu(out["L"][sample].reshape(n, n), 1) == 0)


# --- the Cholesky factor of a lower triangular matrix ----------------------------


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("n", SIZES)
def test_a_built_factor_solves_and_fails_on_its_diagonal(build, n, mode):
    mats, vecs, rhs = _inputs(n, mode, _built_factor)
    planes, _ = _planes(mats, vecs, rhs, mode)
    out = _run(
        build(chol_from_kernel(CTX, n), mode),
        planes,
        {"x": n, "X": n * RHS_COLUMNS, "L": n * n, "info": 1},
        mode,
    )
    first_bad = {BAD: n // 2 + 1, BAD + 1: 1, BAD + 2: n, BAD + 3: n}
    for sample in range(SAMPLES):
        a = mats[sample]
        if sample in first_bad:
            assert out["info"][sample, 0] == first_bad[sample]
            for name in ("x", "X", "L"):
                assert np.all(out[name][sample] == 0) and not np.any(
                    np.signbit(out[name][sample])
                )
            continue
        low = np.tril(a)
        s = low @ low.T
        cond = np.linalg.cond(s)
        assert out["info"][sample, 0] == 0
        np.testing.assert_array_equal(out["L"][sample].reshape(n, n), low)
        x, big = np.linalg.solve(s, vecs[sample]), np.linalg.solve(s, rhs[sample])
        np.testing.assert_allclose(
            out["x"][sample],
            x,
            rtol=0,
            atol=_tol(mode, n, cond * max(1.0, np.abs(x).max())),
        )
        np.testing.assert_allclose(
            out["X"][sample].reshape(n, RHS_COLUMNS),
            big,
            rtol=0,
            atol=_tol(mode, n, cond * max(1.0, np.abs(big).max())),
        )


# --- eigh -------------------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("n", SIZES)
def test_eigh_values_vectors_and_info_match_numpy(build, n, mode):
    mats, vecs, rhs = _inputs(n, mode, _symmetric)
    planes, _ = _planes(mats, vecs, rhs, mode)
    out = _run(
        build(eigh_kernel(CTX, n), mode), planes, {"w": n, "V": n * n, "info": 1}, mode
    )
    for sample in range(SAMPLES):
        s = (mats[sample] + mats[sample].T) / 2  # what eigh reads, whatever the input
        w, v = (
            out["w"][sample].astype(np.float64),
            out["V"][sample].reshape(n, n).astype(np.float64),
        )
        assert out["info"][sample, 0] & 1 == 0
        ref_w, ref_v = np.linalg.eigh(s)
        norm = np.abs(s).max() * n
        tol = _tol(mode, n, norm)
        np.testing.assert_allclose(w, ref_w, rtol=0, atol=tol)
        np.testing.assert_allclose(s @ v, v * w, rtol=0, atol=tol)
        np.testing.assert_allclose(
            v.T @ v, np.eye(n), rtol=0, atol=FACTOR * n * _EPS[mode]
        )
        assert np.all(np.diff(w) >= 0)
        big = np.argmax(np.abs(v), axis=0)
        assert np.all(v[big, np.arange(n)] > 0), (
            "the largest component of each vector is positive"
        )
        if n > 1:
            gap = np.diff(ref_w).min()
            if gap > 1e-2 * norm:
                np.testing.assert_allclose(
                    np.abs(v), np.abs(ref_v), rtol=0, atol=tol / gap * norm
                )
        else:
            assert v[0, 0] == 1.0


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("n", (5, 32))
def test_eigh_without_eigenvectors_is_bit_identical_and_never_builds_them(
    build, n, mode
):
    mats, vecs, rhs = _inputs(n, mode, _symmetric)
    planes, _ = _planes(mats, vecs, rhs, mode)
    full = _run(
        build(eigh_kernel(CTX, n), mode), planes, {"w": n, "V": n * n, "info": 1}, mode
    )
    only = _run(
        build(eigh_values_kernel(CTX, n), mode), planes, {"w": n, "info": 1}, mode
    )
    assert np.array_equal(only["w"], full["w"]) and np.array_equal(
        only["info"], full["info"]
    )
    text = (
        emit_source(eigh_values_kernel(CTX, n), targets=("host",)).sources["host"].text
    )
    assert (
        f"aether::linalg::EighValues<Real, {n}>" in text
        and "aether::linalg::Eigh<" not in text
    )
    assert (
        "aether::linalg::Eigh<"
        in emit_source(eigh_kernel(CTX, n), targets=("host",)).sources["host"].text
    )


# --- inside a dispatch -------------------------------------------------------------


@pytest.mark.parametrize("strategy", ["switch", "predicated"])
def test_factorisations_inside_the_arms_of_a_dispatch_run_per_case(build, strategy):
    n = 4
    f64 = "f64"
    context = _ir.new_context()
    vector = _ir.TensorType((n,), f64)
    a = _ir.leaf(context, "vocab_read", "plane_in", "A", _ir.TensorType((n, n), f64))
    b = _ir.leaf(context, "vocab_read", "plane_in", "b", vector)
    k = _ir.leaf(context, "vocab_read", "plane_in", "k", _ir.TensorType((), "i32"))
    lu, chol = _ir.make("lu", (a,)), _ir.make("chol", (a,))
    arms = (
        _ir.make("lu_solve", (lu, b)),
        _ir.make("cho_solve", (chol, b)),
        _ir.make("mul", (b, _ir.make("lu_det", (lu,)))),
    )
    chosen = dispatch_node(k, arms, strategy, vector)
    kernel = Kernel(
        f"la_dispatch_{strategy}",
        (_ir.make_node("Assign", vector, (chosen,), name="x"),),
    )
    rng = np.random.default_rng(7)
    g = rng.standard_normal((SAMPLES, n, n))
    mats = np.einsum("lij,lkj->lik", g, g) + n * np.eye(n)
    vecs = rng.standard_normal((SAMPLES, n))
    kinds = np.arange(SAMPLES, dtype=np.int32) % 3
    x = np.zeros((n, SAMPLES))
    hawk.run(
        build(kernel, "float64"),
        A=_plane(mats.reshape(SAMPLES, -1)),
        b=_plane(vecs),
        k=kinds,
        x=x,
    )
    want = np.stack(
        [
            np.linalg.solve(mats[i], vecs[i])
            if kinds[i] < 2
            else vecs[i] * np.linalg.det(mats[i])
            for i in range(SAMPLES)
        ]
    )
    np.testing.assert_allclose(x.T, want, rtol=1e-12, atol=0)


# --- the emitted text ---------------------------------------------------------


@pytest.mark.parametrize(
    "make,n",
    [(lu_kernel, 5), (chol_kernel, 22), (eigh_kernel, 32), (chol_from_kernel, 22)],
)
def test_the_device_source_compiles_to_ptx(make, n, tmp_path, cache_dir):
    kernel = make(CTX, n)
    bundle = hawk.build(
        [kernel], tmp_path / kernel.name, targets=("cuda",), cache_dir=cache_dir
    )
    assert (
        bundle.library.stat().st_size > 0
        and "aether::linalg::" in (bundle.place / f"{kernel.name}.cu").read_text()
    )
