# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Per-sample linear algebra written through the front end.

``hawk.math``'s linear-algebra names are traced inside ``@hawk.kernel`` bodies,
built for the host and read back against NumPy. The rows after the surface are
the places a kernel puts them: inside a ``for`` that leaves early, inside a
``Kind``'s vocabulary, beside a broadcast input of a ``Grid`` launch, and under
``vjp`` and ``jvp``.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pytest
from _eval import evaluate
from conftest import sidecar_of

import hawk
import hawk.math as m
from hawk import Grid, Index, Matrix, Mutable, Param, Scalar, Vector
from hawk.diff import jvp, vjp
from hawk.ext import Guard, Kind
from hawk.errors import HawkError
from hawk import _ir

SAMPLES = 8
BAD = 3
I32 = _ir.TensorType((), "int32")


@pytest.fixture(scope="module")
def host(tmp_path_factory, cache_dir):
    root = tmp_path_factory.mktemp("la_front")

    def build(kernel, primal=None):
        kw = dict(targets=("host",), cache_dir=cache_dir, options={"host.profile": "native"})
        extra = {}
        if primal is not None:
            home = hawk.build([primal], pathlib.Path(root) / primal.name, **kw)
            extra = {"derivative": {kernel.name: (primal.name, home.key)}}
        bundle = hawk.build([kernel], pathlib.Path(root) / kernel.name, **kw, **extra)
        return hawk.load(bundle.directory, kernel.name, sidecar_of(bundle, kernel.name))
    return build


def _plane(a, samples=SAMPLES):
    plane = np.ascontiguousarray(np.asarray(a).reshape(samples, -1).T)
    return plane[0] if plane.shape[0] == 1 else plane


def _run(compiled, inputs, outs, samples=SAMPLES):
    """``outs``: name -> width (``info`` planes are ``int32``)."""
    sink = {name: np.zeros(samples if width == 1 else (width, samples),
                           dtype=np.int32 if name.startswith("i_") else np.float64)
            for name, width in outs.items()}
    hawk.run(compiled, **{k: _plane(v, samples) for k, v in inputs.items()}, **sink)
    return {name: plane.reshape(outs[name], samples).T for name, plane in sink.items()}


def _spd(rng, n):
    g = rng.standard_normal((n, n))
    return g @ g.T + n * np.eye(n)


# --- the surface -----------------------------------------------------------------

@hawk.kernel
def surface(M: Matrix[3, 3], S: Matrix[3, 3], b: Vector[3], J: Matrix[4, 3],
            r: Vector[4], mu: Param,
            x: Mutable[Vector[3]], i_x: Mutable[hawk.Int32],
            Ainv: Mutable[Matrix[3, 3]], d: Mutable[Scalar],
            L: Mutable[Matrix[3, 3]], xc: Mutable[Vector[3]], i_c: Mutable[hawk.Int32],
            w: Mutable[Vector[3]], V: Mutable[Matrix[3, 3]], i_e: Mutable[hawk.Int32],
            xl: Mutable[Vector[3]], i_l: Mutable[hawk.Int32], step: Mutable[Vector[3]],
            shape: Mutable[Matrix[3, 3]]):
    x, i_x = m.solve(M, b)
    Ainv, _ = m.inv(M)
    d = m.det(M)
    chol, i_c = m.cholesky(S)
    L = chol
    xc = m.cho_solve(chol, b)
    w, V, i_e = m.eigh(S)
    xl, i_l = m.lstsq(J, r)
    step = m.lm_step(J, r, mu)
    shape = m.tril(M) + m.diag(m.diagonal(M)) + m.eye(3) * m.trace(M)


def test_the_surface_matches_numpy_and_zeroes_a_failed_sample(host):
    rng = np.random.default_rng(5)
    mats = rng.standard_normal((SAMPLES, 3, 3)) + 3.0 * np.eye(3)
    spd = np.stack([_spd(rng, 3) for _ in range(SAMPLES)])
    mats[BAD, 1] = 0.0                                   # singular
    spd[BAD, 1, 1] = -1.0                                # not positive definite
    jac = rng.standard_normal((SAMPLES, 4, 3))
    inputs = {"M": mats, "S": spd, "b": rng.standard_normal((SAMPLES, 3)), "J": jac,
              "r": rng.standard_normal((SAMPLES, 4)), "mu": 0.25}
    widths = {"x": 3, "i_x": 1, "Ainv": 9, "d": 1, "L": 9, "xc": 3, "i_c": 1, "w": 3, "V": 9,
              "i_e": 1, "xl": 3, "i_l": 1, "step": 3, "shape": 9}
    compiled = host(surface)
    sink = {name: np.zeros(SAMPLES if width == 1 else (width, SAMPLES),
                           dtype=np.int32 if name.startswith("i_") else np.float64)
            for name, width in widths.items()}
    planes = {k: (v if k == "mu" else _plane(v)) for k, v in inputs.items()}
    hawk.run(compiled, **planes, **sink)
    got = {name: plane.reshape(widths[name], SAMPLES).T for name, plane in sink.items()}
    for sample in range(SAMPLES):
        a, s, rhs = mats[sample], spd[sample], inputs["b"][sample]
        if sample == BAD:
            assert got["i_x"][sample, 0] > 0 and got["i_c"][sample, 0] > 0
            for name in ("x", "Ainv", "d", "L", "xc"):
                assert not np.any(got[name][sample]), name
        else:
            assert got["i_x"][sample, 0] == 0 and got["i_c"][sample, 0] == 0
            np.testing.assert_allclose(got["x"][sample], np.linalg.solve(a, rhs), rtol=1e-12)
            np.testing.assert_allclose(got["Ainv"][sample].reshape(3, 3), np.linalg.inv(a),
                                       rtol=1e-11, atol=1e-13)
            np.testing.assert_allclose(got["d"][sample, 0], np.linalg.det(a), rtol=1e-12)
            np.testing.assert_allclose(got["L"][sample].reshape(3, 3), np.linalg.cholesky(s),
                                       rtol=1e-12, atol=1e-13)
            np.testing.assert_allclose(got["xc"][sample], np.linalg.solve(s, rhs), rtol=1e-12)
        ws, vs = np.linalg.eigh((s + s.T) / 2)
        np.testing.assert_allclose(got["w"][sample], ws, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(np.abs(got["V"][sample].reshape(3, 3)), np.abs(vs), atol=1e-10)
        j, res = jac[sample], inputs["r"][sample]
        np.testing.assert_allclose(got["xl"][sample], np.linalg.lstsq(j, res, rcond=None)[0],
                                   rtol=1e-9, atol=1e-11)
        np.testing.assert_allclose(
            got["step"][sample], -np.linalg.solve(j.T @ j + 0.25 * np.eye(3), j.T @ res),
            rtol=1e-11, atol=1e-13)
        want = np.tril(a) + np.diag(np.diag(a)) + np.eye(3) * np.trace(a)
        np.testing.assert_allclose(got["shape"][sample].reshape(3, 3), want, rtol=1e-13)


@hawk.kernel
def from_factor(L: Matrix[3, 3], b: Vector[3], x: Mutable[Vector[3]], i_x: Mutable[hawk.Int32],
                F: Mutable[Matrix[3, 3]]):
    factor, i_x = m.chol_from(m.mat([[L[0, 0], 0.0, 0.0], [L[1, 0], L[1, 1], 0.0],
                                     [L[2, 0], L[2, 1], L[2, 2]]]))
    F = factor
    x = m.cho_solve(factor, b)


def test_a_factor_built_in_the_kernel_solves_and_reports_its_diagonal(host):
    rng = np.random.default_rng(8)
    low = np.stack([np.tril(rng.standard_normal((3, 3)), -1) + np.diag(1.0 + rng.random(3))
                    for _ in range(SAMPLES)])
    low[BAD, 1, 1] = 0.0
    rhs = rng.standard_normal((SAMPLES, 3))
    got = _run(host(from_factor), {"L": low, "b": rhs}, {"x": 3, "i_x": 1, "F": 9})
    for sample in range(SAMPLES):
        if sample == BAD:
            assert got["i_x"][sample, 0] == 2 and not np.any(got["x"][sample]) and not np.any(got["F"][sample])
        else:
            assert got["i_x"][sample, 0] == 0
            np.testing.assert_allclose(got["x"][sample], np.linalg.solve(low[sample] @ low[sample].T, rhs[sample]),
                                       rtol=1e-12)
            np.testing.assert_array_equal(got["F"][sample].reshape(3, 3), low[sample])


def test_chol_from_refuses_a_matrix_that_is_not_square():
    with pytest.raises(HawkError, match="chol_from: a square matrix is wanted"):
        @hawk.kernel
        def tall(J: Matrix[4, 3], x: Mutable[Vector[3]]):
            f, _ = m.chol_from(J)
            x = m.cho_solve(f, x)


def test_cho_solve_refuses_a_matrix_it_did_not_factor():
    with pytest.raises(HawkError, match="cho_solve reads the factor that cholesky"):
        @hawk.kernel
        def built(S: Matrix[3, 3], b: Vector[3], x: Mutable[Vector[3]]):
            x = m.cho_solve(m.tril(S), b)


def test_an_lu_factor_is_not_a_matrix():
    with pytest.raises(HawkError, match="an LU factor is not a matrix"):
        @hawk.kernel
        def arithmetic(A: Matrix[3, 3], y: Mutable[Matrix[3, 3]]):
            factor, _ = m.lu_factor(A)
            y = factor * 2.0


# --- a pathwise Gaussian draw ---------------------------------------------------------

@hawk.kernel
def draw(seed: Index, counter: Index, mu: Vector[3], S: Matrix[3, 3],
         y: Mutable[Vector[3]]):
    y = m.mvn_sample(seed, counter, mu, S)


@hawk.kernel
def draw_by_hand(seed: Index, counter: Index, mu: Vector[3], S: Matrix[3, 3],
                 y: Mutable[Vector[3]]):
    chol, _ = m.cholesky(S)
    y = m.random.multivariate_normal(seed, counter, mu, chol)


def test_mvn_sample_is_the_mean_plus_the_cholesky_factor_times_the_draws(host):
    count = 20000
    cov = np.array([[2.0, 0.5, 0.2], [0.5, 1.0, 0.3], [0.2, 0.3, 1.5]])
    mean = np.array([1.0, -2.0, 0.5])
    inputs = {"seed": np.full(count, 7, np.int32), "counter": np.zeros(count, np.int32),
              "mu": np.tile(mean, (count, 1)), "S": np.tile(cov.ravel(), (count, 1))}
    sink = {"y": np.zeros((3, count))}
    hawk.run(host(draw), **{k: _plane(v, count) for k, v in inputs.items()}, **sink)
    twin = {"y": np.zeros((3, count))}
    hawk.run(host(draw_by_hand), **{k: _plane(v, count) for k, v in inputs.items()}, **twin)
    assert np.array_equal(sink["y"], twin["y"])
    y = sink["y"].T
    assert np.all(np.abs(y.mean(axis=0) - mean) < 5 * np.sqrt(np.diag(cov) / count))
    assert np.abs(np.cov(y.T) - cov).max() < 5 * cov.max() * np.sqrt(2.0 / count)


# --- inside a for that leaves early ---------------------------------------------------

CAP = 6


@hawk.kernel
def newton(A: Matrix[3, 3], b: Vector[3], tol: Scalar, y: Mutable[Vector[3]]):
    """Newton's method for ``A x + 0.1 x^3 = b``: a solve in every trip."""
    x = b
    for _k in range(CAP):
        f = A @ x + 0.1 * x * x * x - b
        dx, _ = m.solve(A + m.diag(0.3 * x * x), f)
        x = x - dx
        if m.norm(f) < tol:
            break
    y = x


def _newton_reference(a, b, tol):
    x = b.copy()
    for _ in range(CAP):
        f = a @ x + 0.1 * x ** 3 - b
        x = x - np.linalg.solve(a + np.diag(0.3 * x * x), f)
        if np.linalg.norm(f) < tol:
            break
    return x


def _newton_inputs(rng):
    mats = np.stack([np.array([[4.0, 1, 0], [1, 3, 0.5], [0, 0.5, 2]]) + 0.2 * rng.standard_normal((3, 3))
                     for _ in range(SAMPLES)])
    return mats, rng.standard_normal((SAMPLES, 3))


def test_a_solve_in_a_loop_that_breaks_runs_on_the_host_and_in_the_interpreter(host):
    rng = np.random.default_rng(9)
    mats, rhs = _newton_inputs(rng)
    tols = np.array([1e-12, 1e-12, 1e-12, 1e-12, 5.0, 1.0, 1e-3, 1e-12])   # some leave early
    got = _run(host(newton), {"A": mats, "b": rhs, "tol": tols}, {"y": 3})["y"]
    for sample in range(SAMPLES):
        want = _newton_reference(mats[sample], rhs[sample], tols[sample])
        np.testing.assert_allclose(got[sample], want, rtol=1e-12, atol=1e-13)
        interp = evaluate(newton.sinks, {"A": mats[sample], "b": rhs[sample], "tol": tols[sample]})["y"]
        np.testing.assert_allclose(interp, want, rtol=1e-12, atol=1e-13)


def test_the_loop_with_a_solve_differentiates_both_ways():
    rng = np.random.default_rng(10)
    mats, rhs = _newton_inputs(rng)
    a, b, tol = mats[0], rhs[0], 1e-12
    env = {"A": a, "b": b, "tol": tol}
    seed, tangent, h = np.array([0.3, -1.0, 0.7]), np.array([0.2, 0.1, -0.4]), 1e-6
    reverse = evaluate(vjp(newton), {**env, "bar_y": seed})
    forward = evaluate(jvp(newton), {**env, "dot_b": tangent, "dot_A": np.zeros((3, 3)),
                                     "dot_tol": 0.0})["dot_y"]
    for i in range(3):
        e = np.zeros(3)
        e[i] = h
        fd = (_newton_reference(a, b + e, tol) - _newton_reference(a, b - e, tol)) @ seed / (2 * h)
        assert reverse["bar_b"][i] == pytest.approx(fd, rel=1e-6, abs=1e-8)
    fd = (_newton_reference(a, b + h * tangent, tol) - _newton_reference(a, b - h * tangent, tol)) / (2 * h)
    np.testing.assert_allclose(forward, fd, rtol=1e-6, atol=1e-8)


# --- inside a Kind's vocabulary -------------------------------------------------------

@Kind("la_vocab", vocabulary={"damping": Scalar, "A": Matrix[3, 3]}, guard=Guard(mask=None))
def vocab_solve(b: Vector[3], damping, A, y: Mutable[Vector[3]]):
    """``damping`` and ``A`` are the kind's vocabulary: declared once, bound by name."""
    x, _ = m.solve(A + m.eye(3) * damping, b)
    y = x


def test_a_solve_inside_a_kinds_vocabulary_binds_the_declared_matrix(host):
    rng = np.random.default_rng(12)
    mats = rng.standard_normal((SAMPLES, 3, 3)) + 3.0 * np.eye(3)
    rhs = rng.standard_normal((SAMPLES, 3))
    assert ("plane_in", "A") in vocab_solve.arg_spec
    got = _run(host(vocab_solve), {"A": mats, "b": rhs, "damping": np.linspace(0.1, 0.8, SAMPLES)},
               {"y": 3})["y"]
    for sample, damping in enumerate(np.linspace(0.1, 0.8, SAMPLES)):
        np.testing.assert_allclose(
            got[sample], np.linalg.solve(mats[sample] + damping * np.eye(3), rhs[sample]), rtol=1e-12)


# --- beside a broadcast input ---------------------------------------------------------

A_AXIS, B_AXIS, C_AXIS = 3, 4, 6


@hawk.kernel
def grid_solve(sample: Grid["a", "b":4, "c":6], M: Matrix[4, 4], rhs: Vector[4]) -> Vector[4]:
    x, _ = m.solve(M, rhs)
    return x


def test_a_per_sample_matrix_beside_a_broadcast_vector(cache_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("HAWK_CACHE_DIR", str(tmp_path / "cache"))
    rng = np.random.default_rng(1)
    mats = rng.standard_normal((4, 4, A_AXIS, B_AXIS, C_AXIS)) + 5.0 * np.eye(4)[:, :, None, None, None]
    rhs = rng.standard_normal((4, 1, 1, C_AXIS))            # one vector per column of the grid
    out = grid_solve(mats.reshape(16, -1), rhs, a=A_AXIS)
    assert out.shape == (4, A_AXIS, B_AXIS, C_AXIS)
    for i in range(A_AXIS):
        for j in range(B_AXIS):
            for k in range(C_AXIS):
                np.testing.assert_allclose(out[:, i, j, k],
                                           np.linalg.solve(mats[:, :, i, j, k], rhs[:, 0, 0, k]),
                                           rtol=1e-12)
    with pytest.raises(hawk.HawkError, match="16 component"):
        grid_solve(mats[:, :, :1].reshape(16, -1), rhs, a=A_AXIS)      # a matrix plane is exact


# --- the compiled derivative ----------------------------------------------------------

@pytest.mark.parametrize("derive", [vjp, jvp], ids=["vjp", "jvp"])
def test_the_compiled_derivative_of_the_loop_matches_the_interpreter(host, derive):
    rng = np.random.default_rng(11)
    mats, rhs = _newton_inputs(rng)
    tols = np.full(SAMPLES, 1e-12)
    tols[::2] = 1.0                                          # half the samples leave early
    kernel = hawk.Kernel(f"newton_{derive.__name__}", derive(newton, wrt=("A", "b")))
    seeds = rng.standard_normal((SAMPLES, 3))
    tangents = {"dot_A": rng.standard_normal((SAMPLES, 3, 3)), "dot_b": rng.standard_normal((SAMPLES, 3))}
    extra = {"bar_y": seeds} if derive is vjp else tangents
    outs = {"bar_A": 9, "bar_b": 3} if derive is vjp else {"dot_y": 3}
    got = _run(host(kernel, primal=newton), {"A": mats, "b": rhs, "tol": tols, **extra}, outs)
    for sample in range(SAMPLES):
        env = {"A": mats[sample], "b": rhs[sample], "tol": tols[sample],
               **{k: v[sample] for k, v in extra.items()}}
        want = evaluate(kernel.sinks, env)
        for name, width in outs.items():
            np.testing.assert_allclose(got[name][sample], np.asarray(want[name]).reshape(width),
                                       rtol=1e-11, atol=1e-12, err_msg=f"{name} lane {sample}")


# --- least squares and the forms around it, over per-sample inputs read in place --------------
#
# A per-sample input above the fold threshold (16 elements) is read where it lies; these rows put such an input under
# every operation that takes it as an operand, at sizes above 16 and above 64 elements, and check the values against
# NumPy evaluated in float64 on the same inputs. Each bound is derived: ``gamma(k) = k u / (1 - k u)`` times the
# operands' magnitudes for a sum of ``k`` products, plus ``u`` of the result for the final rounding.

LSQ_SHAPES = [(5, 3), (6, 4), (8, 5), (10, 8), (12, 4)]
FORM_SHAPES = [(6, 4), (10, 8)]                       # 24 and 80 elements: past 16, and past 64
LSQ_SAMPLES = 4
DEVICE = pytest.mark.gpu
TARGETS = [pytest.param("host", id="host"), pytest.param("cuda", marks=DEVICE, id="cuda")]
PRECISIONS = ["float64", "float32"]


def _roundoff(precision):
    return 2.0**-53 if precision == "float64" else 2.0**-24


def _gamma(k, precision):
    u = _roundoff(precision)
    return k * u / (1 - k * u)


def _tall(rng, rows, cols):
    """``LSQ_SAMPLES`` full-rank ``rows x cols`` matrices, a different one per sample."""
    head = np.vstack([2.0 * np.eye(cols), np.zeros((rows - cols, cols))])
    return np.stack([rng.standard_normal((rows, cols)) / np.sqrt(rows) + head for _ in range(LSQ_SAMPLES)])


def _deployed_run(kernel, inputs, outs, target, precision):
    """Run ``kernel`` on ``target`` over ``inputs`` (``{name: (LSQ_SAMPLES, ...)}``); the outputs ``{name: (LSQ_SAMPLES,
    *shape)}`` as float64 NumPy arrays."""
    dtype = np.float64 if precision == "float64" else np.float32
    if target == "cuda":
        xp = pytest.importorskip("cupy")
    else:
        xp = np
    planes = {k: xp.asarray(_plane(np.asarray(v, dtype), LSQ_SAMPLES)) for k, v in inputs.items()}
    sinks = {name: xp.zeros((int(np.prod(shape)), LSQ_SAMPLES) if shape else LSQ_SAMPLES, dtype)
             for name, shape in outs.items()}
    hawk.deploy(kernel, targets=(target,), precision=precision)(**planes, **sinks, layout="samples_last")
    host = {name: (xp.asnumpy(a) if xp is not np else a) for name, a in sinks.items()}
    return {name: host[name].T.reshape(LSQ_SAMPLES, *outs[name]).astype(np.float64) for name in outs}


def _assert_within(got, want, bound, what):
    excess = np.abs(got - want) - bound
    assert excess.max() <= 0, f"{what}: |got - numpy| passes its bound by {excess.max():.3g} (largest |numpy| " \
                              f"{np.abs(want).max():.3g})"


def _lstsq_kernel(rows, cols):
    @hawk.kernel
    def least_squares(J: Matrix[rows, cols], r: Vector[rows], x: Mutable[Vector[cols]]):
        x, _ = m.lstsq(J, r)

    return least_squares


def _normal_equations_bound(j, r, x, damping, precision):
    """The componentwise error of solving ``(J^T J + damping I) x = J^T r``: forming ``J^T J`` and ``J^T r`` moves each by
    ``gamma(rows)`` of ``|J^T| |J|`` and ``|J^T| |r|``, the Cholesky solve by ``gamma(3 cols)`` of ``|J^T| |J|``, and
    ``|G^-1|`` carries both to ``x``; then ``u |x|`` for its rounding."""
    rows, cols = j.shape
    g = j.T @ j + damping * np.eye(cols)
    carry = np.abs(np.linalg.inv(g))
    gram = np.abs(j.T) @ np.abs(j)
    moved = _gamma(rows, precision) * np.abs(j.T) @ np.abs(r) \
        + (_gamma(rows, precision) + _gamma(3 * cols, precision)) * gram @ np.abs(x)
    return carry @ moved + _roundoff(precision) * np.abs(x)


@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("rows,cols", LSQ_SHAPES, ids=[f"{r}x{c}" for r, c in LSQ_SHAPES])
def test_lstsq_over_a_per_sample_matrix_matches_numpys_lstsq(rows, cols, target, precision):
    """Oracle: NumPy's ``lstsq`` in float64 of each sample's ``J`` and ``r``, bound by the normal equations' error."""
    rng = np.random.default_rng(rows * 100 + cols)
    j, r = _tall(rng, rows, cols), rng.standard_normal((LSQ_SAMPLES, rows))
    dtype = np.float64 if precision == "float64" else np.float32
    j, r = j.astype(dtype).astype(np.float64), r.astype(dtype).astype(np.float64)
    got = _deployed_run(_lstsq_kernel(rows, cols), {"J": j, "r": r}, {"x": (cols,)}, target, precision)
    for sample in range(LSQ_SAMPLES):
        want = np.linalg.lstsq(j[sample], r[sample], rcond=None)[0]
        bound = _normal_equations_bound(j[sample], r[sample], want, 0.0, precision)
        _assert_within(got["x"][sample], want, bound, f"x of sample {sample}")


def _lm_kernel(rows, cols):
    @hawk.kernel
    def damped(J: Matrix[rows, cols], r: Vector[rows], mu: Param, step: Mutable[Vector[cols]]):
        step = m.lm_step(J, r, mu)

    return damped


@pytest.mark.parametrize("target", TARGETS)
def test_the_levenberg_marquardt_step_over_a_10_by_8_per_sample_matrix_matches_numpy(target):
    """Oracle: NumPy's ``-solve(J^T J + mu I, J^T r)`` in float64, bound by the damped normal equations' error."""
    rows, cols, mu = 10, 8, 0.25
    rng = np.random.default_rng(108)
    j, r = _tall(rng, rows, cols), rng.standard_normal((LSQ_SAMPLES, rows))
    xp = np if target == "host" else pytest.importorskip("cupy")
    planes = {k: xp.asarray(_plane(v, LSQ_SAMPLES)) for k, v in {"J": j, "r": r}.items()}
    step = xp.zeros((cols, LSQ_SAMPLES))
    hawk.deploy(_lm_kernel(rows, cols), targets=(target,))(**planes, mu=mu, step=step, layout="samples_last")
    got = (step if xp is np else xp.asnumpy(step)).T
    for sample in range(LSQ_SAMPLES):
        a, b = j[sample], r[sample]
        want = -np.linalg.solve(a.T @ a + mu * np.eye(cols), a.T @ b)
        bound = _normal_equations_bound(a, b, want, mu, "float64")
        _assert_within(got[sample], want, bound, f"step of sample {sample}")


def _form_kernel(form, rows, cols):
    """One operation over the per-sample ``J`` (and the vectors ``r``, ``v``), stored whole."""
    if form == "transpose_times_vector":
        @hawk.kernel
        def kernel(J: Matrix[rows, cols], r: Vector[rows], y: Mutable[Vector[cols]]):
            y = m.transpose(J) @ r
    elif form == "gram":
        @hawk.kernel
        def kernel(J: Matrix[rows, cols], y: Mutable[Matrix[cols, cols]]):
            y = m.transpose(J) @ J
    elif form == "elementwise_after_transpose":
        @hawk.kernel
        def kernel(J: Matrix[rows, cols], y: Mutable[Matrix[cols, rows]]):
            y = 2.0 * m.transpose(J) + 1.0
    elif form == "row_in_a_product":
        @hawk.kernel
        def kernel(J: Matrix[rows, cols], v: Vector[cols], y: Mutable[Scalar]):
            y = m.dot(J.rows[1], v)
    elif form == "outer":
        @hawk.kernel
        def kernel(J: Matrix[rows, cols], v: Vector[cols], y: Mutable[Matrix[rows, cols]]):
            y = J * m.outer(J @ v, v)
    elif form == "select":
        @hawk.kernel
        def kernel(J: Matrix[rows, cols], y: Mutable[Matrix[rows, cols]]):
            y = m.where(J > 0.0, J, 0.5 * J)
    elif form == "product":
        @hawk.kernel
        def kernel(J: Matrix[rows, cols], v: Vector[cols], y: Mutable[Vector[rows]]):
            y = J @ v
    else:
        @hawk.kernel
        def kernel(J: Matrix[rows, cols], y: Mutable[Scalar]):
            y = m.sum(J)
    kernel.name = f"{form}_{rows}x{cols}"
    return kernel


def _form_reference(form, j, r, v, precision):
    """NumPy's value of the form in float64, and its derived bound."""
    rows, cols = j.shape
    u = _roundoff(precision)
    if form == "transpose_times_vector":
        want, size = j.T @ r, np.abs(j.T) @ np.abs(r)
        return want, _gamma(rows, precision) * size + u * np.abs(want)
    if form == "gram":
        want = j.T @ j
        return want, _gamma(rows, precision) * np.abs(j.T) @ np.abs(j) + u * np.abs(want)
    if form == "elementwise_after_transpose":
        want = 2.0 * j.T + 1.0
        return want, u * np.abs(want)                 # 2 x is exact: one rounding, of the sum
    if form == "row_in_a_product":
        want = j[1] @ v
        return np.array(want), np.array(_gamma(cols, precision) * np.abs(j[1]) @ np.abs(v) + u * abs(want))
    if form == "outer":
        jv = j @ v
        want = j * np.outer(jv, v)
        size = np.abs(j) * np.outer(np.abs(j) @ np.abs(v), np.abs(v))
        return want, (_gamma(cols, precision) + _gamma(2, precision)) * size + u * np.abs(want)
    if form == "select":
        want = np.where(j > 0.0, j, 0.5 * j)
        return want, np.zeros_like(want)              # a choice and a halving are exact
    if form == "product":
        want = j @ v
        return want, _gamma(cols, precision) * np.abs(j) @ np.abs(v) + u * np.abs(want)
    want = j.sum()
    return np.array(want), np.array(_gamma(rows * cols, precision) * np.abs(j).sum())


FORMS = ["transpose_times_vector", "gram", "elementwise_after_transpose", "row_in_a_product", "outer", "select",
         "product", "sum"]

_OUTPUT = {"transpose_times_vector": lambda r, c: (c,), "gram": lambda r, c: (c, c),
           "elementwise_after_transpose": lambda r, c: (c, r), "row_in_a_product": lambda r, c: (),
           "outer": lambda r, c: (r, c), "select": lambda r, c: (r, c), "product": lambda r, c: (r,),
           "sum": lambda r, c: ()}


@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("rows,cols", FORM_SHAPES, ids=[f"{r}x{c}" for r, c in FORM_SHAPES])
@pytest.mark.parametrize("form", FORMS)
def test_an_operation_over_a_per_sample_matrix_read_in_place_matches_numpy(form, rows, cols, target, precision):
    """Oracle: NumPy in float64 on the same inputs; bound: ``gamma`` of the form's sums times its operands' magnitudes."""
    rng = np.random.default_rng(rows * 10 + cols + FORMS.index(form))
    dtype = np.float64 if precision == "float64" else np.float32
    j = rng.standard_normal((LSQ_SAMPLES, rows, cols)).astype(dtype).astype(np.float64)
    r = rng.standard_normal((LSQ_SAMPLES, rows)).astype(dtype).astype(np.float64)
    v = rng.standard_normal((LSQ_SAMPLES, cols)).astype(dtype).astype(np.float64)
    kernel = _form_kernel(form, rows, cols)
    declared = {name for _, name in kernel.arg_spec}
    inputs = {k: a for k, a in {"J": j, "r": r, "v": v}.items() if k in declared}
    got = _deployed_run(kernel, inputs, {"y": _OUTPUT[form](rows, cols)}, target, precision)
    for sample in range(LSQ_SAMPLES):
        want, bound = _form_reference(form, j[sample], r[sample], v[sample], precision)
        _assert_within(got["y"][sample].reshape(want.shape), want, bound, f"y of sample {sample}")
