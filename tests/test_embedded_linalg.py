# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""LU and Cholesky factorisations and their solves on the C target, in the order of operations of the numerics library.

The unit is compared with hawk's host build byte for byte; NumPy's LAPACK is the independent oracle, held to a bound derived from
the condition of each system (a solve may differ from LAPACK by about n * eps * cond * |x|, from the order of its operations).
"""

from __future__ import annotations

import _embedded as E
import _oracle as O
import numpy as np
import pytest

import hawk
import hawk.diff
from hawk import runtime
from hawk import Int32, Matrix, Mutable, Vector
from hawk import math as hm
from hawk.embedded import export

N = 12
EPS = np.finfo(np.float64).eps


@hawk.kernel
def general(a: Matrix[3, 3], b: Vector[3], x: Mutable[Vector[3]], status: Mutable[Int32], inverse: Mutable[Matrix[3, 3]]):
    factor, info = hm.lu(a)
    x = hm.lu_solve(factor, b)
    status = info
    inverse, _ = hm.inv(a)


@hawk.kernel
def symmetric(a: Matrix[3, 3], b: Vector[3], x: Mutable[Vector[3]], status: Mutable[Int32]):
    factor, info = hm.cholesky(a)
    x = hm.cho_solve(factor, b)
    status = info


def systems(seed, spd):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(N, 3, 3))
    if spd:
        a = a @ a.transpose(0, 2, 1) + 3.0 * np.eye(3)
    a[N - 1] = 0.0  # a singular sample: zeros come back and the status names the failing column
    return a, rng.normal(size=(N, 3))


def planes_of(a, b):
    return {"mtx_a": a.reshape(N, 9).T, "vin_b": b.T}


def host_planes(directory, name, a, b):
    """The planes of the host build's run by name: an output is filled in place."""
    kernel = O.load(directory, name)
    given = {"a": a.reshape(N, 9).T, "b": b.T, "status": np.zeros(N, dtype=np.int32)}
    bound = O.planes(kernel, N, given)
    runtime.run(kernel, base=0, count=N, n_samples=N, **bound)
    return bound


def bound(a, b):
    """n * eps * cond * |x| per sample: what re-ordering the operations of a solve may move."""
    return np.array([3 * EPS * np.linalg.cond(m) * np.abs(np.linalg.solve(m, v)).max() for m, v in zip(a[:-1], b[:-1], strict=True)])


def test_lu_solve_status_and_inverse_are_the_host_builds_bytes_and_lapacks_values(tmp_path, cache_dir):
    a, b = systems(5, spd=False)
    art = export(general, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, **planes_of(a, b))
    hawk.build([general], tmp_path / "h", targets=("host",), options={"host.profile": "native"}, cache_dir=cache_dir)
    host = host_planes(tmp_path / "h", "general", a, b)
    assert status == 0
    for name in ("x", "status", "inverse"):
        assert held[f"mut_{name}"].tobytes() == np.asarray(host[name]).tobytes()
    assert held["mut_status"][N - 1] == 1 and not held["mut_x"][:, N - 1].any()
    reference = np.stack([np.linalg.solve(m, v) for m, v in zip(a[:-1], b[:-1], strict=True)], axis=1)
    assert np.all(np.abs(held["mut_x"][:, :-1] - reference).max(axis=0) <= bound(a, b))


def test_cholesky_solve_and_status_are_the_host_builds_bytes_and_lapacks_values(tmp_path, cache_dir):
    a, b = systems(6, spd=True)
    art = export(symmetric, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, **planes_of(a, b))
    hawk.build([symmetric], tmp_path / "h", targets=("host",), options={"host.profile": "native"}, cache_dir=cache_dir)
    host = host_planes(tmp_path / "h", "symmetric", a, b)
    assert status == 0
    for name in ("x", "status"):
        assert held[f"mut_{name}"].tobytes() == np.asarray(host[name]).tobytes()
    assert held["mut_status"][N - 1] == 1 and not held["mut_x"][:, N - 1].any()
    reference = np.stack([np.linalg.solve(m, v) for m, v in zip(a[:-1], b[:-1], strict=True)], axis=1)
    assert np.all(np.abs(held["mut_x"][:, :-1] - reference).max(axis=0) <= bound(a, b))


@hawk.kernel
def determinant(a: Matrix[3, 3], d: Mutable[hawk.Scalar]):
    d = hm.det(a)


@hawk.kernel
def factoring(a: Matrix[3, 3], lower: Mutable[Matrix[3, 3]], status: Mutable[Int32]):
    lower, status = hm.cholesky(a)


def test_a_determinant_is_the_host_builds_bytes_and_numpys_value(tmp_path, cache_dir):
    a, _ = systems(7, spd=False)
    art = export(determinant, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, mtx_a=a.reshape(N, 9).T)
    hawk.build([determinant], tmp_path / "h", targets=("host",), options={"host.profile": "native"}, cache_dir=cache_dir)
    kernel = O.load(tmp_path / "h", "determinant")
    host = O.planes(kernel, N, {"a": a.reshape(N, 9).T})
    runtime.run(kernel, base=0, count=N, n_samples=N, **host)
    assert status == 0 and held["mut_d"].tobytes() == np.asarray(host["d"]).tobytes()
    assert np.allclose(held["mut_d"], np.linalg.det(a), rtol=1e-12, atol=1e-14) and held["mut_d"][N - 1] == 0.0


def test_the_tangent_of_a_determinant_reads_matrix_elements_by_row_and_column_and_matches_jacobis_formula(tmp_path, cache_dir):
    rng = np.random.default_rng(13)
    a = rng.normal(size=(N, 3, 3)) + 3.0 * np.eye(3)
    tangent = rng.normal(size=(N, 3, 3))
    forward = hawk.Kernel("determinant_forward", hawk.diff.jvp(determinant, wrt=("a",)))
    art = export(forward, tmp_path / "c", cache_dir=cache_dir)
    planes = {"a": a.reshape(N, 9).T, "dot_a": tangent.reshape(N, 9).T}
    status, held = E.run_c(art, tmp_path, N, mtx_a=planes["a"], mtx_dot_a=planes["dot_a"])
    host = _host_run(tmp_path / "h", forward, determinant, planes, cache_dir)
    assert status == 0
    # Jacobi's formula, independent of the library: d det(A) = det(A) tr(A^-1 dA); the bound is what re-ordering a 3x3 solve may move
    expected = np.linalg.det(a) * np.trace(np.linalg.solve(a, tangent), axis1=1, axis2=2)
    scale = np.array([8 * EPS * np.linalg.cond(m) for m in a]) * (np.abs(expected) + np.abs(np.linalg.det(a)) * np.abs(tangent).max(axis=(1, 2)))
    assert np.all(np.abs(held["mut_dot_d"] - expected) <= scale)
    assert np.all(np.abs(np.asarray(host["dot_d"]) - expected) <= scale)


def test_a_cholesky_factor_is_the_host_builds_bytes_and_zero_where_it_failed(tmp_path, cache_dir):
    a, _ = systems(8, spd=True)
    art = export(factoring, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, mtx_a=a.reshape(N, 9).T)
    hawk.build([factoring], tmp_path / "h", targets=("host",), options={"host.profile": "native"}, cache_dir=cache_dir)
    kernel = O.load(tmp_path / "h", "factoring")
    host = O.planes(kernel, N, {"a": a.reshape(N, 9).T, "status": np.zeros(N, dtype=np.int32)})
    runtime.run(kernel, base=0, count=N, n_samples=N, **host)
    assert status == 0
    for name in ("lower", "status"):
        assert held[f"mut_{name}"].tobytes() == np.asarray(host[name]).tobytes()
    expected = np.linalg.cholesky(a[:-1])
    assert np.allclose(held["mut_lower"].T.reshape(N, 3, 3)[:-1], expected, rtol=1e-12, atol=1e-14)
    assert not held["mut_lower"][:, N - 1].any()


def _host_run(directory, kernel, primal, given, cache_dir):
    """The planes of the host build's run of the derivative ``kernel`` of ``primal`` over the planes ``given``: an output is filled in
    place."""
    hawk.build([primal, kernel] if primal is not kernel else [kernel], directory, targets=("host",), options={"host.profile": "native"}, cache_dir=cache_dir)
    loaded = O.load(directory, kernel.name)
    bound = O.planes(loaded, N, given)
    runtime.run(loaded, base=0, count=N, n_samples=N, **bound)
    return bound


def _host_run_plain(directory, kernel, given, cache_dir):
    """The planes of the host build's run of ``kernel`` (no derivative) over the planes ``given``."""
    return _host_run(directory, kernel, kernel, given, cache_dir)


def _same_bytes(held, host, names):
    """Every named output of the C unit is the host build's bytes: the two solves run in one order of operations."""
    for name in names:
        assert held[f"mut_{name}"].tobytes() == np.asarray(host[name]).tobytes(), name


def _spd_systems(seed):
    """``N`` symmetric positive definite 3 x 3 matrices, right-hand sides and cotangents."""
    rng = np.random.default_rng(seed)
    g = rng.normal(size=(N, 3, 3))
    return g @ g.transpose(0, 2, 1) + 3.0 * np.eye(3), rng.normal(size=(N, 3)), rng.normal(size=(N, 3))


@hawk.kernel
def solving(a: Matrix[3, 3], b: Vector[3], x: Mutable[Vector[3]]):
    x, _ = hm.solve(a, b)


def test_the_reverse_of_an_lu_solve_solves_against_the_transpose_and_matches_the_analytic_gradient(tmp_path, cache_dir):
    a, b = systems(9, spd=False)  # the last sample is singular: its solves are zeros
    cotangent = np.random.default_rng(10).normal(size=b.shape)
    reverse = hawk.Kernel("solving_reverse", hawk.diff.vjp(solving, wrt=("a", "b")))
    art = export(reverse, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, mtx_a=a.reshape(N, 9).T, vin_b=b.T, vin_bar_x=cotangent.T)
    host = _host_run(tmp_path / "h", reverse, solving, {"a": a.reshape(N, 9).T, "b": b.T, "bar_x": cotangent.T}, cache_dir)
    assert status == 0
    _same_bytes(held, host, ("bar_a", "bar_b"))
    assert not held["mut_bar_b"][:, N - 1].any()
    # the oracle is the analytic gradient of x = A^-1 b: bar_b = A^-T bar_x and bar_A = -bar_b x^T
    a, b, cotangent = a[:-1], b[:-1], cotangent[:-1]
    bar_b = np.stack([np.linalg.solve(m.T, c) for m, c in zip(a, cotangent, strict=True)])
    x = np.stack([np.linalg.solve(m, v) for m, v in zip(a, b, strict=True)])
    bar_a = -bar_b[:, :, None] * x[:, None, :]
    scale = np.array([3 * EPS * np.linalg.cond(m) for m in a])
    assert np.all(np.abs(held["mut_bar_b"][:, :-1].T - bar_b).max(axis=1) <= scale * np.abs(bar_b).max(axis=1))
    assert np.all(np.abs(held["mut_bar_a"][:, :-1].T.reshape(N - 1, 3, 3) - bar_a).max(axis=(1, 2)) <= scale * np.abs(bar_a).max(axis=(1, 2)))


def test_the_derivatives_of_a_cholesky_solve_use_both_triangular_solves_and_match_the_analytic_ones(tmp_path, cache_dir):
    s, b, direction = _spd_systems(11)
    reverse = hawk.Kernel("symmetric_reverse", hawk.diff.vjp(symmetric_pair, wrt=("a", "b")))
    forward = hawk.Kernel("symmetric_forward", hawk.diff.jvp(symmetric_pair, wrt=("a", "b")))
    planes = {"a": s.reshape(N, 9).T, "b": b.T}
    rev_art = export(reverse, tmp_path / "rc", cache_dir=cache_dir)
    zeros = np.zeros((9, N))
    status, held = E.run_c(rev_art, tmp_path, N, mtx_a=planes["a"], vin_b=planes["b"], vin_bar_x=direction.T, mtx_bar_l=zeros)
    host = _host_run(tmp_path / "rh", reverse, symmetric_pair, {**planes, "bar_x": direction.T, "bar_l": zeros}, cache_dir)
    assert status == 0
    _same_bytes(held, host, ("bar_a", "bar_b"))
    # x = S^-1 b: bar_b = S^-1 bar_x, and S enters through its symmetric part, so bar_S = -sym(bar_b x^T)
    x = np.linalg.solve(s, b[:, :, None])[:, :, 0]
    bar_b = np.linalg.solve(s, direction[:, :, None])[:, :, 0]
    outer = -bar_b[:, :, None] * x[:, None, :]
    bar_a = (outer + outer.transpose(0, 2, 1)) / 2
    scale = np.array([3 * EPS * np.linalg.cond(m) for m in s])
    assert np.all(np.abs(held["mut_bar_b"].T - bar_b).max(axis=1) <= scale * np.abs(bar_b).max(axis=1))
    assert np.all(np.abs(held["mut_bar_a"].T.reshape(N, 3, 3) - bar_a).max(axis=(1, 2)) <= scale * np.abs(bar_a).max(axis=(1, 2)))

    fwd_art = export(forward, tmp_path / "fc", cache_dir=cache_dir)
    tangent = np.random.default_rng(12).normal(size=(N, 3, 3))
    given = {"mtx_a": planes["a"], "vin_b": planes["b"], "vin_dot_b": direction.T, "mtx_dot_a": tangent.reshape(N, 9).T}
    status, held = E.run_c(fwd_art, tmp_path, N, **given)
    host = _host_run(tmp_path / "fh", forward, symmetric_pair, {"a": planes["a"], "b": planes["b"], "dot_b": direction.T, "dot_a": given["mtx_dot_a"]}, cache_dir)
    assert status == 0
    _same_bytes(held, host, ("dot_l", "dot_x"))
    # the factor's tangent is L Phi(L^-1 dS L^-T) with Phi the lower triangle with a halved diagonal, dS the symmetric part of the tangent
    lower = np.linalg.cholesky(s)
    ds = (tangent + tangent.transpose(0, 2, 1)) / 2
    inner = np.linalg.solve(lower, np.linalg.solve(lower, ds.transpose(0, 2, 1)).transpose(0, 2, 1))
    phi = np.tril(inner) - 0.5 * np.einsum("nij,ij->nij", inner, np.eye(3))
    dot_l = lower @ phi
    dot_x = np.linalg.solve(s, direction[:, :, None] - ds @ x[:, :, None])[:, :, 0]
    assert np.all(np.abs(held["mut_dot_l"].T.reshape(N, 3, 3) - dot_l).max(axis=(1, 2)) <= 4 * scale * np.abs(dot_l).max(axis=(1, 2)))
    assert np.all(np.abs(held["mut_dot_x"].T - dot_x).max(axis=1) <= 4 * scale * (np.abs(dot_x).max(axis=1) + np.abs(x).max(axis=1)))


@hawk.kernel
def symmetric_pair(a: Matrix[3, 3], b: Vector[3], l: Mutable[Matrix[3, 3]], x: Mutable[Vector[3]]):
    factor, _ = hm.cholesky(a)
    l = factor
    x = hm.cho_solve(factor, b)


@hawk.kernel
def from_triangle(lower: Matrix[3, 3], b: Vector[3], x: Mutable[Vector[3]], status: Mutable[Int32]):
    factor, status = hm.chol_from(lower)
    x = hm.cho_solve(factor, b)


def test_a_factor_taken_from_a_triangle_solves_like_numpy_and_a_bad_diagonal_gives_zeros_and_its_column(tmp_path, cache_dir):
    rng = np.random.default_rng(13)
    lower = np.tril(rng.normal(size=(N, 3, 3)), -1) + 0.5 * np.triu(rng.normal(size=(N, 3, 3)), 1)  # garbage above the diagonal
    lower += np.einsum("ni,ij->nij", 1.0 + np.abs(rng.normal(size=(N, 3))), np.eye(3))
    lower[N - 1, 1, 1] = -1.0  # a column whose diagonal entry is not positive
    b = rng.normal(size=(N, 3))
    art = export(from_triangle, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, mtx_lower=lower.reshape(N, 9).T, vin_b=b.T)
    host = _host_run_plain(tmp_path / "h", from_triangle, {"lower": lower.reshape(N, 9).T, "b": b.T, "status": np.zeros(N, dtype=np.int32)}, cache_dir)
    assert status == 0
    _same_bytes(held, host, ("x", "status"))
    assert held["mut_status"][N - 1] == 2 and not held["mut_x"][:, N - 1].any() and not held["mut_status"][: N - 1].any()
    factors = np.tril(lower[:-1])
    reference = np.linalg.solve(factors @ factors.transpose(0, 2, 1), b[:-1, :, None])[:, :, 0]
    cond = np.array([np.linalg.cond(m @ m.T) for m in factors])
    assert np.all(np.abs(held["mut_x"][:, :-1].T - reference).max(axis=1) <= 3 * EPS * cond * np.abs(reference).max(axis=1))


@hawk.kernel
def spectrum(a: Matrix[3, 3], w: Mutable[Vector[3]], v: Mutable[Matrix[3, 3]], status: Mutable[Int32]):
    w, v, status = hm.eigh(a)


@hawk.kernel
def spectrum_of_five(a: Matrix[5, 5], w: Mutable[Vector[5]], status: Mutable[Int32]):
    w, _, status = hm.eigh(a)


def _eigen_systems(seed, n):
    """``N`` general (not symmetric) matrices, the last an identity whose eigenvalues all coincide."""
    a = np.random.default_rng(seed).normal(size=(N, n, n))
    a[N - 1] = np.eye(n)
    return a


def test_the_eigenpairs_of_the_symmetric_part_are_the_host_builds_bytes_and_numpys_values(tmp_path, cache_dir):
    a = _eigen_systems(14, 3)
    art = export(spectrum, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, mtx_a=a.reshape(N, 9).T)
    host = _host_run_plain(tmp_path / "h", spectrum, {"a": a.reshape(N, 9).T, "status": np.zeros(N, dtype=np.int32)}, cache_dir)
    assert status == 0
    _same_bytes(held, host, ("w", "v", "status"))
    symmetric = (a + a.transpose(0, 2, 1)) / 2
    values, vectors = np.linalg.eigh(symmetric[:-1])
    norm = np.linalg.norm(symmetric[:-1], axis=(1, 2))
    gap = np.diff(values, axis=1).min(axis=1)
    # Jacobi and LAPACK both round within n * eps * ||S|| in the values, and the vectors move by that over the gap
    assert np.all(np.abs(held["mut_w"][:, :-1].T - values).max(axis=1) <= 10 * 3 * EPS * norm)
    assert not held["mut_status"][:-1].any() and held["mut_status"][N - 1] == 2  # the identity's eigenvalues coincide
    signs = np.sign(vectors[np.arange(len(values))[:, None], np.abs(vectors).argmax(axis=1), np.arange(3)[None, :]])
    vectors = vectors * signs[:, None, :]  # each vector signed so that its largest component is positive, as the library does
    ours = held["mut_v"][:, :-1].T.reshape(N - 1, 3, 3)
    assert np.all(np.abs(ours - vectors).max(axis=(1, 2)) <= 100 * 3 * EPS * norm / gap)


def test_a_larger_matrix_runs_its_own_count_of_sweeps_like_the_host_build(tmp_path, cache_dir):
    a = _eigen_systems(15, 5)
    art = export(spectrum_of_five, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, mtx_a=a.reshape(N, 25).T)
    host = _host_run_plain(tmp_path / "h", spectrum_of_five, {"a": a.reshape(N, 25).T, "status": np.zeros(N, dtype=np.int32)}, cache_dir)
    assert status == 0
    _same_bytes(held, host, ("w", "status"))
    values = np.linalg.eigvalsh((a[:-1] + a[:-1].transpose(0, 2, 1)) / 2)
    assert np.all(np.abs(held["mut_w"][:, :-1].T - values).max(axis=1) <= 10 * 5 * EPS * np.abs(values).max(axis=1))


@hawk.kernel
def triangle_factor(lower: Matrix[3, 3], l: Mutable[Matrix[3, 3]], status: Mutable[Int32]):
    factor, status = hm.chol_from(lower)
    l = factor


def _triangles(seed):
    """``N`` lower triangles that are Cholesky factors, half of a well-conditioned matrix and half of one whose smallest eigenvalue is
    1e-6, with garbage above each diagonal that the operation must ignore."""
    rng = np.random.default_rng(seed)
    g = rng.normal(size=(N, 3, 3))
    spd = g @ g.transpose(0, 2, 1) + 3.0 * np.eye(3)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    edge = q @ np.diag([2.0, 0.5, 1e-6]) @ q.T
    spd[N // 2 :] = edge
    lower = np.linalg.cholesky(spd)
    return lower, lower + np.triu(rng.normal(size=(N, 3, 3)), 1)


def _factor_of(triangle):
    """The reference factor of one triangle: the Cholesky factor of the matrix its lower part multiplies out to."""
    lower = np.tril(triangle)
    return np.linalg.cholesky(lower @ lower.T)


def _factor_error(lower):
    """What one evaluation of the reference may be off by: the factor of a matrix of condition number cond moves by about n * eps * cond
    of its size, and the matrix here is the product of the triangle with itself (cond of the triangle squared)."""
    n = lower.shape[-1]
    return np.array([n * n * EPS * np.linalg.cond(m) ** 2 * np.abs(m).max() for m in lower])


def _check_triangle_derivatives(kernel, lower, given, tmp_path, cache_dir):
    """The jvp and the vjp of ``kernel`` (a factor taken from a triangle) over the triangles ``given``, whose factors are ``lower``: each
    equals the host build's byte for byte and the central differences of NumPy's Cholesky to the bound derived below."""
    n = lower.shape[-1]
    flat = given.reshape(N, n * n).T
    rng = np.random.default_rng(17)
    tangent = rng.normal(size=(N, n, n))
    cotangent = rng.normal(size=(N, n, n))
    # the step keeps every diagonal entry positive under the perturbation; the factor is linear in the triangle, so the central
    # difference has no truncation error and is off only by the two evaluations' rounding over the step
    step = 1e-2 * np.array([np.diag(m).min() for m in lower]) / np.abs(tangent).max(axis=(1, 2))
    bound = _factor_error(lower) / step + 8 * EPS * np.abs(tangent).max(axis=(1, 2))

    forward = hawk.Kernel("triangle_forward", hawk.diff.jvp(kernel, wrt=("lower",)))
    art = export(forward, tmp_path / "fc", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, mtx_lower=flat, mtx_dot_lower=tangent.reshape(N, n * n).T)
    host = _host_run(tmp_path / "fh", forward, kernel, {"lower": flat, "dot_lower": tangent.reshape(N, n * n).T, "status": np.zeros(N, dtype=np.int32)}, cache_dir)
    assert status == 0
    _same_bytes(held, host, ("dot_l",))
    difference = np.stack(
        [(_factor_of(m + h * t) - _factor_of(m - h * t)) / (2 * h) for m, t, h in zip(given, tangent, step, strict=True)]
    )
    assert np.all(np.abs(held["mut_dot_l"].T.reshape(N, n, n) - difference).max(axis=(1, 2)) <= bound)

    reverse = hawk.Kernel("triangle_reverse", hawk.diff.vjp(kernel, wrt=("lower",)))
    art = export(reverse, tmp_path / "rc", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, mtx_lower=flat, mtx_bar_l=cotangent.reshape(N, n * n).T, mtx_bar_lower=np.zeros((n * n, N)))
    host = _host_run(tmp_path / "rh", reverse, kernel, {"lower": flat, "bar_l": cotangent.reshape(N, n * n).T, "bar_lower": np.zeros((n * n, N)), "status": np.zeros(N, dtype=np.int32)}, cache_dir)
    assert status == 0
    _same_bytes(held, host, ("bar_lower",))
    # the gradient of the weighted sum of the factor's entries, one unit direction per entry of the triangle
    gradient = np.zeros((N, n, n))
    for k in range(n * n):
        unit = np.zeros(n * n)
        unit[k] = 1.0
        unit = unit.reshape(n, n)
        for s in range(N):
            h = 1e-2 * np.diag(lower[s]).min()
            ahead, behind = (_factor_of(given[s] + h * unit), _factor_of(given[s] - h * unit))
            gradient[s].flat[k] = np.sum(cotangent[s] * (ahead - behind)) / (2 * h)
    sums = np.abs(cotangent).sum(axis=(1, 2)) * _factor_error(lower) / (1e-2 * np.array([np.diag(m).min() for m in lower]))
    assert np.all(np.abs(held["mut_bar_lower"].T.reshape(N, n, n) - gradient).max(axis=(1, 2)) <= sums + 8 * EPS * np.abs(cotangent).sum(axis=(1, 2)))


def test_the_derivatives_of_a_factor_taken_from_a_triangle_match_central_differences_of_numpys_cholesky(tmp_path, cache_dir):
    lower, given = _triangles(16)
    _check_triangle_derivatives(triangle_factor, lower, given, tmp_path, cache_dir)


@hawk.kernel
def triangle_factor_6(lower: Matrix[6, 6], l: Mutable[Matrix[6, 6]], status: Mutable[Int32]):
    factor, status = hm.chol_from(lower)
    l = factor


@pytest.mark.parametrize("order, kernel", [(3, triangle_factor), (6, triangle_factor_6)])
def test_the_derivatives_of_a_factor_of_a_well_conditioned_matrix_match_central_differences_and_the_host_build(order, kernel, tmp_path, cache_dir):
    rng = np.random.default_rng(18 + order)
    g = rng.normal(size=(N, order, order))
    lower = np.linalg.cholesky(g @ g.transpose(0, 2, 1) + order * np.eye(order))
    given = lower + np.triu(rng.normal(size=(N, order, order)), 1)
    _check_triangle_derivatives(kernel, lower, given, tmp_path, cache_dir)
