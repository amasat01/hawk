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

import hawk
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
