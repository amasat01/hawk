# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The C unit computes the SAME BITS as hawk's host build under the exact profile, and what NumPy computes.

The unit is compiled with the machine's C compiler without floating-point contraction (the harness, ``_embedded``) and called
through its args struct; the host build of the same kernel runs through the runtime. Both are serial and spell the same
evaluation order, so the comparison is ``tobytes()`` equality, never a band; NumPy is the independent oracle for the values.
"""

from __future__ import annotations

import _embedded as E
import _kernels as K
import _oracle as O
import numpy as np
import pytest

import hawk
from hawk import Mutable, Param, Scalar, Vector
from hawk.embedded import export
from hawk.math import dot, exp, norm, sin, sqrt, vec, where

N = 17


@hawk.kernel
def mixed(x: Scalar, v: Vector[3], a: Param, y: Mutable[Scalar], w: Mutable[Vector[3]]):
    y = where(x > 0.5, sqrt(x) + a, sin(x) * 3.5 - 1.0)
    w = (v * a + vec(1.0, 2.0, x)) / (1.0 + x * x)


@hawk.kernel
def products(v: Vector[3], u: Vector[3], s: Mutable[Scalar], n: Mutable[Scalar], e: Mutable[Scalar]):
    s = dot(v, u)
    n = norm(v - u)
    e = exp(-0.5 * dot(v, v))



def test_drag_is_bit_identical_to_the_host_build_and_matches_numpy(tmp_path, cache_dir):
    rng = np.random.default_rng(7)
    state, rho = rng.normal(size=(3, N)), 0.7
    art = export(K.drag, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, vin_state=state, uniforms={"uni_rho": rho})
    hawk.build([K.drag], tmp_path / "h", targets=("host",), options={"host.profile": "native"}, cache_dir=cache_dir)
    host = O.run(tmp_path / "h", "drag", N, state=state, rho=rho)
    assert status == 0
    assert held["mut_out"].tobytes() == np.asarray(host).tobytes()
    reference = -rho * state * np.sqrt((state * state).sum(axis=0))
    assert np.allclose(held["mut_out"], reference, rtol=1e-14, atol=0)


def test_select_math_and_vector_division_are_bit_identical_to_the_host_build(tmp_path, cache_dir):
    rng = np.random.default_rng(11)
    x, v, a = np.abs(rng.normal(size=N)), rng.normal(size=(3, N)), 0.3
    art = export(mixed, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, psc_x=x, vin_v=v, uniforms={"uni_a": a})
    hawk.build([mixed], tmp_path / "h", targets=("host",), options={"host.profile": "native"}, cache_dir=cache_dir)
    w, y = O.run(tmp_path / "h", "mixed", N, x=x, v=v, a=a)
    assert status == 0
    assert held["mut_y"].tobytes() == np.asarray(y).tobytes()
    assert held["mut_w"].tobytes() == np.asarray(w).tobytes()
    chosen = np.where(x > 0.5, np.sqrt(x) + a, np.sin(x) * 3.5 - 1.0)
    assert np.allclose(held["mut_y"], chosen, rtol=1e-14, atol=0)
    assert np.allclose(held["mut_w"], (v * a + np.stack([np.ones(N), 2 * np.ones(N), x])) / (1.0 + x * x), rtol=1e-14)


def test_dot_norm_and_exp_are_bit_identical_to_the_host_build(tmp_path, cache_dir):
    rng = np.random.default_rng(3)
    v, u = rng.normal(size=(3, N)), rng.normal(size=(3, N))
    art = export(products, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, vin_v=v, vin_u=u)
    hawk.build([products], tmp_path / "h", targets=("host",), options={"host.profile": "native"}, cache_dir=cache_dir)
    e, n, s = O.run(tmp_path / "h", "products", N, v=v, u=u)
    assert status == 0
    for field, host in (("mut_s", s), ("mut_n", n), ("mut_e", e)):
        assert held[field].tobytes() == np.asarray(host).tobytes(), field
    assert np.allclose(held["mut_s"], (v * u).sum(axis=0), rtol=1e-14)


def test_a_partition_runs_only_its_samples(tmp_path, cache_dir):
    rng = np.random.default_rng(5)
    state = rng.normal(size=(3, 8))
    art = export(K.drag, tmp_path / "c", cache_dir=cache_dir)
    status, whole = E.run_c(art, tmp_path, 8, vin_state=state, uniforms={"uni_rho": 1.0})
    status_part, part = E.run_c(art, tmp_path, 8, base=2, count=3, vin_state=state, uniforms={"uni_rho": 1.0})
    assert status == status_part == 0
    assert np.array_equal(part["mut_out"][:, 2:5], whole["mut_out"][:, 2:5])
    assert not part["mut_out"][:, :2].any() and not part["mut_out"][:, 5:].any()


@pytest.mark.parametrize(("base", "count", "n"), [(-1, 2, 4), (5, 0, 4), (2, 3, 4), (0, -1, 4)])
def test_an_out_of_range_partition_is_refused_before_any_plane_is_touched(tmp_path, cache_dir, base, count, n):
    art = export(K.drag, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, n, base=base, count=count, vin_state=np.ones((3, n)), uniforms={"uni_rho": 1.0})
    assert status == 2 and not held["mut_out"].any()


@hawk.kernel
def operators(x: Scalar, y: Scalar, a: Param, o: Mutable[Vector[8]], b: Mutable[Vector[4]]):
    o = vec(
        hawk.math.minimum(x, y),
        hawk.math.maximum(x, y),
        abs(x - y),
        x**2.0 + y,
        hawk.math.atan2(x, y),
        hawk.math.hypot(x, y),
        hawk.math.floor(x * 3.0) + hawk.math.ceil(y * 3.0),
        hawk.math.tanh(x) * hawk.math.cos(y) - hawk.math.log(1.0 + x * x),
    )
    b = vec(
        where((x < y) & (y > 0.0), 1.0, 0.0),
        where((x >= y) | (a == 0.0), 1.0, 0.0),
        where(~(x != y), 1.0, 0.0),
        where(x <= a, x / y, -x),
    )


def test_operators_and_comparisons_are_bit_identical_to_the_host_build(tmp_path, cache_dir):
    rng = np.random.default_rng(23)
    x, y = rng.normal(size=N), np.abs(rng.normal(size=N)) + 0.1
    art = export(operators, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, psc_x=x, psc_y=y, uniforms={"uni_a": 0.25})
    hawk.build([operators], tmp_path / "h", targets=("host",), options={"host.profile": "native"}, cache_dir=cache_dir)
    b, o = O.run(tmp_path / "h", "operators", N, x=x, y=y, a=0.25)
    assert status == 0
    for field, host in (("mut_o", o), ("mut_b", b)):
        assert held[field].tobytes() == np.asarray(host).tobytes(), field
    assert np.array_equal(held["mut_o"][0], np.minimum(x, y)) and np.array_equal(held["mut_o"][1], np.maximum(x, y))
    assert np.allclose(held["mut_o"][4], np.arctan2(x, y), rtol=1e-14)


@hawk.kernel
def geometry(v: Vector[3], u: Vector[3], q: hawk.Quat, s: Scalar, w: Mutable[Vector[3]], r: Mutable[Vector[3]], t: Mutable[hawk.Quat]):
    w = hawk.math.cross(v, u) * hawk.math.rsqrt(1.0 + s * s)
    r = hawk.math.quat_rotate(q, v) + hawk.math.sign(s)
    t = hawk.math.quat_mul(q, hawk.math.quat_conj(q)) + hawk.math.quat_recip(q) * v[1]


def test_cross_quaternion_rsqrt_component_and_sign_are_bit_identical_to_the_host_build(tmp_path, cache_dir):
    rng = np.random.default_rng(31)
    v, u, q, s = rng.normal(size=(3, N)), rng.normal(size=(3, N)), rng.normal(size=(4, N)), rng.normal(size=N)
    art = export(geometry, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, vin_v=v, vin_u=u, vin_q=q, psc_s=s)
    hawk.build([geometry], tmp_path / "h", targets=("host",), options={"host.profile": "native"}, cache_dir=cache_dir)
    r, t, w = O.run(tmp_path / "h", "geometry", N, v=v, u=u, q=q, s=s)
    assert status == 0
    for field, host in (("mut_w", w), ("mut_r", r), ("mut_t", t)):
        assert held[field].tobytes() == np.asarray(host).tobytes(), field
    assert np.allclose(held["mut_w"], np.cross(v, u, axis=0) / np.sqrt(1.0 + s * s), rtol=1e-14)


def test_the_float32_mode_is_bit_identical_to_the_float32_host_build_and_nothing_is_promoted(tmp_path, cache_dir):
    rng = np.random.default_rng(37)
    x, v, a = np.abs(rng.normal(size=N)), rng.normal(size=(3, N)), 0.3
    art = export(mixed, tmp_path / "c", precision="float32", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, psc_x=x, vin_v=v, uniforms={"uni_a": a})
    hawk.build([mixed], tmp_path / "h", targets=("host",), precision="float32", options={"host.profile": "native"}, cache_dir=cache_dir)
    w, y = O.run(tmp_path / "h", "mixed", N, x=x, v=v, a=a)
    assert status == 0 and held["mut_y"].dtype == np.float32
    assert held["mut_y"].tobytes() == np.asarray(y).tobytes() and held["mut_w"].tobytes() == np.asarray(w).tobytes()
    assert art.report["scalar_mode"] == "float32" and "sinf" in art.report["libm"] and "sin" not in art.report["libm"]
    assert "HAWK_EMBEDDED_TYPES 32" in art.h_path.read_text()


@hawk.kernel
def looped(x: Scalar, v: Vector[3], y: Mutable[Scalar], z: Mutable[Scalar], w: Mutable[Vector[3]]):
    acc = x
    for j in range(8):
        acc = acc * 0.5 + j
    y = acc
    t = x * 8.0
    for _ in range(40):
        if t > 0.1:
            t = t * 0.5
    z = t
    r = v
    for j in range(3):
        for k in range(2):
            r = r * 0.9 + k
    w = r


def test_loops_with_static_trips_are_bit_identical_to_the_host_build_and_counted(tmp_path, cache_dir):
    rng = np.random.default_rng(41)
    x, v = np.abs(rng.normal(size=N)) + 0.2, rng.normal(size=(3, N))
    art = export(looped, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, psc_x=x, vin_v=v)
    hawk.build([looped], tmp_path / "h", targets=("host",), options={"host.profile": "native"}, cache_dir=cache_dir)
    w, y, z = O.run(tmp_path / "h", "looped", N, x=x, v=v)
    assert status == 0
    for field, host in (("mut_y", y), ("mut_z", z), ("mut_w", w)):
        assert held[field].tobytes() == np.asarray(host).tobytes(), field
    acc = x.copy()
    for j in range(8):
        acc = acc * 0.5 + j
    assert np.allclose(held["mut_y"], acc, rtol=1e-14)
    budgets = art.report["budgets"]
    assert [loop["trips"] for loop in budgets["loops"]] == [8, 40, 3 * (1 + 2)] and budgets["max_trips"] == 8 + 40 + 9
    assert budgets["static_bytes"]["carries"] > 0


@hawk.kernel
def counted(x: Scalar, k: hawk.Int32, y: Mutable[Scalar], b: Mutable[Scalar]):
    y = x * hawk.math.floating(k) + 0.5
    b = where(k > 3, x, -x)


def test_an_integer_plane_is_read_as_the_real_of_its_value_and_bit_identical_to_the_host_build(tmp_path, cache_dir):
    rng = np.random.default_rng(43)
    x, k = rng.normal(size=N), rng.integers(-5, 9, size=N).astype(np.int32)
    art = export(counted, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, psc_x=x, psc_k=k)
    hawk.build([counted], tmp_path / "h", targets=("host",), options={"host.profile": "native"}, cache_dir=cache_dir)
    b, y = O.run(tmp_path / "h", "counted", N, x=x, k=k)
    assert status == 0
    assert held["mut_y"].tobytes() == np.asarray(y).tobytes() and held["mut_b"].tobytes() == np.asarray(b).tobytes()
    assert np.array_equal(held["mut_y"], x * k + 0.5)


def _dispatching(strategy):
    @hawk.kernel
    def routed(x: Scalar, kind: Scalar, y: Mutable[Scalar], w: Mutable[Vector[3]]):
        pick = hawk.math.index(kind, 3)
        y = hawk.math.dispatch(pick, [x * 2.0, x + 1.0, sqrt(x)], strategy=strategy)
        w = hawk.math.dispatch(pick, [vec(x, x, x), vec(1.0, 2.0, 3.0) * x, vec(x, 0.0, -x)], strategy=strategy)

    return routed


@pytest.mark.parametrize("strategy", ["switch", "predicated"])
def test_dispatch_is_a_select_chain_bit_identical_to_the_host_build(tmp_path, cache_dir, strategy):
    rng = np.random.default_rng(47)
    x, kind = np.abs(rng.normal(size=N)) + 0.1, rng.integers(-1, 5, size=N).astype(np.float64)
    kernel = _dispatching(strategy)
    art = export(kernel, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, psc_x=x, psc_kind=kind)
    hawk.build([kernel], tmp_path / "h", targets=("host",), options={"host.profile": "native"}, cache_dir=cache_dir)
    w, y = O.run(tmp_path / "h", "routed", N, x=x, kind=kind)
    assert status == 0
    assert held["mut_y"].tobytes() == np.asarray(y).tobytes() and held["mut_w"].tobytes() == np.asarray(w).tobytes()
    chosen = np.clip(np.trunc(kind), 0, 2).astype(int)
    assert np.allclose(held["mut_y"], np.choose(chosen, [x * 2.0, x + 1.0, np.sqrt(x)]), rtol=1e-14)


@hawk.kernel
def matrices(a: hawk.Matrix[3, 3], b: hawk.Matrix[3, 3], v: Vector[3], p: Mutable[Vector[3]], q: Mutable[hawk.Matrix[3, 3]],
             r: Mutable[hawk.Matrix[3, 3]], o: Mutable[hawk.Matrix[3, 3]]):
    p = a @ v
    q = a @ b
    r = hawk.math.transpose(a)
    o = hawk.math.outer(v, v + 1.0)


def test_matrix_products_transpose_and_outer_are_bit_identical_to_the_host_build(tmp_path, cache_dir):
    rng = np.random.default_rng(53)
    a, b, v = rng.normal(size=(9, N)), rng.normal(size=(9, N)), rng.normal(size=(3, N))
    art = export(matrices, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, mtx_a=a, mtx_b=b, vin_v=v)
    hawk.build([matrices], tmp_path / "h", targets=("host",), options={"host.profile": "native"}, cache_dir=cache_dir)
    o, p, q, r = O.run(tmp_path / "h", "matrices", N, a=a, b=b, v=v)
    assert status == 0
    for field, host in (("mut_p", p), ("mut_q", q), ("mut_r", r), ("mut_o", o)):
        assert held[field].tobytes() == np.asarray(host).tobytes(), field
    am, bm = a.T.reshape(N, 3, 3), b.T.reshape(N, 3, 3)
    assert np.allclose(held["mut_q"].T.reshape(N, 3, 3), am @ bm, rtol=1e-13)
    assert np.allclose(held["mut_p"], np.einsum("nij,jn->in", am, v), rtol=1e-13)


def test_an_auto_dispatch_counts_the_branch_it_takes_in_its_mix_plane(tmp_path, cache_dir):
    rng = np.random.default_rng(59)
    x, kind = np.abs(rng.normal(size=N)) + 0.1, rng.integers(-1, 5, size=N).astype(np.float64)
    kernel = _dispatching("auto")
    art = export(kernel, tmp_path / "c", cache_dir=cache_dir)
    mixes = [row for row in art.report["interface"] if row["field"].endswith("_mix")]
    counts = {row["field"]: np.zeros(row["shape"], np.uint32) for row in mixes}
    status, held = E.run_c(art, tmp_path, N, psc_x=x, psc_kind=kind, **counts)
    hawk.build([kernel], tmp_path / "h", targets=("host",), options={"host.profile": "native"}, cache_dir=cache_dir)
    w, y = O.run(tmp_path / "h", "routed", N, x=x, kind=kind, dispatch0_mix=np.zeros(3, np.uint32),
                 dispatch1_mix=np.zeros(3, np.uint32))
    assert status == 0
    assert held["mut_y"].tobytes() == np.asarray(y).tobytes() and held["mut_w"].tobytes() == np.asarray(w).tobytes()
    taken = np.clip(np.trunc(kind), 0, 2).astype(int)
    for field in counts:
        assert np.array_equal(counts[field], np.bincount(taken, minlength=3))


@hawk.kernel
def drawn(seed: hawk.Index, counter: hawk.Index, y: Mutable[Scalar]):
    y = hawk.math.random.uniform(seed, counter)


def test_a_counter_based_uniform_draw_is_bit_identical_to_the_host_build_and_in_the_unit_interval(tmp_path, cache_dir):
    rng = np.random.default_rng(41)
    seed, counter = rng.integers(0, 2**30, size=N), rng.integers(0, 2**30, size=N)
    art = export(drawn, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, psc_seed=seed, psc_counter=counter)
    hawk.build([drawn], tmp_path / "h", targets=("host",), options={"host.profile": "native"}, cache_dir=cache_dir)
    host = O.run(tmp_path / "h", "drawn", N, seed=seed, counter=counter)
    assert status == 0 and held["mut_y"].tobytes() == np.asarray(host).tobytes()
    assert ((held["mut_y"] >= 0.0) & (held["mut_y"] < 1.0)).all() and len(set(held["mut_y"].tolist())) == N
