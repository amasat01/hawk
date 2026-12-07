# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Loops that can be left early or run a counted number of trips, finishing kernels and steps, on the C target.

The C unit is compared with hawk's host build byte for byte (both are serial and spell the same evaluation order) and with a
plain Python reference of the same stop rule as the independent oracle.
"""

from __future__ import annotations

import math

import _embedded as E
import _oracle as O
import numpy as np
import pytest

import hawk
import hawk.diff
from hawk import Index, Mutable, Param, Scalar, Terminated
from hawk import math as m
from hawk.embedded import export

N = 23
CAP = 12


def _host(kernel, directory, cache_dir):
    """The host build of ``kernel``, loaded."""
    hawk.build([kernel], directory, targets=("host",), options={"host.profile": "native"}, cache_dir=cache_dir)
    return O.load(directory, kernel.name)


@hawk.kernel
def ignite(x: Scalar, g: Scalar, lim: Scalar, tau: Mutable[Scalar], y: Mutable[Scalar]):
    s = x
    t = 0.0
    r = -1.0
    for _k in range(CAP):
        s = m.sin(g * s) + s * 1.2
        t = t + 0.1
        if s > lim:
            r = t + 0.25 * s
            break
    tau = r
    y = s


@hawk.kernel
def trips(x: Scalar, g: Scalar, tol: Scalar, n: Mutable[Scalar], e_out: Mutable[Scalar]):
    e = x
    count = -1.0
    for k in range(CAP):
        e = e * g
        if e < tol:
            count = 1.0 * k
            break
    n = count
    e_out = e


@hawk.kernel
def head_break(x: Scalar, lim: Scalar, y: Mutable[Scalar], c: Mutable[Scalar]):
    acc = x
    cnt = 0.0
    for _j in range(CAP):
        if acc > lim:
            break
        acc = acc * 1.5 + 0.1
        cnt = cnt + 1.0
    y = acc
    c = cnt


def test_a_break_in_the_middle_of_the_body_is_bit_identical_to_the_host_build(tmp_path, cache_dir):
    rng = np.random.default_rng(5)
    x, g, lim = rng.normal(size=N), np.full(N, 0.8), np.abs(rng.normal(size=N)) + 0.5
    art = export(ignite, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, psc_x=x, psc_g=g, psc_lim=lim)
    tau, y = O.run_kernel(_host(ignite, tmp_path / "h", cache_dir), N, x=x, g=g, lim=lim)
    assert status == 0
    assert held["mut_tau"].tobytes() == tau.tobytes() and held["mut_y"].tobytes() == y.tobytes()
    reference = []
    for xi, gi, li in zip(x, g, lim, strict=True):
        s, t, r = xi, 0.0, -1.0
        for _ in range(CAP):
            s = math.sin(gi * s) + s * 1.2
            t = t + 0.1
            if s > li:
                r = t + 0.25 * s
                break
        reference.append((r, s))
    assert np.allclose(held["mut_tau"], [r for r, _ in reference], rtol=1e-13)
    assert np.allclose(held["mut_y"], [s for _, s in reference], rtol=1e-13)
    assert art.report["budgets"]["max_trips"] == CAP


def test_a_break_that_records_its_trip_is_bit_identical_to_the_host_build(tmp_path, cache_dir):
    rng = np.random.default_rng(6)
    x, g, tol = np.abs(rng.normal(size=N)) + 1.0, np.full(N, 0.7), np.full(N, 0.05)
    art = export(trips, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, psc_x=x, psc_g=g, psc_tol=tol)
    e_out, n = O.run_kernel(_host(trips, tmp_path / "h", cache_dir), N, x=x, g=g, tol=tol)
    assert status == 0
    assert held["mut_n"].tobytes() == n.tobytes() and held["mut_e_out"].tobytes() == e_out.tobytes()
    assert len(set(held["mut_n"])) > 3


def test_a_break_before_any_work_is_bit_identical_to_the_host_build(tmp_path, cache_dir):
    rng = np.random.default_rng(7)
    x, lim = rng.uniform(0.0, 3.0, size=N), np.full(N, 2.0)
    art = export(head_break, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, psc_x=x, psc_lim=lim)
    c, y = O.run_kernel(_host(head_break, tmp_path / "h", cache_dir), N, x=x, lim=lim)
    assert status == 0
    assert held["mut_y"].tobytes() == y.tobytes() and held["mut_c"].tobytes() == c.tobytes()
    assert (held["mut_c"] == 0).any() and (held["mut_c"] > 0).any()


K = 6


@hawk.kernel
def powers(x: Scalar, n: Index, y: Mutable[Scalar]):
    s = 1.0
    for _k in range(n, max=K):
        s = s * x + 0.5
    y = s


@hawk.kernel
def powers_open(x: Scalar, n: Index, y: Mutable[Scalar]):
    s = 1.0
    for _k in range(n):
        s = s * x + 0.5
    y = s


def test_a_loop_counted_at_run_time_runs_its_count_held_to_the_stated_maximum(tmp_path, cache_dir):
    rng = np.random.default_rng(8)
    x, n = rng.uniform(0.5, 1.5, size=N), rng.integers(-3, K + 5, size=N).astype(np.int32)
    art = export(powers, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, psc_x=x, psc_n=n)
    kernel = _host(powers, tmp_path / "h", cache_dir)
    bound = O.planes(kernel, N, {"x": x, "n": n})
    hawk.runtime.run(kernel, base=0, count=N, n_samples=N, **bound)
    y = O.returned(kernel, bound)
    assert status == 0
    assert held["mut_y"].tobytes() == y.tobytes()
    reference = []
    for xi, ni in zip(x, n, strict=True):
        s = 1.0
        for _ in range(max(0, min(int(ni), K))):
            s = s * xi + 0.5
        reference.append(s)
    assert np.allclose(held["mut_y"], reference, rtol=1e-13)


def test_a_loop_with_no_stated_maximum_is_refused_by_name(tmp_path, cache_dir):
    with pytest.raises(hawk.errors.HawkError, match="no loop without a stated maximum trip count"):
        export(powers_open, tmp_path / "c", cache_dir=cache_dir)


@hawk.kernel(steps=1)
def osc(dt: Param, t_final: Scalar, terminated: Terminated, x: Mutable[Scalar], v: Mutable[Scalar], t: Mutable[Scalar]):
    v_start = v
    a = -x
    v = v_start + dt * a
    x = x + dt * v_start
    tn = t + dt
    t = tn
    terminated = tn >= t_final


@hawk.kernel
def stop_only(t: Scalar, t_final: Param, terminated: Terminated):
    terminated = t >= t_final


STEPS = 6
DT = 0.25


def test_a_finishing_kernel_sets_its_mask_and_counts_each_newly_finished_sample_like_the_host_build(tmp_path, cache_dir):
    rng = np.random.default_rng(9)
    x, v, t = rng.normal(size=N), rng.normal(size=N), rng.uniform(0.0, 0.5, size=N)
    t_final = rng.uniform(0.6, 1.4, size=N)
    art = export(osc, tmp_path / "c", cache_dir=cache_dir)
    kernel = _host(osc, tmp_path / "h", cache_dir)
    # every fifth sample is finished before the first step: it is skipped and never counted
    mask_c, mask_h = np.zeros(N, np.uint8), np.zeros(N, bool)
    mask_c[::5] = mask_h[::5] = True
    count_c, count_h = np.zeros(1, np.uint32), np.zeros(1, np.uint32)
    planes_c = {"mut_x": x.copy(), "mut_v": v.copy(), "mut_t": t.copy(), "psc_t_final": t_final,
                "trm_terminated": mask_c, "lut_finished_count": count_c}
    planes_h = O.planes(kernel, N, {"x": x.copy(), "v": v.copy(), "t": t.copy(), "t_final": t_final, "dt": DT,
                                    "terminated": mask_h, "finished_count": count_h})
    for _ in range(STEPS):
        status, _ = E.run_c(art, tmp_path, N, uniforms={"uni_dt": DT}, **planes_c)
        assert status == 0
        hawk.runtime.run(kernel, base=0, count=N, n_samples=N, **planes_h)
    for field, name in (("mut_x", "x"), ("mut_v", "v"), ("mut_t", "t")):
        assert planes_c[field].tobytes() == planes_h[name].tobytes(), name
    assert mask_c.astype(bool).tobytes() == mask_h.tobytes() and count_c[0] == count_h[0] > 0
    # NumPy reference of the stop rule
    rx, rv, rt, done = x.copy(), v.copy(), t.copy(), np.zeros(N, bool)
    done[::5] = True
    newly = 0
    for _ in range(STEPS):
        live = ~done
        rv_new = np.where(live, rv + DT * -rx, rv)
        rx = np.where(live, rx + DT * rv, rx)
        rv = rv_new
        rt = np.where(live, rt + DT, rt)
        finished = live & (rt >= t_final)
        newly += int(finished.sum())
        done |= finished
    assert np.allclose(planes_c["mut_x"], rx, rtol=1e-13) and np.array_equal(mask_c.astype(bool), done)
    assert count_c[0] == newly


def test_a_kernel_that_only_finishes_writes_nothing_but_its_mask_and_the_counter(tmp_path, cache_dir):
    rng = np.random.default_rng(10)
    t = rng.uniform(0.0, 2.0, size=N)
    art = export(stop_only, tmp_path / "c", cache_dir=cache_dir)
    mask, count = np.zeros(N, np.uint8), np.zeros(1, np.uint32)
    status, _ = E.run_c(art, tmp_path, N, psc_t=t, trm_terminated=mask, lut_finished_count=count, uniforms={"uni_t_final": 1.0})
    assert status == 0
    assert np.array_equal(mask.astype(bool), t >= 1.0) and count[0] == (t >= 1.0).sum()
    directions = {row["field"]: row["dir"] for row in art.report["interface"]}
    assert directions["trm_terminated"] == "inout" and directions["lut_finished_count"] == "inout"


def test_steps_of_a_finishing_kernel_are_bit_identical_to_the_host_build(tmp_path, cache_dir):
    rng = np.random.default_rng(11)
    x, v, t = rng.normal(size=N), rng.normal(size=N), rng.uniform(0.0, 0.5, size=N)
    t_final = rng.uniform(1.0, 2.0, size=N)
    four = hawk.steps(osc, 4)
    art = export(four, tmp_path / "c", cache_dir=cache_dir)
    kernel = _host(four, tmp_path / "h", cache_dir)
    mask_c, mask_h = np.zeros(N, np.uint8), np.zeros(N, bool)
    count_c, count_h = np.zeros(1, np.uint32), np.zeros(1, np.uint32)
    planes_c = {"mut_x": x.copy(), "mut_v": v.copy(), "mut_t": t.copy(), "psc_t_final": t_final,
                "trm_terminated": mask_c, "lut_finished_count": count_c}
    planes_h = O.planes(kernel, N, {"x": x.copy(), "v": v.copy(), "t": t.copy(), "t_final": t_final, "dt": DT,
                                    "terminated": mask_h, "finished_count": count_h})
    status, _ = E.run_c(art, tmp_path, N, uniforms={"uni_dt": DT}, **planes_c)
    hawk.runtime.run(kernel, base=0, count=N, n_samples=N, **planes_h)
    assert status == 0 and count_c[0] == count_h[0]
    for field, name in (("mut_x", "x"), ("mut_v", "v"), ("mut_t", "t")):
        assert planes_c[field].tobytes() == planes_h[name].tobytes(), name


TRIPS = 24


@hawk.kernel
def relaxing(x: Scalar, g: Scalar, y: Mutable[Scalar]):
    s = x
    for _k in range(TRIPS):
        s = m.sin(g * s) + 0.9 * s
    y = s


def test_the_reverse_of_a_loop_reads_each_trips_carried_value_back_from_its_tape(tmp_path, cache_dir):
    rng = np.random.default_rng(51)
    x, g, bar = rng.uniform(0.5, 1.5, N), rng.uniform(0.2, 0.8, N), rng.normal(size=N)
    reverse = hawk.Kernel("relaxing_reverse", hawk.diff.vjp(relaxing, wrt=("x", "g")))
    art = export(reverse, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, psc_x=x, psc_g=g, psc_bar_y=bar)
    assert status == 0
    # the oracle is the adjoint recurrence in NumPy over its own forward trace: the tape held in an array of trips
    tape, s = [], x.copy()
    for _ in range(TRIPS):
        tape.append(s)
        s = np.sin(g * s) + 0.9 * s
    adjoint, bar_g = bar.copy(), np.zeros(N)
    for s in reversed(tape):
        bar_g += adjoint * np.cos(g * s) * s
        adjoint = adjoint * (g * np.cos(g * s) + 0.9)
    # the contraction keeps the trips' rounding from growing: each of them is within a few ulps of the library's sin and cos
    assert np.allclose(held["mut_bar_x"], adjoint, rtol=1e-12, atol=0.0)
    assert np.allclose(held["mut_bar_g"], bar_g, rtol=1e-12, atol=0.0)


@hawk.kernel
def accumulating(table: hawk.Table[Scalar], x: Scalar, y: Mutable[Scalar]):
    s = x
    for k in range(TRIPS):
        s = s * 0.9 + table.at(k)
    y = s


def test_the_reverse_of_a_loop_adds_into_the_tables_adjoint_inside_each_trip(tmp_path, cache_dir):
    rng = np.random.default_rng(52)
    table, x, bar = rng.normal(size=TRIPS), rng.normal(size=N), rng.normal(size=N)
    reverse = hawk.Kernel("accumulating_reverse", hawk.diff.vjp(accumulating, wrt=("table", "x")))
    art = export(reverse, tmp_path / "c", cache_dir=cache_dir)
    bar_table = np.zeros(TRIPS)
    status, held = E.run_c(art, tmp_path, N, lut_table=table, psc_x=x, psc_bar_y=bar, wout_bar_table=bar_table)
    assert status == 0
    # y = 0.9^T x + sum_k 0.9^(T-1-k) table[k], so the adjoint of table[k] is 0.9^(T-1-k) times the sum of the samples' cotangents,
    # each rounded once in the sum over N terms: NumPy's exact weights are the oracle, held to N * eps of the magnitudes
    weights = 0.9 ** (TRIPS - 1 - np.arange(TRIPS))
    assert np.all(np.abs(bar_table - weights * bar.sum()) <= 2 * N * np.finfo(np.float64).eps * weights * np.abs(bar).sum())
    assert np.allclose(held["mut_bar_x"], 0.9**TRIPS * bar, rtol=1e-12, atol=0.0)
