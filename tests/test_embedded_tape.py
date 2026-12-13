# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The taping twin of a stepped kernel, and an integer counter, on the C target.

The twin keeps a count of the steps each sample has applied (a written plane of the unit's integer) and a row of the state
each step read (a tape plane). Both are compared with the host build run on the same inputs, which is the independent
reference: the two are serial and evaluate in the same order, so every real is equal bit for bit, and the counts are exact
integers that no rounding touches.
"""

from __future__ import annotations

import _embedded as E
import _oracle as O
import numpy as np

import hawk
from hawk import runtime
from hawk import Index, Int32, Mutable, Param, Scalar, Terminated
from hawk.diff.tape import tape
from hawk.embedded import export

N = 17
WINDOW = 4
STEPS = 7
DT = 0.0625


@hawk.kernel(steps=1)
def oscillator(dt: Param, t_final: Scalar, terminated: Terminated, x: Mutable[Scalar], v: Mutable[Scalar], t: Mutable[Scalar]):
    v_start = v
    a = -x
    v = v_start + dt * a
    x = x + dt * v_start
    tn = t + dt
    t = tn
    terminated = tn >= t_final


def _inputs():
    """The state of N samples, and a stop time that ends each sample after its own number of steps."""
    rng = np.random.default_rng(11)
    stops = DT * (1 + np.arange(N) % STEPS) - 0.5 * DT
    return {"x": rng.normal(size=N), "v": rng.normal(size=N), "t": np.zeros(N), "t_final": stops}


def _host_run(twin, directory, cache_dir, given, steps, tape_on=1):
    """The host build of ``twin`` launched ``steps`` times over the state; ``{plane: array}`` at the end."""
    hawk.build([twin], directory, targets=("host",), options={"host.profile": "native"}, cache_dir=cache_dir)
    kernel = O.load(directory, twin.name)
    bound = O.planes(kernel, N, {**given, "terminated": np.zeros(N, bool), "finished_count": np.zeros(1, np.uint32),
                                  "dt": DT, "tape_on": tape_on})
    for _ in range(steps):
        runtime.run(kernel, base=0, count=N, n_samples=N, **bound)
    return bound


def _c_run(art, directory, given, steps, tape_on=1):
    """The exported unit called ``steps`` times, the planes carried from call to call."""
    carried = {f"mut_{k}": given[k] for k in ("x", "v", "t")}
    carried["psc_t_final"] = given["t_final"]
    for _ in range(steps):
        status, held = E.run_c(art, directory, N, uniforms={"uni_dt": DT, "uni_tape_on": tape_on}, strict=True, **carried)
        assert status == 0
        carried = {**held, "psc_t_final": given["t_final"]}
    return held


def test_the_taping_twin_exports_builds_as_strict_c11_and_matches_the_host_build(tmp_path, cache_dir):
    twin = tape(oscillator, WINDOW)
    art = export(twin, tmp_path / "c", cache_dir=cache_dir)
    assert {"mut_applied_steps": "i32", "uni_tape_on": "i32"}.items() <= {r["field"]: r["dtype"] for r in art.report["interface"]}.items()
    given = _inputs()
    want = _host_run(twin, tmp_path / "h", cache_dir, {k: v.copy() for k, v in given.items()}, STEPS)
    got = _c_run(art, tmp_path, {k: v.copy() for k, v in given.items()}, STEPS)
    assert got["mut_applied_steps"].dtype == np.int64
    np.testing.assert_array_equal(got["mut_applied_steps"], want["applied_steps"])
    assert got["out_tape"].tobytes() == np.asarray(want["tape"]).tobytes()
    for plane in ("x", "v", "t"):
        assert got[f"mut_{plane}"].tobytes() == np.asarray(want[plane]).tobytes()


def test_the_header_states_the_counter_and_the_switch_as_integers_beside_the_real_planes(tmp_path, cache_dir):
    art = export(tape(oscillator, WINDOW), tmp_path, cache_dir=cache_dir)
    header = " ".join(art.h_path.read_text().split())
    assert "int64_t* mut_applied_steps;" in header and "int64_t uni_tape_on;" in header
    assert "hawk_real_t* mut_x;" in header and "hawk_real_t* out_tape;" in header


def test_a_twin_with_its_switch_off_counts_the_same_steps_and_never_writes_the_tape(tmp_path, cache_dir):
    twin = tape(oscillator, WINDOW)
    art = export(twin, tmp_path / "c", cache_dir=cache_dir)
    given = _inputs()
    want = _host_run(twin, tmp_path / "h", cache_dir, {k: v.copy() for k, v in given.items()}, STEPS, tape_on=0)
    got = _c_run(art, tmp_path, {k: v.copy() for k, v in given.items()}, STEPS, tape_on=0)
    np.testing.assert_array_equal(got["mut_applied_steps"], want["applied_steps"])
    assert not got["out_tape"].any() and not np.asarray(want["tape"]).any()


@hawk.kernel
def index_division(a: Index, b: Index, y: Mutable[Index]):
    y = a / b


@hawk.kernel
def integer_uniform(s: Param[Int32], y: Mutable[Int32]):
    y = s * 3


def test_a_written_index_plane_holds_the_quotient_the_host_build_and_numpy_give(tmp_path, cache_dir):
    rng = np.random.default_rng(2)
    a, b = rng.integers(-50, 50, N), rng.integers(1, 9, N)
    art = export(index_division, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, strict=True, psc_a=a, psc_b=b)
    hawk.build([index_division], tmp_path / "h", targets=("host",), options={"host.profile": "native"}, cache_dir=cache_dir)
    host = O.run_kernel(O.load(tmp_path / "h", "index_division"), N, a=a, b=b)
    assert status == 0 and held["mut_y"].dtype == np.int64
    np.testing.assert_array_equal(held["mut_y"], np.asarray(host))
    np.testing.assert_array_equal(held["mut_y"], np.sign(a) * (np.abs(a) // b))  # an index division truncates toward zero


def test_an_integer_uniform_is_passed_by_value_as_the_unit_integer(tmp_path, cache_dir):
    art = export(integer_uniform, tmp_path / "c", cache_dir=cache_dir)
    assert "int64_t uni_s;" in " ".join(art.h_path.read_text().split())
    status, held = E.run_c(art, tmp_path, N, strict=True, uniforms={"uni_s": 7})
    assert status == 0
    np.testing.assert_array_equal(held["mut_y"], np.full(N, 21))
