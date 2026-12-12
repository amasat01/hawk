# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A loop body of the C target stores into an element of an output or of a local array, at the loop's own index.

The unit is exported (which compiles it strictly under C99 and C11, warnings denied) and run, and its planes are compared with
the host build's. The independent oracle is NumPy over the same inputs. Every element is one product and one sum of the inputs, so
both builds are held to ``ULPS`` units in the last place of the sum of the absolute terms: the two compile the same operations in
the same order and the bound only allows for a contracted multiply-add on one side.
"""

from __future__ import annotations

import _embedded as E
import _oracle as O
import numpy as np

import hawk
from hawk import Index, Matrix, Mutable, Scalar, Vector
from hawk import math as m
from hawk.embedded import export

N = 17
W = 6
ROWS, COLS = 3, 4
EPS = np.finfo(np.float64).eps
#: The sum of the absolute terms is scaled by this many units in the last place: one product, one sum, and a contracted
#: multiply-add on either side changes each by at most one unit.
ULPS = 4


def _zeros():
    return m.vec(*([0.0] * W))


def _zeros_grid():
    return m.vec(*([0.0] * (ROWS * COLS)))


@hawk.kernel
def squares_into_output(x: Vector[W], out: Mutable[Vector[W]]):
    for k in range(W):
        out[k] = x[k] * x[k] + 1.0


@hawk.kernel
def local_array_then_sum(x: Vector[W], out: Mutable[Scalar]):
    acc = _zeros()
    for k in range(W):
        acc[k] = x[k] * x[k]
    total = 0.0
    for k in range(W):
        total = total + acc[k]
    out = total


@hawk.kernel
def component_sum(x: Vector[W], out: Mutable[Scalar]):
    total = 0.0
    for k in range(W):
        total = total + x[k]
    out = total


@hawk.kernel
def counted_fill(x: Vector[W], n: Index, out: Mutable[Vector[W]]):
    acc = _zeros()
    for k in range(n, max=W):
        acc[k] = x[k] + 1.0
    out = acc


@hawk.kernel
def grid_fill(x: Vector[COLS], out: Mutable[Vector[ROWS * COLS]]):
    acc = _zeros_grid()
    for r in range(ROWS):
        for c in range(COLS):
            acc[r * COLS + c] = x[c] * m.real(r + 1)
    out = acc


@hawk.kernel
def matrix_diagonal(a: Matrix[ROWS, ROWS], out: Mutable[Matrix[ROWS, ROWS]]):
    acc = a
    for k in range(ROWS):
        acc[k, k] = a[k, k] + 2.0
    out = acc


def _host(kernel, directory, cache_dir, given):
    """The host build's planes after one run of ``kernel`` over ``given``."""
    hawk.build([kernel], directory, targets=("host",), options={"host.profile": "native"}, cache_dir=cache_dir)
    loaded = O.load(directory, kernel.name)
    bound = O.planes(loaded, N, given)
    hawk.runtime.run(loaded, base=0, count=N, n_samples=N, **bound)
    return bound


def _within(got, want, scale):
    """Every element of ``got`` is ``want`` to ``ULPS`` units in the last place of that element's sum of absolute terms."""
    assert np.all(np.abs(got - want) <= ULPS * EPS * scale), np.abs(got - want).max()


def _inputs(width, seed):
    return np.random.default_rng(seed).uniform(-2.0, 2.0, size=(N, width))


def test_a_loop_that_stores_each_element_of_an_output_matches_numpy_and_the_host_build(tmp_path, cache_dir):
    x = _inputs(W, 1)
    art = export(squares_into_output, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, vin_x=x.T)
    host = _host(squares_into_output, tmp_path / "h", cache_dir, {"x": x.T})
    want = x * x + 1.0
    assert status == 0
    got = held["mut_out"].T
    _within(got, want, x * x + 1.0)
    _within(got, np.asarray(host["out"]).T, x * x + 1.0)


def test_a_local_array_filled_in_one_loop_and_summed_in_another_matches_numpy_and_the_host_build(tmp_path, cache_dir):
    x = _inputs(W, 2)
    art = export(local_array_then_sum, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, vin_x=x.T)
    host = _host(local_array_then_sum, tmp_path / "h", cache_dir, {"x": x.T})
    assert status == 0
    # W squares added in order: each partial sum adds one unit in the last place of its size
    scale = W * (x * x).sum(axis=1)
    _within(held["mut_out"], (x * x).sum(axis=1), scale)
    _within(held["mut_out"], np.asarray(host["out"]), scale)


def test_a_loop_counted_at_run_time_stores_only_the_trips_it_runs_up_to_its_stated_maximum(tmp_path, cache_dir):
    x = _inputs(W, 3)
    n = np.random.default_rng(4).integers(-2, W + 3, size=N).astype(np.int32)
    art = export(counted_fill, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, vin_x=x.T, psc_n=n)
    host = _host(counted_fill, tmp_path / "h", cache_dir, {"x": x.T, "n": n})
    trips = np.clip(n, 0, W)
    want = np.where(np.arange(W)[None, :] < trips[:, None], x + 1.0, 0.0)
    assert status == 0
    assert (trips == 0).any() and (trips == W).any()
    _within(held["mut_out"].T, want, np.abs(x) + 1.0)
    _within(held["mut_out"].T, np.asarray(host["out"]).T, np.abs(x) + 1.0)


def test_a_nested_loop_stores_each_element_of_a_local_grid_at_its_row_and_column(tmp_path, cache_dir):
    x = _inputs(COLS, 5)
    art = export(grid_fill, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, vin_x=x.T)
    host = _host(grid_fill, tmp_path / "h", cache_dir, {"x": x.T})
    want = np.einsum("nc,r->nrc", x, np.arange(1.0, ROWS + 1)).reshape(N, ROWS * COLS)
    assert status == 0
    _within(held["mut_out"].T, want, np.abs(want))
    _within(held["mut_out"].T, np.asarray(host["out"]).T, np.abs(want))


def test_a_loop_adds_to_the_diagonal_of_a_local_matrix_at_two_run_time_indices(tmp_path, cache_dir):
    a = np.random.default_rng(6).uniform(-2.0, 2.0, size=(N, ROWS, ROWS))
    flat = a.reshape(N, ROWS * ROWS).T
    art = export(matrix_diagonal, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, mtx_a=flat)
    host = _host(matrix_diagonal, tmp_path / "h", cache_dir, {"a": flat})
    want = a + 2.0 * np.eye(ROWS)
    assert status == 0
    got = held["mut_out"].T.reshape(N, ROWS, ROWS)
    _within(got, want, np.abs(want))
    _within(got, np.asarray(host["out"]).T.reshape(N, ROWS, ROWS), np.abs(want))


def _reverse(kernel, wrt, directory, cache_dir, cotangent, **given):
    """The C unit's and the host build's planes after one run of the reverse of ``kernel`` over ``given`` and the cotangent
    plane ``bar_out``; the gradient plane ``bar_<wrt>`` starts at zero in both."""
    reverse = hawk.Kernel(f"{kernel.name}_reverse", hawk.diff.vjp(kernel, wrt=(wrt,)))
    art = export(reverse, directory / "c", cache_dir=cache_dir)
    shaped = {**given, "bar_out": cotangent}
    fields = {row["field"].split("_", 1)[1]: row["field"] for row in art.report["interface"] if row["role"] != "mutable"}
    # a plane the reverse does not read (a value that does not enter the gradient) has no field in its unit
    status, held = E.run_c(art, directory, N, **{fields[name]: plane for name, plane in shaped.items() if name in fields})
    hawk.build([kernel, reverse], directory / "h", targets=("host",), options={"host.profile": "native"}, cache_dir=cache_dir)
    loaded = O.load(directory / "h", reverse.name)
    bound = O.planes(loaded, N, shaped)
    hawk.runtime.run(loaded, base=0, count=N, n_samples=N, **bound)
    assert status == 0
    return held[f"mut_bar_{wrt}"], np.asarray(bound[f"bar_{wrt}"])


def test_the_reverse_of_a_loop_that_stores_each_element_adds_each_trips_cotangent_at_its_element(tmp_path, cache_dir):
    x, bar = _inputs(W, 7), _inputs(W, 8)
    got, host = _reverse(squares_into_output, "x", tmp_path, cache_dir, bar.T, x=x.T)
    # d(x^2 + 1)/dx = 2x, one product and one sum per element
    _within(got.T, 2.0 * x * bar, np.abs(2.0 * x * bar))
    _within(got.T, host.T, np.abs(2.0 * x * bar))


def test_the_reverse_of_a_loop_counted_at_run_time_adds_only_the_trips_it_ran(tmp_path, cache_dir):
    x, bar = _inputs(W, 9), _inputs(W, 10)
    n = np.random.default_rng(11).integers(-2, W + 3, size=N).astype(np.int32)
    got, host = _reverse(counted_fill, "x", tmp_path, cache_dir, bar.T, x=x.T, n=n)
    trips = np.clip(n, 0, W)
    want = np.where(np.arange(W)[None, :] < trips[:, None], bar, 0.0)
    assert (trips == 0).any() and (trips == W).any()
    _within(got.T, want, np.abs(bar))
    _within(got.T, host.T, np.abs(bar))


def test_a_loop_that_reads_each_component_of_a_vector_sums_it_like_numpy_and_the_host_build(tmp_path, cache_dir):
    x = _inputs(W, 12)
    art = export(component_sum, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, vin_x=x.T)
    host = _host(component_sum, tmp_path / "h", cache_dir, {"x": x.T})
    assert status == 0
    # W terms added in order: each partial sum adds one unit in the last place of its size
    scale = W * np.abs(x).sum(axis=1)
    _within(held["mut_out"], x.sum(axis=1), scale)
    _within(held["mut_out"], np.asarray(host["out"]), scale)


def test_the_reverse_of_that_sum_adds_the_cotangent_at_every_component(tmp_path, cache_dir):
    x, bar = _inputs(W, 13), np.random.default_rng(14).uniform(-2.0, 2.0, size=N)
    got, host = _reverse(component_sum, "x", tmp_path, cache_dir, bar, x=x.T)
    want = np.repeat(bar[:, None], W, axis=1)
    _within(got.T, want, np.abs(want))
    _within(got.T, host.T, np.abs(want))
