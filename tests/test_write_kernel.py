# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``hawk.write_kernel`` writes a kernel as C++ that ``hawk.raise_kernel`` raises back into the same IR.

The oracle of every row is the IR digest of the original kernel: written, raised again, the digest must be unchanged.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pytest
from _written import run_lanes

import hawk
import hawk.math as m
from hawk import HawkError, Mutable, Param, Scalar, Vector, _ir
from hawk.artifact import build_bundle

SOURCES = pathlib.Path(__file__).parent / "data" / "raised"
BUILD = {
    "entry": str(SOURCES / "entry.cpp"),
    "roots": [str(SOURCES)],
    "include": [str(SOURCES)],
}


@hawk.kernel
def magnitude_authored(x: Scalar, y: Scalar, out: Mutable[Scalar]):
    out = m.sqrt(x * x + y * y) + m.abs(x - y)


@hawk.kernel
def clamped_authored(v: Scalar, limit: Param, out: Mutable[Scalar]):
    r = v * 2.0
    if v > limit:
        r = limit + v * 0.5
    else:
        r = r - limit
    out = r


@hawk.kernel
def tile_authored(x: Scalar, y: Mutable[Scalar]):
    with hawk.group(lanes=8) as g:
        t = g.scratch("t", Scalar)
        t[g.rank] = m.sqrt(x)
        own = t[g.rank]
        y = own / g.sum(own, order="tree")


@hawk.kernel
def group_vector_authored(p: Vector[3], y: Mutable[Scalar]):
    with hawk.group(lanes=8) as g:
        y = m.norm(g.sum(p * 2.0))


@hawk.kernel
def group_vector_scratch_authored(p: Vector[3], y: Mutable[Scalar]):
    with hawk.group(lanes=8) as g:
        t = g.scratch("t", Vector[3])
        t[g.rank] = p * p
        g.barrier()
        y = m.norm(g.sum(t.at(g.rank + 1, edge="wrap")))


@hawk.kernel
def winners_authored(
    x: Scalar,
    low: Mutable[Scalar],
    low_at: Mutable[Scalar],
    high: Mutable[Scalar],
    high_at: Mutable[Scalar],
):
    low, low_at = hawk.min(x, with_index=True)
    high, high_at = hawk.max(x, with_index=True)


@hawk.kernel
def group_exclusive_authored(x: Scalar, y: Mutable[Scalar]):
    with hawk.group(lanes=8) as g:
        y = g.scan(x, exclusive=True)


@hawk.kernel
def vectors_authored(x: Vector[3], y: Mutable[Vector[3]]):
    y = x * 2.0


@hawk.kernel
def negated_authored(x: Vector[3], y: Mutable[Vector[3]]):
    y = -x


def _raised_from_text(text: str, name: str, folder: pathlib.Path) -> hawk.Kernel:
    """Raise the kernel ``name`` from a header holding ``text``, through an entry file that includes it."""
    (folder / "written.h").write_text(text)
    (folder / "entry.cpp").write_text('#include "written.h"\n')
    build = {
        "entry": str(folder / "entry.cpp"),
        "roots": [str(folder)],
        "include": [str(folder)],
    }
    return hawk.raise_kernel(build, name)


def test_a_raised_kernel_written_and_raised_again_has_its_digest(tmp_path):
    original = hawk.raise_kernel(BUILD, "tests::magnitude")
    text = hawk.write_kernel(original)
    again = _raised_from_text(text, original.name, tmp_path)
    assert _ir.digest(again.walk) == _ir.digest(original.walk)


@pytest.mark.parametrize(
    "kernel",
    [
        magnitude_authored,
        clamped_authored,
        tile_authored,
        group_vector_authored,
        group_vector_scratch_authored,
        group_exclusive_authored,
        vectors_authored,
        negated_authored,
    ],
    ids=[
        "math calls",
        "a select",
        "a group of lanes",
        "a vector summed over a group",
        "a vector held in group scratch",
        "an exclusive group scan",
        "a vector stored whole",
        "a negated vector",
    ],
)
def test_a_kernel_authored_in_hawk_is_written_as_cxx_and_raised_to_its_digest(
    kernel, tmp_path
):
    text = hawk.write_kernel(kernel)
    assert f"inline void {kernel.name}(" in text
    again = _raised_from_text(text, kernel.name, tmp_path)
    assert _ir.digest(again.walk) == _ir.digest(kernel.walk)


def test_a_sampled_table_read_is_written_as_the_sample_member_and_raised_to_its_digest(
    tmp_path,
):
    build = {**BUILD, "entry": str(SOURCES / "derivative_entry.cpp")}
    original = hawk.raise_kernel(build, "tests::tableSample")
    text = hawk.write_kernel(original)
    for filter_, edge in (
        ("linear", "wrap"),
        ("linear", "clamp"),
        ("linear", "zero"),
        ("nearest", "clamp"),
    ):
        assert (
            f"table.sample(position, aether::filter::{filter_}, aether::edge::{edge})"
            in text
        )
    again = _raised_from_text(text, original.name, tmp_path)
    assert _ir.digest(again.walk) == _ir.digest(original.walk)


def test_only_a_kernel_is_written():
    with pytest.raises(HawkError, match="a kernel is required, not str"):
        hawk.write_kernel("tests::magnitude")


def test_a_vector_held_in_group_scratch_is_written_with_its_item_type_and_runs_as_numpy(tmp_path):
    text = hawk.write_kernel(group_vector_scratch_authored)
    assert "scratch<aether::Item<aether::Real, 3>>" in text
    lanes = 16
    p = np.random.default_rng(20261209).normal(size=(3, lanes))
    out = run_lanes(text, group_vector_scratch_authored.name, {"p": p}, lanes, tmp_path, group_lanes=8)
    # Each lane sums, over its group of eight, the squares of the vectors its right neighbours stored, wrapping in the group.
    squares = (p * p).T.reshape(2, 8, 3)
    want = np.repeat(np.linalg.norm(squares.sum(axis=1), axis=1), 8)
    np.testing.assert_allclose(out["y"], want, rtol=1e-13)


def test_the_winner_of_a_run_is_written_as_argmin_and_argmax_and_runs_as_numpy(
    tmp_path, cache_dir
):
    text = hawk.write_kernel(winners_authored)
    assert "aether::argmin(x)" in text and "aether::argmax(x)" in text
    again = _raised_from_text(text, winners_authored.name, tmp_path)
    assert _ir.digest(again.walk) == _ir.digest(winners_authored.walk)
    bundle = build_bundle(
        [again], tmp_path / "bundle", targets=("host",), cache_dir=cache_dir, options={"host.profile": "native"}
    )
    # A tie for both extremes (the lowest lane wins) and a NaN lane that never wins; then a plane of nothing but NaN,
    # which has no winner and the lane n.
    x = np.array([np.nan, 3.0, -2.0, 7.0, -2.0, 7.0, 1.0])
    for plane, want in (
        (x, (np.nanmin(x), np.nanargmin(x), np.nanmax(x), np.nanargmax(x))),
        (np.full(5, np.nan), (np.nan, 5, np.nan, 5)),
    ):
        cells = {name: np.full(1, -1.0) for name in ("low", "low_at", "high", "high_at")}
        bound = hawk.plan(hawk.load(bundle.directory, winners_authored.name)).bind(x=plane, **cells)
        bound.launch()
        bound.wait()
        np.testing.assert_array_equal(
            [cells[name][0] for name in ("low", "low_at", "high", "high_at")], want
        )


@hawk.kernel
def index_as_value(x: Scalar, out: Mutable[Scalar]):
    total = 0.0
    for i in range(6):
        weight = m.real(i) * x + i * 0.5
        if i >= 2:
            weight = weight + x
        total = total + weight * weight
    out = total


@hawk.kernel
def index_pair_as_value(x: Scalar, out: Mutable[Scalar]):
    total = 0.0
    for i in range(4):
        for j in range(3):
            total = total + (m.real(i) - j) * x
    out = total


def _index_as_value_reference(x):
    """The sum over i < 6 of the square of ``i x + i / 2`` (plus ``x`` from i = 2 on), and its slope in x, from NumPy."""
    i = np.arange(6)[None]
    bump = np.where(i >= 2, 1.0, 0.0)
    weight = (i + bump) * x[:, None] + i * 0.5
    return (weight**2).sum(axis=1), (2 * weight * (i + bump)).sum(axis=1)


@pytest.mark.parametrize("mode", ["primal", "jvp", "vjp"])
def test_a_counted_loop_that_reads_its_index_as_a_real_is_written_raised_to_its_digest_and_runs_as_numpy(
    mode, tmp_path
):
    from hawk.diff import jvp, vjp

    derived = {
        "primal": index_as_value,
        "jvp": jvp(index_as_value, wrt=("x",)),
        "vjp": vjp(index_as_value, wrt=("x",)),
    }[mode]
    text = hawk.write_kernel(derived, name="index_value")
    twin = derived if mode == "primal" else hawk.Kernel("index_value", derived)
    assert _ir.digest(_raised_from_text(text, "index_value", tmp_path).walk) == _ir.digest(twin.walk)
    x = np.array([-1.5, -0.3, 0.0, 0.7, 2.0])
    value, slope = _index_as_value_reference(x)
    inputs = {
        "primal": {"x": x},
        "jvp": {"x": x, "dot_x": np.ones_like(x)},
        "vjp": {"x": x, "bar_out": np.ones_like(x)},
    }[mode]
    want, plane = {"primal": (value, "out"), "jvp": (slope, "dot_out"), "vjp": (slope, "bar_x")}[mode]
    got = run_lanes(text, "index_value", inputs, len(x), tmp_path)[plane]
    # Six terms of a square of values under 20, each a few roundings: a relative 64 * 2**-53 of the largest term, six times.
    bound = 64 * 2.0**-53 * np.maximum(np.abs(want), 1.0) * 6
    assert np.all(np.abs(got - want) <= bound), (got, want)


@pytest.mark.parametrize("mode", ["primal", "jvp", "vjp"])
def test_a_nested_counted_loop_that_reads_both_indices_as_reals_is_written_and_raised_to_its_digest(
    mode, tmp_path
):
    from hawk.diff import jvp, vjp

    derived = {
        "primal": index_pair_as_value,
        "jvp": jvp(index_pair_as_value, wrt=("x",)),
        "vjp": vjp(index_pair_as_value, wrt=("x",)),
    }[mode]
    text = hawk.write_kernel(derived, name="index_pair")
    twin = derived if mode == "primal" else hawk.Kernel("index_pair", derived)
    assert _ir.digest(_raised_from_text(text, "index_pair", tmp_path).walk) == _ir.digest(twin.walk)
    # The sum of (i - j) x over i < 4 and j < 3 is 6 x (3 * (0 + 1 + 2 + 3) - 4 * (0 + 1 + 2)), so the slope is 6.
    x = np.array([-1.5, 0.0, 2.0])
    inputs = {"primal": {"x": x}, "jvp": {"x": x, "dot_x": np.ones(3)}, "vjp": {"x": x, "bar_out": np.ones(3)}}[mode]
    want, plane = {"primal": (6 * x, "out"), "jvp": (np.full(3, 6.0), "dot_out"), "vjp": (np.full(3, 6.0), "bar_x")}[mode]
    got = run_lanes(text, "index_pair", inputs, 3, tmp_path)[plane]
    assert np.all(np.abs(got - want) <= 64 * 2.0**-53 * 12 * np.maximum(np.abs(want), 1.0)), (got, want)
