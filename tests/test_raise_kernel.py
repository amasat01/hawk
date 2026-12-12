# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Kernels written in native C++ and raised by ``hawk.raise_kernel``, against the same kernels authored in hawk.

Every raised kernel has an authored twin: the two have one IR digest and run to the same values, and the values are checked
against a NumPy reference written in the test. The C++ sources are in ``tests/data/raised``.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

import hawk
import hawk.math as m
from hawk import (
    HawkError,
    Index,
    Mutable,
    Param,
    Scalar,
    Table,
    Terminated,
    Vector,
    WideOut,
    _ir,
)
from hawk.trace.decl import Grid
from hawk.diff import jvp, vjp
from hawk.raising import _planes
from hawk.trace.kernel import Kernel

SOURCES = pathlib.Path(__file__).parent / "data" / "raised"
BUILD = {
    "entry": str(SOURCES / "entry.cpp"),
    "roots": [str(SOURCES)],
    "include": [str(SOURCES)],
}
N = 64
RNG = np.random.default_rng(20261203)
#: Positive and well apart, so a square root and an absolute value are smooth at every sample.
X = RNG.uniform(1.0, 2.0, N)
Y = RNG.uniform(-3.0, -2.0, N)
V = RNG.uniform(1.0, 9.0, N)


@hawk.kernel
def scaled(x: Scalar, y: Scalar, k: Param, out: Mutable[Scalar]):
    out = k * x * y + x - 0.5 * y


@hawk.kernel
def clamped(v: Scalar, limit: Param, out: Mutable[Scalar]):
    r = v * 2.0
    if v > limit:
        r = limit + v * 0.5
    else:
        r = r - limit
    out = r


@hawk.kernel
def newton(v: Scalar, out: Mutable[Scalar]):
    root = v
    for i in range(8):
        root = 0.5 * (root + v / root)
        if m.abs(root * root - v) < 1e-12:
            break
    out = root


@hawk.kernel
def magnitude(x: Scalar, y: Scalar, out: Mutable[Scalar]):
    out = m.sqrt(x * x + y * y) + m.abs(x - y)


def _raised(name: str) -> Kernel:
    return hawk.raise_kernel(BUILD, f"tests::{name}")


#: name -> (authored twin, the arguments of a call, the NumPy reference of ``out``, its relative tolerance).
#: The tolerance of the straight cases is the rounding of at most eight operations, 8 * 2**-53 < 1e-15, taken as 1e-14.
#: A Newton iteration stops when the residual of the square is under 1e-12, so the root is within 1e-12 / (2 * sqrt(v))
#: <= 5e-13 of the square root, and 1e-11 absolute covers it.
CASES = {
    "scaled": (
        scaled,
        {"x": X, "y": Y, "k": 1.5},
        lambda a: a["k"] * a["x"] * a["y"] + a["x"] - 0.5 * a["y"],
        1e-14,
    ),
    "clamped": (
        clamped,
        {"v": V, "limit": 4.0},
        lambda a: np.where(
            a["v"] > a["limit"], a["limit"] + 0.5 * a["v"], 2.0 * a["v"] - a["limit"]
        ),
        1e-14,
    ),
    "newton": (newton, {"v": V}, lambda a: np.sqrt(a["v"]), 1e-11),
    "magnitude": (
        magnitude,
        {"x": X, "y": Y},
        lambda a: np.sqrt(a["x"] ** 2 + a["y"] ** 2) + np.abs(a["x"] - a["y"]),
        1e-14,
    ),
}


@pytest.mark.parametrize("name", CASES)
def test_a_raised_kernel_has_the_digest_and_the_values_of_its_authored_twin(name):
    twin, arguments, reference, tolerance = CASES[name]
    raised = _raised(name)
    assert _ir.digest(raised.walk) == _ir.digest(twin.walk)
    got = raised(**arguments)
    assert np.array_equal(got, twin(**arguments))
    np.testing.assert_allclose(
        got, reference(arguments), rtol=tolerance, atol=tolerance
    )


def _derived(make, kernel: Kernel, wrt) -> Kernel:
    return Kernel(f"{kernel.name}_{make.__name__}", make(kernel, wrt=wrt))


def test_the_derivatives_of_a_raised_kernel_are_the_twins_and_match_central_differences():
    raised, twin = _raised("magnitude"), magnitude
    wrt = ("x", "y")
    tangent = {"dot_x": RNG.uniform(-1.0, 1.0, N), "dot_y": RNG.uniform(-1.0, 1.0, N)}
    cotangent = RNG.uniform(-1.0, 1.0, N)
    primal = {"x": X, "y": Y}
    forward = _derived(jvp, raised, wrt)(**primal, **tangent)
    reverse = _derived(vjp, raised, wrt)(**primal, bar_out=cotangent)
    assert np.array_equal(forward, _derived(jvp, twin, wrt)(**primal, **tangent))
    twin_reverse = _derived(vjp, twin, wrt)(**primal, bar_out=cotangent)
    assert reverse.keys() == twin_reverse.keys() == {"bar_x", "bar_y"}
    for plane in reverse:
        assert np.array_equal(reverse[plane], twin_reverse[plane])

    # The central difference (f(a + h) - f(a - h)) / 2h of this kernel, with h = 1e-5 and x - y of every sample over 3
    # (away from the kink of abs): it errs by h**2 / 6 * |f'''| <= 1e-10 * 1 (the third derivative of sqrt(x*x + y*y) is under 1 when
    # the radius is over 2) plus rounding, 2**-53 * |f| / h <= 1.1e-16 * 9 / 1e-5 = 1e-10. The bound 1e-8 keeps a 100-fold margin.
    h, bound = 1e-5, 1e-8

    def difference(shift):
        return (
            raised(x=X + h * shift["x"], y=Y + h * shift["y"])
            - raised(x=X - h * shift["x"], y=Y - h * shift["y"])
        ) / (2 * h)

    along = difference({"x": tangent["dot_x"], "y": tangent["dot_y"]})
    np.testing.assert_allclose(forward, along, rtol=0, atol=bound)
    # Samples do not interact, so the vjp of sample i is the cotangent times the partial derivative of sample i.
    for name in wrt:
        unit = {plane: np.full(N, float(plane == name)) for plane in wrt}
        np.testing.assert_allclose(
            reverse[f"bar_{name}"], cotangent * difference(unit), rtol=0, atol=bound
        )


def test_the_mapping_and_the_response_file_give_the_same_kernel(tmp_path):
    response = tmp_path / "build.rsp"
    response.write_text(
        "\n".join(
            [
                "--entry",
                BUILD["entry"],
                "--root",
                *BUILD["roots"],
                *(f"-I{folder}" for folder in BUILD["include"]),
            ]
        )
        + "\n"
    )
    from_file = hawk.raise_kernel(response, "tests::scaled")
    assert _ir.digest(from_file.walk) == _ir.digest(_raised("scaled").walk)
    assert _ir.digest(from_file.walk) == _ir.digest(scaled.walk)


def test_the_library_states_what_it_refuses_in_its_own_words():
    with pytest.raises(
        HawkError, match="tests::absent is not defined in a project file"
    ):
        hawk.raise_kernel(BUILD, "tests::absent")
    with pytest.raises(
        HawkError, match="the request names cxx, which the library supplies itself"
    ) as named:
        hawk.raise_kernel({**BUILD, "cxx": "/usr/bin/c++"}, "tests::scaled")
    assert named.value.code == "bad_request"
    unbounded = {**BUILD, "entry": str(SOURCES / "unbounded_entry.cpp")}
    with pytest.raises(
        HawkError,
        match="a `while` without `aether::bounded\\(condition, bound\\)` is left; state its bound",
    ):
        hawk.raise_kernel(unbounded, "tests::unbounded")


def test_a_raised_kernel_is_an_ordinary_kernel_built_and_run_for_the_default_target():
    raised = _raised("scaled")
    assert type(raised) is type(scaled)
    plan = hawk.deploy(raised)
    out = np.zeros(N)
    hawk.run(plan, x=X, y=Y, k=1.5, out=out)
    np.testing.assert_allclose(out, 1.5 * X * Y + X - 0.5 * Y, rtol=1e-14)


@hawk.kernel
def table_clamped(row: Index, table: Table[Scalar], x: Scalar, y: Mutable[Scalar]):
    y = table.at(row) * x + table.at(row + 1)


@hawk.kernel
def table_sample(
    position: Scalar,
    table: Table[Scalar],
    wrapped: Mutable[Scalar],
    clamped: Mutable[Scalar],
    zeroed: Mutable[Scalar],
    nearest: Mutable[Scalar],
):
    wrapped = table.sample(position, filter="linear", edge="wrap")
    clamped = table.sample(position, filter="linear", edge="clamp")
    zeroed = table.sample(position, filter="linear", edge="zero")
    nearest = table.sample(position, filter="nearest", edge="clamp")


@hawk.kernel
def dot_and_gap(a: Vector[3], b: Vector[3], gain: Param, y: Mutable[Scalar]):
    y = gain * m.dot(a, b) + m.norm(a - b)


def test_a_kernel_with_a_lookup_table_is_raised_to_the_digest_of_its_authored_twin():
    build = {**BUILD, "entry": str(SOURCES / "derivative_entry.cpp")}
    raised = hawk.raise_kernel(build, "tests::tableClamped")
    assert _ir.digest(raised.walk) == _ir.digest(table_clamped.walk)
    length = 12
    # Rows below, inside and above the table: the clamp rule reads the edge entry.
    row = np.array([-3, 0, 5, 10, 11, 14], dtype=np.int32)
    table, x = RNG.uniform(-1.0, 1.0, length), RNG.uniform(1.0, 2.0, row.size)
    got = raised(row=row, table=table, x=x)
    assert np.array_equal(got, table_clamped(row=row, table=table, x=x))
    reference = (
        table[np.clip(row, 0, length - 1)] * x + table[np.clip(row + 1, 0, length - 1)]
    )
    np.testing.assert_allclose(got, reference, rtol=1e-14, atol=1e-14)


def test_a_sampled_table_read_is_raised_to_the_digest_of_its_authored_twin_and_runs_to_numpy():
    build = {**BUILD, "entry": str(SOURCES / "derivative_entry.cpp")}
    raised = hawk.raise_kernel(build, "tests::tableSample")
    assert _ir.digest(raised.walk) == _ir.digest(table_sample.walk)
    length = 12
    nodes = np.arange(length)
    # Inside the table, on its nodes and on the halves between them, and past both ends.
    position = np.concatenate(
        [
            RNG.uniform(-4.0, length + 3.0, 100),
            np.arange(-3, length + 3),
            np.arange(-3, length + 3) + 0.5,
        ]
    )
    table = RNG.uniform(-1.0, 1.0, length)
    got = raised(position=position, table=table)
    assert got.keys() == table_sample(position=position, table=table).keys()
    for plane, value in got.items():
        assert np.array_equal(
            value, table_sample(position=position, table=table)[plane]
        )
    # The oracle is NumPy's own interpolation. Each result is two products and a sum of table entries under 1 in
    # magnitude, 4 roundings at most, so 4 * 2**-53 < 1e-15 off it, taken as 1e-14.
    padded = np.concatenate([[0.0], table, [0.0]])
    reference = {
        "clamped": np.interp(position, nodes, table),
        "wrapped": np.interp(position, nodes, table, period=length),
        "zeroed": np.interp(
            position, np.arange(-1, length + 1), padded, left=0.0, right=0.0
        ),
        "nearest": table[np.clip(np.floor(position + 0.5).astype(int), 0, length - 1)],
    }
    for plane, want in reference.items():
        np.testing.assert_allclose(got[plane], want, rtol=1e-14, atol=1e-14)


def test_a_kernel_with_vector_planes_is_raised_to_the_digest_of_its_authored_twin():
    build = {**BUILD, "entry": str(SOURCES / "derivative_entry.cpp")}
    raised = hawk.raise_kernel(build, "tests::dotAndGap")
    assert _ir.digest(raised.walk) == _ir.digest(dot_and_gap.walk)
    a, b = RNG.uniform(1.0, 2.0, (3, N)), RNG.uniform(-2.0, -1.0, (3, N))
    got = raised(a=a, b=b, gain=1.5)
    assert np.array_equal(got, dot_and_gap(a=a, b=b, gain=1.5))
    reference = 1.5 * np.sum(a * b, axis=0) + np.linalg.norm(a - b, axis=0)
    np.testing.assert_allclose(got, reference, rtol=1e-14, atol=1e-14)


@hawk.kernel
def scatter_totals(key: Index, value: Scalar, bins: WideOut[Scalar]):
    hawk.scatter(bins, edge="unchecked")[key] += value


def test_a_kernel_that_scatters_is_raised_to_the_digest_of_its_authored_twin():
    build = {**BUILD, "entry": str(SOURCES / "derivative_entry.cpp")}
    raised = hawk.raise_kernel(build, "tests::scatterTotals")
    assert _ir.digest(raised.walk) == _ir.digest(scatter_totals.walk)
    bins = 5
    key = RNG.integers(0, bins, N).astype(np.int32)
    value = RNG.uniform(-1.0, 1.0, N)
    got, twin = np.zeros(bins), np.zeros(bins)
    raised(key=key, value=value, bins=got)
    scatter_totals(key=key, value=value, bins=twin)
    assert np.array_equal(got, twin)
    # The sums of at most N values below one in magnitude, in any order: N * 2**-53 each, taken as N * 1e-16 absolute.
    reference = np.zeros(bins)
    np.add.at(reference, key, value)
    np.testing.assert_allclose(got, reference, rtol=0, atol=N * 1e-16)


@hawk.kernel
def run_total_shifted(x: Scalar, f: Mutable[Scalar]):
    f = hawk.sum(x) + 1.0


def test_a_per_run_value_is_raised_to_the_digest_of_its_authored_twin_and_runs_to_numpy():
    build = {**BUILD, "entry": str(SOURCES / "derivative_entry.cpp")}
    raised = hawk.raise_kernel(build, "tests::runTotalShifted")
    assert _ir.digest(raised.walk) == _ir.digest(run_total_shifted.walk)
    got, twin = np.zeros(1), np.zeros(1)
    hawk.deploy(raised).run(x=X, f=got)
    hawk.deploy(run_total_shifted).run(x=X, f=twin)
    assert np.array_equal(got, twin)
    # one sum of N values between one and two, rounded in the library's pairwise order: within N * 2**-53 relative of NumPy's
    np.testing.assert_allclose(got, X.sum() + 1.0, rtol=N * 2.0**-53, atol=0)


def test_a_written_per_run_value_raises_back_to_the_digest_of_its_kernel(tmp_path):
    text = hawk.write_kernel(run_total_shifted)
    (tmp_path / "written.h").write_text(text)
    (tmp_path / "entry.cpp").write_text('#include "written.h"\n')
    build = {"entry": str(tmp_path / "entry.cpp"), "roots": [str(tmp_path)], "include": [str(tmp_path)]}
    again = hawk.raise_kernel(build, run_total_shifted.name)
    assert _ir.digest(again.walk) == _ir.digest(run_total_shifted.walk)


@hawk.kernel
def run_vector_shifted(v: Vector[3], f: Mutable[Vector[3]]):
    f = hawk.sum(v) * 2.0


def test_a_per_run_value_of_rank_one_is_refused_by_name_where_it_is_written():
    with pytest.raises(HawkError, match="stores a value of rank above zero, which the author text has no spelling for"):
        hawk.write_kernel(run_vector_shifted)


@hawk.kernel
def group_along_axis(lane: Grid["row", "col":4], x: Scalar, y: Mutable[Scalar]):  # noqa: F821 axis labels
    with hawk.group(over=("col",)) as g:
        y = m.where(g.any(x > 0.5), g.max(x), 0.0)


@hawk.kernel
def finish_above(x: Scalar, y: Mutable[Scalar], terminated: Terminated):
    y = x * 2.0
    terminated = y > 3.0


def test_a_group_along_an_axis_is_raised_to_the_digest_of_its_authored_twin():
    build = {**BUILD, "entry": str(SOURCES / "derivative_entry.cpp")}
    raised = hawk.raise_kernel(build, "tests::groupAlongAxis")
    assert _ir.digest(raised.walk) == _ir.digest(group_along_axis.walk)
    x = RNG.uniform(0.0, 1.0, (3, 4))
    got, twin = np.zeros_like(x), np.zeros_like(x)
    raised(x=x, y=got)
    group_along_axis(x=x, y=twin)
    assert np.array_equal(got, twin)
    peak = np.where(
        (x > 0.5).any(axis=1, keepdims=True), x.max(axis=1, keepdims=True), 0.0
    )
    assert np.array_equal(got, np.broadcast_to(peak, x.shape))


def test_an_exclusive_group_scan_written_in_cpp_runs_to_the_numpy_prefix_sums(tmp_path):
    """A group scan that leaves each lane's own value out, raised from C++ and built, against NumPy.

    Oracle: ``cumsum`` of each group of eight lanes less the lanes' own values, which no kernel of the library computes.
    The sums add one value at a time in lane order, so each lane is within seven roundings of the sum of magnitudes.
    """
    (tmp_path / "before.h").write_text(
        '#pragma once\n#include "aether/expr/Assign.h"\n#include "aether/group/Group.h"\n'
        '#include "aether/raise/real.h"\nnamespace before {\n'
        "inline void k(aether::PerSample<aether::Real> x, aether::Mutable<aether::Real> y) {\n"
        "    aether::Group g = aether::group(aether::lanes(8));\n"
        "    y = g.scan(x, aether::exclusive);\n}\n}\n"
    )
    (tmp_path / "entry.cpp").write_text('#include "before.h"\n')
    build = {
        "entry": str(tmp_path / "entry.cpp"),
        "roots": [str(tmp_path)],
        "include": [str(tmp_path)],
    }
    raised = hawk.raise_kernel(build, "before::k")
    rows = RNG.normal(size=(4, 8))
    got = np.zeros(rows.size)
    raised(x=rows.ravel(), y=got)
    want = (np.cumsum(rows, axis=1) - rows).ravel()
    limit = 7 * np.finfo(np.float64).eps * np.abs(rows).sum(axis=1).max()
    assert np.max(np.abs(got - want)) <= limit
    assert got[0] == 0.0 and got[8] == 0.0


def test_a_kernel_with_a_terminated_mask_is_raised_to_the_digest_of_the_step_of_its_authored_twin():
    build = {**BUILD, "entry": str(SOURCES / "derivative_entry.cpp")}
    raised = hawk.raise_kernel(build, "tests::finishAbove")
    # An authored kernel with a mask repeats its body until every sample is finished; the raised kernel is the body.
    assert _ir.digest(raised.walk) == _ir.digest(finish_above.one_step.walk)
    x = np.linspace(0.0, 3.0, N)
    got, mask = np.zeros(N), np.zeros(N, dtype=bool)
    raised(x=x, y=got, terminated=mask)
    np.testing.assert_allclose(got, 2.0 * x, rtol=1e-15)
    assert np.array_equal(mask, 2.0 * x > 3.0)


def test_the_plane_report_is_read_in_every_form_the_library_states_it():
    planes = _planes(
        "plane_in a f64 3 -\nplane_in row index - -\nlookup table f64 - dyn\nuniform k f64\nmutable n i32"
    )
    assert [(p.form, p.ttype.shape, p.ttype.dtype) for p in planes.values()][:3] == [
        ("in", (3,), "f64"),
        ("in", (), "i32"),
        ("table", (), "f64"),
    ]
    assert _planes("mutable b f64 3x3 -")["b"].ttype.shape == (3, 3)
    assert _planes("plane_out bins f64 - -")["bins"].form == "wide_out"


@pytest.mark.parametrize(
    ("line", "sentence"),
    [
        ("axis row", "the plane report line 'axis row' is not an axis line"),
        (
            "terminated t i32",
            "the plane report line 'terminated t i32' is not one hawk reads",
        ),
        (
            "wide_in bins f64 - -",
            "the plane report line 'wide_in bins f64 - -' is not one hawk reads",
        ),
        ("lookup t f64 - -", "states the extent '-', wrong for the role 'lookup'"),
        ("plane_in a f32 - -", "has the type 'f32'"),
    ],
)
def test_a_plane_report_line_hawk_does_not_read_is_refused_by_name(line, sentence):
    with pytest.raises(HawkError, match=sentence):
        _planes(line)


def test_every_raise_call_works_in_a_folder_of_its_own(monkeypatch):
    """Two calls for one kernel never share the folder the library builds in, and each folder is gone after its call.

    Oracle: the folders the library is asked to work in, seen at the door. Two test processes raising one kernel at the
    same time wrote the same program file and one of them failed.
    """
    import hawk.raising as raising

    real = raising.backends.serving
    seen = []

    class Watched:
        def __init__(self, backend):
            self._aerie = backend

        def raise_kernels(self, asked):
            seen.append((asked["out"], pathlib.Path(asked["out"]).is_dir()))
            return self._aerie.raise_kernels(asked)

    monkeypatch.setattr(
        raising.backends, "serving", lambda target: Watched(real(target))
    )
    for _ in range(2):
        _raised("scaled")
    (first, first_there), (second, second_there) = seen
    assert first != second
    assert first_there and second_there
    assert not pathlib.Path(first).exists() and not pathlib.Path(second).exists()
