# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The derivative of a kernel raised from C++ is written back as C++ that raises again and runs.

Per kernel family and per mode (forward, reverse) a row checks the written text three ways: it raises again to the IR
digest of the derivative it was written from; built natively as a normal build of the library it gives, on fixed
inputs, the values of hawk's own run of that derivative within a rounding bound derived in the row; and it agrees with
central differences of the primal kernel within a truncation bound derived in the row.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pytest
from _written import raised_from_text, rounding_bound, run_samples

import hawk
from hawk import _ir
from hawk.diff import jvp, vjp
from hawk.trace.kernel import Kernel

SOURCES = pathlib.Path(__file__).parent / "data" / "raised"
RNG = np.random.default_rng(20261204)
N = 64
GROUP = 8
#: Step of the central differences, shared by every row.
H = 1e-5


def _raised(entry: str, name: str) -> Kernel:
    build = {
        "entry": str(SOURCES / entry),
        "roots": [str(SOURCES)],
        "include": [str(SOURCES)],
    }
    return hawk.raise_kernel(build, f"tests::{name}")


def _written(kernel: Kernel, make, wrt, name: str, folder: pathlib.Path):
    """The derivative ``make(kernel, wrt)``, its written text, and the digest check of the text raised again."""
    derived = make(kernel, wrt=wrt)
    text = hawk.write_kernel(derived, name=name)
    assert f"inline void {name}(" in text
    again = raised_from_text(text, name, folder)
    assert _ir.digest(again.walk) == _ir.digest(Kernel(name, derived).walk)
    return Kernel(name, derived), text


def _central(kernel: Kernel, primal: dict, shift: dict) -> np.ndarray:
    """The central difference ``(f(a + h s) - f(a - h s)) / 2h`` of ``kernel``'s one output along ``shift``."""
    plus = {k: v + H * shift[k] if k in shift else v for k, v in primal.items()}
    minus = {k: v - H * shift[k] if k in shift else v for k, v in primal.items()}
    return (kernel(**plus) - kernel(**minus)) / (2 * H)


def _agree(got, want, bound, what):
    worst = float(np.max(np.abs(np.asarray(got) - np.asarray(want))))
    assert worst <= bound, (
        f"{what}: worst difference {worst:.3g} over the bound {bound:.3g}"
    )


# Family 1: scalar math with a select. magnitude(x, y) = sqrt(x*x + y*y) + abs(x - y).
X = RNG.uniform(1.0, 2.0, N)
Y = RNG.uniform(-3.0, -2.0, N)
SCALAR_PRIMAL = {"x": X, "y": Y}
#: The central difference of this kernel errs by h**2 / 6 * |f'''| <= 1e-10 (the third derivative of sqrt(x*x + y*y) is
#: under 1 where the radius is over 2, and abs is linear away from x = y, which is at least 3 apart) plus rounding,
#: 2**-53 * |f| / h <= 1.1e-16 * 9 / 1e-5 = 1e-10; the bound 1e-8 keeps a 100-fold margin.
SCALAR_TRUNCATION = 1e-8


def test_the_forward_derivative_of_scalar_math_with_a_select_is_written_and_runs(
    tmp_path,
):
    magnitude = _raised("entry.cpp", "magnitude")
    derived, text = _written(magnitude, jvp, ("x", "y"), "magnitude_forward", tmp_path)
    tangent = {"dot_x": RNG.uniform(-1.0, 1.0, N), "dot_y": RNG.uniform(-1.0, 1.0, N)}
    inputs = {**SCALAR_PRIMAL, **tangent}
    native = run_samples(text, "magnitude_forward", inputs, N, tmp_path)["dot_out"]
    # The text has 17 operations; every term is under 5 (a sum of four products of at most 2 or 3, 10 in all, times
    # 0.5 / sqrt(x*x + y*y) <= 0.23, plus a difference of tangents of at most 2).
    _agree(native, derived(**inputs), rounding_bound(17, 5.0), "native against hawk")
    _agree(
        native,
        _central(
            magnitude, SCALAR_PRIMAL, {"x": tangent["dot_x"], "y": tangent["dot_y"]}
        ),
        SCALAR_TRUNCATION,
        "native against central differences",
    )


def test_the_reverse_derivative_of_scalar_math_with_a_select_is_written_and_runs(
    tmp_path,
):
    magnitude = _raised("entry.cpp", "magnitude")
    derived, text = _written(magnitude, vjp, ("x", "y"), "magnitude_reverse", tmp_path)
    inputs = {**SCALAR_PRIMAL, "bar_out": RNG.uniform(-1.0, 1.0, N)}
    native = run_samples(text, "magnitude_reverse", inputs, N, tmp_path)
    run = derived(**inputs)
    # The text has at most 12 operations on terms under 3 (the cotangent is under 1, so are the sign and
    # 0.5 / sqrt(x*x + y*y) <= 0.23, and x or y is at most 3).
    for plane in ("bar_x", "bar_y"):
        _agree(
            native[plane],
            run[plane],
            rounding_bound(12, 3.0),
            f"{plane}: native against hawk",
        )
        # Samples do not interact: the vjp of a sample is the cotangent times the partial derivative of that sample.
        unit = {name: np.full(N, float(plane == f"bar_{name}")) for name in ("x", "y")}
        _agree(
            native[plane],
            inputs["bar_out"] * _central(magnitude, SCALAR_PRIMAL, unit),
            SCALAR_TRUNCATION,
            f"{plane}: native against central differences",
        )


# Family 4: a group kernel. shareOfSquares(x) = x*x / (the sum of x*x over the eight lanes of its group).
GX = RNG.uniform(1.0, 2.0, N)
GROUP_PRIMAL = {"x": GX}
#: The share is a ratio of two quadratics in the step t of the shift x + t * d (|d| <= 1, x >= 1): the numerator is under
#: 4, the denominator (a sum of eight squares) between 8 and 32, so |f'''| <= 50; the central difference errs by
#: h**2 / 6 * 50 <= 9e-10 plus rounding 2**-53 / h = 1.1e-11. The bound 1e-8 keeps a 10-fold margin.
GROUP_TRUNCATION = 1e-8


def test_the_forward_derivative_of_a_group_kernel_is_written_and_runs_through_the_launcher(
    tmp_path,
):
    share = _raised("derivative_entry.cpp", "shareOfSquares")
    derived, text = _written(share, jvp, ("x",), "share_forward", tmp_path)
    inputs = {**GROUP_PRIMAL, "dot_x": RNG.uniform(-1.0, 1.0, N)}
    native = run_samples(text, "share_forward", inputs, N, tmp_path, group_lanes=GROUP)[
        "dot_y"
    ]
    # 24 operations (two sums of seven additions among them) on terms under 3: 2 * x * dot_x / sum <= 0.5 and
    # share * sum(2 * x * dot_x) / sum <= 0.5 * 32 / 8 = 2; the sum of the tangent terms stays under 32 before it is
    # divided by a sum of at least 8 twice.
    _agree(native, derived(**inputs), rounding_bound(24, 3.0), "native against hawk")
    _agree(
        native,
        _central(share, GROUP_PRIMAL, {"x": inputs["dot_x"]}),
        GROUP_TRUNCATION,
        "native against central differences",
    )


def test_the_reverse_derivative_of_a_group_kernel_is_written_and_runs_through_the_launcher(
    tmp_path,
):
    share = _raised("derivative_entry.cpp", "shareOfSquares")
    derived, text = _written(share, vjp, ("x",), "share_reverse", tmp_path)
    inputs = {**GROUP_PRIMAL, "bar_y": RNG.uniform(-1.0, 1.0, N)}
    native = run_samples(text, "share_reverse", inputs, N, tmp_path, group_lanes=GROUP)[
        "bar_x"
    ]
    # 24 operations on terms under 3: the cotangent per sample is under 1 / 8 + 8 * 0.5 / 8 = 0.63, so the result is
    # under 2.5 and the partial sums of the group under 0.5.
    _agree(native, derived(**inputs), rounding_bound(24, 3.0), "native against hawk")
    # The lanes of a group interact: the adjoint of a direction d is the sum over lanes of bar_x * d, which the
    # central difference gives as the sum over samples of the cotangent times the change of the output along d.
    direction = RNG.uniform(-1.0, 1.0, N)
    adjoint = (native * direction).reshape(-1, GROUP).sum(axis=1)
    difference = (
        (inputs["bar_y"] * _central(share, GROUP_PRIMAL, {"x": direction}))
        .reshape(-1, GROUP)
        .sum(axis=1)
    )
    _agree(adjoint, difference, GROUP_TRUNCATION, "native against central differences")


# Families 2 and 3: a table read with edge rules, and a vector kernel; both take view planes. The C++ kernels are in
# derivative_kernels.h: `tableClamped` and `tableRead` (a row under clamp and the next under wrap), `vectorComponents`
# and `dotAndGap`.
TABLE_LENGTH = 12
#: Rows well inside the table, so that no read needs an edge rule.
TABLE_ROWS = RNG.integers(1, TABLE_LENGTH - 2, N).astype(np.int32)
TABLE = RNG.uniform(-1.0, 1.0, TABLE_LENGTH)
TABLE_PRIMAL = {"row": TABLE_ROWS, "table": TABLE, "x": X}


def _forward_raised(entry, name, wrt, primal, tangent, folder, *, samples=N):
    """Raise ``name`` from C++, write its forward derivative, and run the written text.

    Returns hawk's run of the derivative, the values of the written text built natively, and the central differences
    of the primal along the tangent.
    """
    kernel = _raised(entry, name)
    derived, text = _written(kernel, jvp, wrt, f"{name}_forward", folder)
    inputs = {**primal, **tangent}
    native = run_samples(text, f"{name}_forward", inputs, samples, folder)["dot_y"]
    shift = {plane: tangent[f"dot_{plane}"] for plane in wrt}
    return derived(**inputs), native, _central(kernel, primal, shift)


def test_the_forward_derivative_of_a_table_read_is_written_and_runs(tmp_path):
    tangent = {
        "dot_x": RNG.uniform(-1.0, 1.0, N),
        "dot_table": RNG.uniform(-1.0, 1.0, TABLE_LENGTH),
    }
    run, native, central = _forward_raised(
        "derivative_entry.cpp",
        "tableClamped",
        ("x", "table"),
        TABLE_PRIMAL,
        tangent,
        tmp_path,
    )
    # Four operations on terms under 3 (a table entry or its tangent under 1, x under 2).
    _agree(native, run, rounding_bound(4, 3.0), "native against hawk")
    # The read is bilinear in (x, table), so the central difference has no truncation term (its t**2 part cancels);
    # what is left is rounding: three roundings of values under 3, each over h, 3 * 2**-53 * 3 / 1e-5 = 1e-10.
    _agree(native, central, 1e-9, "native against central differences")


@pytest.mark.parametrize("name", ["tableClamped", "tableRead"])
def test_the_written_table_read_keeps_the_edge_rule_of_the_read_it_came_from(
    name, tmp_path
):
    primal = {
        "row": np.array([-3, 0, 5, 11, 14], dtype=np.int32),
        "table": TABLE,
        "x": np.ones(5),
    }
    tangent = {"dot_x": np.ones(5), "dot_table": np.zeros(TABLE_LENGTH)}
    run, native, _ = _forward_raised(
        "derivative_entry.cpp", name, ("x", "table"), primal, tangent, tmp_path, samples=5
    )
    _agree(native, run, rounding_bound(4, 3.0), "native against hawk")


def test_the_reverse_derivative_of_a_table_read_is_written_with_the_edge_rule_of_the_read(
    tmp_path,
):
    table_read = _raised("derivative_entry.cpp", "tableClamped")
    derived = vjp(table_read, wrt=("x", "table"))
    text = hawk.write_kernel(derived, name="table_reverse")
    assert "aether::scatter(bar_table, aether::contract::automatic).at(" in text
    assert "aether::edge::clamp" in text
    # Every sample adds its term into the bin of its row: the adjoint of a direction d of the table is the sum over
    # samples of the cotangent times the change of the output along d, which the central difference gives; x is
    # linear in the output, so its adjoint is the cotangent times the central difference along a unit step.
    inputs = {**TABLE_PRIMAL, "bar_y": RNG.uniform(-1.0, 1.0, N)}
    run = Kernel("table_reverse", derived)(**inputs)
    direction = RNG.uniform(-1.0, 1.0, TABLE_LENGTH)
    adjoint = float(np.dot(run["bar_table"], direction))
    difference = float(
        np.dot(
            inputs["bar_y"], _central(table_read, TABLE_PRIMAL, {"table": direction})
        )
    )
    # N products of terms under 1 summed in a bin: rounding of N * 2**-53 each, and the difference is bilinear.
    assert abs(adjoint - difference) <= 1e-8, (adjoint, difference)
    _agree(
        run["bar_x"],
        inputs["bar_y"] * _central(table_read, TABLE_PRIMAL, {"x": np.ones(N)}),
        1e-9,
        "bar_x against central differences",
    )


@pytest.mark.parametrize(
    "wrt",
    [
        ("table",),
        ("x", "table"),
    ],
)
def test_the_reverse_derivative_of_a_table_read_is_written_and_raises_to_its_own_digest(
    wrt, tmp_path
):
    table_read = _raised("derivative_entry.cpp", "tableClamped")
    _written(table_read, vjp, wrt, "table_reverse", tmp_path)


@hawk.kernel
def anySampleStores(key: hawk.Index, value: hawk.Scalar, bins: hawk.WideOut[hawk.Scalar]):
    hawk.scatter(bins, conflict="any")[key] = value


def test_a_store_under_a_conflict_rule_is_refused_naming_the_kernel_and_the_construct():
    with pytest.raises(
        hawk.HawkError,
        match="kernel any_sample: the update of bins with a conflict, edge or reduction rule has no author spelling",
    ):
        hawk.write_kernel(anySampleStores, name="any_sample")


A_VECTORS = RNG.uniform(1.0, 2.0, (3, N))
B_VECTORS = RNG.uniform(-2.0, -1.0, (3, N))
VECTOR_PRIMAL = {"a": A_VECTORS, "b": B_VECTORS, "gain": 1.5}


def test_the_forward_derivative_of_a_vector_kernel_is_written_and_runs(tmp_path):
    tangent = {
        "dot_a": RNG.uniform(-1.0, 1.0, (3, N)),
        "dot_b": RNG.uniform(-1.0, 1.0, (3, N)),
    }
    run, native, central = _forward_raised(
        "derivative_entry.cpp",
        "vectorComponents",
        ("a", "b"),
        VECTOR_PRIMAL,
        tangent,
        tmp_path,
    )
    # The text has 11 operations on terms under 14: a component of a vector or of a tangent is under 2, so a product
    # is under 4 and the gain times a difference of two products under 12.
    _agree(native, run, rounding_bound(11, 14.0), "native against hawk")
    # The kernel is a sum of products of the components, quadratic in the step, so the central difference has no
    # truncation term; the rounding is 3 * 2**-53 * 14 / 1e-5 = 5e-10, and 1e-8 keeps a 20-fold margin.
    _agree(native, central, 1e-8, "native against central differences")


def test_the_forward_derivative_of_a_dot_product_and_a_norm_is_written_and_runs(
    tmp_path,
):
    tangent = {
        "dot_a": RNG.uniform(-1.0, 1.0, (3, N)),
        "dot_b": RNG.uniform(-1.0, 1.0, (3, N)),
    }
    run, native, central = _forward_raised(
        "derivative_entry.cpp",
        "dotAndGap",
        ("a", "b"),
        VECTOR_PRIMAL,
        tangent,
        tmp_path,
    )
    # The text has under 20 operations on terms under 22: a dot-product tangent is under 3 * 2 * 2 = 12, times the
    # gain 1.5 is 18, and the tangent of the norm of a gap (components under 4) is a unit vector times a tangent
    # difference, under 4.
    _agree(native, run, rounding_bound(20, 22.0), "native against hawk")
    # The norm has a third derivative under 2 along a unit step for gaps longer than 3, so the truncation of a central
    # difference is 1e-5**2 * 2 / 6 = 7e-11; its rounding is 3 * 2**-53 * 22 / 1e-5 = 7e-10, and 1e-7 keeps a
    # large margin.
    _agree(native, central, 1e-7, "native against central differences")


def test_the_forward_derivative_of_a_component_sum_is_written_and_runs(tmp_path):
    tangent = {
        "dot_a": RNG.uniform(-1.0, 1.0, (3, N)),
        "dot_b": RNG.uniform(-1.0, 1.0, (3, N)),
    }
    run, native, central = _forward_raised(
        "derivative_entry.cpp",
        "vectorTotals",
        ("a", "b"),
        VECTOR_PRIMAL,
        tangent,
        tmp_path,
    )
    # The text has under 16 operations on terms under 60: a sum of components is under 6 (u) and 12 (u + v at worst),
    # their tangent sums under 3 and 6, so a product term is under 1.5 * 6 * 6 = 54.
    _agree(native, run, rounding_bound(16, 60.0), "native against hawk")
    # The kernel is quadratic in (a, b), so the central difference has no truncation term; the rounding of values
    # under 108 is 3 * 2**-53 * 108 / 1e-5 = 4e-9, and 1e-7 keeps a 25-fold margin.
    _agree(native, central, 1e-7, "native against central differences")


def test_the_reverse_derivative_of_a_vector_kernel_is_written_and_runs(tmp_path):
    kernel = _raised("derivative_entry.cpp", "vectorComponents")
    derived, text = _written(kernel, vjp, ("a", "b"), "vector_reverse", tmp_path)
    inputs = {**VECTOR_PRIMAL, "bar_y": RNG.uniform(-1.0, 1.0, N)}
    zeros = {f"bar_{name}": np.zeros((3, N)) for name in ("a", "b")}
    native = run_samples(text, "vector_reverse", {**inputs, **zeros}, N, tmp_path)
    native = {plane: values.reshape(3, N) for plane, values in native.items()}
    run = derived(**inputs)
    # The text has at most 12 operations on terms under 3: the cotangent is under 1 and a partial derivative is a
    # component of a vector (under 2) or the gain times one (under 3).
    for plane in ("bar_a", "bar_b"):
        _agree(
            native[plane],
            run[plane],
            rounding_bound(12, 3.0),
            f"{plane}: native against hawk",
        )
        # Samples do not interact: component k of the vjp of a sample is the cotangent times the change of the output
        # along the unit step of component k. The kernel is bilinear, so the central difference has no truncation
        # term; its rounding is 3 * 2**-53 * 10 / 1e-5 = 3e-10, and 1e-8 keeps a 30-fold margin.
        for k in range(3):
            unit = np.zeros((3, N))
            unit[k] = 1.0
            shift = {name: unit for name in ("a", "b") if f"bar_{name}" == plane}
            _agree(
                native[plane][k],
                inputs["bar_y"] * _central(kernel, VECTOR_PRIMAL, shift),
                1e-8,
                f"{plane}[{k}]: native against central differences",
            )


# Family 5: a table read at a real position, `tableSample` (linear under wrap, clamp and zero, and the nearest element).
SAMPLE_LENGTH = 12
SAMPLE_TABLE = RNG.uniform(-1.0, 1.0, SAMPLE_LENGTH)
#: Each position is a third of the way into a cell, so it is 0.3 from the nearest node and a step of 1e-5 never
#: crosses one; the three end cells and the two cells past the ends are inside.
SAMPLE_POSITION = np.concatenate(
    [
        np.arange(-2, SAMPLE_LENGTH + 2) + 1 / 3,
        RNG.integers(0, SAMPLE_LENGTH, 20) + 1 / 3,
    ]
)
SAMPLE_PRIMAL = {"position": SAMPLE_POSITION, "table": SAMPLE_TABLE}


def _slope(table, cell, edge):
    """The slope of the linear interpolant in the cell starting at the whole index ``cell`` (its two end
    elements under the edge rule): the analytic derivative of the read with respect to the position."""
    length = len(table)
    if edge == "wrap":
        low, high = table[cell % length], table[(cell + 1) % length]
    elif edge == "clamp":
        low, high = (
            table[np.clip(cell, 0, length - 1)],
            table[np.clip(cell + 1, 0, length - 1)],
        )
    else:
        low, high = (
            np.where((i >= 0) & (i < length), table[np.clip(i, 0, length - 1)], 0.0)
            for i in (cell, cell + 1)
        )
    return high - low


def test_the_forward_derivative_of_a_sampled_read_is_the_local_slope():
    sampled = _raised("derivative_entry.cpp", "tableSample")
    derived = Kernel("sample_forward", jvp(sampled, wrt=("position",)))
    ones = np.ones(len(SAMPLE_POSITION))
    run = derived(**SAMPLE_PRIMAL, dot_position=ones)
    cell = np.floor(SAMPLE_POSITION).astype(int)
    # The slope is a difference of two table entries under 1, one rounding, so under 2 * 2**-53 off the analytic value;
    # the tangent is 1. The nearest element is a step function: its derivative is zero.
    for plane, edge in (
        ("dot_wrapped", "wrap"),
        ("dot_clamped", "clamp"),
        ("dot_zeroed", "zero"),
    ):
        _agree(
            run[plane],
            _slope(SAMPLE_TABLE, cell, edge),
            1e-15,
            f"{plane}: against the local slope",
        )
    assert not np.any(run["dot_nearest"])
    # Central differences of the primal, away from the nodes: the interpolant is linear in each cell, so they
    # have no truncation term and err by rounding only, 2**-53 * |f| / h <= 1.1e-16 * 1 / 1e-5 = 1.1e-11.
    for plane, name in (
        ("dot_wrapped", "wrapped"),
        ("dot_clamped", "clamped"),
        ("dot_zeroed", "zeroed"),
    ):
        plus, minus = (
            sampled(**{**SAMPLE_PRIMAL, "position": SAMPLE_POSITION + sign * H})[name]
            for sign in (1, -1)
        )
        _agree(
            run[plane],
            (plus - minus) / (2 * H),
            1e-9,
            f"{plane}: against central differences",
        )


SAMPLE_OUTPUTS = (
    ("dot_wrapped", "wrapped", "wrap"),
    ("dot_clamped", "clamped", "clamp"),
    ("dot_zeroed", "zeroed", "zero"),
    ("dot_nearest", "nearest", None),
)


def test_the_forward_derivative_of_a_sampled_read_is_written_and_runs(tmp_path):
    sampled = _raised("derivative_entry.cpp", "tableSample")
    derived, text = _written(sampled, jvp, ("position",), "sample_forward", tmp_path)
    # The whole index of the position is the library's own conversion of the floor of the position.
    assert "aether::Int(aether::math::floor(position))" in text
    ones = np.ones(len(SAMPLE_POSITION))
    run = derived(**SAMPLE_PRIMAL, dot_position=ones)
    native = run_samples(
        text,
        "sample_forward",
        {**SAMPLE_PRIMAL, "dot_position": ones},
        len(SAMPLE_POSITION),
        tmp_path,
    )
    cell = np.floor(SAMPLE_POSITION).astype(int)
    for plane, name, edge in SAMPLE_OUTPUTS:
        # Two products and a sum of terms under 2, and the negated tangent.
        _agree(native[plane], run[plane], rounding_bound(4, 2.0), f"{plane}: native against hawk")
        if edge is None:
            # The nearest element is a step function of the position: its derivative is zero everywhere.
            assert not np.any(native[plane]), f"{plane}: not zero"
            continue
        _agree(
            native[plane],
            _slope(SAMPLE_TABLE, cell, edge),
            1e-15,
            f"{plane}: native against the local slope",
        )
        plus, minus = (
            sampled(**{**SAMPLE_PRIMAL, "position": SAMPLE_POSITION + sign * H})[name]
            for sign in (1, -1)
        )
        # Linear in each cell, so rounding only: 2**-53 * 1 / 1e-5 = 1.1e-11.
        _agree(
            native[plane],
            (plus - minus) / (2 * H),
            1e-9,
            f"{plane}: native against central differences",
        )


def test_the_forward_derivative_of_a_sampled_read_along_the_table_is_written_and_runs(tmp_path):
    sampled = _raised("derivative_entry.cpp", "tableSample")
    derived, text = _written(sampled, jvp, ("table",), "sample_along_table", tmp_path)
    direction = RNG.uniform(-1.0, 1.0, SAMPLE_LENGTH)
    # The read is linear in the table, so its derivative along the table does not take the table itself.
    inputs = {"position": SAMPLE_POSITION, "dot_table": direction}
    run = derived(**inputs)
    native = run_samples(text, "sample_along_table", inputs, len(SAMPLE_POSITION), tmp_path)
    for plane, name, _ in SAMPLE_OUTPUTS:
        _agree(native[plane], run[plane], rounding_bound(4, 2.0), f"{plane}: native against hawk")
        # Every read is linear in the table, so the central difference along the direction has no truncation
        # term; rounding only: 2**-53 * 2 / 1e-5 = 2.3e-11.
        plus, minus = (
            sampled(**{**SAMPLE_PRIMAL, "table": SAMPLE_TABLE + sign * H * direction})[name]
            for sign in (1, -1)
        )
        _agree(native[plane], (plus - minus) / (2 * H), 1e-9, f"{plane}: against central differences")
    # NumPy's clamped interpolation of the direction is the tangent of the clamped read.
    _agree(
        native["dot_clamped"],
        np.interp(SAMPLE_POSITION, np.arange(SAMPLE_LENGTH), direction),
        rounding_bound(4, 2.0),
        "dot_clamped: against np.interp of the direction",
    )


@pytest.mark.parametrize("wrt", [("position",), ("table",), ("position", "table")])
def test_the_reverse_derivative_of_a_sampled_read_is_written_and_raises_to_its_own_digest(
    wrt, tmp_path
):
    _written(_raised("derivative_entry.cpp", "tableSample"), vjp, wrt, "sample_reverse", tmp_path)
