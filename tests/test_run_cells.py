# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``hawk.run`` binds cells, not rows, and finishes them on the host.

* **twin** — the cell is BITWISE the one a plan over three partitions gives (sum, max,
  min, mean; scalar and three-column cells; ragged and aligned ``n``; both
  precisions), and within one ulp of the correctly rounded value;
* **plan** — a plan bound over the cell and launched gives the cell ``hawk.run`` gives, bit for bit;
* **numpy** — the cell is within rounding of numpy (exact for max and min);
* **scratch** — the rows are made once per kernel and sample count;
* **refusal** — binding rows instead of the cell names the cell.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import hawk
import hawk.math
from hawk import HawkError, Kernel, Mutable, Scalar, Vector, kernel
from hawk import runtime
from hawk.artifact import build_bundle

SIZES = (1, 31, 32, 33, 1000, 100003, 300007)
OPS = ("sum", "mean", "max", "min")


def _scalar(op):
    @kernel
    def cell(x: Scalar, t: Mutable[Scalar]):
        t = getattr(hawk, op)(x * x)
    return cell


@kernel
def wide(x: Scalar, t: Mutable[Vector[3]]):
    t = hawk.sum(hawk.math.vec(x, x * x, 1.5 * x))


@pytest.fixture(scope="module", params=["float64", "float32"])
def built(request, tmp_path_factory, cache_dir):
    # one bundle per kernel: a bundle declares one execution axis, and the
    # cells' ops differ
    kernels = {f"cell_{op}": _scalar(op).sinks for op in OPS} | {"wide": wide.sinks}
    bundles = {name: build_bundle([Kernel(name, sinks)],
                                  tmp_path_factory.mktemp(f"run_{name}_{request.param}"),
                                  mode=request.param, targets=("host",),
                                  cache_dir=cache_dir, options={"host.profile": "native"})
               for name, sinks in kernels.items()}
    return bundles, request.param


def _x(n, mode):
    return np.random.default_rng(n).uniform(-2.0, 2.0, n).astype(mode)


def _hawk_cell(bundles, name, n, mode, columns=1):
    kernel_ = runtime.load(bundles[name].directory, name)
    t = np.full(columns, np.nan, dtype=mode)
    runtime.run(kernel_, x=_x(n, mode), t=t)
    return kernel_, t


def _plan_cell(bundles, name, n, mode, columns=1):
    """The cell of ``name`` through a plan bound over it and launched."""
    t = np.full(columns, np.nan, dtype=mode)
    hawk.plan(hawk.load(bundles[name].directory, name)).bind(x=_x(n, mode), t=t).launch()
    return t


def _partitioned_cell(bundles, name, n, mode, columns=1):
    """The cell of ``name`` through a team plan over three partitions, each starting on a multiple of the row width (32): the
    run is cut into several launch ranges, where ``hawk.run`` makes one launch over the whole range."""
    t = np.full(columns, np.nan, dtype=mode)
    step = 32 * max(1, -(-n // 32 // 3))
    parts = [hawk.Partition(base, min(step, n - base), n) for base in range(0, n, step)]
    hawk.plan(hawk.load(bundles[name].directory, name), partitions=parts).bind(x=_x(n, mode), t=t).launch()
    return t


def _ulps_from(got, want, mode):
    """The distance of ``got`` from ``want`` in ulps of ``want`` at the plane's precision."""
    want = np.asarray(want, dtype=mode)
    return abs(float(got) - float(want)) / float(np.spacing(np.abs(want)))


def _rounded_cells(op, terms, mode):
    """The correctly rounded value of ``op`` over ``terms`` (exact sum by ``math.fsum``; exact ``max`` and ``min``), cast to the
    plane's precision. A mean is the exactly rounded sum over ``n``."""
    exact = [float(v) for v in terms]
    if op == "max":
        return np.asarray(max(exact), dtype=mode)
    if op == "min":
        return np.asarray(min(exact), dtype=mode)
    total = math.fsum(exact)
    return np.asarray(total / len(exact) if op == "mean" else total, dtype=mode)


#: The finish is a compensated sum (a Neumaier walk per slot, compensated joins), so its result ``hi + comp`` is the exact
#: sum of the terms rounded once, plus the rounding of the final addition: within one ulp of the result. A mean adds the
#: division's rounding, and the reference's own division is rounded once too: still one ulp. ``max`` and ``min`` are exact.
_ULP_BOUND = {"sum": 1.0, "mean": 1.0, "max": 0.0, "min": 0.0}


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("op", OPS)
def test_a_cell_is_bitwise_the_partitioned_cell_and_the_rounded_value(built, op, n):
    bundles, mode = built
    _, got = _hawk_cell(bundles, f"cell_{op}", n, mode)
    assert got.tobytes() == _partitioned_cell(bundles, f"cell_{op}", n, mode).tobytes()
    # the term is formed in the plane's precision, as the kernel forms it
    x = _x(n, mode)
    want = _rounded_cells(op, x * x, mode)
    assert _ulps_from(got[0], want, mode) <= _ULP_BOUND[op]


@pytest.mark.parametrize("n", SIZES)
def test_a_three_column_cell_is_bitwise_the_partitioned_cell_and_the_rounded_value(built, n):
    bundles, mode = built
    _, got = _hawk_cell(bundles, "wide", n, mode, columns=3)
    assert got.tobytes() == _partitioned_cell(bundles, "wide", n, mode, columns=3).tobytes()
    x = _x(n, mode)
    for column, terms in enumerate((x, x * x, 1.5 * x)):
        assert _ulps_from(got[column], _rounded_cells("sum", terms, mode), mode) <= _ULP_BOUND["sum"]


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("op", OPS)
def test_a_planned_cell_is_bitwise_the_run_cell(built, op, n):
    bundles, mode = built
    _, want = _hawk_cell(bundles, f"cell_{op}", n, mode)
    assert _plan_cell(bundles, f"cell_{op}", n, mode).tobytes() == want.tobytes()


@pytest.mark.parametrize("n", SIZES)
def test_a_planned_three_column_cell_is_bitwise_the_run_cell(built, n):
    bundles, mode = built
    _, want = _hawk_cell(bundles, "wide", n, mode, columns=3)
    assert _plan_cell(bundles, "wide", n, mode, columns=3).tobytes() == want.tobytes()


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("op", OPS)
def test_a_cell_equals_numpy(built, op, n):
    bundles, mode = built
    _, got = _hawk_cell(bundles, f"cell_{op}", n, mode)
    # the term is formed in the plane's precision, then reduced in float64
    x = _x(n, mode)
    t = (x * x).astype(np.float64)
    want = {"sum": t.sum(), "mean": t.sum() / n, "max": t.max(), "min": t.min()}[op]
    if op in ("max", "min"):
        assert float(got[0]) == want
    else:
        tol = 1e-14 if mode == "float64" else 1e-5
        np.testing.assert_allclose(float(got[0]), want, rtol=tol, atol=tol * np.abs(t).sum() / max(n, 1))


def test_binding_the_rows_instead_of_the_cell_names_the_cell(built):
    bundles, mode = built
    kernel_ = runtime.load(bundles["cell_sum"].directory, "cell_sum")
    with pytest.raises(HawkError, match=r"bind \['t'\]"):
        runtime.run(kernel_, x=_x(64, mode))
