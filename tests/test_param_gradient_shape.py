# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The gradient of a by-value parameter is ONE number made in ONE order, whichever path produces it.

Rows (host): a runner's reverse, a recorded graph's reverse, the vjp of a promoted kernel and the vjp of a kernel whose
loss is one value per run give the same bits at every thread count; the number is the sum over the samples of the per-sample
derivative (oracle: ``math.fsum`` of NumPy's per-sample derivative, within the derived bound of a compensated sum); a
parameter two launches read gets the added sum; a per-cell parameter plane gets one sum per cell; a float parameter no
launch reads is refused by name and an integer one is left out.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from conftest import _launch as _bound_plan

import hawk
import hawk.math as m
from hawk import HawkError, Mutable, Param, Scalar, Terminated, _place, kernel
from hawk.artifact import build_bundle
from hawk.diff import jvp, param_planes, vjp

SIZES = (1, 31, 32, 33, 1000)
THREADS = (1, 2, 4, 8)
PARAMETER = 0.7
SEED = 0.5  # one cotangent for every sample, a power of two: scaling by it is exact, so a sum scaled by it keeps its bits
DTYPES = ("float64", "float32")


@kernel
def scaled(x: Scalar, a: Param, y: Mutable[Scalar]):
    y = a * x * x


def _step(
    a: Param,
    t_final: Scalar,
    terminated: Terminated,
    x: Mutable[Scalar],
    t: Mutable[Scalar],
):
    x = a * x * x
    tn = t + 1.0
    t = tn
    terminated = tn >= t_final


stepped = hawk.kernel(_step, steps=1)


@kernel
def mixed(x: Scalar, a: Param, total: Mutable[Scalar]):
    total = hawk.sum(a * x * x) + a * hawk.sum(x)


@kernel
def summed(x: Scalar, a: Param, total: Mutable[Scalar]):
    total = a * hawk.sum(x * x)


PROMOTED = param_planes(scaled)
PROMOTED_VJP = hawk.Kernel("scaled_pvjp", vjp(PROMOTED, wrt=("a",)))
RUN_VJP = hawk.Kernel("summed_vjp", vjp(summed, wrt=("a",)))
BOTH_VJP = hawk.Kernel("mixed_vjp", vjp(mixed, wrt=("a",)))


def _inputs(n: int, dtype: str) -> np.ndarray:
    return np.random.default_rng(n).uniform(0.5, 1.5, n).astype(dtype)


def _bound(dtype: str, n: int) -> float:
    """The most a compensated sum of the ``n`` per-sample derivatives of a unit seed may differ from the exact sum: one
    rounding of the result plus the second-order term of the pair, ``(n u)^2 sum|d|`` (Ogita, Rump, Oishi)."""
    unit = np.finfo(dtype).eps
    derivative = _derivative(_inputs(n, dtype), dtype)
    exact = math.fsum(map(float, derivative))
    return unit * abs(exact) + (n * unit) ** 2 * float(
        np.abs(derivative.astype(np.float64)).sum()
    )


def _derivative(x: np.ndarray, dtype: str) -> np.ndarray:
    """The per-sample derivative of ``a * x * x`` with respect to ``a`` for the cotangent ``SEED``, in the kernels' order."""
    return ((np.asarray(SEED, dtype) * x) * x).astype(dtype)


@pytest.fixture(scope="module")
def bundles(tmp_path_factory, cache_dir):
    """The two derivative kernels built once per precision."""
    return {
        dtype: build_bundle(
            [PROMOTED, PROMOTED_VJP, summed, RUN_VJP, mixed, BOTH_VJP],
            tmp_path_factory.mktemp(f"param_gradient_{dtype}"),
            targets=("host",),
            cache_dir=cache_dir,
            mode=dtype,
            options={"host.profile": "native"},
        )
        for dtype in DTYPES
    }


def _promoted(bundles, dtype, x):
    """The promoted vjp's one-element plane."""
    bar = np.full(1, np.nan, dtype)
    bound = _bound_plan(
        bundles[dtype],
        "scaled_pvjp",
        "host",
        dict(x=x, bar_y=np.full(x.size, SEED, dtype), bar_a=bar),
    )
    bound.launch()
    assert bar.shape == (1,)
    return bar[0]


def _per_run(bundles, dtype, x, name="summed_vjp"):
    """The vjp of a kernel whose loss is one value per run: the seed is that one number."""
    bar = np.full(1, np.nan, dtype)
    bound = _bound_plan(
        bundles[dtype],
        name,
        "host",
        dict(x=x, bar_total=np.asarray(SEED, dtype), bar_a=bar),
    )
    bound.launch()
    return bar[0]


def _graph(dtype, x):
    """The gradient of ``a`` through a recorded graph of one launch."""
    y = np.zeros(x.size, dtype)
    plan = hawk.deploy(scaled, reverse=True, scalar_type=dtype)
    graph = (
        hawk.Graph(record=True)
        .add(plan.bind(x=x.copy(), a=PARAMETER, y=y), name="s")
        .build()
    )
    graph.launch()
    gradient = hawk.reverse(graph.record, {"s.y": np.full(x.size, SEED, dtype)})["a"]
    assert gradient.ndim == 0
    return gradient[()]


def _runner(dtype, x):
    """The gradient of ``a`` through a recorded runner of one step."""
    plan = hawk.deploy(stepped, record=True, scalar_type=dtype)
    runner = hawk.until_done(
        plan,
        max_steps=4,
        record=True,
        x=x.copy(),
        t=np.zeros(x.size, dtype),
        t_final=np.ones(x.size, dtype),
        a=PARAMETER,
    )
    runner.run()
    gradient = runner.reverse({"x": np.full(x.size, SEED, dtype)})["a"]
    assert gradient.ndim == 0
    return gradient[()]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", SIZES)
def test_four_paths_give_the_sum_of_the_per_sample_derivative_in_the_same_bits(
    bundles, dtype, n
):
    x = _inputs(n, dtype)
    exact = math.fsum(map(float, _derivative(x, dtype)))
    for threads in THREADS:
        hawk.set_host_threads(threads)
        try:
            found = {
                "runner": _runner(dtype, x),
                "graph": _graph(dtype, x),
                "promoted": _promoted(bundles, dtype, x),
                "per_run": _per_run(bundles, dtype, x),
            }
        finally:
            hawk.set_host_threads(None)
        assert {k: v.tobytes() for k, v in found.items()} == {
            k: found["runner"].tobytes() for k in found
        }, (threads, found)
        assert found["runner"].dtype == np.dtype(dtype)
        assert abs(float(found["runner"]) - exact) <= _bound(dtype, n)


def test_a_gradient_that_a_lane_term_and_a_per_run_term_both_feed_is_their_sum(bundles):
    """Oracle: ``total = sum(a x^2) + a sum(x)`` has the derivative ``sum(x^2) + sum(x)`` along the cotangent."""
    x = _inputs(1000, "float64")
    parts = [*(x * x), *x]
    want = SEED * math.fsum(map(float, parts))
    got = float(_per_run(bundles, "float64", x, "mixed_vjp"))
    assert abs(got - want) <= 4 * np.finfo(np.float64).eps * math.fsum(
        abs(float(p)) for p in parts
    )


def test_a_parameter_that_two_launches_read_is_the_added_sums(cache_dir):
    first, second = _inputs(33, "float64"), _inputs(1000, "float64")
    plan = hawk.deploy(scaled, reverse=True)
    graph = hawk.Graph(record=True)
    graph.add(
        plan.bind(x=first.copy(), a=PARAMETER, y=np.zeros(first.size)), name="first"
    )
    graph.add(
        plan.bind(x=second.copy(), a=PARAMETER, y=np.zeros(second.size)), name="second"
    )
    graph = graph.build()
    graph.launch()
    seeds = {
        "first.y": np.full(first.size, SEED),
        "second.y": np.full(second.size, SEED),
    }
    gradients = hawk.reverse(graph.record, seeds)
    want = math.fsum(
        map(float, [*_derivative(first, "float64"), *_derivative(second, "float64")])
    )
    assert gradients["a"].ndim == 0
    assert abs(float(gradients["a"]) - want) <= 4 * np.finfo(np.float64).eps * abs(want)


def test_a_float_parameter_that_no_launch_reads_is_refused_by_name_and_an_integer_one_is_left_out():
    @kernel
    def reads_one(
        x: Scalar, a: Param, unread: Param, n: Param[hawk.Int32], y: Mutable[Scalar]
    ):
        y = a * x + m.where(n > 0, 0.0, 1.0)

    y = np.zeros(4)
    plan = hawk.deploy(reads_one, reverse=True)
    graph = (
        hawk.Graph(record=True)
        .add(plan.bind(x=np.ones(4), a=2.0, unread=3.0, n=1, y=y), name="r")
        .build()
    )
    graph.launch()
    seed = {"r.y": np.ones(4)}
    assert sorted(hawk.reverse(graph.record, seed)) == ["a", "x"]
    with pytest.raises(
        HawkError,
        match="wrt 'unread' is read by no launch of the graph, so it has no gradient",
    ):
        hawk.reverse(graph.record, seed, wrt="unread")
    assert hawk.reverse(graph.record, seed, wrt="n") == {}
    with pytest.raises(
        HawkError,
        match="wrt 'nope' is not a plane of the graph and is bound by no launch as a value",
    ):
        hawk.reverse(graph.record, seed, wrt="nope")


def test_the_gradient_of_a_promoted_parameter_has_no_correction_plane_of_its_own(
    bundles,
):
    names = {n for _, n in hawk._ir.arg_spec(PROMOTED_VJP.walk)}
    assert "bar_a" in names and "bar_a_comp" not in names
    assert "ceil(n/32)" not in (hawk.diff.params.__doc__ or "")


@kernel
def gated(x: Scalar, a: Param, terminated: Terminated, y: Mutable[Scalar]):
    y = a * x * x


@kernel
def gated_total(x: Scalar, a: Param, terminated: Terminated, total: Mutable[Scalar]):
    total = a * hawk.sum(x * x)


GATED = param_planes(gated)
GATED_VJP = hawk.Kernel("gated_pvjp", vjp(GATED, wrt=("a",)))
TOTAL_VJP = hawk.Kernel("gated_total_v", vjp(gated_total, wrt=("a",)))
TOTAL_TANGENT = hawk.Kernel("gated_total_vj", jvp(TOTAL_VJP, wrt=("x",)))
TOTAL_COTANGENT = hawk.Kernel("gated_total_vv", vjp(TOTAL_VJP, wrt=("x",)))


def test_a_terminated_sample_adds_nothing_to_the_gradient_of_a_promoted_parameter(
    tmp_path, cache_dir
):
    """Oracle: ``fsum`` of the per-sample derivative over the samples that run."""
    bundle = build_bundle(
        [GATED, GATED_VJP],
        tmp_path,
        targets=("host",),
        cache_dir=cache_dir,
        options={"host.profile": "native"},
    )
    x = _inputs(1000, "float64")
    stopped = x > 1.0
    bar = np.full(1, np.nan)
    bound = _bound_plan(
        bundle,
        "gated_pvjp",
        "host",
        dict(x=x, bar_y=np.full(x.size, SEED), bar_a=bar, terminated=stopped),
    )
    bound.launch()
    want = math.fsum(map(float, _derivative(x, "float64")[~stopped]))
    assert 0 < stopped.sum() < x.size
    assert abs(bar[0] - want) <= _bound("float64", 1000)


def test_the_derivatives_of_a_per_run_gradient_under_a_terminated_plane_equal_the_closed_forms(
    tmp_path, cache_dir
):
    """``bar_a = bar sum(x^2)`` is one value for the run: its tangent along ``dot_x`` is ``2 bar sum(x dot_x)`` and its
    cotangent for ``x`` is ``2 bar x`` times the seed of ``bar_a``; both against NumPy."""
    kernels = [gated_total, TOTAL_VJP, TOTAL_TANGENT, TOTAL_COTANGENT]
    bundle = build_bundle(
        kernels,
        tmp_path,
        targets=("host",),
        cache_dir=cache_dir,
        options={"host.profile": "native"},
    )
    rng = np.random.default_rng(3)
    x, dot_x = rng.uniform(0.5, 1.5, 200), rng.normal(size=200)
    tangent = np.full(1, np.nan)
    _bound_plan(
        bundle,
        "gated_total_vj",
        "host",
        dict(x=x, dot_x=dot_x, bar_total=SEED, dot_bar_a=tangent),
    ).launch()
    want = SEED * 2.0 * math.fsum(map(float, x * dot_x))
    assert abs(tangent[0] - want) <= 8 * np.finfo(np.float64).eps * math.fsum(
        map(float, np.abs(2.0 * SEED * x * dot_x))
    )
    arg_names = {name for _, name in hawk._ir.arg_spec(TOTAL_COTANGENT.walk)}
    cotangent = next(n for n in arg_names if n.startswith("bar") and n.endswith("_x"))
    seed = next(n for n in arg_names if n.startswith("bar") and n.endswith("_bar_a"))
    out = np.zeros(200)
    _bound_plan(
        bundle,
        "gated_total_vv",
        "host",
        {"x": x, "bar_total": SEED, seed: np.asarray(1.5), cotangent: out},
    ).launch()
    np.testing.assert_allclose(out, 1.5 * 2.0 * SEED * x, rtol=1e-14)


def test_a_parameters_gradient_is_one_zero_dimensional_plane_the_door_made():
    # the library writes the sum into the plane it is handed and the caller reads that same array: no view of an export
    plane, number = _place.shared_gradient(_place.Maker.at(_place.HOST), "float64")
    assert plane is number
    assert number.shape == () and number.dtype == np.float64 and number == 0.0
