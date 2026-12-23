# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A group-wide reduce and scan run on the card.

The kernels and the references are those of ``test_group_reduce_host``, which writes each reference from the contract in NumPy:
the halving tree of the runtime, the serial loop of the ``sample`` order, ``numpy.nanmin`` / ``nanmax``, ``any`` / ``all`` and
``numpy.cumsum`` per group. A block serves a group, so a group of more lanes than a block has threads is covered too.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_group_reduce_host import (
    BIG,
    MANY,
    PLANED_LANES,
    RNG,
    SIZES,
    _expected,
    _groups,
    _sample_sum,
    _scan_kernel,
    _sum_kernel,
    _tree_sum,
    group_all,
    group_any,
    group_max,
    group_min,
    many_maxima,
    over_cols,
    over_rows,
    scratch_over_max,
    share,
    share_twice,
    sum_of_sums,
    third_sum_alone,
    three_sums,
)

import hawk
from hawk.artifact import emit_source

pytestmark = pytest.mark.gpu

LONG = 1000  # more lanes than a block has threads
KERNELS = (
    [_sum_kernel(n, order) for n in SIZES for order in ("tree", "sample", "any")]
    + [_sum_kernel(n, "tree") for n in BIG]
    + [_sum_kernel(LONG, "sample")]
    + [_scan_kernel(n) for n in (1, 3, 8, 100, LONG)]
    + [group_min, group_max, group_any, group_all, share, share_twice, sum_of_sums, over_cols, over_rows]
    + [three_sums, third_sum_alone, many_maxima, scratch_over_max]
)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory, cache_dir):
    """Every kernel above built for the card and the host in 64-bit floats, once."""
    return hawk.build(
        KERNELS,
        tmp_path_factory.mktemp("group_reduce_device"),
        targets=("cuda", "host"),
        cache_dir=cache_dir,
        options={"host.profile": "native"},
    )


@pytest.fixture(scope="module")
def bundle32(tmp_path_factory, cache_dir):
    """The sums built for the card and the host in 32-bit floats."""
    return hawk.build(
        [_sum_kernel(n, order) for n in SIZES for order in ("tree", "sample")],
        tmp_path_factory.mktemp("group_reduce_device32"),
        precision="float32",
        targets=("cuda", "host"),
        cache_dir=cache_dir,
        options={"host.profile": "native"},
    )


def _run(bundle, name, **planes):
    """The kernel ``name`` run on the card over the NumPy ``planes``; each is copied back into its array."""
    cupy = pytest.importorskip("cupy")
    on_card = {key: cupy.asarray(value) for key, value in planes.items()}
    bound = hawk.plan(hawk.load(bundle.directory, name), hawk.DeviceKernel).bind(**on_card)
    bound.launch()
    bound.wait()
    for key, value in planes.items():
        value[...] = on_card[key].get()


def _summed(bundle, name, x, lanes, one):
    """The sum kernel ``name`` over ``x`` equals ``one`` of each group, bit for bit."""
    y = np.zeros_like(x)
    _run(bundle, name, x=x, y=y)
    np.testing.assert_array_equal(y, _expected(x, lanes, lambda g: one(g, x.dtype.type), x.dtype))


@pytest.mark.parametrize("lanes", SIZES)
@pytest.mark.parametrize("order, one", [("tree", _tree_sum), ("any", _tree_sum), ("sample", _sample_sum)])
def test_a_group_sum_adds_in_its_stated_order_with_a_short_last_group(bundle, lanes, order, one):
    x = RNG.normal(size=107) * 10.0 ** RNG.integers(-3, 4, size=107)
    _summed(bundle, f"sum_{order}_{lanes}", x, lanes, one)


@pytest.mark.parametrize("lanes", SIZES)
@pytest.mark.parametrize("order, one", [("tree", _tree_sum), ("sample", _sample_sum)])
def test_a_single_precision_group_sum_adds_in_its_stated_order(bundle32, lanes, order, one):
    x = (RNG.normal(size=107) * 10.0 ** RNG.integers(-2, 3, size=107)).astype(np.float32)
    _summed(bundle32, f"sum_{order}_{lanes}", x, lanes, one)


@pytest.mark.parametrize("name, lanes, one", [(f"sum_tree_{n}", n, _tree_sum) for n in BIG] + [(f"sum_sample_{LONG}", LONG, _sample_sum)])
def test_a_sum_over_a_group_of_more_lanes_than_a_block_has_threads(bundle, name, lanes, one):
    x = RNG.normal(size=3 * lanes + 11) * 10.0 ** RNG.integers(-3, 4, size=3 * lanes + 11)
    _summed(bundle, name, x, lanes, one)


def test_many_blocks_of_one_launch_each_reduce_their_own_group(bundle):
    x = RNG.normal(size=300_005)
    _summed(bundle, "sum_tree_64", x, 64, _tree_sum)


def test_the_text_of_a_reducing_block_folds_on_one_thread_between_two_barriers():
    text = emit_source(_sum_kernel(8, "tree"), targets=("cuda",)).sources["cuda"].text
    fold = text.index("if (threadIdx.x == 0) {")
    assert text[:fold].rstrip().endswith("__syncthreads();")
    assert fold < text.index("__syncthreads();", fold) < text.index("const Real hawk_total_")


def test_a_minimum_and_a_maximum_ignore_a_nan_term_and_are_nan_only_when_every_term_is(bundle):
    x = RNG.normal(size=50)
    x[[3, 11, 12, 40]] = np.nan
    x[16:24] = np.nan  # a whole group of NaN
    with np.errstate(all="ignore"), pytest.warns(RuntimeWarning, match="All-NaN"):
        for name, reference in (("group_min", np.nanmin), ("group_max", np.nanmax)):
            y = np.zeros(50)
            _run(bundle, name, x=x, y=y)
            np.testing.assert_array_equal(y, _expected(x, 8, reference, np.float64))


def test_any_and_all_are_numpys_per_group_with_a_short_last_group(bundle):
    x = RNG.uniform(-1.0, 1.0, size=50)
    x[8:16] = 0.0
    x[24:32] = 0.95
    x[40:48] = -0.95
    x[49] = 0.99
    for name, reference in (("group_any", lambda g: np.any(g > 0.9)), ("group_all", lambda g: np.all(g > -0.9))):
        y = np.zeros(50)
        _run(bundle, name, x=x, y=y)
        np.testing.assert_array_equal(y, _expected(x, 8, lambda g: float(reference(g)), np.float64))


@pytest.mark.parametrize("n", (8, 100, 19))
def test_a_group_sum_read_in_a_later_phase_normalises_every_lane(bundle, n):
    """Oracle: ``t / T`` and ``t / T + t x / T^2`` from NumPy's per-group sum ``T`` of ``t = x^2``."""
    x = RNG.uniform(0.5, 2.0, size=n)
    once, twice = np.zeros(n), np.zeros(n)
    _run(bundle, "share", x=x, y=once)
    _run(bundle, "share_twice", x=x, y=twice)
    pairs = list(zip(_groups(x * x, 8), _groups(x, 8)))
    np.testing.assert_allclose(once, np.concatenate([g / g.sum() for g, _ in pairs]), rtol=1e-14, atol=0)
    want = np.concatenate([g / g.sum() + g * xs / g.sum() ** 2 for g, xs in pairs])
    np.testing.assert_allclose(twice, want, rtol=1e-13, atol=0)


def test_a_reduce_whose_operand_holds_a_reduce_is_evaluated_after_the_inner_one(bundle):
    x = RNG.normal(size=40)
    y = np.zeros(40)
    _run(bundle, "sum_of_sums", x=x, y=y)
    want = np.concatenate([np.full(8, (g - g.sum() / 8.0).sum()) for g in _groups(x, 8)])
    np.testing.assert_allclose(y, want, rtol=0, atol=1e-13)


def test_a_group_over_a_trailing_and_over_a_leading_axis_sums_that_axis(bundle):
    x = RNG.normal(size=(64, 4))
    y = np.zeros_like(x)
    _run(bundle, "over_cols", x=x, y=y)
    np.testing.assert_array_equal(y, np.repeat(np.array([_tree_sum(r, np.float64) for r in x])[:, None], 4, axis=1))
    x = RNG.normal(size=(3, 5))
    y = np.zeros_like(x)
    _run(bundle, "over_rows", x=x, y=y)
    column = np.array([_sample_sum(x[:, c], np.float64) for c in range(5)])
    np.testing.assert_array_equal(y, np.broadcast_to(column, (3, 5)))


@pytest.mark.parametrize("lanes", (1, 3, 8, 100, LONG))
def test_a_scan_is_numpys_cumulative_sum_of_each_group_with_a_short_last_group(bundle, lanes):
    n = 2 * lanes + 7
    x = RNG.normal(size=n)
    y = np.zeros(n)
    _run(bundle, f"scan_{lanes}", x=x, y=y)
    np.testing.assert_array_equal(y, np.concatenate([np.cumsum(g) for g in _groups(x, lanes)]))


def test_a_sum_whose_work_array_is_a_large_share_of_a_blocks_memory(bundle):
    x = RNG.normal(size=4096 + 77)
    y = np.zeros(x.size)
    _run(bundle, "third_sum_alone", x=x, y=y)
    np.testing.assert_array_equal(y, _expected(x * 3.0, 4096, lambda g: _tree_sum(g, np.float64), np.float64))


def test_three_sums_whose_work_arrays_a_block_holds_partly_in_planes_add_in_the_tree_order(bundle):
    """Oracle: ``_tree_sum`` of each group of the operand at its own scale; one work array fits the block's shared memory and two
    are slices of device planes."""
    n = 2 * PLANED_LANES + 77
    x = RNG.normal(size=n) * 10.0 ** RNG.integers(-3, 4, size=n)
    a, b, c = (np.zeros(n) for _ in range(3))
    _run(bundle, "three_sums", x=x, a=a, b=b, c=c)
    for got, scale in ((a, 1.0), (b, 2.0), (c, 3.0)):
        np.testing.assert_array_equal(got, _expected(x, PLANED_LANES, lambda g: _tree_sum(g * scale, np.float64), np.float64))


def test_twenty_group_maxima_of_one_block_equal_the_numpy_reference(bundle):
    """Oracle: each scaled maximum is the group's maximum times the scale, added in the kernel's order."""
    x = RNG.normal(size=3 * PLANED_LANES + 11)
    y = np.zeros_like(x)
    _run(bundle, "many_maxima", x=x, y=y)
    for group, got in zip(_groups(x, PLANED_LANES), _groups(y, PLANED_LANES)):
        want = group.max() * 1.0
        for k in range(2, MANY + 1):
            want = want + group.max() * float(k)
        np.testing.assert_array_equal(got, np.full(len(group), want))


def test_a_scratch_and_the_work_array_of_its_maximum_both_in_planes_give_the_numpy_values(bundle):
    """Oracle: ``numpy`` per group: each square over the group's largest square."""
    x = RNG.normal(size=3 * 8192 + 5)
    y = np.zeros_like(x)
    _run(bundle, "scratch_over_max", x=x, y=y)
    np.testing.assert_array_equal(y, np.concatenate([g * g / (g * g).max() for g in _groups(x, 8192)]))
