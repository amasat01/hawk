"""Two keyed sums that differ only in their key are two computations: they must not share a walk digest, as a plain reduction or as a block."""

import math

import numpy as np
import pytest
from conftest import sum_bound

import hawk
from hawk import Grid, Mutable, Scalar, kernel
from hawk import _ir
from hawk.artifact import build_bundle
from hawk.errors import HawkError


def make(over, contract):
    @kernel
    def k(lane: Grid["a":4, "b":4], x: Scalar) -> Scalar:
        return hawk.sum(x, over=over, contract=contract)

    return k


@pytest.mark.parametrize("contract", ["auto", "ordered"])
def test_keyed_sums_that_differ_only_in_their_key_have_two_digests(contract):
    assert _ir.digest(make("a", contract).walk) != _ir.digest(make("b", contract).walk)


def reading_back(over, contract):
    """A kernel that divides by the sum, so that the reduction is a node of the walk."""

    @kernel
    def k(lane: Grid["a":4, "b":4], x: Scalar, y: Mutable[Scalar]):
        y = x / hawk.sum(x, over=over, contract=contract)

    return k


def grids(k):
    """The launch grid each reduction of the kernel's walk states."""
    return [
        _ir.field_pairs(node, "grid")
        for node in _ir.walk_order(k.walk)
        if _ir.has_feather(node, "reduces_samples")
    ]


@pytest.mark.parametrize("contract", ["auto", "ordered"])
def test_a_keyed_sum_states_every_lane_axis_of_the_launch(contract):
    assert grids(reading_back("a", contract)) == [(("a", 4), ("b", 4))]


def test_a_sum_over_every_lane_states_no_grid():
    assert grids(reading_back(None, "auto")) == [()]


def test_a_launch_grid_without_a_key_is_refused():
    leaf = _ir.leaf(_ir.new_context(), "vocab_read", "plane_in", "x", ((), "f64", None))
    with pytest.raises(HawkError, match="launch grid is stated only by a keyed reduction"):
        _ir.reduce_samples("sum", leaf, grid=(("a", 4),))


def test_a_sum_and_a_compensated_sum_of_one_body_have_two_digests():
    """Oracle: the contract is part of what a sum computes, so two kernels that differ only in it are not one unit."""
    assert _ir.digest(make("a", "auto").walk) != _ir.digest(make("a", "compensated").walk)


def test_a_body_over_two_grids_that_differ_in_one_extent_has_two_digests():
    """Oracle: the reduction states the launch grid, so the same body over a wider grid is another unit."""

    def over(extent):
        @kernel
        def k(lane: Grid["a":4, "b":extent], x: Scalar) -> Scalar:
            return hawk.sum(x, over="a")

        return k

    assert _ir.digest(over(4).walk) != _ir.digest(over(8).walk)


def test_a_reduction_in_either_arm_of_a_branch_is_refused_by_name():
    """A reduction is a collective every lane reaches, so neither arm of a condition may hold one."""
    with pytest.raises(HawkError, match="reduces over the samples, a collective every lane reaches"):

        @kernel
        def k(x: Scalar, t: Mutable[Scalar]):
            if x > 0.0:
                t = hawk.sum(x)
            else:
                t = hawk.sum(x, contract="compensated")


def test_two_sums_of_one_condition_run_each_under_its_own_contract(tmp_path):
    """Oracle: NumPy for the plain sum within its bound, ``math.fsum`` for the compensated one within one ulp.

    The condition is folded into ``where=``, the form a branch is refused in favour of.
    """

    @kernel
    def both(x: Scalar, plain: Mutable[Scalar], exact: Mutable[Scalar]):
        plain = hawk.sum(x, where=x > 0.0)
        exact = hawk.sum(x, where=x > 0.0, contract="compensated")

    bundle = build_bundle([both], tmp_path, mode="float32", targets=("host",), options={"host.profile": "native"})
    x = np.random.default_rng(3).uniform(-2, 2, 1000).astype(np.float32)
    planes = {"x": x, "plain": np.zeros(1, np.float32), "exact": np.zeros(1, np.float32)}
    bound = hawk.plan(hawk.load(bundle.directory, "both")).bind(**planes)
    bound.launch()
    bound.wait()
    terms = x[x > 0].astype(np.float64)
    ulp = np.finfo(np.float32).eps * abs(math.fsum(terms))
    assert abs(float(planes["plain"][0]) - terms.sum()) <= sum_bound(terms, np.float32)
    assert abs(float(planes["exact"][0]) - math.fsum(terms)) <= ulp
