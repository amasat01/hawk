"""Two keyed sums that differ only in their key are two computations: they must not share a walk digest, as a plain reduction or as a block."""

import pytest

import hawk
from hawk import Grid, Mutable, Scalar, kernel
from hawk import _ir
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
