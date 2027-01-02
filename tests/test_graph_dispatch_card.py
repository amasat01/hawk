# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A segmented dispatch group is not recorded on a card: the card reads its classes back to the host at each launch, so recording
a graph over one is refused by name, with the reason."""

from __future__ import annotations

import pytest
from conftest import Place, _xp
from test_graph_reverse import (
    _gradient_flows_through_a_segmented_group_and_the_launch_after_it,
    _gradient_is_the_slope_of_the_arm_each_sample_takes,
    _replays_like_the_unrecorded_graph,
)

from hawk import HawkError

pytestmark = pytest.mark.gpu

REFUSAL = r"SEGMENTED group reads its classes back to the host at each launch and is not recorded"


@pytest.fixture
def card():
    """The card, through cupy."""
    return Place(_xp("device"))


def test_a_segmented_dispatch_group_is_refused_by_name_when_a_graph_over_it_is_recorded_on_the_card(card):
    with pytest.raises(HawkError, match=REFUSAL):
        _replays_like_the_unrecorded_graph(card, "segmented")


def test_the_gradient_through_a_segmented_dispatch_group_is_refused_by_name_on_the_card(card):
    with pytest.raises(HawkError, match=REFUSAL):
        _gradient_is_the_slope_of_the_arm_each_sample_takes(card, "segmented")


def test_a_gradient_through_a_segmented_group_and_the_launch_after_it_is_refused_by_name_on_the_card(card):
    with pytest.raises(HawkError, match=REFUSAL):
        _gradient_flows_through_a_segmented_group_and_the_launch_after_it(card)
