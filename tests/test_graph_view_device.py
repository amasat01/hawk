# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A graph over card arrays is described before it is built, as the library derives it, and the same after the build.

The kernels and the hand-written edge are those of ``test_graph_view``: the first launch writes ``y``, the second reads it.
"""

from __future__ import annotations

import pytest

import hawk
import test_graph_view as view
from hawk.graph import Edge

pytestmark = pytest.mark.gpu


def _on_card():
    cupy = pytest.importorskip("cupy")
    y, w = cupy.zeros(view.N), cupy.zeros(view.N)
    graph = hawk.Graph().add(hawk.deploy(view.axpb).bind(x=cupy.asarray(view.X), a=2.0, b=1.0, y=y), name="first")
    return graph.add(hawk.deploy(view.twice).bind(y=y, w=w), name="second")


def test_a_graph_over_card_arrays_not_built_yet_states_its_edges_and_they_are_those_after_build():
    graph = _on_card()
    before = graph.edges()
    assert before == (Edge(0, 1, "y", "RAW"),)
    assert (graph.node_labels(), graph.node_kinds(), graph.num_nodes()) == (["first", "second"], ["launch", "launch"], 2)
    assert graph.edges() == before
    built = graph.build()
    assert built.edges() == before and built.node_labels() == ["first", "second"]
    assert built.schedule() == ((0,), (1,))


def test_a_graph_over_card_arrays_described_before_build_still_takes_more_launches_and_builds_what_was_added():
    cupy = pytest.importorskip("cupy")
    graph = _on_card()
    assert graph.num_nodes() == 2
    graph.add(hawk.deploy(view.twice).bind(y=cupy.zeros(view.N), w=cupy.zeros(view.N)), name="third")
    built = graph.build()
    assert built.node_labels() == ["first", "second", "third"]
