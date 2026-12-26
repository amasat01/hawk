# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""What a built graph says about the arrays it carries and the kind of each node: ``arrays`` and ``node_kinds``. The rows are held
against what the builder bound."""

from __future__ import annotations

import numpy as np
import pytest

import hawk
from hawk import HawkError, Mutable, Param, Scalar, Vector
from hawk.graph import ArrayInfo

N = 6


@hawk.kernel
def lengthen(v: Vector[3], a: Param, y: Mutable[Scalar]):
    y = a * v[0]


@hawk.kernel
def halve(y: Scalar, w: Mutable[Scalar]):
    w = y * 0.5


@hawk.host_step
def note(w: Mutable[Scalar]):
    w[:] = w + 1.0


def _built(second_output: np.ndarray):
    v, y, w = np.zeros((3, N)), np.zeros(N), second_output

    @hawk.Graph.builder
    def program(v, y, w) -> hawk.Graph:
        g = hawk.Graph()
        lengthen(v, a=2.0, y=y)
        halve(y, w=w)
        note(w=w)
        return g

    return program(v, y, w)


def test_arrays_lists_each_bound_array_once_with_its_dtype_and_per_sample_shape():
    assert _built(np.zeros(N)).arrays() == (
        ArrayInfo("v", "float64", (3,)),
        ArrayInfo("y", "float64", ()),
        ArrayInfo("w", "float64", ()),
    )


def test_node_kinds_follow_the_order_of_the_labels():
    graph = _built(np.zeros(N))
    assert graph.node_kinds() == ["launch", "launch", "host_step"]
    assert len(graph.node_kinds()) == len(graph.node_labels())


def test_two_arrays_under_one_name_are_told_apart_by_their_launch():
    @hawk.Graph.builder
    def twice(a, b) -> hawk.Graph:
        g = hawk.Graph()
        halve(a, w=np.zeros(N))
        halve(b, w=np.zeros(N))
        return g

    names = [info.name for info in twice(np.ones(N), np.ones(N)).arrays()]
    assert names == ["halve.y", "halve.w", "halve#2.y", "halve#2.w"]


def test_arrays_of_a_graph_that_is_not_built_is_refused_by_name():
    with pytest.raises(HawkError, match="the graph is not built"):
        hawk.Graph().arrays()
