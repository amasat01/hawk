# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Reverse of a recorded graph where a later launch stores only part of a plane an earlier launch wrote: the elements the later
launch left pass their cotangent to the earlier one. Every gradient is against its closed form."""

import numpy as np
import pytest

import hawk
from hawk import Index, Mutable, Scalar, Terminated

A = np.array([1.2, 0.6, -0.9, 1.4, 0.8, -1.1])
X = np.array([0.7, -0.8, 0.9, 1.1, -1.3, 1.5])
BAR = np.array([1.25, -0.5, 3.5, 2.0, -1.5, 0.75])
MASK = np.array([0, 1, 0, 1, 0, 0], bool)


@hawk.kernel
def triple(z: Scalar, y: Mutable[Scalar]):
    y = 3.0 * z


@hawk.kernel
def double_live(x: Scalar, terminated: Terminated, y: Mutable[Scalar]):
    y = 2.0 * x


@hawk.kernel
def double_keyed(x: Scalar, key: Index, y: Mutable[Scalar]):
    hawk.scatter(y)[key] = 2.0 * x


@hawk.Graph.builder
def repeated(g: hawk.Graph, bound, cell):
    """``bound`` three times, while ``cell`` holds."""
    for _ in range(3):
        if not cell:
            break
        g.add(bound)


def _gradients(kernel, x, extra, loop):
    first = hawk.deploy(triple, reverse=True)
    later = hawk.deploy(kernel, reverse=True)
    y = np.zeros(6)
    graph = hawk.Graph(record=True)
    graph.add(first.bind(z=A.copy(), y=y))
    bound = later.bind(x=x, y=y, **extra)
    if loop:
        repeated(graph, bound, np.array([1], np.uint32))
    else:
        graph.add(bound)
    graph.build()
    graph.launch()
    return hawk.reverse(graph.record, {"y": BAR.copy()})


@pytest.mark.parametrize("loop", [False, True])
def test_a_finished_sample_passes_the_cotangent_of_its_element_to_the_earlier_launch(loop):
    got = _gradients(double_live, X.copy(), {"terminated": MASK.copy()}, loop)
    np.testing.assert_allclose(got["z"], np.where(MASK, 3.0 * BAR, 0.0), rtol=1e-12)
    np.testing.assert_allclose(got["x"], np.where(MASK, 0.0, 2.0 * BAR), rtol=1e-12)


@pytest.mark.parametrize("loop", [False, True])
def test_a_keyed_store_passes_the_cotangent_of_the_elements_no_key_names(loop):
    keys = np.array([1, 2, 4], np.int32)
    got = _gradients(double_keyed, X[:3].copy(), {"key": keys}, loop)
    left = np.ones(6, bool)
    left[keys] = False
    np.testing.assert_allclose(got["z"], np.where(left, 3.0 * BAR, 0.0), rtol=1e-12)
    np.testing.assert_allclose(got["x"], 2.0 * BAR[keys], rtol=1e-12)
