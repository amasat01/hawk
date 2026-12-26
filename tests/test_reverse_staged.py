# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``hawk.reverse`` over a launch of a kernel that reads a value reduced over every sample: such a kernel runs in stages (the
reduction, then what reads it), and its reverse is the stages' reverses, each against its own unit.

Each row names two oracles: the closed form of the gradient, worked out by hand from the kernel's definition, and central differences
of the forward replay of the same graph. The closed forms are held to 1e-12 of the largest gradient; a central difference of a
function of the squares of the inputs is exact to rounding, so its error is the forward's rounding over the step: held to 1e-6 of the
largest gradient at ``H = 1e-5``. A value that is one number (a whole-run sum, a mean) is a one-element plane.
"""

from __future__ import annotations

import numpy as np
import pytest

import hawk
from hawk import HawkError, Mutable, Param, Scalar

N = 64
X = 0.5 + np.random.default_rng(11).random(N)
G = np.random.default_rng(12).standard_normal(N)
A = 1.5
H = 1e-5
CLOSED, DIFFERENCES = 1e-12, 1e-6


@hawk.kernel
def whole(x: Scalar, a: Param, out: Mutable[Scalar]):
    out = a * hawk.sum(x * x)


@hawk.kernel
def share(x: Scalar, z: Mutable[Scalar]):
    z = x / hawk.sum(x)


@hawk.kernel
def two_sums(x: Scalar, z: Mutable[Scalar]):
    z = x * hawk.sum(x) - hawk.sum(x * x)


@hawk.kernel
def spread(x: Scalar, var: Mutable[Scalar]):
    mu = hawk.mean(x)
    var = hawk.mean((x - mu) * (x - mu))


def _graph(kernel, **planes):
    graph = hawk.Graph(record=True)
    graph.add(hawk.deploy(kernel, reverse=True).bind(**planes), name="staged")
    graph.build()
    return graph


def _rows(kernel, out_name, size, seed, **numbers):
    """``(gradients, central differences)`` of ``seed . output`` with respect to ``x``: the gradients ``hawk.reverse`` returns after
    one launch, and the central differences of relaunches of the same graph over a shifted copy of ``x`` in its bound plane."""
    x, out = X.copy(), np.zeros(size)
    graph = _graph(kernel, x=x, **{out_name: out}, **numbers)
    graph.launch()
    got = {name: np.asarray(value) for name, value in hawk.reverse(graph.record, {out_name: seed}).items()}

    def value(shifted):
        x[:] = shifted
        graph.launch()
        return seed @ out

    steps = np.eye(N) * H
    return got, np.array([(value(X + steps[j]) - value(X - steps[j])) / (2 * H) for j in range(N)])


def _agrees(got, closed, differences):
    scale = np.abs(closed).max()
    assert np.abs(got - closed).max() <= CLOSED * scale
    assert np.abs(got - differences).max() <= DIFFERENCES * scale


def test_a_number_times_a_whole_run_sum_reverses_to_the_broadcast_of_the_sums_adjoint():
    seed = np.array([2.0])
    got, differences = _rows(whole, "out", 1, seed, a=A)
    closed = 2.0 * A * X * seed[0]
    _agrees(got["x"], closed, differences)
    # d out / d a = sum(x * x): a number's gradient is one value
    assert abs(float(got["a"]) - seed[0] * np.sum(X * X)) <= CLOSED * seed[0] * np.sum(X * X)


def test_a_sum_feeding_a_per_sample_expression_reverses_through_both_stages():
    got, differences = _rows(share, "z", N, G)
    s = X.sum()
    closed = G / s - (G @ X) / s**2
    _agrees(got["x"], closed, differences)


def test_two_sums_read_by_one_expression_reverse_to_the_sum_of_their_adjoints():
    got, differences = _rows(two_sums, "z", N, G)
    closed = G @ X + X.sum() * G - 2.0 * G.sum() * X
    _agrees(got["x"], closed, differences)


def test_a_sum_that_reads_an_earlier_sum_reverses_through_three_stages():
    seed = np.array([0.75])
    got, differences = _rows(spread, "var", 1, seed)
    closed = seed[0] * 2.0 / N * (X - X.mean())
    _agrees(got["x"], closed, differences)


def test_a_whole_run_value_held_in_a_plane_of_many_samples_is_refused_by_name_when_the_graph_is_built():
    with pytest.raises(HawkError, match=r"adjoint of a one-element plane \(a cell\); 'out' is not one"):
        _graph(whole, x=X.copy(), a=A, out=np.zeros(N))
