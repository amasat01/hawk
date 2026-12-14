# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A small vector held in a group body: built and updated per lane, kept in scratch, combined over the group.

A group combines scalars, so a vector value is combined component by component. Every value is checked against NumPy written
here, never against the kernel's own output: per group of eight lanes, the sum of the lanes' vectors and its norm are
``numpy.sum`` and ``numpy.linalg.norm``, the running sum is ``numpy.cumsum`` along the lanes.
"""

from __future__ import annotations

import numpy as np
import pytest

import hawk
from hawk import HawkError, Matrix, Mutable, Scalar, Vector
from hawk import math as m
from hawk.artifact import build_bundle

RNG = np.random.default_rng(20261209)
LANES = 19  # two groups of 8 and a last one of 3


@hawk.kernel
def vector_norm(p: Vector[3], y: Mutable[Scalar]):
    """The lane's vector, bumped component by component in a loop, summed over the group, then its length."""
    with hawk.group(lanes=8) as g:
        v = 2.0 * p
        for k in range(3):
            v[k] = v[k] + 1.0
        y = m.norm(g.sum(v))


@hawk.kernel
def vector_scratch(p: Vector[3], y: Mutable[Scalar]):
    """Each lane stores a vector, the group meets, each lane sums its right neighbour's vector over the group."""
    with hawk.group(lanes=8) as g:
        t = g.scratch("t", Vector[3])
        t[g.rank] = p * p
        g.barrier()
        y = m.norm(g.sum(t.at(g.rank + 1, edge="wrap")))


@hawk.kernel
def vector_running(p: Vector[3], q: Mutable[Vector[3]]):
    with hawk.group(lanes=8) as g:
        q = g.scan(p)


@hawk.kernel
def vector_before(p: Vector[3], q: Mutable[Vector[3]]):
    with hawk.group(lanes=8) as g:
        q = g.scan(p, exclusive=True)


@hawk.kernel
def vector_largest(p: Vector[3], q: Mutable[Vector[3]]):
    with hawk.group(lanes=8) as g:
        q = g.max(p)


KERNELS = [vector_norm, vector_scratch, vector_running, vector_before, vector_largest]


@pytest.fixture(scope="module")
def bundle(tmp_path_factory, cache_dir):
    """Every kernel above built for the host in float64, once."""
    return build_bundle(
        KERNELS,
        tmp_path_factory.mktemp("group_vector"),
        targets=("host",),
        cache_dir=cache_dir,
        options={"host.profile": "native"},
    )


def _run(bundle, name, **planes):
    hawk.run(hawk.load(bundle.directory, name), **planes)


def _per_group(field, one):
    """``one`` of each group of 8 lanes of the (lanes, 3) field, as the rows of its lanes."""
    return np.concatenate([one(field[s : s + 8]) for s in range(0, len(field), 8)])


def _spread(field, one):
    """``one`` of each group of 8 lanes, repeated for every lane of the group."""
    groups = [field[start : start + 8] for start in range(0, len(field), 8)]
    return np.concatenate([np.full(len(g), one(g)) for g in groups])


def _component_major(field):
    """The plane a kernel binds: one row per component."""
    return np.ascontiguousarray(field.T)


def test_the_length_of_the_sum_of_a_vector_updated_in_the_group_is_numpys(bundle):
    p = RNG.normal(size=(LANES, 3))
    y = np.zeros(LANES)
    _run(bundle, "vector_norm", p=_component_major(p), y=y)
    want = _spread(p, lambda g: np.linalg.norm((2.0 * g + 1.0).sum(axis=0)))
    np.testing.assert_allclose(y, want, rtol=1e-13)


def test_the_sum_over_a_group_of_vectors_kept_in_scratch_reads_the_neighbours_after_the_barrier(
    bundle,
):
    p = RNG.normal(size=(LANES, 3))
    y = np.zeros(LANES)
    _run(bundle, "vector_scratch", p=_component_major(p), y=y)
    want = _spread(p, lambda g: np.linalg.norm((g * g).sum(axis=0)))
    np.testing.assert_allclose(y, want, rtol=1e-13)


@pytest.mark.parametrize(
    ("name", "one"),
    [
        ("vector_running", lambda g: np.cumsum(g, axis=0)),
        ("vector_before", lambda g: np.cumsum(g, axis=0) - g),
        ("vector_largest", lambda g: np.broadcast_to(g.max(axis=0), g.shape)),
    ],
)
def test_a_vector_scanned_or_maximised_over_a_group_is_numpys_per_component(bundle, name, one):
    p = RNG.normal(size=(LANES, 3))
    q = np.zeros((3, LANES))
    _run(bundle, name, p=_component_major(p), q=q)
    np.testing.assert_allclose(q.T, _per_group(p, one), rtol=1e-13, atol=1e-15)


def test_a_matrix_is_not_combined_over_a_group_and_the_refusal_names_the_shape():
    with pytest.raises(HawkError, match=r"a value of shape \[2, 2\] is not combined in this step"):

        @hawk.kernel
        def matrix_total(a: Matrix[2, 2], y: Mutable[Scalar]):
            with hawk.group(lanes=8) as g:
                y = g.sum(a)[0, 0]
