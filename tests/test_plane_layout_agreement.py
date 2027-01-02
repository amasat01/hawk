# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""hawk's plane classifier on a corpus of arrays, every one-sample shape and the ``samples_first`` / ``samples_last`` markers.

The rule is ``hawk._plane_layout.plane_layout``. Each row states the word it must give as a literal, with the rule that
produces it beside the table, so a reader can recompute every word by hand from the shape and strides."""

from __future__ import annotations

import numpy as np
import pytest

from hawk._plane_layout import plane_layout

W, N = 3, 8


#: Every corpus array with the word its shape and strides give, for width ``W = 3``. The rule, for an array that is not one
#: sample: when it is not 2-D it is "native"; when its first extent is ``W`` it is "native" (``(W, L)`` is the native
#: layout); when its second extent is not ``W`` it is "native" too (it reads as nothing else); otherwise it is sample-major
#: ``(L, W)``: "view" when its transpose is C-contiguous (the bytes ARE the native layout), "copy" when only a copy could
#: bind it. ``(W, W)`` reads both ways and is "ambiguous".
def _corpus():
    base = np.zeros((W, N))
    return [
        (base, "native"),                                   # (3, 8): first extent is W
        (base.T, "view"),                                   # (8, 3), strides (8, 64): the transpose is C-contiguous
        (np.zeros((N, W)), "copy"),                         # (8, 3) C order: the transpose is not C-contiguous
        (np.zeros((W, W)), "ambiguous"),                    # (3, 3): both readings
        (np.zeros((W, W)).T, "ambiguous"),                  # still (3, 3)
        (np.zeros((1, W)), "view"),                         # (1, 3): one row is contiguous in both orders
        (np.zeros((W, 1)), "native"),                       # (3, 1): first extent is W
        (np.zeros((N, 2 * W))[:, ::2], "copy"),             # (8, 3), strides (48, 16): a gap, so only a copy binds
        (np.zeros((2 * W, N))[::2].T, "copy"),              # (8, 3), strides (8, 128): skipped source rows
        (np.zeros((2, N)), "native"),                       # (2, 8): neither extent is W
        (np.zeros(N), "native"),                            # 1-D
    ]


def test_hawk_classifies_every_corpus_array_as_stated():
    for a, expected in _corpus():
        assert plane_layout(memoryview(a), W) == expected, (a.shape, a.strides)


#: ONE SAMPLE: ``(head, flat width, shape, expected)``. A shape that is both a
#: batch and one sample is a batch (native is never guessed away).
_SINGLE_CORPUS = [
    ((), 1, (), "single"),               # a 0-d array (a number's shape)
    ((), 1, (1,), "native"),             # a batch of one
    ((), 1, (N,), "native"),
    ((3,), 3, (3,), "single"),
    ((3,), 3, (3, 1), "native"),         # a batch of one
    ((3,), 3, (3, 3), "ambiguous"),      # a batch of w: both readings, refused
    ((3,), 3, (1, 3), "view"),           # sample-major batch of one
    ((4,), 4, (4,), "single"),           # a quaternion
    ((4,), 4, (4, 1), "native"),
    ((4,), 4, (1, 4), "view"),
    ((2, 3), 6, (2, 3), "single"),       # a matrix as (r, c)
    ((2, 3), 6, (6,), "single"),         # ... or flat (r*c,)
    ((2, 3), 6, (6, 1), "native"),
    ((3, 1), 3, (3, 1), "native"),       # Matrix[r, 1] given (r, 1): a batch
]


@pytest.mark.parametrize("head,width,shape,expected", _SINGLE_CORPUS)
def test_hawk_classifies_every_single_sample_shape_as_stated(head, width, shape, expected):
    assert plane_layout(memoryview(np.zeros(shape)), width) == expected


#: ``(array, axis marker, per-call layout, expected word)``. A marker names the axis that holds the samples and beats the
#: call's layout. Samples first ("first"): sample-major, so "view" when the transpose is C-contiguous (the transpose of a
#: C-order square and an F-order square are), else "copy". Samples last ("last"): "native". Neither: "ambiguous" for
#: ``(W, W)``. A marker the shape contradicts is a "conflict": "first" needs a second extent of ``W``, "last" a first.
def _marker_cases():
    square_c, square_f = np.zeros((W, W)), np.asfortranarray(np.zeros((W, W)))
    cases = []
    for a, first in ((square_c, "copy"), (square_c.T, "view"), (square_f, "view")):
        cases += [(a, None, None, "ambiguous"), (a, None, "samples_first", first), (a, None, "samples_last", "native")]
        cases += [(a, "first", layout, first) for layout in (None, "samples_first", "samples_last")]
        cases += [(a, "last", layout, "native") for layout in (None, "samples_first", "samples_last")]
    for a, none, first, last in ((np.zeros((W, N)), "native", "conflict", "native"),
                                 (np.zeros((W, N)).T, "view", "view", "conflict"),
                                 (np.zeros((N, W)), "copy", "copy", "conflict")):
        cases += [(a, None, None, none), (a, "first", None, first), (a, "last", None, last)]
    return cases


def test_hawk_resolves_the_ambiguous_cases_and_markers_as_stated():
    for a, axis, layout, expected in _marker_cases():
        assert plane_layout(memoryview(a), W, axis, layout) == expected, (a.shape, a.strides, axis, layout)
