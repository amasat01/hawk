# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A helper whose source the kernel-body rewrite cannot take runs as written, as long as it never asks a traced value for
its truth: a boolean operator, a conditional expression or a comparison chain on a plain Python value is plain Python. The
same forms on a traced value are refused with the rewrite's sentence. Each value row runs on the host and is held against
the closed form in NumPy; one row counts the effects of a helper the rewrite takes, which run once."""

from __future__ import annotations

import numpy as np
import pytest

import hawk
import hawk.math as m
from hawk import HawkError, Mutable, Scalar

X = np.linspace(-1.5, 2.5, 9)
#: the rewrite's refusal of a helper it cannot take, met when the helper asks a traced value for its truth
REFUSED = r"helper '\w+' reaches traced control flow, so it is inlined like a kernel body, and a kernel body refuses it"


def flat_start(v, scale=None):
    base = m.vec(*[0.0] * 3)
    return m.dot(base, base) + v * (scale or 1.0)


def with_and(v, a=1.0, b=2.0):
    return m.dot(*[m.vec(1.0, 0.0, 0.0)] * 2) * v * (a and b)


def with_or(v, s=None):
    return m.dot(*[m.vec(1.0, 0.0, 0.0)] * 2) * v * (s or 3.0)


def with_not(v, flag=False):
    return m.dot(*[m.vec(1.0, 0.0, 0.0)] * 2) * v * (1.0 + (not flag))


def with_conditional(v, k=2):
    return m.dot(*[m.vec(1.0, 0.0, 0.0)] * 2) * v * (4.0 if k > 1 else 1.0)


def with_chain(v, k=2):
    return m.dot(*[m.vec(1.0, 0.0, 0.0)] * 2) * v * (1.0 if 0 < k < 3 else 7.0)


STATIC = {
    "or with unpacking": (flat_start, 1.0),
    "and": (with_and, 2.0),
    "or": (with_or, 3.0),
    "not": (with_not, 2.0),
    "conditional expression": (with_conditional, 4.0),
    "comparison chain": (with_chain, 1.0),
}


@pytest.mark.parametrize("form", sorted(STATIC))
def test_a_helper_the_rewrite_refuses_runs_as_written_on_a_static_value_and_equals_numpy(
    form, cache_dir
):
    helper, factor = STATIC[form]

    @hawk.kernel
    def k(x: Scalar, y: Mutable[Scalar]):
        y = helper(x)

    y = np.zeros_like(X)
    hawk.deploy(k, targets=("host",), cache_dir=cache_dir).run(x=X, y=y)
    np.testing.assert_array_equal(y, factor * X)


def traced_and(v):
    return m.dot(*[m.vec(1.0, 0.0, 0.0)] * 2) * (v and 2.0)


def traced_or(v):
    return m.dot(*[m.vec(1.0, 0.0, 0.0)] * 2) * (v or 2.0)


def traced_not(v):
    return m.dot(*[m.vec(1.0, 0.0, 0.0)] * 2) * (not v)


def traced_conditional(v):
    return m.dot(*[m.vec(1.0, 0.0, 0.0)] * 2) * (2.0 if v > 0 else 1.0)


def traced_chain(v):
    return m.dot(*[m.vec(1.0, 0.0, 0.0)] * 2) * (1.0 if 0 < v < 3 else 7.0)


@pytest.mark.parametrize(
    "helper", [traced_and, traced_or, traced_not, traced_conditional, traced_chain]
)
def test_the_same_forms_on_a_traced_value_are_refused_with_the_rewrite_sentence(helper):
    with pytest.raises(HawkError, match=REFUSED + r".*argument unpacking"):

        @hawk.kernel
        def k(x: Scalar, y: Mutable[Scalar]):
            y = helper(x)


EFFECTS: list = []


def counted_clamp(v):
    """A helper the rewrite takes (a branch on a traced value) with an effect: one entry per run of its body."""
    EFFECTS.append("ran")
    if v > 1.0:
        v = 1.0
    return v


def test_a_helper_the_rewrite_takes_runs_its_effects_once_and_equals_numpy(cache_dir):
    EFFECTS.clear()

    @hawk.kernel
    def k(x: Scalar, y: Mutable[Scalar]):
        y = counted_clamp(x)

    assert EFFECTS == ["ran"]
    y = np.zeros_like(X)
    hawk.deploy(k, targets=("host",), cache_dir=cache_dir).run(x=X, y=y)
    np.testing.assert_array_equal(y, np.minimum(X, 1.0))
