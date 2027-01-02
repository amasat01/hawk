# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A bind writes into the caller's own arrays and a direct call of a plan makes an output it is not given; the refusal of a
bind that leaves such an output out says so and names the call, while a bind that leaves out an argument no call makes
keeps the plain sentence."""

from __future__ import annotations

import numpy as np
import pytest

import hawk
from hawk import HawkError, Mutable, Scalar, Vector

N = 16


@hawk.kernel
def doubled(v: Vector[3], w: Mutable[Vector[3]]):
    w = v * 2.0


@hawk.kernel
def accumulated(x: Scalar, total: Mutable[Scalar]):
    total = total + x


@pytest.fixture(scope="module")
def plans(tmp_path_factory):
    root = tmp_path_factory.mktemp("bind_missing_output")
    bundle = hawk.build([doubled, accumulated], root, targets=("host",))
    return {
        k.name: hawk.plan(hawk.load(bundle.directory, k.name))
        for k in (doubled, accumulated)
    }


def test_a_bind_without_an_output_a_call_makes_is_refused_saying_why_and_naming_the_call(
    plans,
):
    with pytest.raises(HawkError) as refusal:
        plans["doubled"].bind(v=np.ones((3, N)))
    assert str(refusal.value) == (
        "kernel 'doubled': argument 'w': this kernel declares a 'mutable' slot for it, but no value was bound: "
        "bind writes into your own arrays, so pass one (a call of the plan, plan(...), makes it for you)"
    )


def test_a_bind_without_an_input_keeps_the_plain_sentence(plans):
    with pytest.raises(HawkError) as refusal:
        plans["doubled"].bind(w=np.zeros((3, N)))
    assert str(refusal.value) == (
        "kernel 'doubled': argument 'v': this kernel declares a 'plane_in' slot for it, but no value was bound"
    )


def test_a_bind_without_an_array_read_first_gives_the_initial_value_sentence_and_no_promise(
    plans,
):
    with pytest.raises(HawkError) as refusal:
        plans["accumulated"].bind(x=np.ones(N))
    assert "makes it for you" not in str(refusal.value)
    assert "needs an initial value: pass total=..." in str(refusal.value)


def test_a_direct_call_without_the_output_makes_it_and_matches_the_reference(plans):
    v = np.arange(3 * N, dtype=np.float64).reshape(3, N)
    np.testing.assert_allclose(
        hawk.to_numpy(plans["doubled"](v=v)), v * 2.0, rtol=1e-15
    )
