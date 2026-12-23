# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A host step refuses a strided array as a kernel does: when the step is bound to it, naming the step and the argument, with a
contiguous copy as the way out. A contiguous array of the same values runs; the oracle is NumPy's own arithmetic."""

from __future__ import annotations

import numpy as np
import pytest

import hawk
from hawk import HawkError, Mutable

BASE = np.arange(8.0)


@hawk.host_step
def doubled(x: Mutable):
    x *= 2.0


@hawk.host_step
def total(x, y: Mutable):
    y[0] = x.sum()


def strided(writable: bool) -> np.ndarray:
    view = BASE.copy()[::2]
    view.flags.writeable = writable
    return view


def test_a_writable_strided_array_is_refused_at_the_bind_naming_the_step_and_the_argument():
    with pytest.raises(HawkError) as refused:
        doubled(x=strided(True))
    sentence = str(refused.value)
    assert "host_step doubled" in sentence and "argument 'x'" in sentence
    assert "must be C-contiguous" in sentence and "contiguous copy" in sentence


def test_a_read_only_strided_array_is_refused_naming_the_step_and_the_argument():
    with pytest.raises(HawkError) as refused:
        total(x=strided(False), y=np.zeros(1))
    sentence = str(refused.value)
    assert "host_step total" in sentence and "argument 'x'" in sentence
    assert "contiguous copy" in sentence


def test_the_argument_named_is_the_strided_one_of_two():
    with pytest.raises(HawkError, match="argument 'y'"):
        total(x=np.ones(4), y=np.zeros(8)[::2])


def test_a_contiguous_copy_of_the_same_values_runs_and_gives_the_reference():
    x = np.ascontiguousarray(strided(True))
    hawk.Graph().add(doubled(x=x)).build().launch()
    np.testing.assert_array_equal(x, 2.0 * BASE[::2])
