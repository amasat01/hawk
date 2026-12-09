# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The kernels the C target does not write yet are refused by name, each by the message that names the missing kind.

Each row turns red when its kind is written: the row is then restated as a value test against the host build's bytes and NumPy,
like the rows of ``test_embedded_bit_identity``.
"""

from __future__ import annotations

import _kernels as K
import pytest

import hawk
from hawk import Index, Int32, Mutable, Param, Scalar, Vector
from hawk.embedded import export
from hawk.errors import HawkError


@hawk.kernel
def component_sum(v: Vector[3], y: Mutable[Scalar]):
    s = 0.0
    for k in range(3):
        s = s + v[k]
    y = s


@hawk.kernel
def index_division(a: Index, b: Index, y: Mutable[Index]):
    y = a / b


@hawk.kernel
def integer_uniform(s: Param[Int32], y: Mutable[Int32]):
    y = s * 3


def _refused(kernel, tmp_path, cache_dir, mode="float64"):
    with pytest.raises(HawkError) as refusal:
        export(kernel, tmp_path, mode=mode, cache_dir=cache_dir)
    return str(refusal.value)


def test_a_component_read_at_a_loop_index_is_refused_naming_its_op_kind(tmp_path, cache_dir):
    assert "does not write the op kind component_at" in _refused(component_sum, tmp_path, cache_dir)


def test_a_vector_built_by_a_body_kind_is_refused_naming_its_op_kind(tmp_path, cache_dir):
    assert "does not write the op kind as_vec3" in _refused(K.as_body, tmp_path, cache_dir)


def test_an_index_output_is_refused_naming_its_role_and_element(tmp_path, cache_dir):
    assert "the C target has no argument of role mutable and element i32" in _refused(index_division, tmp_path, cache_dir)


def test_an_integer_uniform_is_refused_naming_its_role_and_element(tmp_path, cache_dir):
    assert "the C target has no argument of role uniform and element int32" in _refused(integer_uniform, tmp_path, cache_dir)


def test_the_reverse_of_a_loop_reading_a_vector_by_its_index_is_refused_naming_the_op_kind_it_needs(tmp_path, cache_dir):
    import hawk.diff

    reverse = hawk.Kernel("component_sum_reverse", hawk.diff.vjp(component_sum, wrt=("v",)))
    assert "does not write the op kind add_at" in _refused(reverse, tmp_path, cache_dir)
