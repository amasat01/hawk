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
import hawk.math as hm
from hawk import Index, Int32, Matrix, Mutable, Param, Scalar, Terminated, Vector, WideOut
from hawk.diff import vjp
from hawk.embedded import export
from hawk.errors import HawkError
from hawk.trace.kernel import Kernel


@hawk.kernel
def spectrum(A: Matrix[3, 3], w: Mutable[Vector[3]], V: Mutable[Matrix[3, 3]], info: Mutable[Int32]):
    w, V, info = hm.eigh(A)


@hawk.kernel
def component_sum(v: Vector[3], y: Mutable[Scalar]):
    s = 0.0
    for k in range(3):
        s = s + v[k]
    y = s


@hawk.kernel
def recurrence(x: Scalar, g: Param, y: Mutable[Scalar]):
    s = x
    for _k in range(64):
        s = hm.tanh(g * s)
    y = s


@hawk.kernel
def index_division(a: Index, b: Index, y: Mutable[Index]):
    y = a / b


@hawk.kernel
def integer_uniform(s: Param[Int32], y: Mutable[Int32]):
    y = s * 3


@hawk.kernel
def wide_output(x: Scalar, terminated: Terminated, w: WideOut[Scalar]):
    w = x * 2.0


def _derivative(kernel):
    return Kernel(f"{kernel.name}_vjp", vjp(kernel))


def _refused(kernel, tmp_path, cache_dir, mode="float64"):
    with pytest.raises(HawkError) as refusal:
        export(kernel, tmp_path, mode=mode, cache_dir=cache_dir)
    return str(refusal.value)


def test_an_eigenproblem_is_refused_naming_its_op_kind(tmp_path, cache_dir):
    assert "the C target does not write the op kind eigh" in _refused(spectrum, tmp_path, cache_dir)


def test_a_component_read_at_a_loop_index_is_refused_naming_its_op_kind(tmp_path, cache_dir):
    assert "does not write the op kind component_at" in _refused(component_sum, tmp_path, cache_dir)


def test_the_reverse_of_a_loop_is_refused_naming_the_tape_read(tmp_path, cache_dir):
    assert "does not write the node class TapeRead" in _refused(_derivative(recurrence), tmp_path, cache_dir)


def test_a_vector_built_by_a_body_kind_is_refused_naming_its_op_kind(tmp_path, cache_dir):
    assert "does not write the op kind as_vec3" in _refused(K.as_body, tmp_path, cache_dir)


def test_an_index_output_is_refused_naming_its_role_and_element(tmp_path, cache_dir):
    assert "the C target has no argument of role mutable and element i32" in _refused(index_division, tmp_path, cache_dir)


def test_an_integer_uniform_is_refused_naming_its_role_and_element(tmp_path, cache_dir):
    assert "the C target has no argument of role uniform and element int32" in _refused(integer_uniform, tmp_path, cache_dir)


def test_a_wide_output_is_refused_by_its_name(tmp_path, cache_dir):
    assert "an output of several values per sample (wide output)" in _refused(wide_output, tmp_path, cache_dir)
