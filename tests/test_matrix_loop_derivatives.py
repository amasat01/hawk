# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The derivatives of kernels that step a matrix in a loop, one matrix per sample.

Each kernel multiplies matrices in one or two loops of three trips and reads what the loops leave. Its forward and its
reverse derivative by ``a`` are built, run and compared with NumPy, at sizes on both sides of the 64 elements a thread keeps.

The reference is NumPy's product of the same matrices at ``a + i h d``: with ``h = 1e-30`` the imaginary part over ``h`` is the
exact tangent along ``d``, with nothing subtracted. The reverse derivative is compared element by element, each element of
``a`` giving one direction.

The bound counts roundings. Every output is a sum of products of at most ``degree`` matrices. A step of either derivative
adds two matrix products, ``2 n`` terms of an element, then at most scales and adds twice, so one term of a tangent passes
through at most ``k = degree (2 n + 2)`` roundings, and one of the adjoint through ``2 n n`` more, where the reference sums the
elements of both outputs. Each side is then within ``gamma(k)`` of the exact value, times the same derivative of the operands'
magnitudes, whose terms are all positive.
"""

from __future__ import annotations

from typing import Callable, NamedTuple

import numpy as np
import pytest
from conftest import gamma

import hawk
from hawk import Kernel, Matrix, Mutable
from hawk.diff import jvp, vjp

SAMPLES = 5
STEP = 1e-30
SIZES = (3, 5, 8, 9, 12)


def _squared(x):
    for _ in range(3):
        x = x @ x
    return x


def _stored(n):
    @hawk.kernel
    def loop_stored(a: Matrix[n, n], b: Matrix[n, n], y: Mutable[Matrix[n, n]], z: Mutable[Matrix[n, n]]):
        x = 1.0 * a
        for _ in range(3):
            x = x @ x
        y = x
        z = b @ b

    return loop_stored


def _one_product(n):
    @hawk.kernel
    def loop_one_product(a: Matrix[n, n], b: Matrix[n, n], y: Mutable[Matrix[n, n]], z: Mutable[Matrix[n, n]]):
        x = 1.0 * a
        for _ in range(3):
            x = x @ x
        y = x @ a
        z = b @ b

    return loop_one_product


def _shared_product(n):
    @hawk.kernel
    def loop_shared_product(a: Matrix[n, n], b: Matrix[n, n], y: Mutable[Matrix[n, n]], z: Mutable[Matrix[n, n]]):
        x = 1.0 * a
        for _ in range(3):
            x = x @ x
        p = x @ a
        y = p @ a
        z = p @ b

    return loop_shared_product


def _shared_product_of(a, b):
    p = _squared(a) @ a
    return p @ a, p @ b


def _two_terms(n):
    @hawk.kernel
    def loop_two_terms(a: Matrix[n, n], b: Matrix[n, n], y: Mutable[Matrix[n, n]], z: Mutable[Matrix[n, n]]):
        x = 1.0 * a
        for _ in range(3):
            h = x @ x
            x = 0.5 * (h @ b) + 0.25 * h
        y = x @ a
        z = b @ b

    return loop_two_terms


def _two_terms_of(a, b):
    x = a
    for _ in range(3):
        x = 0.5 * (x @ x @ b) + 0.25 * (x @ x)
    return x @ a, b @ b


def _two_loops_apart(n):
    @hawk.kernel
    def two_loops_apart(a: Matrix[n, n], b: Matrix[n, n], y: Mutable[Matrix[n, n]], z: Mutable[Matrix[n, n]]):
        x = 1.0 * a
        for _ in range(3):
            x = x @ x
        w = 1.0 * b
        for _ in range(3):
            w = w @ w
        y = x @ a
        z = w @ b

    return two_loops_apart


def _two_loops_joined(n):
    @hawk.kernel
    def two_loops_joined(a: Matrix[n, n], b: Matrix[n, n], y: Mutable[Matrix[n, n]], z: Mutable[Matrix[n, n]]):
        x = 1.0 * a
        for _ in range(3):
            x = x @ x
        w = 1.0 * b
        for _ in range(3):
            w = w @ w
        y = x @ a
        z = w @ x

    return two_loops_joined


def _loop_after_loop(n):
    @hawk.kernel
    def loop_after_loop(a: Matrix[n, n], b: Matrix[n, n], y: Mutable[Matrix[n, n]], z: Mutable[Matrix[n, n]]):
        x = 1.0 * a
        for _ in range(3):
            x = x @ x
        w = 1.0 * x
        for _ in range(3):
            w = w @ b
        y = x @ a
        z = w @ x

    return loop_after_loop


def _loop_after_loop_of(a, b):
    x = _squared(a)
    return x @ a, x @ b @ b @ b @ x


class Shape(NamedTuple):
    """A kernel, the same outputs in NumPy, and what its derivative by ``a`` depends on."""

    #: The kernel at a size.
    kernel: Callable
    #: ``(y, z)`` of ``a`` and ``b`` in NumPy.
    outputs: Callable
    #: The largest number of matrices multiplied in one term of an output.
    degree: int
    #: Whether the derivative reads ``b``.
    reads_b: bool
    #: Whether ``z`` depends on ``a``.
    z_moves: bool


SHAPES = {
    "the value of the loop stored": Shape(_stored, lambda a, b: (_squared(a), b @ b), 8, False, False),
    "one product after the loop": Shape(_one_product, lambda a, b: (_squared(a) @ a, b @ b), 9, False, False),
    "a product two others read after the loop": Shape(_shared_product, _shared_product_of, 10, True, True),
    "a step of two terms": Shape(_two_terms, _two_terms_of, 16, True, False),
    "two loops read apart": Shape(_two_loops_apart, lambda a, b: (_squared(a) @ a, _squared(b) @ b), 9, False, False),
    "two loops read together": Shape(
        _two_loops_joined, lambda a, b: (_squared(a) @ a, _squared(b) @ _squared(a)), 16, True, True
    ),
    "a loop started from the value of another": Shape(_loop_after_loop, _loop_after_loop_of, 19, True, True),
}


def _matrices(n, count):
    """``count`` operands of one ``n x n`` matrix per sample, their products neither growing nor vanishing."""
    rng = np.random.default_rng(n)
    return rng.standard_normal((count, SAMPLES, n, n)) / np.sqrt(n)


def _tangents(shape, a, b, direction):
    """The exact tangents of ``y`` and ``z`` along ``direction``, to rounding; zeros for an output ``a`` does not reach."""
    at = a + 1j * STEP * direction
    return [np.broadcast_to(np.imag(out) / STEP, at.shape) for out in shape.outputs(at, b)]


def _adjoint(shape, a, b, bar_y, bar_z):
    """The adjoint of ``a``: for each element of ``a``, the outputs' tangents along it summed against the outputs' adjoints."""
    n = a.shape[-1]
    along = np.eye(n * n).reshape(n * n, 1, n, n)
    dot_y, dot_z = _tangents(shape, a, b, along)
    moved = np.sum(bar_y * dot_y, axis=(2, 3)) + np.sum(bar_z * dot_z, axis=(2, 3))
    return moved.T.reshape(a.shape)


def _plane(matrices, place):
    """One matrix per sample as the plane a kernel reads: its elements by row along the first axis, the samples along the last."""
    return place.array(np.ascontiguousarray(matrices.reshape(SAMPLES, -1).T))


def _answers(kernel, place, values):
    """What ``kernel`` answers where ``place`` is, each output one square matrix per sample."""
    target = "host" if place.library is np else "cuda"
    answer = hawk.deploy(kernel, targets=(target,))(**{name: _plane(v, place) for name, v in values.items()})
    named = dict(answer) if hasattr(answer, "keys") else {"bar_a": answer}
    return {name: place.host(v).T.reshape(values["a"].shape) for name, v in named.items()}


def _assert_within(name, got, want, scale, roundings):
    bound = 2 * gamma(roundings, "float64") * scale
    excess = np.abs(got - want) - bound
    assert np.all(excess <= 0), f"{name} passes its bound by {excess.max():.3g}"


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("name", SHAPES)
def test_the_forward_derivative_of_a_matrix_loop_matches_numpy(name, n, place):
    shape = SHAPES[name]
    a, b, direction = _matrices(n, 3)
    values = {"a": a, "dot_a": direction} | ({"b": b} if shape.reads_b else {})
    primal = shape.kernel(n)
    got = _answers(Kernel(f"{primal.name}_jvp", jvp(primal, wrt=("a",))), place, values)
    want = _tangents(shape, a, b, direction)
    scale = _tangents(shape, np.abs(a), np.abs(b), np.abs(direction))
    for k, output in enumerate(("dot_y", "dot_z")):
        _assert_within(output, got[output], want[k], scale[k], shape.degree * (2 * n + 2))


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("name", SHAPES)
def test_the_reverse_derivative_of_a_matrix_loop_matches_numpy(name, n, place):
    shape = SHAPES[name]
    a, b, bar_y, bar_z = _matrices(n, 4)
    values = {"a": a, "bar_y": bar_y} | ({"b": b} if shape.reads_b else {}) | ({"bar_z": bar_z} if shape.z_moves else {})
    primal = shape.kernel(n)
    got = _answers(Kernel(f"{primal.name}_vjp", vjp(primal, wrt=("a",))), place, values)
    want = _adjoint(shape, a, b, bar_y, bar_z)
    scale = _adjoint(shape, *(np.abs(v) for v in (a, b, bar_y, bar_z)))
    _assert_within("bar_a", got["bar_a"], want, scale, shape.degree * (2 * n + 2) + 2 * n * n)
