# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Derivatives of the Fourier transforms, and the real-to-complex and complex-to-real calls on their own.

A transform is linear, so its forward derivative is the same transform of the tangent, and its reverse derivative is the
transpose under the real inner product of the stored values (``adjoint=True``). The transpose is checked by the
defining identity ``<F x, c> = <x, F^T c>`` on random planes; the forward derivative against NumPy's transform of the
tangent; the direct calls against ``np.fft.rfftn`` and ``np.fft.irfftn``.
"""

from __future__ import annotations

import numpy as np
import pytest

import hawk
import hawk.diff
from hawk import Mutable, Scalar

RNG = np.random.default_rng(20260207)


def complex_plane(z):
    """The float plane (real part, imaginary part last) of the complex NumPy array ``z``."""
    return np.ascontiguousarray(np.stack([z.real, z.imag], axis=-1))


def as_complex(plane):
    return plane[..., 0] + 1j * plane[..., 1]


def random_complex(shape):
    return RNG.normal(size=shape) + 1j * RNG.normal(size=shape)


def stored_dot(a, b):
    """The real inner product of two planes over every stored value."""
    return float(np.sum(np.asarray(a) * np.asarray(b)))


@pytest.mark.parametrize("norm", ["backward", "forward", "ortho"])
@pytest.mark.parametrize("axes", [None, (1,), (0, 1)])
def test_the_adjoint_of_c2c_is_the_transpose_under_the_stored_inner_product(axes, norm):
    """Oracle: ``<F x, c> = <x, F^T c>`` for random ``x`` and ``c``."""
    x, c = complex_plane(random_complex((4, 6))), complex_plane(random_complex((4, 6)))
    forward = hawk.fft.c2c(x, axes=axes, norm=norm)
    transposed = hawk.fft.c2c(c, axes=axes, norm=norm, adjoint=True)
    assert stored_dot(forward, c) == pytest.approx(stored_dot(x, transposed), rel=1e-12)


@pytest.mark.parametrize("norm", ["backward", "forward", "ortho"])
def test_the_adjoint_of_c2c_is_the_conjugate_transpose_of_numpy_fftn(norm):
    """Oracle: the conjugate transpose of ``fftn`` is ``ifftn`` under the opposite scaling convention."""
    c = random_complex((4, 6))
    opposite = {"backward": "forward", "forward": "backward", "ortho": "ortho"}[norm]
    got = as_complex(hawk.fft.c2c(complex_plane(c), norm=norm, adjoint=True))
    np.testing.assert_allclose(got, np.fft.ifftn(c, norm=opposite), atol=1e-12)


@pytest.mark.parametrize("norm", ["backward", "ortho"])
@pytest.mark.parametrize("axes", [None, (1,)])
def test_the_adjoint_of_r2c_is_the_transpose_under_the_stored_inner_product(axes, norm):
    """Oracle: ``<F x, c> = <x, F^T c>``; the transpose takes the complex plane and returns a real one."""
    x = RNG.normal(size=(4, 6))
    spectrum = hawk.fft.r2c(x, axes=axes, norm=norm)
    c = RNG.normal(size=spectrum.shape)
    transposed = hawk.fft.r2c(c, axes=axes, norm=norm, adjoint=True)
    assert transposed.shape == x.shape
    assert stored_dot(spectrum, c) == pytest.approx(stored_dot(x, transposed), rel=1e-12)


@pytest.mark.parametrize("norm", ["backward", "ortho"])
@pytest.mark.parametrize("axes", [None, (1,)])
def test_the_adjoint_of_c2r_is_the_transpose_under_the_stored_inner_product(axes, norm):
    """Oracle: ``<F z, r> = <z, F^T r>``; the transpose takes the real plane and returns a complex one."""
    z = complex_plane(random_complex((4, 4)))
    real = hawk.fft.c2r(z, axes=axes, norm=norm)
    r = RNG.normal(size=real.shape)
    transposed = hawk.fft.c2r(r, axes=axes, norm=norm, adjoint=True)
    assert transposed.shape == z.shape
    assert stored_dot(real, r) == pytest.approx(stored_dot(z, transposed), rel=1e-12)


@pytest.mark.parametrize("axes", [None, (1,), (0,)])
def test_an_eager_r2c_equals_numpy_rfftn(axes):
    y = RNG.normal(size=(4, 7))
    got = as_complex(hawk.fft.r2c(y, axes=axes))
    np.testing.assert_allclose(got, np.fft.rfftn(y, axes=axes), atol=1e-12)


@pytest.mark.parametrize("norm", ["backward", "forward", "ortho"])
def test_an_eager_c2r_of_a_numpy_spectrum_equals_numpy_irfftn(norm):
    """Oracle: ``irfftn`` of a spectrum made by NumPy, with the odd real length stated by ``out=``."""
    y = RNG.normal(size=(4, 7))
    spectrum = np.fft.rfftn(y, norm=norm)
    got = hawk.fft.c2r(complex_plane(spectrum), norm=norm, out=np.zeros(y.shape))
    np.testing.assert_allclose(
        got, np.fft.irfftn(spectrum, s=y.shape, axes=(0, 1), norm=norm), atol=1e-12
    )


@hawk.kernel
def double(x: Scalar, y: Mutable[Scalar]):
    y = 2.0 * x


@hawk.Graph.builder
def double_then_spectrum(x, spectrum):
    g = hawk.Graph(record=True)
    hawk.fft.r2c(double(x), out=spectrum)
    return g


def test_the_forward_derivative_of_a_transform_is_numpy_rfft_of_the_tangent():
    """Oracle: ``rfft`` is linear, so the tangent of ``rfft(2 x)`` is ``rfft(2 dx)``."""
    x, dx = RNG.normal(size=8), RNG.normal(size=8)
    spectrum, tangent = np.zeros((5, 2)), np.zeros((5, 2))
    graph = hawk.diff.jvp(double_then_spectrum)(
        x, spectrum, tangents={"x": dx, "spectrum": tangent}
    )
    graph.launch()
    hawk.synchronize()
    np.testing.assert_allclose(as_complex(tangent), np.fft.rfft(2.0 * dx), atol=1e-12)
    np.testing.assert_allclose(as_complex(spectrum), np.fft.rfft(2.0 * x), atol=1e-12)
