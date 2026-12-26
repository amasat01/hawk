# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A caller whose arrays are JAX's or torch's runs the host path: a launch, a derivative and a recorded graph.

Every value is held against the closed form in NumPy. On the host the arrays hawk makes are NumPy's; the memory of a
caller's writable array is the plane the kernel writes, with no copy in between.
"""

from __future__ import annotations

from functools import partial

import numpy as np
import pytest

import hawk
import hawk.diff
from hawk import Mutable, Param, Scalar
from hawk.trace.kernel import Kernel

N = 7
X = np.linspace(0.5, 2.5, N)


@hawk.kernel
def axpb(x: Scalar, a: Param, b: Param, y: Mutable[Scalar]):
    y = a * x + b


@hawk.kernel
def twice(y: Scalar, w: Mutable[Scalar]):
    w = y * 2.0


def _jax_on_the_host():
    """The function making a JAX array in host memory, stated because JAX places an array on a device where it has one."""
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    return partial(jax.numpy.asarray, device=jax.devices("cpu")[0])


@pytest.fixture(params=["jax", "torch"])
def library(request):
    """The function making the caller's array of ``X``-like values in host memory in the library under test."""
    if request.param == "jax":
        return _jax_on_the_host()
    return pytest.importorskip("torch").from_numpy


@pytest.fixture(scope="module")
def axpb_deployed(cache_dir):
    return hawk.deploy(axpb, targets=("host",), cache_dir=cache_dir)


def test_a_launch_over_the_callers_arrays_gives_the_closed_form(library, axpb_deployed):
    out = axpb_deployed(x=library(X), a=3.0, b=-2.0)
    np.testing.assert_allclose(out, 3.0 * X - 2.0, rtol=1e-14)


def test_the_array_a_run_makes_on_the_host_is_numpys(library, axpb_deployed):
    assert isinstance(axpb_deployed(x=library(X), a=3.0, b=-2.0), np.ndarray)


def test_the_tangent_over_the_callers_arrays_is_the_closed_form(library, cache_dir):
    tangent = Kernel("axpb_jvp", hawk.diff.jvp(axpb))
    got = hawk.deploy(tangent, targets=("host",), cache_dir=cache_dir)(
        x=library(X), dot_x=library(np.ones(N)), a=3.0, dot_a=1.0, dot_b=0.5
    )
    np.testing.assert_allclose(got, X + 3.0 * 1.0 + 0.5, rtol=1e-14)  # dot_a * x + a * dot_x + dot_b


def test_a_recorded_graph_over_the_callers_arrays_replays_the_closed_form(library, cache_dir):
    @hawk.Graph.builder
    def chain(x) -> hawk.Graph:
        g = hawk.Graph()
        g.result = twice(axpb(x, a=3.0, b=-2.0))
        return g

    graph = chain(library(X))
    np.testing.assert_allclose(graph(), 2.0 * (3.0 * X - 2.0), rtol=1e-14)
    graph.close()


def test_a_kernel_writes_the_memory_of_the_callers_tensor_in_place(cache_dir):
    torch = pytest.importorskip("torch")
    y = torch.zeros(N, dtype=torch.float64)
    pointer = y.data_ptr()
    deployed = hawk.deploy(axpb, targets=("host",), cache_dir=cache_dir)
    deployed(x=torch.from_numpy(X), a=3.0, b=-2.0, y=y)
    assert y.data_ptr() == pointer
    np.testing.assert_allclose(y.numpy(), 3.0 * X - 2.0, rtol=1e-14)


def test_a_bound_launch_reads_the_memory_of_the_callers_tensor_as_it_is_then(cache_dir):
    """Writing through the tensor between two launches changes the second result: the bound plane is the tensor's memory."""
    torch = pytest.importorskip("torch")
    x = torch.from_numpy(X.copy())
    y = torch.zeros(N, dtype=torch.float64)
    bound = hawk.deploy(axpb, targets=("host",), cache_dir=cache_dir).bind(x=x, a=3.0, b=-2.0, y=y)
    bound.launch()
    bound.wait()
    np.testing.assert_allclose(y.numpy(), 3.0 * X - 2.0, rtol=1e-14)
    x += 1.0
    bound.launch()
    bound.wait()
    np.testing.assert_allclose(y.numpy(), 3.0 * (X + 1.0) - 2.0, rtol=1e-14)


def test_a_jax_array_is_not_written_and_the_refusal_names_the_way_out(cache_dir):
    on_the_host = _jax_on_the_host()
    deployed = hawk.deploy(axpb, targets=("host",), cache_dir=cache_dir)
    with pytest.raises(hawk.HawkError, match="must be writable.*pass a writable array"):
        deployed(x=on_the_host(X), a=3.0, b=-2.0, y=on_the_host(np.zeros(N)))


def _warp_on_the_host(values):
    """A Warp array of ``values`` in host memory; Warp states no strides for it, as DLPack allows for a compact tensor."""
    wp = pytest.importorskip("warp")
    wp.init()
    return wp.array(values, dtype=wp.float64, device="cpu")


def test_a_warp_host_array_is_imported_over_its_own_memory():
    """Warp's host array states no strides; it is contiguous by that statement and shares memory with the NumPy view."""
    w = _warp_on_the_host(X)
    got = hawk.import_buffer(w, hawk.Requirements(dtype="float64", shape=(N,), contiguous=True))
    np.testing.assert_array_equal(got, X)
    w.numpy()[0] = -1.0
    assert got[0] == -1.0


def test_a_launch_bound_to_warp_host_arrays_equals_the_numpy_result_bit_for_bit(cache_dir):
    deployed = hawk.deploy(axpb, targets=("host",), cache_dir=cache_dir)
    want = deployed(x=X, a=3.0, b=-2.0)
    out = _warp_on_the_host(np.zeros(N))
    bound = deployed.bind(x=_warp_on_the_host(X), a=3.0, b=-2.0, y=out)
    bound.launch()
    bound.wait()
    np.testing.assert_array_equal(out.numpy(), want)
