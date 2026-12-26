# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The library that reads memory made for a caller's array is the one the array names.

An array that states an array namespace (``__array_namespace__``) is read by that namespace's ``from_dlpack``: jax arrays are
defined in ``jaxlib``, which has none, and answer ``jax.numpy``. An array that states none (torch, cupy) is read by the library
its type is defined in. A library with neither is refused by name.
"""

from __future__ import annotations

import types

import numpy as np
import pytest

from hawk import HawkError, _place


def test_a_numpy_array_is_read_by_numpy():
    assert _place.reader(np.zeros(2)) is np.from_dlpack


def test_a_jax_array_is_read_by_the_namespace_it_states():
    jnp = pytest.importorskip("jax.numpy")
    assert _place.reader(jnp.zeros(2)) is jnp.from_dlpack


def test_a_torch_tensor_is_read_by_torch():
    torch = pytest.importorskip("torch")
    assert _place.reader(torch.zeros(2)) is torch.from_dlpack


@pytest.mark.gpu
def test_a_cupy_array_is_read_by_cupy():
    cupy = pytest.importorskip("cupy")
    assert _place.reader(cupy.zeros(2)) is cupy.from_dlpack


def _stub(module: str, namespace=None):
    """An array type defined in ``module``, which states ``namespace`` when it is given."""
    members = {"__module__": module}
    if namespace is not None:
        members["__array_namespace__"] = lambda self: namespace
    return type("Stub", (), members)()


def test_a_namespace_the_array_states_wins_over_the_module_its_type_is_defined_in(monkeypatch):
    own = types.ModuleType("stub_root")                       # the type's own module root states no reader
    monkeypatch.setitem(__import__("sys").modules, "stub_root", own)
    stated = types.SimpleNamespace(from_dlpack=lambda exported: exported)
    assert _place.reader(_stub("stub_root.inner", stated)) is stated.from_dlpack


def test_an_array_with_no_namespace_and_a_module_with_no_reader_is_refused_by_name(monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "stub_root", types.ModuleType("stub_root"))
    with pytest.raises(HawkError, match="Stub comes from a library with no from_dlpack"):
        _place.reader(_stub("stub_root.inner"))
