# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Bridges that make a hawk kernel callable from an array framework.

Each bridge is imported on its own and needs its framework installed; importing
this package imports no framework and nothing heavy. The modules whose names
start with an underscore are what the bridges share: how a kernel's planes read
off its declaration, the tower of derived kernels deployed from one kernel, and the
plans bound over a caller's arrays.

:data:`BRIDGES` is the list of what hawk certifies: every bridge, whether its state is ``"certified"`` or ``"foreseen"``, and the
test files that are the evidence of a certified one.
"""

from types import MappingProxyType
from typing import NamedTuple

from ._layout import LayoutWarning  # noqa: F401 the class keeps its earlier path

__all__ = ["BRIDGES", "Bridge"]


class Bridge(NamedTuple):
    """One framework hawk meets: ``state`` is ``"certified"`` (``evidence`` names the test files, under ``tests/``, that run
    it end to end) or ``"foreseen"`` (it speaks the same array protocol, and nothing here claims it works)."""

    state: str
    evidence: tuple


#: Each framework by name. A certified one has a module of this package; a foreseen one has none.
BRIDGES = MappingProxyType(
    {
        "cupy": Bridge("certified", ("test_frameworks_cupy.py",)),
        "jax": Bridge("certified", ("test_frameworks_jax.py", "test_jax_preload.py")),
        "torch": Bridge("certified", ("test_frameworks_torch.py", "test_example_autodiff_vs_torch.py")),
        "warp": Bridge("certified", ("test_frameworks_warp.py",)),
        "tensorflow": Bridge("foreseen", ()),
    }
)
