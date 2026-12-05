# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Bridges that make a hawk kernel callable from an array framework.

Each bridge is imported on its own and needs its framework installed; importing
this package imports no framework and nothing heavy. The modules whose names
start with an underscore are what the bridges share: how a kernel's planes read
off its declaration, the tower of derived kernels deployed from one kernel, and the
plans bound over a caller's arrays.
"""

from ._layout import LayoutWarning

__all__ = ["LayoutWarning"]
