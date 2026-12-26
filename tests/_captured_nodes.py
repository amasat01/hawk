# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""How many nodes a captured CUDA graph holds, asked of the driver: what a row compares when a call must add none."""

from __future__ import annotations

import ctypes


def node_count(handle: int) -> int:
    """The nodes of the captured (not instantiated) driver graph ``handle``."""
    count = ctypes.c_size_t()
    status = ctypes.CDLL("libcuda.so.1").cuGraphGetNodes(ctypes.c_void_p(handle), None, ctypes.byref(count))
    assert status == 0, f"cuGraphGetNodes answered {status}"
    return count.value
