# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""An array of a library that is not NumPy, over host memory, so the host rows run the path a device array takes."""

from __future__ import annotations


class OwnViews:
    """``memory``, a NumPy array, seen as another library's: it exports DLPack and no buffer, and has a ``T`` and a ``reshape``
    of its own that view the same memory."""

    def __init__(self, memory):
        self.memory = memory
        self.shape = memory.shape
        self.dtype = memory.dtype

    @property
    def T(self):  # noqa: N802 - the name array libraries give the transpose
        return OwnViews(self.memory.T)

    def reshape(self, *shape):
        return OwnViews(self.memory.reshape(*shape))

    def __dlpack__(self, **kwargs):
        return self.memory.__dlpack__(**kwargs)

    def __dlpack_device__(self):
        return self.memory.__dlpack_device__()
