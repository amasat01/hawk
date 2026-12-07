# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""CuPy beside hawk: :func:`to_cupy`, :func:`user_stream` and :func:`external_stream_stats`.

Arrays cross by DLPack and streams by their raw handle, so these are the three things DLPack and :class:`hawk.Stream`
do not already say: a CuPy array of a hawk array in one call, hawk's queue as CuPy's current stream for a block, and how
often that block found its stream wrapper already made.

CuPy is imported here and nowhere else in hawk; without it, importing this module is refused by name.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterator
from typing import Any

from hawk import Stream, _place, asarray
from hawk.errors import HawkError

try:
    import cupy
except ImportError as error:
    raise HawkError("hawk.frameworks.cupy: CuPy is not installed; install it to use these helpers") from error

#: One CuPy wrapper per raw stream handle, so a handle used again is not wrapped again; ``_STATS`` counts both outcomes.
_WRAPPERS: dict[int, Any] = {}
_STATS = {"hits": 0, "misses": 0}
_LOCK = threading.Lock()


def to_cupy(x: Any, device: str | None = None) -> Any:
    """``x`` as a CuPy array. An array already in device memory is shared by DLPack, without a copy. Anything else is
    uploaded first, to the ``device`` named as :func:`hawk.asarray` reads it (``"<target>:<ordinal>"``); without one
    there is nowhere to upload to and the call is refused."""
    if device is not None:
        return cupy.from_dlpack(asarray(x, device=device))
    if _place.device_of(x) in (None, _place.HOST):
        raise HawkError(
            f"hawk.frameworks.cupy.to_cupy: {type(x).__name__} is in host memory; pass device= to upload it"
        )
    return cupy.from_dlpack(x)


@contextlib.contextmanager
def user_stream(stream: Any) -> Iterator[Any]:
    """Make ``stream`` CuPy's current stream inside the block, so CuPy work queues behind and ahead of the launches made on
    it. ``stream`` is whatever :class:`hawk.Stream` adopts (a raw handle or an object with ``__cuda_stream__``, a hawk
    stream included); the caller keeps it alive and frees it. Yields the CuPy stream object."""
    handle = Stream(stream).__cuda_stream__()[1]
    with _LOCK:
        wrapper = _WRAPPERS.get(handle)
        _STATS["misses" if wrapper is None else "hits"] += 1
        if wrapper is None:
            wrapper = _WRAPPERS[handle] = cupy.cuda.ExternalStream(handle)
    with wrapper:
        yield wrapper


def external_stream_stats() -> dict[str, int]:
    """How many :func:`user_stream` blocks found their stream's CuPy wrapper already made (``"hits"``) and how many made
    it (``"misses"``) since the process began."""
    with _LOCK:
        return dict(_STATS)
