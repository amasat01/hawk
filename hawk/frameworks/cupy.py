# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""CuPy beside hawk: :func:`to_cupy` and :func:`user_stream`.

Arrays cross by DLPack and streams by their raw handle, so these are the two things DLPack and :class:`hawk.Stream`
do not already say: a CuPy array of a hawk array in one call, and hawk's queue as CuPy's current stream for a block.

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

#: One CuPy wrapper per raw stream handle and the device it belongs to, so a handle used again is not wrapped again; a
#: default-stream word given while another device is current is that device's stream, and gets that device's wrapper.
_WRAPPERS: dict[tuple[int, int], Any] = {}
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


#: The words CUDA gives the default streams (the legacy stream as 0 and 1, the per-thread stream as 2): each is the stream
#: of the device current on the calling thread, so its device needs no driver question, which works before CUDA is started.
_DEFAULT_STREAMS = frozenset({0, 1, 2})


def _card_of(handle: int) -> int:
    """The ordinal of the device the stream ``handle`` belongs to: for a default-stream word the device CuPy has current, else
    the device of the stream's context as the driver answers it, the caller's context current again afterwards. A handle the
    driver answers with an error is refused by name."""
    if handle in _DEFAULT_STREAMS:
        return cupy.cuda.Device().id
    driver = cupy.cuda.driver
    try:
        saved = driver.ctxGetCurrent()
        try:
            driver.ctxSetCurrent(driver.streamGetCtx(handle))
            return driver.ctxGetDevice()
        finally:
            driver.ctxSetCurrent(saved)
    except driver.CUDADriverError as error:
        raise HawkError(
            f"hawk.frameworks.cupy.user_stream: the driver gives no device for the stream handle {handle:#x} ({error}); "
            "pass a live stream of a device"
        ) from error


@contextlib.contextmanager
def user_stream(stream: Any) -> Iterator[Any]:
    """Make ``stream`` CuPy's current stream inside the block, so CuPy work queues behind and ahead of the launches made on
    it. ``stream`` is whatever :class:`hawk.Stream` adopts (a raw handle or an object with ``__cuda_stream__``, a hawk
    stream included); the caller keeps it alive and frees it. Each time a handle is given, its device is read from the
    driver, and the block runs with that device current (CuPy enters a stream only on its own device), whatever device was
    current before it; the caller's device is current again after it. So the handle must be a live stream
    when it is given: the driver cannot tell a freed or made-up handle from a live one, and reading one ends the process.
    The words 0, 1 and 2 (the default streams) are the streams of the device current when they are given. Yields the CuPy
    stream object."""
    handle = Stream(stream).__cuda_stream__()[1]
    card = _card_of(handle)
    with _LOCK:
        wrapper = _WRAPPERS.get((handle, card))
        if wrapper is None:
            wrapper = _WRAPPERS[(handle, card)] = cupy.cuda.ExternalStream(handle, card)
    with cupy.cuda.Device(card), wrapper:
        yield wrapper

