# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``hawk.Stream``: an ordered queue of one device and the scope that puts launches on it.

A stream is either made by the library (``hawk.Stream(device="cuda:0")``: the library owns the queue, and its handle frees
itself) or adopted (``hawk.Stream(theirs)``: the caller's raw stream, which stays the caller's). ``with s:`` puts
every launch made inside it on ``s``: a kernel call, a whole-array operation, a graph replay. Which device a stream belongs to
is the runtime's to find; hawk carries the handle and the scope and decides nothing about a target.
"""

from __future__ import annotations

import contextvars
import threading
from typing import Any

from . import _place, graph_builder
from .errors import HawkError
from .retired import refuse_retired
from .runtime import _through_door

__all__ = ["apply", "in_scope"]  # Stream is spelled hawk.Stream

#: The scope this context is in: ``(stream, outer scope, open)``, or ``None`` outside every scope. ``open`` is set while the
#: thread that entered the scope is inside it; a copy of the context made for another thread shares it, so that leaving the
#: scope is seen wherever the scope was inherited.
_SCOPE: contextvars.ContextVar = contextvars.ContextVar(
    "hawk_stream_scope", default=None
)


def _current() -> tuple | None:
    """The innermost scope still open, else ``None``. A scope the calling thread inherited and whose starter has left is not in
    scope any more: the runtimes this thread stated for it are put back here, as leaving would have."""
    scope = _SCOPE.get()
    left = []
    while scope is not None and not scope[2].is_set():
        left.append(scope[0])
        scope = scope[1]
    for stream in left:
        stream._put_back(scope)
    return scope


def in_scope() -> bool:
    """Whether a stream scope was entered in this context: a launch outside every scope states no stream."""
    return _SCOPE.get() is not None


def apply(door: Any) -> None:
    """State the stream of the scope to the runtime passed as the argument, on the calling thread, at call time, before every launch a runtime queues. The
    scope is read on the calling thread and the runtime keeps its stream in use per thread, so a launch made on another thread is
    placed by that thread's own scope. Outside every scope there is nothing to state: leaving a scope has already put back the
    runtimes its thread used."""
    scope = _current()
    if scope is None:
        return
    _through_door(door.stream_use, scope[0]._handle)
    scope[0]._doors.add(door)
    scope[0]._stated_here().add(door)


def _door_in_scope() -> Any:
    """The runtime the stream in scope launches on, else the host's runtime (where a call with no array and no stream runs).

    A stream knows its runtime once it has launched through it, and a stream the library made knows it from the start; a stream
    adopted and not yet launched on, or one launched on over several runtimes, has no one runtime and is refused by name."""
    scope = _current()
    if scope is None:
        return _place.door_of(_place.HOST)
    doors = scope[0]._doors
    if len(doors) != 1:
        raise HawkError(
            "hawk.Stream: the stream in scope is on "
            + (
                "no runtime yet (launch on it once, or make it with device=)"
                if not doors
                else "several runtimes"
            )
            + ", so the runtime of this call is not known"
        )
    return next(iter(doors))


def _door_of_device(device: str) -> Any:
    """The runtime of the device ``device`` names (``"<target>:<ordinal>"``, as :func:`hawk.asarray` reads it); the text itself goes
    on to the runtime unparsed."""
    # plans imports the runtime, which calls apply: the import is made here to break that cycle.
    from . import plans

    target, ordinal = plans._device_target(device, "hawk.Stream")
    return _through_door(_place.open_door, target, ordinal)


def _raw_handle(theirs: Any) -> int:
    """The raw stream handle of ``theirs``: an integer, or the handle an object states by ``__cuda_stream__``."""
    if isinstance(theirs, int) and not isinstance(theirs, bool):
        return theirs
    if hasattr(theirs, "__cuda_stream__"):
        return int(theirs.__cuda_stream__()[1])
    raise HawkError(
        f"hawk.Stream: {type(theirs).__name__} is neither a raw stream handle (an int) nor an object with __cuda_stream__"
    )


class Stream:
    """An ordered queue of one device. ``Stream(device="cuda:0")`` makes one the library owns, freed by :meth:`close` or when the
    object is collected, and refused by name once closed; ``Stream(theirs)`` adopts a raw handle or an object with ``__cuda_stream__``, which the caller keeps
    alive and frees. ``with stream:`` puts every launch made inside on it; scopes nest per thread and the outer one is back on
    exit, an exception included. A scope cannot be opened inside a graph builder or block: there, order is ``parallel()`` and
    ``wait(arrays)``.

    Reading a result (:func:`hawk.to_numpy`, or an import by another array library) waits for the library's own streams and,
    inside its scope, for an adopted one. Once the scope of an adopted stream has ended, work queued on it is the caller's to
    wait for before reading (:meth:`synchronize`, or the stream's own library)."""

    def __init__(self, theirs: Any = None, *, device: str | None = None) -> None:
        """Adopt ``theirs``, or make a stream the library owns on ``device``; exactly one is given. The library's reason for a
        refusal (a host-only context has one queue) is raised as given."""
        if (theirs is None) == (device is None):
            raise HawkError(
                "hawk.Stream: give theirs (a stream to adopt) or device= (a stream to make), not both and not neither"
            )
        self._doors: set = set()
        self._stated = threading.local()
        #: the door that made the stream; ``None`` for an adopted one
        self._maker = None
        if theirs is not None:
            self._handle = _raw_handle(theirs)
            return
        self._maker = _door_of_device(device)
        self._handle = _through_door(self._maker.stream_new, device)
        self._doors.add(self._maker)

    def _check_open(self, verb: str) -> None:
        """Refuse ``verb`` on a stream the library made once it is closed."""
        if self._maker is not None and not self._handle.live:
            raise HawkError(f"hawk.Stream.{verb}: the stream is closed; make another")

    def __cuda_stream__(self) -> tuple[int, int]:
        """The stream protocol other libraries read: the protocol version (0) and the raw handle of the queue. A stream the
        library made is refused by name: the binding hands out no raw word of a queue it owns."""
        if self._maker is not None:
            raise HawkError(
                "hawk.Stream.__cuda_stream__: the stream's word is not exposed by this binding; adopt a stream of your "
                "own library to hand it to another"
            )
        return (0, self._handle)

    def __enter__(self) -> Stream:
        """Put the launches made inside the ``with`` on this stream."""
        self._check_open("__enter__")
        if graph_builder.current() is not None:
            raise HawkError(
                "hawk.Stream: a stream scope cannot be opened inside a recording; there the queues are derived from "
                "parallel() branches and wait(arrays)"
            )
        opened = threading.Event()
        opened.set()
        _SCOPE.set((self, _SCOPE.get(), opened))
        return self

    def _stated_here(self) -> set:
        """The runtimes this stream was stated to on the calling thread: only those are put back when that thread leaves the scope,
        because a runtime keeps its stream in use per thread."""
        return self._stated.__dict__.setdefault("doors", set())

    def __exit__(self, *exc: object) -> None:
        """Leave the scope: the outer stream is in scope again on every runtime this thread stated this stream to, also after an
        exception."""
        _, outer, opened = _SCOPE.get()
        opened.clear()
        _SCOPE.set(outer)
        self._put_back(_current())

    def _put_back(self, outer: tuple | None) -> None:
        """State ``outer``'s stream (the library's own when there is none) on the runtimes this stream was stated to on the calling
        thread."""
        back = 0 if outer is None else outer[0]._handle
        for door in self._stated_here():
            _through_door(door.stream_use, back)
            if outer is not None:
                outer[0]._doors.add(door)
                outer[0]._stated_here().add(door)
        self._stated_here().clear()

    def synchronize(self) -> None:
        """Return when everything queued on a stream the library made has run. An adopted stream is the caller's to wait for,
        by its own library, and is refused by name."""
        if self._maker is None:
            raise HawkError(
                "hawk.Stream.synchronize: an adopted stream is waited for by the library that made it; synchronize it there"
            )
        self._check_open("synchronize")
        _through_door(self._maker.stream_sync, self._handle)

    def close(self) -> None:
        """Free a stream the library made at once, after the work queued on it; an adopted stream is the caller's and stays.
        Closing twice is harmless."""
        if self._maker is not None and self._handle.live:
            _through_door(self._maker.stream_free, self._handle)


def __getattr__(name: str):
    """Refuse, by name, an earlier name of this module; any other missing name is an ``AttributeError``."""
    if name == "door_in_scope":
        refuse_retired("streams.door_in_scope")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
