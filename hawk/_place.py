# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Where an array lives, which door serves that place, and how arrays cross it: the one home of hawk's device handling.

Arrays cross by the DLPack protocol and nothing else. hawk reads an array's device tuple (``__dlpack_device__``), asks the
backends for the door of that place (:func:`door_of`), wraps the array as a plane through it and hands arrays back by the
protocol too: a plane the door makes is read by the array library the caller's own arrays come from (NumPy on the host). hawk
imports no array library, holds no stream and decides nothing about a device: a device context, its stream and its memory are
the door's, and whether a library runs here is its own machine answer (:func:`hawk.targets.runs_here`).
"""

from __future__ import annotations

import re
import sys
import weakref
from types import MappingProxyType

import _aerie

from . import backends
from ._plane_layout import MARK_ATTR
from .errors import HawkError
from .targets import host_target, runs_here

#: The DLPack device tuple of ordinary host memory, and the types whose memory the host reads: host and pinned host memory.
HOST = (1, 0)
_HOST_TYPES = (1, 3)

_KINDS = MappingProxyType({"int": 0, "uint": 1, "float": 2})


def dlpack_dtype(name: str) -> tuple:
    """``(DLPack type code, bits)`` of the dtype spelled ``name`` as the sidecar spells it (``float64``, ``uint32``, ``bool``)."""
    if name == "bool":
        return 6, 8
    parsed = re.fullmatch(r"(u?int|float)(\d+)", name)
    if parsed is None:
        raise HawkError(f"the dtype {name!r} has no DLPack form")
    return _KINDS[parsed[1]], int(parsed[2])


class Release:
    """Frees the door handles in ``handles`` with ``free`` when called, or when the object that holds it is collected.

    It is held by its owner alone, never by a registry: a graph's or runner's handles reach the host functions a caller wrote,
    and a function that refers back to its graph would be kept alive for ever by a registry that holds the handles
    (``weakref.finalize`` does). Held only by its owner, the cycle through the handles is collected and this runs then.
    """

    def __init__(self, free, handles: list) -> None:
        """Free each of ``handles`` with ``free``, once."""
        self._free = free
        self._handles = handles
        self.alive = True

    def __call__(self) -> None:
        """Free the handles now; a second call does nothing."""
        if self.alive:
            self.alive = False
            for handle in self._handles:
                self._free(handle)
            self._handles.clear()

    def __del__(self) -> None:
        """Free the handles of an owner that was collected without being closed."""
        self()


class _Exported:
    """A plane the door made, as an object that exports DLPack: every ask gets an export of its own from the door, so the array
    can be described, wrapped and read any number of times. It holds the caller's reference of the plane and gives it back when
    collected; the memory stays while an export of it is held."""

    def __init__(self, door, plane, device: tuple) -> None:
        """Take over the caller's reference of ``door``'s ``plane``, whose memory is on ``device`` (a DLPack ``(type, id)``)."""
        self._door = door
        self._plane = plane
        self._device = device
        weakref.finalize(self, door.plane_free, plane)

    def __dlpack__(self, *, stream=None, max_version=None, dl_device=None, copy=None):
        """A fresh export of the plane in the capsule form ``max_version`` asks for. The export orders nothing, so device memory
        is waited for first (:func:`to_host` states what that wait covers); a consumer that asks ``stream=-1`` orders its read
        itself. Inside a recording the wait, and so the export, is refused."""
        if self._device != HOST and stream != -1:
            try:
                self._door.sync()
            except _aerie.BadRequest as refusal:
                raise HawkError(f"{refusal}; export this array before the capture, or ask for it with stream=-1 and order "
                                "the read yourself") from refusal
        return self.export(max_version)

    def export(self, max_version):
        """The door's capsule of the plane, with no wait."""
        return self._door.plane_dlpack(self._plane, max_version)

    def __dlpack_device__(self) -> tuple:
        """The DLPack ``(type, id)`` of the memory."""
        return self._device


class _Unwaited:
    """A plane hawk's door made, as hawk's own door calls take it: exported with no wait, since a bind or a copy keeps the order
    of the streams it runs on and the wait of :class:`_Exported` is for a consumer outside hawk."""

    def __init__(self, exported: _Exported) -> None:
        """Stand for ``exported``."""
        self._exported = exported

    def __dlpack__(self, *, stream=None, max_version=None, dl_device=None, copy=None):
        """The plane's capsule in the form ``max_version`` asks for."""
        return self._exported.export(max_version)

    def __dlpack_device__(self) -> tuple:
        """The DLPack ``(type, id)`` of the memory."""
        return self._exported.__dlpack_device__()


class _Checked:
    """An array of another library as a door call takes it: its ``__dlpack__`` must return a DLPack capsule, else the refusal
    names the array's type and what came back (the door states only that no capsule came)."""

    def __init__(self, array, name) -> None:
        """Stand for ``array``, bound as argument ``name`` (``None``: not an argument of a call)."""
        self._array = array
        self._name = name

    def __dlpack__(self, **kwargs):
        """The exporter's capsule, refused by name when it is not one."""
        capsule = self._array.__dlpack__(**kwargs)
        if type(capsule).__name__ != "PyCapsule":
            where = "an array" if self._name is None else f"argument {self._name!r}"
            raise HawkError(f"{where}: {type(self._array).__name__}.__dlpack__ returned a {type(capsule).__name__}, "
                            "not a DLPack capsule")
        return capsule

    def __dlpack_device__(self) -> tuple:
        """The DLPack ``(type, id)`` the exporter states."""
        return self._array.__dlpack_device__()


def _own(array, name=None):
    """``array`` as a door call of hawk's takes it (:class:`_Unwaited` for a plane hawk exports, :class:`_Checked` for another
    library's array); ``name`` is the argument it is bound as, for a refusal."""
    if isinstance(array, _Exported):
        return _Unwaited(array)
    return _Checked(array, name) if hasattr(array, "__dlpack__") else array


def layout(door, array, name=None) -> dict:
    """What the DLPack tensor of ``array`` states, as ``door`` reads it; no value is read, so nothing is waited for."""
    return door.array_layout(_own(array, name))


def unmarked(value):
    """The array a layout marker (``hawk.samples_last``) holds, else ``value``."""
    return value.array if getattr(value, MARK_ATTR, None) is not None and hasattr(value, "array") else value


def device_of(array) -> tuple | None:
    """The DLPack ``(type, id)`` of ``array``, a host array being :data:`HOST`; ``None`` for an object that exports no DLPack."""
    array = unmarked(array)
    if not hasattr(array, "__dlpack_device__"):
        return None
    kind, ordinal = (int(n) for n in array.__dlpack_device__())
    return HOST if kind in _HOST_TYPES else (kind, ordinal)


def place_of(arrays: dict, where: str) -> tuple | None:
    """``(device, first array there)`` of the arrays of one launch, which all live in one place; ``None`` when none is an array.

    Two places are refused by name: a launch runs on one door, so its planes are in one memory.
    """
    found: dict = {}
    for name, value in arrays.items():
        device = device_of(value)
        if device is not None:
            found.setdefault(device, (name, unmarked(value)))
    if len(found) > 1:
        (first, (a, _)), (second, (b, _)) = list(found.items())[:2]
        raise HawkError(f"{where}: the planes of one launch live in one place; {a!r} is on the DLPack device {first} and "
                        f"{b!r} is on {second}; put a hawk.copy before the launch, so that its planes are in one memory")
    for device, (_, array) in found.items():
        return device, array
    return None


def open_door(target: str, ordinal: int):
    """The door of ``target``'s backend for device ``ordinal``; a library that cannot make it is refused with the machine's
    reason why it does not run here."""
    backend = backends.serving(target)
    try:
        return backend.runtime_door(ordinal)
    except HawkError as refusal:
        runs, why = runs_here(target)
        if not runs:
            raise HawkError(f"the {backend.name} library does not run here: {why}") from refusal
        raise


def door_of(device: tuple):
    """The runtime door of the place ``device`` (a DLPack ``(type, id)``), as the binding answers which library serves it: the
    host backend's for host memory, else the door of the installed device backend whose device ``id`` is of that type, made on
    first use and kept. A place no library serves is refused by name with each library's reason."""
    if device == HOST:
        serving, place = [backends.serving(host_target().id)], None
    else:
        serving, place = [o for o in backends.found().values() if o.serves_a_device()], device
    try:
        return _aerie.door_serving([o.library() for o in serving], place)
    except (_aerie.NotWritten, _aerie.BadRequest, _aerie.Fault) as refusal:
        raise HawkError("; ".join([str(refusal), *_absent(serving)])) from refusal


def backend_of(door) -> str:
    """The name of the backend whose library made ``door`` (as :func:`hawk.backends.found` lists it): the host backend's for a
    door with no stream, else the device backend whose door for the device ``door`` is on is this one (a library keeps one door
    for each device)."""
    if stream_of(door) is None:
        return backends.serving(host_target().id).name
    ordinal = door.ctx_info()["device"]
    for backend in backends.found().values():
        if backend.serves_a_device() and backend.runtime_door(ordinal) is door:
            return backend.name
    raise HawkError("no installed backend owns this door")


def _absent(serving) -> list:
    """What each of the ``serving`` libraries that does not run on this machine says about it, in its own words: the reason
    a user needs when no door could be made for a place."""
    said = []
    for backend in serving:
        for target, row in backend.targets.items():
            runs, why = runs_here(target) if row["device"] else (True, "")
            if not runs:
                said.append(f"the {backend.name} library does not run here: {why}")
                break
    return said


def stream_of(door) -> int | None:
    """The DLPack stream code a producer orders its pending work against before the door reads its array; ``None`` for a host
    door, which has no stream."""
    stream = door.ctx_info()["stream"]
    return stream if stream >= 0 else None


def wrap(door, array):
    """The plane over ``array``, the caller's memory, made by ``door`` and ordered behind the producer's pending work.

    Only an array in device memory has pending work on a stream: the DLPack protocol takes no stream for host memory.
    """
    stream = None if device_of(array) == HOST else stream_of(door)
    theirs = _own(array)
    return door.plane_wrap(theirs) if stream is None else door.plane_wrap(theirs, stream=stream)


def foreign(arrays) -> tuple:
    """The arrays among ``arrays`` that a library other than hawk's door produces in device memory: the arrays whose pending
    writes the door's streams do not see by themselves. A host array, an array of no DLPack and a plane hawk's door made
    (:class:`_Exported`, which the door orders itself) are not among them; one object is named once."""
    found: dict = {}
    for array in arrays:
        array = unmarked(array)
        if not isinstance(array, (_Exported, _Unwaited)) and device_of(array) not in (None, HOST):
            found.setdefault(id(array), array)
    return tuple(found.values())


def order_behind(door, producers: tuple) -> None:
    """Order the launches ``door`` queues next behind the pending work of ``producers`` (:func:`foreign`), as a bind does for the
    arrays it wraps: a DLPack export on the door's stream makes the stream wait for the producer's own, and the capsule is
    dropped unused. With no producers (every array hawk's own, or on the host) nothing is asked."""
    if producers:
        stream = stream_of(door)
        for array in producers:
            array.__dlpack__(stream=stream)


def reader(like):
    """The ``from_dlpack`` of the array library ``like`` comes from: its array namespace states it (``__array_namespace__``);
    an array that states none is read by the library its type is defined in."""
    ask = getattr(like, "__array_namespace__", None)
    library = ask() if ask is not None else sys.modules.get(type(like).__module__.partition(".")[0])
    from_dlpack = getattr(library, "from_dlpack", None)
    if from_dlpack is None:
        raise HawkError(f"{type(like).__name__} comes from a library with no from_dlpack, so arrays cannot be made for it from the "
                        "library's memory; pass arrays of a library that has one")
    return from_dlpack


class Maker:
    """Makes arrays in the memory of one place by the place's door: zeroed, in a shape and dtype the caller states.

    On the host an array is NumPy's; on a device it is of the library the caller's own arrays (``like``) come from.
    """

    def __init__(self, door, device: tuple, like=None) -> None:
        """Make arrays through ``door``, whose memory is ``device``; ``like`` is an array of that place, which names the library
        a device array is read by."""
        self.device = device
        self.door = door
        self._like = like

    @classmethod
    def at(cls, device: tuple, like=None) -> Maker:
        """The maker of the place ``device`` (:func:`door_of`)."""
        return cls(door_of(device), device, like)

    def copy_of(self, array):
        """The NumPy array ``array`` in this place's memory, copied through the door; on the host the array itself."""
        if self.device == HOST:
            return array
        stated = layout(self.door, array)
        source = wrap(self.door, array)
        try:
            made = self.door.plane_new(list(stated["shape"]), *stated["dtype"][:2], kind=_aerie.EG_MEM_DEVICE,
                                       device=self.device[1])
            try:
                self.door.copy(source, made)
                self.door.sync()
            except BaseException:
                self.door.plane_free(made)
                raise
            return read(self.door, made, self.device, self._like)
        finally:
            self.door.plane_free(source)

    def zeros(self, shape, dtype: str):
        """A zeroed array of ``shape`` and ``dtype`` (a sidecar word) in this place's memory."""
        return self._made(shape, dlpack_dtype(dtype))

    def pinned(self, shape, dtype: str):
        """A zeroed array of ``shape`` and ``dtype`` in page-locked host memory of this device's context, as a NumPy array. A
        host-only context refuses it by the library's reason."""
        plane = self.door.plane_new([int(n) for n in shape], *dlpack_dtype(dtype), kind=_aerie.EG_MEM_PINNED,
                                    flags=_aerie.EG_PLANE_ZERO, device=self.device[1])
        return read(self.door, plane, HOST)

    def like(self, array):
        """A zeroed array of the shape and dtype of ``array``, read from the layout its DLPack states."""
        stated = layout(self.door, array)
        return self._made(stated["shape"], stated["dtype"][:2])

    def owned(self, shape, dtype: str):
        """A zeroed plane of ``shape`` and ``dtype`` (a sidecar word) that stays hawk's own writable object, whatever library
        the caller's arrays are of, until :meth:`returned` hands it to the caller. The host's is NumPy's."""
        return self._made(shape, dlpack_dtype(dtype), converted=False)

    def returned(self, array):
        """``array`` as the caller's library holds it: a plane made by :meth:`owned` is turned into that library's array, over
        the same memory; anything else is as it is."""
        if isinstance(array, _Exported) and self._like is not None and not isinstance(self._like, _Exported):
            return reader(self._like)(array)
        return array

    def _made(self, shape, dtype: tuple, converted: bool = True):
        """The zeroed plane of ``shape`` and DLPack ``dtype`` the door makes, as an array of this place (:func:`read`), or
        its own exported object when not ``converted``."""
        if self.device == HOST:
            kind, member = _aerie.EG_MEM_HOST, _aerie.EG_DEVICE_DEFAULT
        else:
            kind, member = _aerie.EG_MEM_DEVICE, self.device[1]
        plane = self.door.plane_new([int(n) for n in shape], *dtype, kind=kind, flags=_aerie.EG_PLANE_ZERO, device=member)
        return read(self.door, plane, self.device, self._like if converted else None)


def shared_gradient(maker: Maker, dtype: str) -> tuple:
    """``(plane, number)`` for the gradient of a by-value parameter: the one-element plane the library writes the sum over samples
    into, and the 0-d view of the same memory the caller receives. ``dtype`` is a sidecar word."""
    plane = maker.zeros((1,), dtype)
    return plane, plane.reshape(())


def read(door, plane, device: tuple, like=None):
    """The memory of ``plane`` as an array: NumPy's on the host, else of the library ``like`` comes from; on a device with no
    ``like``, or one hawk made, the object that exports it. The caller's reference of ``plane`` passes to what is returned, which
    keeps the memory."""
    exported = _Exported(door, plane, device)
    if device == HOST:
        import numpy

        return numpy.from_dlpack(exported)
    return exported if like is None or isinstance(like, _Exported) else reader(like)(exported)


def to_host(array):
    """``array``, device memory, as a NumPy array: copied by the door of its place into host memory it makes, after the door's
    wait. That wait covers every launch on the library's own streams and on a caller's stream while its scope is open
    (:class:`hawk.Stream`)."""
    device = device_of(array)
    door = door_of(device)
    stated = layout(door, array)
    code, bits, _lanes = stated["dtype"]
    source = wrap(door, array)
    try:
        target = door.plane_new(list(stated["shape"]), code, bits, kind=_aerie.EG_MEM_HOST)
        try:
            # the copy is ordered behind its own stream only: a writer on another of the library's streams is waited for first
            door.sync()
            door.copy(source, target)
            door.sync()
        except BaseException:
            door.plane_free(target)
            raise
        return read(door, target, HOST)
    finally:
        door.plane_free(source)


def maker_of(target: str, ordinal: int) -> Maker:
    """The maker of the memory of device ``ordinal`` of the backend serving ``target``."""
    door = open_door(target, ordinal)
    info = door.ctx_info()
    return Maker(door, (info["device_type"], info["device"]))


def to_device(array, target: str, ordinal: int):
    """The NumPy array ``array`` copied into the memory of device ``ordinal`` of the backend serving ``target``, as the object that
    exports it (an array library reads it with its ``from_dlpack``)."""
    return maker_of(target, ordinal).copy_of(array)
