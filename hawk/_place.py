# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Where an array lives, which runtime serves that place, and how arrays cross it: the one home of hawk's device handling.

Arrays cross by the DLPack protocol and nothing else. hawk reads an array's device tuple (``__dlpack_device__``), asks the
backends for the runtime of that place (:func:`door_of`), wraps the array as a plane through it and hands arrays back by the
protocol too: a plane the runtime makes is read by the array library the caller's own arrays come from (NumPy on the host). hawk
imports no array library, holds no stream and decides nothing about a device: a device context, its stream and its memory are
the runtime's, and whether a library runs here is its own machine answer (:func:`hawk.targets.runs_here`). Work hawk does on a
caller's arrays through their own library runs with their device current, whatever device the caller has current
(:func:`card_current`).
"""

from __future__ import annotations

import contextlib
import enum
import re
import sys
from types import MappingProxyType

import _aerie

from . import backends
from ._plane_layout import MARK_ATTR, describe, is_ndarray, is_numpy_number
from .errors import HawkError
from .targets import runs_here

#: The DLPack device tuple of ordinary host memory, and the types whose memory the host reads: host and pinned host memory.
HOST = (1, 0)
_HOST_TYPES = (1, 3)

_KINDS = MappingProxyType({"int": 0, "uint": 1, "float": 2})


def dlpack_dtype(name: str) -> tuple:
    """``(DLPack type code, bits)`` of the dtype spelled ``name`` as the description spells it (``float64``, ``uint32``, ``bool``)."""
    if name == "bool":
        return 6, 8
    parsed = re.fullmatch(r"(u?int|float)(\d+)", name)
    if parsed is None:
        raise HawkError(f"the dtype {name!r} has no DLPack form")
    return _KINDS[parsed[1]], int(parsed[2])


def dtype_word(dtype: tuple) -> str:
    """The description word of the DLPack ``(code, bits, lanes)`` dtype: :func:`dlpack_dtype` read backwards."""
    code, bits = dtype[0], dtype[1]
    if code == 6:
        return "bool"
    return f"{next(kind for kind, known in _KINDS.items() if known == code)}{bits}"


class _Exported:
    """A plane the runtime made, as an object that exports DLPack: every ask gets an export of its own from the runtime, so the array
    can be described, wrapped and read any number of times. It holds the plane's handle, which frees itself with this object;
    the memory stays while an export of it is held."""

    def __init__(self, door, plane, device: tuple) -> None:
        """Hold ``door``'s ``plane``, whose memory is on ``device`` (a DLPack ``(type, id)``)."""
        self._door = door
        self._plane = plane
        self._device = device

    def __dlpack__(self, *, stream=None, max_version=None, dl_device=None, copy=None):
        """A fresh export of the plane in the capsule form ``max_version`` asks for. The export orders nothing, so device memory
        is waited for first (:func:`to_host` states what that wait covers); a consumer that asks ``stream=-1`` orders its read
        itself. Inside a recording the wait, and so the export, is refused."""
        if self._device != HOST and stream != -1:
            try:
                self._door.sync()
            except _aerie.BadRequest as refusal:
                raise HawkError(
                    f"{refusal}; export this array before the capture, or ask for it with stream=-1 and order "
                    "the read yourself"
                ) from refusal
        return self.export(max_version)

    def export(self, max_version):
        """The runtime's capsule of the plane, with no wait."""
        return self._door.plane_dlpack(self._plane, max_version)

    def __dlpack_device__(self) -> tuple:
        """The DLPack ``(type, id)`` of the memory."""
        return self._device


class _Unwaited:
    """A plane hawk's runtime made, as hawk's own runtime calls take it: exported with no wait, since a bind or a copy keeps the order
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
    """An array of another library as a runtime call takes it: its ``__dlpack__`` must return a DLPack capsule, else the refusal
    names the array's type and what came back (the runtime states only that no capsule came)."""

    def __init__(self, array, name) -> None:
        """Stand for ``array``, bound as argument ``name`` (``None``: not an argument of a call)."""
        self._array = array
        self._name = name
        # a type seen with no current device (NumPy's) costs this one lookup
        self._card = (
            None if _CARD_CALLS.get(type(array), False) is None else _card_of(array)
        )

    def __dlpack__(self, **kwargs):
        """The exporter's capsule, made with the array's device current (:func:`card_current`), refused by name when it is not
        one. An ask for no ordering is put as the array's library spells it (:data:`_UNSTATED_ORDERING`)."""
        if (
            kwargs.get("stream") == NO_ORDERING
            and _library_name(self._array) in _UNSTATED_ORDERING
        ):
            kwargs["stream"] = None
        card = self._card
        if card is None or card[1]() == card[0]:
            capsule = self._array.__dlpack__(**kwargs)
        else:
            with card[2](card[0]):
                capsule = self._array.__dlpack__(**kwargs)
        if type(capsule).__name__ != "PyCapsule":
            where = "an array" if self._name is None else f"argument {self._name!r}"
            raise HawkError(
                f"{where}: {type(self._array).__name__}.__dlpack__ returned a {type(capsule).__name__}, "
                "not a DLPack capsule"
            )
        return capsule

    def __dlpack_device__(self) -> tuple:
        """The DLPack ``(type, id)`` the exporter states."""
        return self._array.__dlpack_device__()


def offered(array, name=None):
    """``array`` as a runtime call of hawk's takes it (:class:`_Unwaited` for a plane hawk exports, :class:`_Checked` for another
    library's array); ``name`` is the argument it is bound as, for a refusal."""
    if isinstance(array, _Exported):
        return _Unwaited(array)
    return _Checked(array, name) if hasattr(array, "__dlpack__") else array


def layout(door, array, name=None) -> dict:
    """What the DLPack tensor of ``array`` states, as ``door`` reads it; no value is read, so nothing is waited for, and a
    device array is asked for no ordering (:func:`asked_stream`)."""
    stream = asked_stream(door, device_of(array), Export.LOOK)
    if stream is None:
        return door.array_layout(offered(array, name))
    return door.array_layout(offered(array, name), stream)


def dtype_and_shape(door, array) -> tuple:
    """``(dtype word, shape)`` of ``array``, of whatever library: a NumPy array states them, and any other is read from its DLPack
    (:func:`layout`), because a library's own dtype object is spelled as that library likes."""
    if is_ndarray(array):
        return str(array.dtype), tuple(array.shape)
    stated = layout(door, array)
    return dtype_word(stated["dtype"]), tuple(stated["shape"])


def unmarked(value):
    """The array a layout marker (``hawk.samples_last``) holds, else ``value``."""
    return (
        value.array
        if getattr(value, MARK_ATTR, None) is not None and hasattr(value, "array")
        else value
    )


def host_type(kind: int) -> bool:
    """Whether the DLPack device type ``kind`` is host memory, the place :data:`HOST` stands for."""
    return int(kind) in _HOST_TYPES


def device_of(array) -> tuple | None:
    """The DLPack ``(type, id)`` of ``array``, a host array being :data:`HOST`; ``None`` for an object that exports no DLPack
    and for a NumPy number, which is placed where the arrays beside it live even when it states a device of its own."""
    array = unmarked(array)
    if not hasattr(array, "__dlpack_device__") or is_numpy_number(array):
        return None
    kind, ordinal = (int(n) for n in array.__dlpack_device__())
    return HOST if kind in _HOST_TYPES else (kind, ordinal)


class Asked:
    """What one bind asks of the arrays it binds, each question asked of an array once: its DLPack device
    (:func:`device_of`) and its shape, dtype and flags (:func:`~hawk._plane_layout.describe`, which exports an array that is
    not NumPy's). The checks, the views and the wrap of a bind ask this table, never the array.

    An answer is written once and holds its array, so no other object takes its place in the table. The table lives as long
    as one bind, never on the array, which can change between binds."""

    __slots__ = ("_devices", "_views")

    def __init__(self, devices: dict | None = None, views: dict | None = None) -> None:
        self._devices = {} if devices is None else devices
        self._views = {} if views is None else views

    def device(self, value) -> tuple | None:
        """:func:`device_of` of ``value``, asked of the array once."""
        array = unmarked(value)
        held = self._devices.get(id(array))
        if held is None:
            held = self._devices[id(array)] = (array, device_of(array))
        return held[1]

    def view(self, value, name=None):
        """:func:`~hawk._plane_layout.describe` of ``value``, asked of the array once; a value that states neither a buffer
        nor DLPack is refused at each ask, as :func:`~hawk._plane_layout.describe` refuses it."""
        held = self._views.get(id(value))
        if held is None:
            held = self._views[id(value)] = (value, describe(value, name))
        return held[1]


def place_of(arrays: dict, where: str, asked: Asked | None = None) -> tuple | None:
    """``(device, first array there)`` of the arrays of one launch, which all live in one place; ``None`` when none is an array.
    ``asked`` is the bind's table of answers (:class:`Asked`), a new one when not given.

    Two places are refused by name: a launch runs on one runtime, so its planes are in one memory.
    """
    asked = Asked() if asked is None else asked
    found: dict = {}
    for name, value in arrays.items():
        device = asked.device(value)
        if device is not None:
            found.setdefault(device, (name, unmarked(value)))
    if len(found) > 1:
        (first, (a, _)), (second, (b, _)) = list(found.items())[:2]
        raise HawkError(
            f"{where}: the arrays of one launch live in one place; {a!r} is on the DLPack device {first} and "
            f"{b!r} is on {second}; put a hawk.copy before the launch, so that its arrays are in one memory"
        )
    for device, (_, array) in found.items():
        return device, array
    return None


def open_door(target: str, ordinal: int):
    """The runtime of ``target``'s backend for device ``ordinal``; a library that cannot make it is refused with the machine's
    reason why it does not run here."""
    backend = backends.serving(target)
    try:
        return backend._runtime_door(ordinal)
    except HawkError as refusal:
        runs, why = runs_here(target)
        if not runs:
            raise HawkError(
                f"the {backend.name} library does not run here: {why}"
            ) from refusal
        raise


def door_of(device: tuple):
    """The runtime of the place ``device`` (a DLPack ``(type, id)``), as the binding answers which library serves it: the
    host backend's for host memory, else the first installed library whose device type is that one and whose runtime for device
    ``id`` it can make, made on first use and kept. A place no library serves is refused by name with each library's reason."""
    if device == HOST:
        libraries, place = [backends.host().library()], None
    else:
        libraries, place = [o.library() for o in backends.found().values()], device
    try:
        return _aerie.door_serving(libraries, place)
    except (_aerie.NotWritten, _aerie.BadRequest, _aerie.Fault) as refusal:
        raise HawkError(str(refusal)) from refusal


def as_target(description: dict, target: str) -> dict:
    """The unit of ``description`` as ``target`` sees it: the caller surface (the top level, equal for every target of the
    build) with each member the target's own ``plan`` states in place of the top-level one (its stages, its source unit, its
    cells, its digest, the slots of its entry unit), and every member the plan states as ``None`` taken away: that target's
    description holds no such member. The description itself when the target states no plan."""
    plan = description["targets"][target].get("plan")
    if not plan:
        return description
    view = {**description, **plan}
    for member in [m for m, value in plan.items() if value is None]:
        del view[member]
    return view


def target_of(backend: str, targets) -> str | None:
    """The one of ``targets`` (target ids of a build) that the backend named ``backend`` serves; ``None`` when the build has no
    target of that backend (a build for the other kind of memory)."""
    return next((t for t in targets if backends.serving(t).name == backend), None)


def stream_of(door) -> int | None:
    """The DLPack stream code a producer orders its pending work against before the runtime reads its array; ``None`` for a host
    runtime, which has no stream."""
    stream = door.ctx_info()["stream"]
    return stream if stream >= 0 else None


#: The states ``door.stream_blocked()`` answers for the calling thread's stream: free; the default stream in scope and a capture
#: blocks it; the stream in scope itself under capture (work given to it is recorded); another stream in scope while a capture
#: blocks the default stream. The binding names them from its 0.8.0 release on; an older binding answers a bool, which is the
#: first two.
STREAM_FREE = getattr(_aerie, "EG_STREAM_FREE", 0)
STREAM_BLOCKED = getattr(_aerie, "EG_STREAM_BLOCKED", 1)
STREAM_CAPTURED = getattr(_aerie, "EG_STREAM_CAPTURED", 2)
STREAM_BESIDE_CAPTURE = getattr(_aerie, "EG_STREAM_BESIDE_CAPTURE", 3)

#: The DLPack stream code that asks a producer for no ordering: the consumer orders its read itself.
NO_ORDERING = -1

#: The array libraries whose exporter reads :data:`NO_ORDERING` as the handle of a stream and fails on it: asked with no stream
#: stated, they order nothing. Other libraries order an export with no stream stated on the default stream, which ends a
#: capture that holds it, so neither form serves all.
_UNSTATED_ORDERING = frozenset({"jax"})


class Export(enum.Enum):
    """Why hawk asks a caller's array to export itself: to HAND its memory OVER to the runtime (a wrap, a bind), to LOOK at what
    it states (shape, dtype, device), or to ORDER the runtime's stream behind the producer's pending work (before a launch, after
    a host step); the export of an ordering is dropped unused."""

    HAND_OVER = "hand over"
    LOOK = "look"
    ORDER = "order"


def asked_stream(door, device: tuple, export: Export) -> int | None:
    """The DLPack stream code hawk asks the producer of an array in ``device`` for, in an export for ``export`` read by ``door``;
    ``None``: no stream is stated (host memory, which the protocol asks none, or an object that states no DLPack device), and
    for an ordering no export is made.

    While no capture is near, a hand-over and an ordering order against the runtime's stream. While a capture blocks the
    default stream in scope, or records the stream in scope, an export that orders against it would end the caller's capture,
    so a hand-over asks for no ordering and an ordering asks nothing: the runtime then refuses the launch with its own sentence
    or records it into the capture, where it runs in the capture's order. Nothing then waits for work a producer still has
    pending on another stream: that is the caller's to finish before the capture begins. With another stream in scope
    beside a capture of the default stream a hand-over asks for no ordering and an ordering is refused by name, since no
    export can order it without ending the capture. A look never orders anything."""
    if device is None or device == HOST:
        return None
    if export is Export.LOOK:
        return NO_ORDERING
    answer = door.stream_blocked()
    state = int(answer) if isinstance(answer, int) else None
    if state == STREAM_FREE:
        return stream_of(door)
    if state not in (STREAM_BLOCKED, STREAM_CAPTURED, STREAM_BESIDE_CAPTURE):
        raise HawkError(
            f"the runtime answered the stream state {answer!r}, which this hawk does not know; install the hawk release "
            "that matches the installed backend"
        )
    if export is Export.HAND_OVER:
        return NO_ORDERING
    if state == STREAM_BESIDE_CAPTURE:
        raise HawkError(
            "a launch over another library's device arrays is refused while a stream capture holds the default stream and "
            "another stream is in scope: ordering it behind their pending work would end the capture; launch it with the "
            "captured stream in scope (hawk.Stream), or end the capture first"
        )
    return None


#: The error a library raises when it is asked about a stream another capture holds: the driver's implicit-capture status.
_IMPLICIT_CAPTURE = re.compile(r"\b906\b|StreamCaptureImplicit")


def _torch_captures(torch, card: int) -> bool:
    """Whether torch's current stream captures; a torch whose runtime never started is asked nothing, which starts nothing."""
    return torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing()


def _cupy_captures(cupy, card: int) -> bool:
    """Whether CuPy's current stream captures."""
    return cupy.cuda.get_current_stream().is_capturing()


def _warp_captures(warp, card: int) -> bool:
    """Whether Warp captures on the device asked about (any thread's capture); a Warp whose runtime is not initialised is asked nothing."""
    started = getattr(getattr(warp, "_src", None), "context", None)
    return getattr(started, "runtime", None) is not None and bool(
        warp.get_cuda_device(card).is_capturing
    )


#: ``(module name, the name a refusal gives, the question)`` of each array library that is asked, in the order it is asked.
_CAPTURE_QUESTIONS = (
    ("torch", "torch", _torch_captures),
    ("cupy", "CuPy", _cupy_captures),
    ("warp", "Warp", _warp_captures),
)


class _Answer(enum.Enum):
    """What an array library says of the capture question."""

    NO = 0
    #: the library captures its own current stream, so a refusal names it
    CAPTURES = 1
    #: a capture some other party opened stands in the way of the stream the library asked about: nobody is named
    IN_THE_WAY = 2


def _answered(question, library, card: int) -> _Answer:
    """The answer of ``question``: a raise carrying 906 is a capture of another party, any other raise (a missing attribute, a
    library with no device) is no answer, which is not capturing."""
    try:
        return _Answer.CAPTURES if question(library, card) else _Answer.NO
    except Exception as error:
        said = f"{getattr(error, 'status', '')} {error}"
        return _Answer.IN_THE_WAY if _IMPLICIT_CAPTURE.search(said) else _Answer.NO


def refuse_open_capture(door) -> None:
    """Refuse by name when a stream capture is open that an array library already imported opened or runs into, before ``door``
    queues work: that work would run outside the capture or end it. The refusal names the library that says it captures.
    Libraries are never imported to ask; none loaded asks nothing. The runtime's own stream state is its own to answer; one
    with a recording of its own queues nothing, and a host runtime has no stream: neither is asked anything more, since this
    runs before every launch."""
    if getattr(door, "recording", None) is not False or door.device < 0:
        return
    who = None
    for module, label, question in _CAPTURE_QUESTIONS:
        library = sys.modules.get(module)
        if library is None:
            continue
        answer = _answered(question, library, door.device)
        if answer is _Answer.CAPTURES:
            who = f" ({label})"
            break
        if answer is _Answer.IN_THE_WAY:
            who = ""
    if who is not None:
        raise HawkError(
            f"hawk: a stream capture is open{who}, and work hawk queued now would run outside it or end it; nothing is "
            "launched while a capture is open: end the capture first, or add g.driver_graph() to it as a child graph"
        )


def wrap(door, array, device: tuple | None = None):
    """The plane over ``array``, the caller's memory, made by ``door`` and ordered behind the producer's pending work as
    :func:`asked_stream` states for a hand-over. ``device`` is where ``array`` lives when the caller knows it (a bind does:
    :class:`Asked`), else the array is asked."""
    device = device_of(array) if device is None else device
    stream = asked_stream(door, device, Export.HAND_OVER)
    theirs = offered(array)
    return (
        door.plane_wrap(theirs)
        if stream is None
        else door.plane_wrap(theirs, stream=stream)
    )


def foreign(arrays, device: tuple | None = None) -> tuple:
    """The arrays among ``arrays`` that a library other than hawk's runtime produces in device memory: the arrays whose pending
    writes the runtime's streams do not see by themselves. A host array, an array of no DLPack and a plane hawk's runtime made
    (:class:`_Exported`, which the runtime orders itself) are not among them; one object is named once. ``device`` is the one
    place all of ``arrays`` live in when the caller knows it (the planes of one bind), so no array is asked its own."""
    if device == HOST:
        return ()
    found: dict = {}
    for array in arrays:
        array = unmarked(array)
        if isinstance(array, (_Exported, _Unwaited)):
            continue
        where = device_of(array) if device is None else device
        if where not in (None, HOST) and hasattr(array, "__dlpack__"):
            found.setdefault(id(array), array)
    return tuple(found.values())


def order_behind(door, producers: tuple) -> None:
    """Order the launches ``door`` queues next behind the pending work of ``producers`` (:func:`foreign`), as a bind does for the
    arrays it wraps: a DLPack export on the runtime's stream makes the stream wait for the producer's own, and the capsule is
    dropped unused. The producers live in the runtime's one place, so their device is made current once for all of them
    (:func:`card_current`) and each export finds it current. With no producers (every array hawk's own, or on the host)
    nothing is asked; near a capture :func:`asked_stream` states whether an ordering is asked or refused."""
    if not producers:
        return
    stream = asked_stream(door, device_of(producers[0]), Export.ORDER)
    if stream is not None:
        export_for(producers, stream)


def export_for(producers: tuple, stream: int) -> None:
    """Ask each of ``producers``, arrays of one device, to export itself for ``stream``, and drop the capsule: the export makes
    ``stream`` wait for the producer's pending work. Their device is current for the exports (:func:`card_current`). No call
    of the runtime is made, so this is the form a host step uses from inside its callback, where the runtime takes none."""
    with card_current(producers[0]):
        for array in producers:
            offered(array).__dlpack__(stream=stream)


def _library(like):
    """The array library ``like`` comes from: its array namespace states it (``__array_namespace__``); an array that states
    none belongs to the library its type is defined in."""
    ask = getattr(like, "__array_namespace__", None)
    return (
        ask()
        if ask is not None
        else sys.modules.get(type(like).__module__.partition(".")[0])
    )


def _library_name(like) -> str:
    """The top-level name of the array library ``like`` comes from (:func:`_library`); empty when it states none."""
    return getattr(_library(like), "__name__", "").partition(".")[0]


#: For an array library that keeps a current device: its cheapest ask of the calling thread's current device, and how it makes
#: device ``ordinal`` current for a block and puts the caller's back after it. The calling thread has one current device, which
#: every CUDA library in the process reads, so the library of the caller's own arrays sets it for all of them.
_CARD_LIBRARIES = MappingProxyType(
    {
        "cupy": (
            lambda library: library.cuda.runtime.getDevice,
            lambda library: library.cuda.Device,
        ),
        "torch": (
            lambda library: library.cuda.current_device,
            lambda library: library.cuda.device,
        ),
    }
)

#: The block that changes nothing: entered when the device is current already or there is none. One object, entered again
#: and again, so the host path makes no scope of its own.
_NO_SCOPE = contextlib.nullcontext()

#: ``(current device, scope of a device)`` of each array type seen, ``None`` for a type whose library keeps no current device;
#: filled on first sight, so an export asks no library question after it.
_CARD_CALLS: dict = {}


def _card_calls(value):
    """The ``(current device, scope of a device)`` callables of the library the array ``value`` (or the array a layout marker
    holds) comes from, or ``None`` when it keeps no current device; asked once per type of ``value``."""
    calls = _CARD_CALLS.get(type(value), False)
    if calls is False:
        library = _library(unmarked(value))
        made = _CARD_LIBRARIES.get(_library_name(unmarked(value)))
        calls = None if made is None else (made[0](library), made[1](library))
        _CARD_CALLS[type(value)] = calls
    return calls


def _card_of(array) -> tuple | None:
    """``(device ordinal, current device, scope of a device)`` of ``array``, a caller's array in the memory of a device of a library
    that keeps a current device; ``None`` for any other array, which needs no device made current."""
    calls = _card_calls(array)
    if calls is None:
        return None
    kind, ordinal = unmarked(array).__dlpack_device__()
    return None if int(kind) in _HOST_TYPES else (int(ordinal), *calls)


def card_current(array):
    """A block in which the device that holds ``array``, a caller's array, is the calling thread's current device, and the
    caller's device is current again after it, also when the block raises. hawk's own work on the caller's arrays runs inside:
    CuPy computes on the current device, and torch exports a tensor only while its device is current. Nothing changes when the
    device is current already, for an array in host memory, or of a library that keeps no current device."""
    card = _card_of(array)
    if card is None:
        return _NO_SCOPE
    ordinal, current, scope = card
    return _NO_SCOPE if current() == ordinal else scope(ordinal)


def reader(like):
    """The ``from_dlpack`` of the array library ``like`` comes from (:func:`_library`)."""
    library = _library(like)
    from_dlpack = getattr(library, "from_dlpack", None)
    if from_dlpack is None:
        raise HawkError(
            f"{type(like).__name__} comes from a library with no from_dlpack, so arrays cannot be made for it from the "
            "library's memory; pass arrays of a library that has one"
        )
    return from_dlpack


class Maker:
    """Makes arrays in the memory of one place by the place's runtime: zeroed, in a shape and dtype the caller states.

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
        """The NumPy array ``array`` in this place's memory, copied through the runtime; on the host the array itself."""
        if self.device == HOST:
            return array
        refuse_open_capture(self.door)
        stated = layout(self.door, array)
        source = wrap(self.door, array)
        made = _new_plane(
            self.door,
            list(stated["shape"]),
            *stated["dtype"][:2],
            kind=_aerie.EG_MEM_DEVICE,
            device=self.device[1],
        )
        self.door.copy(source, made)
        self.door.sync()
        return read(self.door, made, self.device, self._like)

    def zeros(self, shape, dtype: str):
        """A zeroed array of ``shape`` and ``dtype`` (a description word) in this place's memory."""
        return self._made(shape, dlpack_dtype(dtype))

    def pinned(self, shape, dtype: str):
        """A zeroed array of ``shape`` and ``dtype`` in page-locked host memory of this device's context, as a NumPy array. A
        host-only context refuses it by the library's reason."""
        plane = _new_plane(
            self.door,
            [int(n) for n in shape],
            *dlpack_dtype(dtype),
            kind=_aerie.EG_MEM_PINNED,
            flags=_aerie.EG_PLANE_ZERO,
            device=self.device[1],
        )
        return read(self.door, plane, HOST)

    def like(self, array):
        """A zeroed array of the shape and dtype of ``array``, read from the layout its DLPack states."""
        stated = layout(self.door, array)
        return self._made(stated["shape"], stated["dtype"][:2])

    def owned(self, shape, dtype: str):
        """A zeroed plane of ``shape`` and ``dtype`` (a description word) that stays hawk's own writable object, whatever library
        the caller's arrays are of, until :meth:`returned` hands it to the caller. The host's is NumPy's."""
        return self._made(shape, dlpack_dtype(dtype), converted=False)

    def card_current(self):
        """A block in which this place's device is current, for an operation on many of the caller's arrays of this place (a
        bind, filling counters): :func:`card_current` of the caller's array, entered once for the whole operation, so that
        each export inside finds its device current. The host's place enters nothing."""
        if self.device == HOST or self._like is None:
            return _NO_SCOPE
        return card_current(self._like)

    def returned(self, array):
        """``array`` as the caller's library holds it: a plane made by :meth:`owned` is turned into that library's array, over
        the same memory; anything else is as it is."""
        if (
            isinstance(array, _Exported)
            and self._like is not None
            and not isinstance(self._like, _Exported)
        ):
            return reader(self._like)(array)
        return array

    def _made(self, shape, dtype: tuple, converted: bool = True):
        """The zeroed plane of ``shape`` and DLPack ``dtype`` the runtime makes, as an array of this place (:func:`read`), or
        its own exported object when not ``converted``."""
        plane = zeroed(self.door, self.device, shape, dtype)
        return read(self.door, plane, self.device, self._like if converted else None)


def _new_plane(door, shape, code, bits, **request):
    """The plane ``door`` makes for ``shape`` and the DLPack ``code`` and ``bits``; a refusal by the runtime (the size, the
    memory left, a stream that cannot take work) is hawk's error with the runtime's sentence."""
    try:
        return door.plane_new(shape, code, bits, **request)
    except (_aerie.NotWritten, _aerie.BadRequest, _aerie.Fault) as refusal:
        raise HawkError(str(refusal)) from refusal


def zeroed(door, device: tuple, shape, dtype: tuple):
    """A zeroed plane of ``shape`` and DLPack ``dtype`` (:func:`dlpack_dtype`) that ``door`` makes in the memory of ``device``,
    as the runtime's handle, which frees itself."""
    if device == HOST:
        kind, member = _aerie.EG_MEM_HOST, _aerie.EG_DEVICE_DEFAULT
    else:
        kind, member = _aerie.EG_MEM_DEVICE, device[1]
    return _new_plane(
        door,
        [int(n) for n in shape],
        *dtype,
        kind=kind,
        flags=_aerie.EG_PLANE_ZERO,
        device=member,
    )


def shared_gradient(maker: Maker, dtype: str) -> tuple:
    """``(plane, number)`` for the gradient of a by-value parameter: the 0-d plane the library writes the sum over samples into,
    and the caller's 0-d array over the same memory, both one array the runtime made. ``dtype`` is a description word."""
    plane = maker.zeros((), dtype)
    return plane, plane


def read(door, plane, device: tuple, like=None):
    """The memory of ``plane`` as an array: NumPy's on the host, else of the library ``like`` comes from; on a device with no
    ``like``, or one hawk made, the object that exports it. What is returned holds ``plane``, and so keeps the memory."""
    exported = _Exported(door, plane, device)
    if device == HOST:
        import numpy

        return numpy.from_dlpack(exported)
    return (
        exported
        if like is None or isinstance(like, _Exported)
        else reader(like)(exported)
    )


def to_host(array):
    """``array``, device memory, as a NumPy array: copied by the runtime of its place into host memory it makes, after the runtime's
    wait. That wait covers every launch on the library's own streams and on a caller's stream while its scope is open
    (:class:`hawk.Stream`)."""
    device = device_of(array)
    door = door_of(device)
    stated = layout(door, array)
    code, bits, _lanes = stated["dtype"]
    source = wrap(door, array)
    target = _new_plane(
        door, list(stated["shape"]), code, bits, kind=_aerie.EG_MEM_HOST
    )
    # the copy is ordered behind its own stream only: a writer on another of the library's streams is waited for first
    door.sync()
    door.copy(source, target)
    door.sync()
    return read(door, target, HOST)


def maker_of(target: str, ordinal: int) -> Maker:
    """The maker of the memory of device ``ordinal`` of the backend serving ``target``."""
    door = open_door(target, ordinal)
    info = door.ctx_info()
    return Maker(door, (info["device_type"], info["device"]))


def to_device(array, target: str, ordinal: int):
    """The NumPy array ``array`` copied into the memory of device ``ordinal`` of the backend serving ``target``, as the object that
    exports it (an array library reads it with its ``from_dlpack``)."""
    return maker_of(target, ordinal).copy_of(array)
