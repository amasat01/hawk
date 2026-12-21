# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Finding and opening the backend libraries a build calls.

A backend is a folder ``aerie_<name>/`` holding ``aerie.json``, its facts and one compiled library
``libaerie_<name>``. The manifest states ``name``, ``version`` and ``targets``, a list of rows. Each row states ``request``
(the target's id as users write it: host, cuda, embedded-c), ``about`` (a phrase), ``cut`` (whether the target ``leads`` the
lowering of a build or ``follows`` the one that does), ``entry`` (how the target's build is entered: ``host``, ``device`` or
``source``) and ``format`` (the manifest's word for its object), and may state ``retired`` (the request words the target
was once asked by, which a request may no longer use). Which manifests are valid and how a target id is spelled are decided by the binding; hawk passes it folder paths
and raw names and takes its checked answers and refusals as they are.

hawk looks in the folders that installed distributions declare under the entry-point group
``hawk.backends`` (the value is a data path, nothing is imported) and in the folders of the
environment variable ``HAWK_BACKEND_PATH``. It asks a library for nothing but the runtime calls of
:class:`Backend`: the machine, the lowering, one unit's build, the link, the store's state, and the runtime that
loads and launches the built units.
"""

from __future__ import annotations

import functools
import json
import os
import threading
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path

from . import _pairing
from .errors import HawkError, ToolchainAbsentError
from .retired import refuse_retired

ENTRY_POINT_GROUP = "hawk.backends"
SEARCH_ENV = "HAWK_BACKEND_PATH"


@functools.cache
def _paired() -> None:
    """Refuse a binding outside the range hawk is released for; run on the first use of the binding, and again while it refuses."""
    import _aerie

    _pairing.require(_aerie)


@functools.cache
def _manifest_ctx():
    """The one binding context that answers every manifest question of the process.

    A manifest call reads only its arguments and writes nothing to the context but the text of a refusal, which it raises
    in the same call under the interpreter lock; so the answers never change and one context serves every thread.
    """
    _paired()
    import _aerie

    return _aerie.Ctx()


def _ask(call: str, *args) -> str:
    """Return the text answer of the binding's manifest call ``backend_<call>``; its refusal is raised as ``HawkError``.

    The binding decides what a valid manifest is and what a target id is; its refusal sentence names the folder or the id and the
    rule, and is passed on as it is.
    """
    import _aerie

    try:
        return getattr(_manifest_ctx(), "backend_" + call)(*args)
    except (_aerie.NotWritten, _aerie.BadRequest, _aerie.Fault) as refusal:
        raise HawkError(str(refusal)) from refusal


def target_id(name: str) -> str:
    """The one spelling of a target id, as the binding states it and as a user reads and types it: lowercase, each run of
    whitespace, dashes and underscores written as one dash, none at either end (``" CUDA "`` is ``cuda``, ``"Embedded_C"`` is
    ``embedded-c``). A name that is no target id is refused by name.
    """
    if not isinstance(name, str):
        raise HawkError(
            f"the target id {name!r} is not a target id: a string is required"
        )
    return _target_id(name)


@functools.lru_cache(maxsize=None)
def _target_id(name: str) -> str:
    """The binding's spelling of ``name``, asked once per spelling: the answer is a function of the text alone."""
    return _ask("target_id", name)


class Backend:
    """One found backend: its manifest as data and, once a call needs it, its opened library.

    Every method takes and returns plain data (dicts parsed from the library's JSON). A refusal
    of the library is raised as :class:`~hawk.errors.HawkError` with the library's ``code``.
    """

    def __init__(self, folder: Path, manifest: dict) -> None:
        """Hold the backend of ``folder`` described by its checked ``manifest``; open nothing yet."""
        self.folder = folder
        #: the backend's name as a user reads it; its machine form (folder, library file, entry point) stays inside
        self.name = manifest["shown"]
        self.version = manifest["version"]
        self.targets = {row["request"]: row for row in manifest["targets"]}
        self._lock = threading.Lock()
        self._open = None

    def __repr__(self) -> str:
        """The backend's name as a user reads it beside the ids of the targets it serves: the package a user installs and the
        target ids a user writes, side by side."""
        return f"Backend(name={self.name!r}, version={self.version!r}, targets={tuple(self.targets)!r})"

    def _opened(self) -> tuple:
        """``(binding module, context, library)``, opened on the first call."""
        with self._lock:
            if self._open is None:
                _paired()
                import _aerie

                context = _aerie.Ctx()
                try:
                    self._open = (
                        _aerie,
                        context,
                        context.backend_open(str(self.folder)),
                    )
                except (_aerie.NotWritten, _aerie.BadRequest, _aerie.Fault) as refusal:
                    raise HawkError(
                        f"the {self.name} backend at {self.folder} cannot be opened: {refusal}"
                    ) from refusal
            return self._open

    def library(self) -> object:
        """The binding's opaque object for this backend's opened library, as its runtime calls take it; opened on the first call."""
        return self._opened()[2]

    def _runtime_door(self, device: int | None = None):
        """Return the runtime of this library: one :class:`_aerie.Door` for the host (``device=None``) or one for each
        device ordinal, each made by the binding on first use and kept with the opened library.

        Units, planes and plans are made through it; its context admits one calling thread at a time, and a device runtime has
        one stream. A library that cannot make the runtime refuses by its reason.
        """
        module, _context, library = self._opened()
        try:
            return module.door_at(library, device)
        except (module.NotWritten, module.BadRequest, module.Fault) as refusal:
            place = "" if device is None else f" for device {device}"
            raise HawkError(
                f"the {self.name} backend at {self.folder} has no runtime{place}: {refusal}"
            ) from refusal

    def _open_doors(self) -> tuple:
        """Return the runtimes the binding has made from this library so far; none is made, and the library is not
        opened, by asking."""
        with self._lock:
            opened = self._open
        if opened is None:
            return ()
        return opened[0].doors_made(opened[2])

    def _refused(self, what: str, refusal: Exception) -> HawkError:
        """Return the ``HawkError`` for the library's ``refusal`` of ``what``, keeping its code."""
        code = getattr(refusal, "code", None)
        if code == "tool_absent":
            return ToolchainAbsentError(f"{self.name}: {refusal}", toolchain=self.name)
        error = HawkError(f"the {self.name} backend refuses {what}: {refusal}")
        error.code = code
        return error

    def _call(self, door: str, *args) -> dict:
        """Call runtime function ``door`` and return its JSON answer parsed."""
        module, context, library = self._opened()
        try:
            return json.loads(getattr(context, "backend_" + door)(library, *args))
        except (module.NotWritten, module.BadRequest, module.Fault) as refusal:
            raise self._refused(door, refusal) from refusal

    def machine(self, ask: dict) -> dict:
        """Return the machine the library builds on for ``ask``, kept as given.

        The answer is ``{"key": ..., "stated": ..., "tools_absent": reason or None}``; a machine with
        no tools still states itself, so source can be emitted. :meth:`require_tools` is what a build asks.
        """
        return self._call("machine", json.dumps(ask))

    def require_tools(self, machine: dict) -> None:
        """Raise :class:`~hawk.errors.ToolchainAbsentError` with the library's reason when ``machine`` says its tools are absent."""
        if machine.get("tools_absent"):
            raise ToolchainAbsentError(
                f"{self.name}: {machine['tools_absent']}", toolchain=self.name
            )

    def lower(self, request: dict, dump: str, dialects: str) -> dict:
        """Return the library's answer to ``request`` over the nodes of ``dump``.

        The answer holds the texts, the units' records and the working set.
        """
        module, context, library = self._opened()
        try:
            return json.loads(
                context.backend_lower(library, dump, dialects, json.dumps(request))
            )
        except (module.NotWritten, module.BadRequest, module.Fault) as refusal:
            raise self._refused(repr(request["name"]), refusal) from refusal

    def build(self, unit: dict, root: Path) -> dict:
        """Build one unit under the store folder ``root``; return the library's answer.

        The answer names the files, the format, the figures and the report.
        """
        return self._call("build", json.dumps(unit), str(root))

    def raise_kernels(self, request: dict) -> dict:
        """Return the library's raise of the kernels ``request`` names: ``{"kernels": [{"name", "ir", "planes"}, ...]}``."""
        return self._call("raise", json.dumps(request))

    def author(
        self, roots: tuple, name: str, corrections: Sequence[tuple[str, str]] = ()
    ) -> str:
        """Return the C++ text of the kernel whose statements are the nodes ``roots``, as a function called ``name``.

        ``corrections`` are the correction planes the kernel declares, each as (correction plane, plane it corrects). The
        library writes the kernel as an author would; a construct it has no spelling for is refused by name.
        """
        module, _context, library = self._opened()
        try:
            return roots[0].ctx.backend_author(
                library, roots, name, json.dumps([list(pair) for pair in corrections])
            )
        except (module.NotWritten, module.BadRequest, module.Fault) as refusal:
            raise self._refused(f"the kernel {name!r}", refusal) from refusal

    def merge(self, plan: dict, answers: list) -> dict:
        """Return the one answer this backend makes of the lowering ``answers`` of every step of ``plan``, as given; it orders them
        by the plan and states the build calls."""
        return self._call("merge", json.dumps({"plan": plan, "answers": answers}))

    def identity(self) -> str:
        """The identity of the opened library (64 hex digits), which names the code a build ran in."""
        module, context, library = self._opened()
        return context.backend_identity(library)

    def publish(self, inputs: dict, root: Path) -> dict:
        """Publish the build ``inputs`` states (``where``, key, name, merged answer, build answers, link answer) under ``root``
        and return its record with ``place``, the build's own folder, which the library chose; a build already there is answered
        as it is. ``where`` is ``"store"`` for the cache root or ``"folder"`` for a work folder, whose name entries the publish
        points at this build."""
        return self._call("publish", json.dumps(inputs), str(root))

    def link(self, parts: list, answers: list, name: str, root: Path) -> dict:
        """Link the units' ``parts`` into the set library ``name``; return ``{"library": path}``.

        ``answers`` are the merged answers of the set's kernels, in order; the library writes the set's text from them.
        """
        return self._call(
            "link", json.dumps(parts), json.dumps(answers), name, str(root)
        )

    def stats(self, root: Path) -> dict:
        """Return the counters of this library's store under ``root``."""
        return self._call("state", str(root))


def _declared_folders() -> list:
    """Return the folders distributions declare under the entry-point group, then those of the variable."""
    folders = [
        Path(point.dist.locate_file(point.value))
        for point in metadata.entry_points(group=ENTRY_POINT_GROUP)
    ]
    folders += [Path(p) for p in os.environ.get(SEARCH_ENV, "").split(os.pathsep) if p]
    return folders


@functools.lru_cache(maxsize=None)
def _roster() -> tuple:
    """Return ``(the binding's roster text, the same parsed)`` of the folders the search list holds.

    Two backends that serve one target are refused by name; a folder whose manifest is refused is listed with its reason and the
    others are kept.
    """
    text = _ask("roster", json.dumps([str(folder) for folder in _declared_folders()]))
    return text, json.loads(text)


@functools.lru_cache(maxsize=None)
def _backend(row: str) -> Backend:
    """The one :class:`Backend` of a roster row (its JSON text); it is kept for the process, so a search again hands back the
    same object, with its opened library and its runtimes, for a row that did not change."""
    manifest = json.loads(row)
    return Backend(Path(manifest["folder"]), manifest)


def found() -> dict:
    """Return ``{backend name: Backend}`` of every backend the search list holds, each named as a user reads it (``cpu``,
    ``cuda``, ``embedded-c``) and each manifest as the binding checked it."""
    rows = _roster()[1]["aeries"]
    return {
        backend.name: backend
        for backend in (_backend(json.dumps(m, sort_keys=True)) for m in rows)
    }


def refused() -> dict:
    """Return ``{folder: why}`` of every folder of the search list that cannot be used, each with its refusal sentence."""
    return dict(_roster()[1]["refused"])


def build_key(inputs: dict) -> str:
    """The key of a build, as the binding states it over ``inputs``: each step's identity and machine key, the requests and the
    dumps."""
    return json.loads(_ask("build_key", json.dumps(inputs)))["key"]


def published(folder: Path, ask: dict) -> str:
    """The text of the record, with its ``place``, of the build ``ask`` names in ``folder``, after the binding checked every file
    against its digest: ``{"key": key}`` (an absent build answers ``{"place": null}``), ``{"unit": name}`` (the build that last
    published that unit), or ``{}`` (the one build of the folder, or the build whose place ``folder`` is). A file that changed,
    a name never built or a folder of several builds asked by ``{}`` is refused by the binding's sentence."""
    return _ask("published", str(folder), json.dumps(ask))


def _reset_store(root: Path) -> None:
    """Remove the folders the store wrote under ``root``, for every backend at once. A root the store never wrote is refused
    by the library's sentence and nothing under it is touched."""
    _ask("store", "reset", str(root))


def forget() -> None:
    """Search again on the next call (the environment or the installed distributions changed). A backend found again keeps its
    :class:`Backend`, its opened library and its runtimes."""
    _roster.cache_clear()
    _served.cache_clear()
    _plan.cache_clear()
    _target_id.cache_clear()


def targets() -> dict:
    """Return ``{target id: its manifest row}`` of every target some backend serves."""
    return {
        t: row for backend in found().values() for t, row in backend.targets.items()
    }


@functools.lru_cache(maxsize=None)
def _served(target: str) -> dict:
    """The binding's serving answer for ``target``, kept per spelling until :func:`forget`; a refusal is not kept.

    The binding states the folders that were searched; where those folders come from is what this module decides, so the
    refusal ends with it: a reader with no backend installed learns how one is found.
    """
    try:
        answer = _ask("serving", _roster()[0], target)
    except HawkError as refusal:
        places = f"the {ENTRY_POINT_GROUP} entry points and ${SEARCH_ENV}"
        raise HawkError(
            f"{refusal}; backend folders are found through {places}"
        ) from refusal
    return json.loads(answer)


def serving(target: str) -> Backend:
    """Return the backend that serves ``target``, in any spelling of its id or by its class word (``"cpu"``, ``"gpu"``); a
    target nobody serves is refused by name."""
    return found()[_served(target)["backend"]]


def exact_id(target: str) -> str:
    """The id of the served target ``target`` names: its id in any spelling, or a class word (``"cpu"``, ``"gpu"``), which
    names the one served target of that class (an exact id wins over a class word). A target nobody serves, and a class two
    served targets share, are refused by the binding's sentence, which names them."""
    return _served(target_id(target))["id"]


def device(text: str) -> tuple:
    """``(backend, target id, ordinal)`` of the device ``text`` names, as the binding's serving answer reads it: a target id, or
    ``"<target>:<ordinal>"`` of a target a device enters. ``ordinal`` is what the answer states (a device target's id alone is its
    first device), ``None`` for a target no device enters; a text that names no device is refused by the binding's sentence."""
    answer = json.loads(_ask("serving", _roster()[0], text))
    return found()[answer["backend"]], answer["id"], answer.get("ordinal")


def host() -> Backend:
    """The backend whose library a runtime enters by symbol, as the roster names it: its runtime makes the planes and runs the units
    of host memory, and a build links its units into its library. A search that holds none is refused by name."""
    name = _roster()[1]["host_backend"]
    if name is None:
        raise HawkError(
            "a build links its units into one library with the one backend a runtime enters by symbol: 0 are served"
        )
    return found()[name]


@functools.lru_cache(maxsize=None)
def _plan(targets: tuple) -> dict:
    """The binding's plan of a build for ``targets`` (canonical ids): one step per target, the leader first, the linking and
    loading backend, and the targets built alone. Asked once per roster and set of ids. It names each backend twice, by
    the word a user reads (``backend``, ``linker_backend``, ``loads_backend``) and by its machine name, and is handed back to the
    binding as it came."""
    return json.loads(_ask("plan", _roster()[0], json.dumps(list(targets))))


def __getattr__(name: str):
    """Refuse, by name, an earlier spelling of a name of this module; any other missing name is an ``AttributeError``."""
    if name == "place":
        refuse_retired("backends.place")
    if name == "reset_store":
        refuse_retired("backends.reset_store")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
