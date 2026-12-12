# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""From a traced kernel to a deployment unit on disk.

One HAWK artifact directory is: one compiled object per declared device target, ONE shared library holding every unit of the
build call, its host code and its device images (with a link ``<unit>.so`` to it for each unit, which the runtime reads), the
emitted SOURCE of each, one JSON sidecar per kernel and one ``manifest.json`` per bundle. Nothing here launches anything: the backend
library loads and runs the device object and the host object; HAWK's job ends at the bytes on disk.

hawk does not compile. A build asks each backend that serves a target for its machine, sends the kernel-side request to the
backends' lowering, asks each for the build of every unit, asks the host backend (a device backend for a build of no host target)
to link the set, and publishes what came back with a sidecar. The backends keep the compilers, the flags, the headers and the
store of built units under the one folder hawk names (:func:`default_cache_dir`), so a second build of an unchanged unit runs
no compiler there.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import uuid
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

from .. import _contracts, _ir
from .. import options as _options_mod
from .. import backends
from ..build_settings import BuildSettings, check as _check_settings, default_settings, refuse_choice, settings_of as _settings_of
from ..errors import HawkError
from ..ext import DEFAULT_KIND, check_lane_set, listed_lanes
from ..targets import DEFAULT_TARGETS, TARGETS
from . import manifest as _manifest
from . import request as _request
from .derivative import _per_kernel_derivative
from .sidecar import sidecar_of_unit


@dataclass(frozen=True)
class Entry:
    """One built target of one kernel: ``artifact`` its compiled object (a host entry names the build's library), ``source`` the
    unit's text, ``key`` the backend's key of the build, ``hit`` whether the store served it and ``seconds`` what it took."""

    target: str
    artifact: Path
    source: Path
    key: str
    hit: bool
    seconds: float


@dataclass(frozen=True)
class Artifact:
    """One kernel's published files + the sidecar it was described by. ``library`` is the shared
    library of the build call (every unit of the call is in it); the ``entries`` of the host target
    name it, and those of a device target name the unit's image file, which the library also holds.
    ``links`` are the files named for this unit that resolve to the library (none when it is itself
    named for the unit). ``later`` are the artifacts of the launches after the first, in run order, of a kernel built for a source
    target that runs as several (a value reduced over samples is read by a later launch)."""

    name: str
    directory: Path
    sidecar_path: Path
    sidecar: dict
    entries: dict
    links: tuple = ()
    library: Path | None = None
    later: tuple = ()


@dataclass(frozen=True)
class Bundle:
    """A deployment unit: one ``manifest.json`` over one or more artifacts.

    ``digest`` is the unit's own content identity — the same value
    :func:`_unit_digest` computes and the stamp file :data:`STAMP_NAME` records, exposed
    here because a second unit's derivative can name this one as its
    primal's home (:func:`_per_kernel_derivative`'s cross-unit reference).

    ``manifest_path``/``manifest`` are ``None`` for a unit built for the
    ``c`` target alone: a standalone C unit has nothing for the backend library to load."""

    directory: Path
    manifest_path: Path | None
    manifest: dict | None
    artifacts: tuple
    digest: str | None = None

    def files(self) -> list:
        """EVERY file this unit published — the set row greps. Each path once."""
        out = [] if self.manifest_path is None else [self.manifest_path]
        for a in self.artifacts:
            out.append(a.sidecar_path)
            out += a.links
            if a.library is not None:
                out.append(a.library)
            for entry in a.entries.values():
                out += [entry.artifact, entry.source]
        return list(dict.fromkeys(out))


# -- The unit's CONTENT, computed before anything is written. -------------- #
@dataclass(frozen=True)
class UnitFile:
    """One file of a unit: its name, its bytes, and their digest.

    ``blob`` is carried inline (HAWK-made text) or fetched from the
    a file of a backend's store on demand (a compiled object, never held in
    memory). Either way the digest is of the bytes on disk, so the unit
    digest is re-computable from the published tree by anyone. A file with
    ``link_to`` is a symbolic link to the file of that name beside it; its
    digest is the one of the bytes it resolves to."""

    name: str
    digest: str
    blob: bytes | None = None
    source_path: Path | None = None
    link_to: str | None = None

    def write(self, directory: Path) -> Path:
        path = directory / self.name
        # Written whole to a private sibling, then renamed into place: a
        # concurrent reader (or a second builder of the same unit) sees the
        # old file or the new one, never a partial write.
        tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            if self.link_to is not None:
                os.symlink(self.link_to, tmp)
            elif self.blob is not None:
                tmp.write_bytes(self.blob)
            else:
                shutil.copyfile(self.source_path, tmp)
                if _digest_file(tmp) != self.digest:
                    raise HawkError(f"{self.source_path} changed while {self.name} was being published: its bytes are not the ones "
                                    "the unit was digested from; build again")
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return path


@dataclass(frozen=True)
class _Draft:
    """One kernel's share of a unit, compiled but not yet published."""

    name: str
    kernel: str                        # the name of the kernel the unit was written for
    meta: dict                         # the unit's record in the library's answer
    sidecar: dict
    sidecar_name: str
    entries: dict                      # target -> (result, art name, src name, fmt)
    files: tuple                       # the UnitFile records this kernel contributes


def text_blob(text: str) -> bytes:
    """The bytes a text file is published as, hashed as bytes so the digest reflects what's on disk, not an encoding assumption."""
    return text.encode("utf-8")


def digest_bytes(blob: bytes) -> str:
    """The sha256 of ``blob``."""
    return hashlib.sha256(blob).hexdigest()


def _digest_file(path: Path) -> str:
    return digest_bytes(path.read_bytes())


def _unit_digest(files) -> str:
    """The unit's identity: its files' NAMES and CONTENT digests, sorted so two publishes of the same content agree regardless of
    build order."""
    h = hashlib.sha256()
    h.update(b"hawk.artifact.unit/1\n")
    for f in sorted(files, key=lambda f: f.name):
        h.update(f.name.encode("utf-8"))
        h.update(b"\0")
        h.update(f.digest.encode("ascii"))
        h.update(b"\0")
    return h.hexdigest()


#: The stamp a published unit folder holds: the unit digest and the digest of each published file, so a reader of the folder can
#: check the files against the publisher. Dot-prefixed, so it is no member of the unit and not part of the digest it records.
STAMP_NAME = ".hawk_stamp"


def _lane_set(kind):
    """The :class:`~hawk.ext.IndexSet` ``kind`` declares, else ``None``."""
    return getattr(kind, "lanes", None)


def _reads_map(kind) -> bool:
    """Whether ``kind`` reads an index map: a thinning guard or a lane set."""
    return bool(getattr(getattr(kind, "guard", None), "active_set", False)
                or _lane_set(kind) is not None)


def _comparable(value):
    """A setting as it is compared: a sequence (``launch_bounds``) as a tuple, anything else as it is."""
    return tuple(value) if isinstance(value, (list, tuple)) else value


def _has_device(targets) -> bool:
    """Whether any target is built for a device."""
    return any(TARGETS[t].device for t in targets)


def _device_only(targets) -> bool:
    """Whether every target is built for a device."""
    return all(TARGETS[t].device for t in targets)


def _lead(entries) -> str:
    """The entry a manifest plugin names: the device object when the unit has one, else the first target's."""
    return next((t for t in entries if TARGETS[t].device), next(iter(entries)))


def _refuse_segmented_position(kernels, names) -> None:
    """Refuse a kernel with a segmented dispatch that reads the launch slot: the units of a segmented kernel address their lanes through
    the run's offsets."""
    for kernel, name in zip(kernels, names):
        reads_position = any(_ir.is_a(n, "sample_position") for n in _ir.walk_order(kernel.walk))
        if reads_position and any(d.strategy == "segmented" for d in _ir.dispatch_groups(kernel.walk)):
            raise HawkError(f"{name!r}: hawk.sample_position() is the launch slot, and a segmented unit addresses its lanes through the "
                            "run's offsets; use sample_index() there")


def _target_ids(targets) -> tuple:
    """``targets`` as a tuple of canonical target ids (:func:`hawk.backends.target_id`): the spelling every lookup below uses."""
    return tuple(backends.target_id(target) for target in targets)


def _refuse_targets(name: str, targets) -> None:
    """Refuse an empty ``targets`` and a target no backend serves (by name, with the served ones, sorted by id)."""
    if not targets:
        raise HawkError(f"{name!r}: no target to build; the served targets are {tuple(sorted(TARGETS)) or 'none'}")
    for target in targets:
        backends.serving(target)


# -- The store the AERIEs keep their built units in: hawk names the folder and asks for its state. -------------------------- #
def default_cache_dir() -> Path:
    """The folder the backends store built units under: ``$HAWK_CACHE_DIR``, else ``$XDG_CACHE_HOME/hawk``, else ``~/.cache/hawk``."""
    override = os.environ.get("HAWK_CACHE_DIR")
    if override:
        return Path(override)
    xdg = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(xdg) / "hawk"


def cache_stats(cache_dir=None) -> dict:
    """``{backend name: the counters of its store}`` under ``cache_dir`` (default: :func:`default_cache_dir`), as the libraries state them."""
    root = Path(cache_dir) if cache_dir else default_cache_dir()
    return {name: backend.state("stats", root) for name, backend in backends.found().items()}


def reset(cache_dir=None) -> None:
    """Empty every backend's store under ``cache_dir`` (default: :func:`default_cache_dir`)."""
    root = Path(cache_dir) if cache_dir else default_cache_dir()
    for backend in backends.found().values():
        backend.state("reset", root)


def build_key(kernels, *, targets, mode: str = "float64", options: Mapping | None = None, opt_level: str = "",
              record: int | None = None, derivative: Mapping | None = None, reverse: bool = False,
              refine: bool = False, settings: BuildSettings | None = None) -> str:
    """One opaque text naming everything a build of ``kernels`` for ``targets`` is made of.

    Per kernel: its name, the text of its traced nodes, the request the lowering is asked (declarations, kind, sinks, settings)
    and its derivative tag; per target: the ``key`` the serving backend states for the machine, which covers the level and the options
    as it resolves them (a default stated and a default left out are one key); and ``mode``. Equal requests give equal texts, and a change in any of these gives another. A caller that has choices of its
    own (a folder name, say) hashes this text together with them. ``record``, ``derivative``, ``reverse`` and ``refine`` are those of :func:`build_bundle`: the
    window whose derived units are part of what is built, the primal each derivative names, and whether each kernel is built
    with its vjp for a graph. ``settings`` are the build settings of the build the key names.
    """
    options = _user_options(options, False, None, "", "")
    kernels, targets = list(kernels), _target_ids(targets)
    names = [k.name for k in kernels]
    _refuse_targets(names[0] if names else "", targets)
    explicit = False
    kind = _resolve_bundle_kind(names, kernels, None)
    kinds = [_member_kind(k, kind, explicit) for k in kernels]
    cfg = _resolved_settings(settings, targets)
    machines = _machines(targets, options, opt_level, default_cache_dir())
    keyed = {t: {"key": machines[t]["key"]} for t in targets}
    plans = _plans(kernels, names, kinds, mode=mode, targets=targets, settings=cfg, machines=keyed, sizes=None,
                   recordings=_recordings(kernels, record, reverse, refine))
    derivative = _per_kernel_derivative(kernels, names, derivative)
    return hashlib.sha256(json.dumps([plans, derivative], sort_keys=True, default=repr).encode()).hexdigest()


# -- A source target: a backend that writes source for a build of the reader's own, never loaded by eagle. -------------------- #
def _split_source(targets) -> tuple:
    """``(native, source)``: the targets a library is built for and the targets whose backend writes source only. A target no
    backend serves is refused by name here, before it is looked up."""
    for target in targets:
        backends.serving(target)
    source = tuple(t for t in targets if TARGETS[t].makes_source)
    return tuple(t for t in targets if t not in source), source


def _source_unit(kernel, name, *, mode, kind, target, options, opt_level, cfg, root: Path) -> tuple:
    """``(files, builds)`` of ONE kernel built for a source target: the files of every launch of it, in run order, and the build
    answer of each launch (a kernel that reads a value reduced over samples runs as several)."""
    answer, units, kind, machines = _emitted_units(kernel, name, mode, kind, (target,), "a source target publishes", "build_bundle",
                                                   cfg, options, opt_level, None, root, exports_block=False)
    _require_tools(machines)
    builds = [_build_one(target, _texts(unit, (target,)), unit, machines=machines, options=options, defines=(), opt_level=opt_level,
                         block=None, kind=kind, root=root) for unit in units]
    files = tuple(UnitFile(file, _digest_file(Path(path)), source_path=Path(path)) for built in builds for file, path in built["files"].items())
    return files, builds


def _source_entry(directory: Path, target: str, built: dict) -> Entry:
    """The entry a source build publishes: its source file and the header-like file it names beside it."""
    return Entry(target, directory / built["artifact"], directory / built["source"], built["key"], built["hit"], built["seconds"] or 0.0)


def _report_path(directory: Path, built: dict) -> Path:
    """The report file the backend wrote beside the unit of one build answer."""
    return directory / next(f for f in built["files"] if f.endswith(".json"))


def _source_launches(directory: Path, builds: dict) -> tuple:
    """``(entries, report, later)`` of a kernel built for source targets: the entries and the backend's report of the first launch,
    and an artifact for each later launch (the report of a launch stands in the sidecar's place). ``builds`` maps a target to the
    build answers of the launches, in run order."""
    launches = next(iter(builds.values()))

    def entries_of(position: int) -> dict:
        return {t: _source_entry(directory, t, b[position]) for t, b in builds.items()}

    later = []
    for position in range(1, len(launches)):
        path = _report_path(directory, launches[position])
        report = json.loads(path.read_text())
        later.append(Artifact(report["kernel"], directory, path, report, entries_of(position)))
    return entries_of(0), json.loads(_report_path(directory, launches[0]).read_text()), tuple(later)


def _source_artifact(name: str, directory: Path, builds: dict) -> Artifact:
    """The artifact of a kernel built for source targets alone: no library and no sidecar of a loadable unit; the report the
    backend wrote of the unit stands in the sidecar's place."""
    entries, report, later = _source_launches(directory, builds)
    return Artifact(name, directory, _report_path(directory, next(iter(builds.values()))[0]), report, entries, later=later)


# -- The calls to the AERIEs. ------------------------------------------------------------------------------------------------ #
def _machines(targets, options, opt_level: str, root: Path) -> dict:
    """``{target: the machine answer of its backend}``, stored as given; a machine with no tools still states itself.

    ``root`` is the folder the backend may keep what it finds out about the machine in (the store of the build).
    """
    return {t: backends.serving(t).machine({"target": t, "options": _options_mod.of_target(options, t), "opt_level": opt_level,
                                           "root": str(root)})
            for t in targets}


def _plans(kernels, names, kinds, *, mode, targets, settings, machines, sizes, exports_block: bool = False, recordings=None) -> list:
    """``(request, dump, dialects)`` of each kernel: the request the lowering is asked, the text of the nodes it names and the
    text of their dialects (empty: the lowering context declares the dialect kinds itself). A build asks for texts without the
    self-check block, which the text of its set carries once; a text that is compiled alone (:func:`emit_source`) asks for it.
    ``recordings`` is the derived units of each kernel (:func:`hawk.diff.recording.recording`), which its request states and its
    answer holds beside its own units."""
    out = []
    for kernel, name, kind, derived in zip(kernels, names, kinds, recordings or [()] * len(kernels)):
        roots = _request.sinks_of(kernel) + [sink for unit in derived for sink in _request.sinks_of(unit.kernel)]
        # the lowering loads the text into an empty context, where a node's handle is its position in the text: so the roots
        # are copied into one first, and the request names the copies' numbers
        copies = _ir.adopt(_ir.new_context(), roots)
        position = dict(zip(roots, _ir.dump_numbers(copies)))
        request = _request.request(kernel, name=name, scalar=mode, kind=kind, targets=targets, settings=settings, position=position,
                                   machines=machines, sizes=sizes, exports_block=exports_block, derived=derived)
        out.append((request, _ir.dump_text(copies), ""))
    return out


def _restricted(request: dict, names) -> dict:
    """``request`` asking only for the targets spelled ``names`` (the ones one backend serves)."""
    mine = {**request, "targets": list(names), "machine": {n: request["machine"][n] for n in names}}
    reserved = next((m["stated"]["reserved_names"] for m in mine["machine"].values()
                     if isinstance(m.get("stated"), dict) and "reserved_names" in m["stated"]), None)
    if reserved is not None:
        mine["reserved_names"] = reserved
    return mine


def _linker(targets):
    """The backend that merges and links the build: the one serving the first host-entry target, else, for a build of devices
    alone, the one serving the first target."""
    return backends.serving(next((t for t in targets if TARGETS[t].host_entry), targets[0]))


def _lower(plan, targets) -> dict:
    """The answer to one kernel's request, as the linking backend merges the answers of the backends lowered.

    The leader (the backend whose target row says ``device``) is lowered first and its request carries ``companions``, the
    target names of the other backends of the build (none for a build of one). The ``peer`` member of its answer is passed on,
    unread, in the request of every other backend as ``peer: {leader's target name: record}``. All answers go, as given, to
    the linking backend's ``merge``, which states a merged answer with no ``peer``.
    """
    request, dump, dialects = plan
    owned = {}
    for target in targets:
        owned.setdefault(backends.serving(target).name, []).append(target)
    leader = next((n for n, ts in owned.items() if any(TARGETS[t].device for t in ts)), None)
    leader_target = None if leader is None else next(TARGETS[t].target for t in owned[leader] if TARGETS[t].device)
    companions = [TARGETS[t].target for n, ts in owned.items() if n != leader for t in ts]
    answers, peer = [], None
    for name in sorted(owned, key=lambda n: n != leader):
        mine = _restricted(request, [TARGETS[t].target for t in owned[name]])
        if name == leader:
            mine["companions"] = companions
        elif leader is not None:
            mine["peer"] = {leader_target: peer}
        answer = backends.found()[name].lower(mine, dump, dialects)
        if name == leader:
            peer = answer.get("peer")
        answers.append(answer)
    return _linker(targets).merge(answers)


def _require_tools(machines: dict) -> None:
    """Raise ``ToolchainAbsent`` for the first target whose machine says its tools are absent: a build needs them."""
    for target, machine in machines.items():
        backends.serving(target).require_tools(machine)


def _texts(unit: dict, targets) -> dict:
    """``{target: the text record the backends wrote for it}`` of one answered unit; a target with no text is refused by name, and
    so is a define the library states for a target this build does not have: it would be dropped, never built."""
    if stray := [t for t in unit.get("defines", {}) if t not in targets]:
        raise HawkError(f"the lowering states defines for {stray[0]!r}, which is not a target of this build {tuple(targets)}")
    by_request = {TARGETS[t].target: t for t in targets}
    found = {by_request[text["target"]]: text for text in unit["texts"] if text["target"] in by_request}
    if absent := [t for t in targets if t not in found]:
        raise HawkError(f"the lowering wrote no {absent[0]} text for {unit['meta']['name']!r}")
    return found


def _build_one(target: str, texts: dict, unit: dict, *, machines, options, defines, opt_level: str, block, kind, root: Path) -> dict:
    """The build of one unit for one target, as its backend answers: the files, the format, the figures."""
    request = {"v": 1, "name": unit["meta"]["name"], "target": TARGETS[target].target, "text": texts[target]["text"], "meta": unit["meta"],
               "machine": machines[target], "options": _options_mod.of_target(options, target),
               # the defines the user gave, then the ones the library states its text for this target needs
               "defines": [*defines, *unit.get("defines", {}).get(target, [])],
               "opt_level": opt_level, "block": block}
    answer = backends.serving(target).build(kind.apply(request), root)
    if not answer["hit"]:  # the backend states whether the store answered; only a build that ran a tool is announced
        logging.getLogger("hawk").info(
            "building %s (%s) in %s — delete the directory to rebuild", request["name"], target, root)
    return answer


def _built(answer: dict) -> tuple:
    """``(result, artifact name, source name, format)`` of one build answer: what a draft's entry holds."""
    return SimpleNamespace(key=answer["key"], hit=answer["hit"], seconds=answer["seconds"]), answer["artifact"], answer["source"], answer["format"]


def _draft(kernel, unit, family, answers, *, mode, targets, machines, derivative, block, records=None, derived=None) -> _Draft:
    """Assemble the unit CONTENT of one answered unit from what each target's backend built for it.

    Everything here is a pure function of the answers; nothing is written, which lets the publish step lay the files down at once.
    ``unit`` is the unit's record in the lowering answer, ``family`` the records of every unit the answer holds for ``kernel``,
    ``answers`` ``{target: its build answer}``. The sidecar is the unit's record and the kernel's own declarations, with the
    figures each backend gave and the machine it stated, written as given. ``derived`` is the list a recordable kernel's sidecar holds
    (:func:`_owners`).
    """
    name = unit["meta"]["name"]
    entries, files = {}, []
    for target in targets:
        # A host-entry target's artifact is the build's linked library: its object is a link input, so only its source is published.
        published = [answers[target]["source"]] if TARGETS[target].host_entry else list(answers[target]["files"])
        files += [UnitFile(file, _digest_file(Path(answers[target]["files"][file])), source_path=Path(answers[target]["files"][file]))
                  for file in published]
        built = _built(answers[target])
        # the runtime opens a host unit as ``<unit>.so``: the file name is the bundle's, the object the library built is link input
        entries[target] = (built[0], f"{name}.so", *built[2:]) if TARGETS[target].host_entry else built
    meta = _sidecar(kernel, unit, family, mode=mode, targets=targets, machines=machines, derivative=derivative, block=block,
                    records=records, built=answers)
    if derived:
        meta = {**meta, "derived": derived}
    blob = text_blob(json.dumps(meta, indent=2) + "\n")
    files.append(UnitFile(f"{name}.json", digest_bytes(blob), blob=blob))
    return _Draft(name, kernel.name, unit["meta"], meta, f"{name}.json", entries, tuple(files))


def _sidecar(kernel, unit, family, *, mode, targets, machines, derivative, block, records, built=None) -> dict:
    """The sidecar of one answered unit: what the lowering states and the machines stated, and, when ``built`` (``{target: its
    build answer}``) is given, what the builds measured (the unit's launch figures and each tool's figures). :func:`describe` and
    :func:`build` both come through here, so the one document has one writer."""
    lead = _lead(built if built is not None else dict.fromkeys(targets))
    stated = {backends.serving(t).name: machines[t]["stated"] for t in targets}
    host = next((t for t in targets if TARGETS[t].host_entry), None)
    measured = tool = None
    if built is not None:
        measured = built[lead].get("launch")
        tool = {backends.serving(t).name: built[t]["figures"] for t in targets}
        if host is not None:    # the build states the width under the defines it compiled with; the lowering states the default
            records = {**records, "index_bytes": built[host]["index_bytes"]}
    return sidecar_of_unit(kernel, unit, lead_device=TARGETS[lead].device, fmt=built[lead]["format"] if built else TARGETS[lead].format,
                           scalar_type=mode, exec_targets=[TARGETS[t].entry for t in targets if not TARGETS[t].makes_source], family=family, derivative=derivative,
                           block=block, measured=measured, tool=tool, stated=stated, records=records)


@dataclass(frozen=True)
class _Library:
    """The shared library of one build call: its file name, the host target whose code it holds (``None`` for a build of devices
    alone) and the files it publishes (the library, then one link to it for each unit not named like it)."""

    name: str
    target: str | None
    files: tuple


def _link_set(drafts, answers, built, *, targets, stem: str, exports, root: Path) -> _Library:
    """Link the units of ``drafts`` into one library with the backend :func:`_linker` names: each unit's part for every target,
    the host's first, with the text of the set. A build of no host target links the same way: its library holds the units'
    records and device images and no host code. The set lists every unit of every answer in the answers' order: a unit with no
    text (the source unit of a split kernel, which names its stages) has a record in the library and no part. Each unit also gets
    a link ``<unit>.so`` to the library, which the runtime opens by the unit's name."""
    host = next((t for t in targets if TARGETS[t].host_entry), None)
    # the host part first, then the unit's part for every other target, as given: the linking library tells an object from an
    # image it embeds in the unit
    order = sorted(targets, key=lambda t: t != host)
    linker = _linker(targets)
    written = iter(built)
    parts, metas = [], []
    for unit in (u for answer in answers for u in answer["units"]):
        metas.append(unit["meta"])
        if unit["texts"]:
            row = next(written)
            parts.extend(row[target] for target in order)
    name = f"{stem}.so"
    # The store keys a link by what it links, never by the name asked: another build's name may be the one its file carries, so the
    # published file is named here, from the name this call asked for.
    path = Path(linker.link(parts, linker.set_text(metas, exports, [len(answer["units"]) for answer in answers]), name, root)["library"])
    digest = _digest_file(path)
    links = tuple(UnitFile(f"{d.name}.so", digest, link_to=name) for d in drafts if f"{d.name}.so" != name)
    return _Library(name, host, (UnitFile(name, digest, source_path=path), *links))


def _refuse_repeated_units(drafts_names) -> None:
    """Refuse two units of one name in one build call (a unit's entry, files and sidecar are named for it): ``drafts_names`` are
    ``(kernel, unit)`` pairs in order."""
    seen = {}
    for kernel, unit in drafts_names:
        if unit in seen:
            raise HawkError(f"the kernels {seen[unit]!r} and {kernel!r} both write a unit named {unit!r}: the units of one build "
                            "have unique names")
        seen[unit] = kernel


def _artifact_of(draft: _Draft, directory: Path, library: _Library) -> Artifact:
    """The public :class:`Artifact` view of a drafted kernel published at ``directory``. A host entry names the build's shared
    library (``library``), and the unit's link to it is listed in ``links``."""
    entries = {
        target: Entry(target, directory / (library.name if target == library.target else art_name),
                      directory / src_name, result.key, result.hit, result.seconds)
        for target, (result, art_name, src_name, _fmt) in draft.entries.items()
    }
    link = f"{draft.name}.so"
    links = () if link == library.name else (directory / link,)
    return Artifact(draft.name, directory, directory / draft.sidecar_name, draft.sidecar, entries, links, directory / library.name)


def _holds_unit(directory: Path, digest: str, files) -> bool:
    """Whether ``directory`` already holds the unit of ``digest``: its stamp states that digest and every file of the unit is there
    with the digest the unit gives it. By content, never by modification time: a file altered in place is not the unit."""
    try:
        if json.loads((directory / STAMP_NAME).read_text()).get("unit") != digest:
            return False
        return all(_digest_file(directory / f.name) == f.digest for f in files)
    except (OSError, ValueError):
        return False


def _publish(files, directory: Path) -> None:
    """Lay ``files`` down in ``directory``, each whole to a private sibling and then renamed into place: a concurrent reader (or a
    second builder of the same unit) sees the old file or the new one, never a partial write. A directory that already holds the
    unit is left alone."""
    digest = _unit_digest(files)
    if _holds_unit(directory, digest, files):
        return
    directory.mkdir(parents=True, exist_ok=True)
    for f in files:
        f.write(directory)
    blob = text_blob(json.dumps({"unit": digest, "aether_abi": _contracts.AETHER_ABI_VERSION,
                                 "files": {f.name: f.digest for f in sorted(files, key=lambda f: f.name)}}, indent=2) + "\n")
    UnitFile(STAMP_NAME, digest_bytes(blob), blob=blob).write(directory)


def _only_lanes(kind) -> bool:
    """Whether ``kind`` declares a lane set and nothing else: the kind of a derivative of a kernel over one."""
    return kind.lanes is not None and kind == replace(DEFAULT_KIND, lanes=kind.lanes)


def resolve_kind(name: str, kernel_kind, explicit_kind):
    """The ``build(kernel, kind=None)`` rule: ``None`` takes ``kernel.kind``;
    an explicit ``kind`` differing from a non-default ``kernel.kind``
    refuses. A bare-``@kernel`` :data:`DEFAULT_KIND` accepts any explicit
    ``kind``, and a kind that declares a lane set alone any ``kind`` running
    lanes of that form."""
    kernel_kind = kernel_kind if kernel_kind is not None else DEFAULT_KIND
    if explicit_kind is None:
        return kernel_kind
    if _only_lanes(kernel_kind):
        check_lane_set(name, kernel_kind.lanes, explicit_kind)
    elif kernel_kind is not DEFAULT_KIND and explicit_kind != kernel_kind:
        raise HawkError(
            f"{name!r}: build() was given kind={explicit_kind!r} but the "
            f"kernel was traced under kind={kernel_kind!r} (via "
            f"@{kernel_kind.slug} or Kind(...)(fn)); an explicit kind "
            "differing from the kernel's own is refused — no silent override"
        )
    return explicit_kind


def _resolve_bundle_kind(names: list, kernels: list, explicit_kind):
    """The same rule as :func:`resolve_kind`, for a whole bundle: every
    member's own (non-default) kind must agree with the resolved one, and
    with no explicit ``kind`` the members may not disagree among
    themselves either — a bundle renders under one kind. A kind that
    declares a lane set alone agrees with another member's kind that
    declares the same set, or that an active-set kind reads as a map."""
    tagged = [(n, getattr(k, "kind", None) or DEFAULT_KIND)
             for n, k in zip(names, kernels)]
    tagged = [(n, k) for n, k in tagged if k is not DEFAULT_KIND]
    if explicit_kind is not None:
        for n, k in tagged:
            if _only_lanes(k):
                check_lane_set(n, k.lanes, explicit_kind)
        conflicting = [(n, k) for n, k in tagged if k != explicit_kind and not _only_lanes(k)]
        if conflicting:
            n, k = conflicting[0]
            raise HawkError(
                f"build_bundle(): kind={explicit_kind!r} was given but {n!r} "
                f"was traced under kind={k!r}; an explicit kind differing "
                "from a member kernel's own is refused — no silent override"
            )
        return explicit_kind
    whole = [k for _n, k in tagged if not _only_lanes(k)]
    distinct: list = []
    for _n, k in tagged:
        if _only_lanes(k) and any(listed_lanes(w) == k.lanes for w in whole):
            continue
        if not any(k == d for d in distinct):
            distinct.append(k)
    if len(distinct) > 1:
        raise HawkError(
            "build_bundle(): member kernels declare different kinds "
            f"{[d.slug for d in distinct]}; a bundle renders under ONE kind "
            "— pass kind= explicitly to pick one"
        )
    return distinct[0] if distinct else DEFAULT_KIND


def _member_kind(kernel, kind, explicit: bool):
    """The kind one bundle member renders under: the bundle's, except that a
    member traced without a kind of its own skips the active-set index map
    from another member's guard unless ``kind=`` was given explicitly, and a
    member that is a derivative of a kernel over the map lists its lanes."""
    own = getattr(kernel, "kind", None) or DEFAULT_KIND
    guard = getattr(kind, "guard", None)
    if explicit or not _reads_map(kind):
        return kind
    if _only_lanes(own):
        # a derivative of a kernel over the map runs the map's lanes as a listed set: there is no mask to follow
        return replace(kind, lanes=own.lanes, guard=replace(guard, active_set=False))
    if own is not DEFAULT_KIND:
        return kind
    return replace(kind, lanes=None, guard=replace(guard, active_set=False))


def _manifest_of(families, library: "_Library | None" = None) -> dict:
    """The ``manifest.json`` document over the units of each kernel
    (``families``: one list of drafts per kernel, in order), on their native
    targets: one execution axis (every kernel must agree), one plugin entry
    per unit naming its device object when it has one, else its host object (the
    link to the build's library, which an entry also names as its ``library``)."""
    drafts = [d for family in families for d in family]
    # the stages of one split kernel run in sequence under the first stage's axis
    first = {st["kernel"]: d.sidecar for d in drafts for st in d.sidecar.get("stages", ())[1:]}
    chain = _manifest.EXEC_ACCESS_CLASSES[:3]

    def axis(family):
        """One kernel's axis. Its own units may differ in access (a guarded branch unit commits across samples, the unit that
        sweeps its stale samples does not): the kernel states the strictest, which a placement check only ever refuses more for."""
        sides = [first.get(d.name, d.sidecar) for d in family]
        mine = {(tuple(side["exec_targets"]), side["exec_access"], side.get("exec_op")) for side in sides}
        if len(mine) > 1 and len({(t, o) for t, _, o in mine}) == 1 and all(a in chain for _, a, _ in mine):
            targets, _, op = next(iter(mine))
            mine = {(targets, max((a for _, a, _ in mine), key=chain.index), op)}
        return mine

    # Two KERNELS that disagree are refused: a bundle is launched as one.
    axes = set().union(*(axis(family) for family in families))
    if len(axes) != 1:
        raise HawkError(
            "a bundle declares ONE execution axis at the manifest level, but "
            f"its members disagree: {sorted(axes)}. Split them into two bundles"
        )
    axis_targets, access, op = next(iter(axes))
    entries = [
        _manifest.plugin_entry(
            d.name, order,
            d.entries[_lead(d.entries)][1],
            d.sidecar_name,
            # The real format (the AERIE states it for the compiled
            # bytes), not a static "ptx" guess.
            d.entries[_lead(d.entries)][3],
            None if library is None else library.name)
        for order, d in enumerate(drafts)
    ]
    return _manifest.manifest_doc(entries, exec_targets=axis_targets,
                                  exec_access=access, exec_op=op)


def _resolved_settings(settings, targets, *, emit_form=None, linalg_form=None, wide_form=None, launch_bounds=None):
    """The :class:`~hawk.build_settings.Settings` of a build: ``settings`` over the defaults, an explicit keyword over both, a
    keyword that disagrees with ``settings`` refused by name. Values the targets cannot take are the library's refusal."""
    given = _settings_of(settings, default_settings())
    for key, value in (("emit_form", emit_form), ("linalg_form", linalg_form), ("wide_form", wide_form), ("launch_bounds", launch_bounds)):
        held = None if settings is None else getattr(settings, key)
        if value is not None and held is not None and _comparable(value) != _comparable(held):
            raise HawkError(f"{key}={value!r} disagrees with settings.{key}={held!r}: build settings have one door, "
                            "settings=; pass the setting once")
    emit_form = given.form if emit_form is None else emit_form
    linalg_form = given.linalg_form if linalg_form is None else linalg_form
    wide_form = given.wide_form if wide_form is None else wide_form
    launch_bounds = given.launch_bounds if launch_bounds is None else launch_bounds
    for key, value in (("emit_form", emit_form), ("linalg_form", linalg_form), ("wide_form", wide_form)):
        refuse_choice(key, value)
    if wide_form == "team" and not _device_only(targets):
        raise HawkError("wide_form='team' (a warp per lane) is built for device targets only; use 'auto' with a host target")
    if launch_bounds is not None and not _has_device(targets):
        raise ValueError(f"launch_bounds={launch_bounds!r}: launch bounds are a device setting, refused on a build with no device target")
    bounds = None if launch_bounds is None else tuple(int(n) for n in launch_bounds)
    return _check_settings(replace(given, form=emit_form, linalg_form=linalg_form, wide_form=wide_form, launch_bounds=bounds))


def _user_options(options, literal_table, embedded_profile, device_arch, host_profile) -> dict:
    """The user's ``options`` with the old keywords folded in, checked (:mod:`hawk.options`)."""
    if embedded_profile is not None:
        raise HawkError("embedded_profile= is not a keyword: state the profile as hawk.embedded.export(kernel, directory, "
                        "profile=EmbeddedProfile(...)) or options={'embedded-c.profile': EmbeddedProfile(...)}")
    merged = _options_mod.merge(options, literal_table=literal_table, device_arch=device_arch, host_profile=host_profile)
    _options_mod.check(merged)
    return merged


def _emitted_units(kernel, name, mode, kind, targets, does, instead, settings, options, opt_level, sizes, root: Path,
                   exports_block: bool) -> tuple:
    """``(answer, units, kind, machines)`` of ONE kernel: the lowering of it, with every unit that carries a text, in run order.
    A segmented dispatch is refused: ``does`` says what the caller publishes and ``instead`` what to call."""
    _refuse_targets(name, targets)
    if any(d.strategy == "segmented" for d in _ir.dispatch_groups(kernel.walk)):
        raise HawkError(f"{name!r} carries a segmented dispatch: {does} ONE artifact, and a segmented kernel needs K "
                        f"— call {instead}([kernel], ...) instead")
    kind = resolve_kind(name, getattr(kernel, "kind", None), kind)
    machines = _machines(targets, options, opt_level, root)
    plan = _plans([kernel], [name], [kind], mode=mode, targets=targets, settings=settings, machines=machines,
                  sizes=sizes, exports_block=exports_block)[0]
    answer = _lower(plan, targets)
    return answer, [u for u in answer["units"] if u["texts"]], kind, machines


def _emitted(kernel, name, mode, kind, targets, does, instead, settings, options, opt_level, sizes, root: Path, exports_block: bool) -> tuple:
    """``(answer, unit, kind, machines)`` of ONE kernel that is published as ONE artifact: the lowering half of :func:`build` and
    :func:`emit_source`. A kernel that needs several launches (a segmented dispatch, a value reduced over samples) is refused:
    ``does`` says what the caller publishes and ``instead`` what to call."""
    answer, written, kind, machines = _emitted_units(kernel, name, mode, kind, targets, does, instead, settings, options, opt_level,
                                                     sizes, root, exports_block)
    if len(written) != 1:
        # what the answer is decides the cause: a split with a team stage is a team kernel, any other split a reduction over samples
        teams = any(stage["team"] is not None for unit in answer["units"] for stage in unit["meta"]["stages"])
        cause = ("is worked by a team per lane, so it runs as several stages, one launch each" if teams
                 else "reads a value reduced over samples, so it runs as several launches")
        raise HawkError(f"{name!r} {cause}: {does} ONE artifact — call {instead}([kernel], ...) instead")
    return answer, written[0], kind, machines


def _lowered(kernels, names, kind, *, mode, targets, cfg, options, opt_level, root: Path, sizes, tools_needed: bool,
             recordings=None) -> tuple:
    """``(kinds, machines, answers)`` of a set of kernels: each target's machine and each kernel's lowering answer, with every refusal
    the lowering makes. ``tools_needed`` refuses a machine that lacks its tools before anything is lowered; a caller that compiles
    nothing does not ask."""
    explicit = kind is not None
    kind = _resolve_bundle_kind(names, kernels, kind)
    kinds = [_member_kind(k, kind, explicit) for k in kernels]
    machines = _machines(targets, options, opt_level, root)
    plans = _plans(kernels, names, kinds, mode=mode, targets=targets, settings=cfg, machines=machines, sizes=sizes,
                   recordings=recordings)
    if tools_needed:
        _require_tools(machines)
    answers = [_lower(plan, targets) for plan in plans]
    _refuse_repeated_units([(k.name, unit["meta"]["name"]) for k, answer in zip(kernels, answers) for unit in answer["units"] if unit["texts"]])
    if cfg.launch_bounds is not None:
        for answer in answers:
            teams = [st["unit"]["name"] for unit in answer["units"] for st in unit["meta"]["stages"] if st["team"] is not None]
            if teams:
                raise HawkError(f"launch_bounds={cfg.launch_bounds!r}: {teams[0]!r} is built as a warp per lane (a team), whose block the "
                                "emit fixes; drop launch_bounds, or build it with wide_form='thread'")
    return kinds, machines, answers


def _build_units(families, *, targets, machines, options, defines, opt_level, block, kinds, root) -> list:
    """The build answers of every unit of every family, ``[[{target: answer}]]``: every call runs on its own thread and the backends
    bound how many compiles run at once; a failure is the first one in order, raised after every started call has finished."""
    calls = [[[(target, unit, _texts(unit, targets), kind) for target in targets] for unit in answer["units"] if unit["texts"]]
             for answer, kind in zip(families, kinds)]
    flat = [call for family in calls for unit in family for call in unit]
    if not flat:
        return [[] for _ in calls]
    with ThreadPoolExecutor(max_workers=len(flat), thread_name_prefix="hawk-build") as pool:
        futures = [pool.submit(_build_one, target, texts, unit, machines=machines, options=options, defines=defines,
                               opt_level=opt_level, block=block, kind=kind, root=root) for target, unit, texts, kind in flat]
        for future in futures:
            future.exception()
    done = iter(f.result() for f in futures)
    return [[{call[0]: next(done) for call in unit} for unit in family] for family in calls]


def _recordings(kernels, window, reverse: bool = False, refine: bool = False) -> list:
    """The derived units of each kernel for a build asked to record with ``window`` steps, or with the vjp of the kernel for a
    graph's reverse (none when it is not asked)."""
    if reverse:
        if window is not None:
            raise HawkError("a kernel is built for a recorded run (record=) or for a graph's reverse (reverse=), not both")
        from ..diff.recording import graph_reverse_unit

        return [tuple(unit for unit in (graph_reverse_unit(k),) if unit is not None) for k in kernels]
    if window is None:
        return [()] * len(kernels)
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise HawkError(f"record= is a window of steps, a positive whole number, got {window!r}")
    from ..diff.recording import recording

    return [recording(k, window, refine) for k in kernels]


#: The roles of a derived unit that is a vjp of its primal, which its sidecar tags as that primal's derivative.
_VJP_ROLES = ("step_vjp", "fused_vjp", "refine_vjp", "state_guard_vjp")


def _owners(kernel, derivative, answer, recorded) -> list:
    """``(kernel, derivative block, derived list)`` of each written unit of an answer, in order: the units of ``kernel`` itself and
    then those of each derived kernel, whose own kernel declares them. The units of a derived kernel run from the unit that carries
    its derived record to the next such unit, and the first of them is the one the runtime loads for it: the primal's derived list
    names that unit and its digest. A vjp is tagged the derivative of ``kernel``."""
    owner_of, owner = [], None
    for unit in answer["units"]:
        if unit["meta"].get("derived"):
            owner = 0 if owner is None else owner + 1
        owner_of.append(owner)
    written = [(owner, unit["meta"]) for owner, unit in zip(owner_of, answer["units"]) if unit["texts"]]
    first = {}
    for owner, meta in written:
        first.setdefault(owner, meta)
    listed = [{"role": unit.role, "kernel": first[at]["name"], "digest": first[at]["digest"],
               **({} if unit.window is None else {"window": unit.window}),
               **({} if unit.events == "step" else {"events": unit.events})} for at, unit in enumerate(recorded)]
    out = []
    for owner, meta in written:
        if owner is None:
            out.append((kernel, derivative, listed or None if meta is first[None] else None))
        elif recorded[owner].role in _VJP_ROLES:
            unit = recorded[owner]
            block = _per_kernel_derivative([kernel, unit.kernel], [kernel.name, unit.kernel.name], {unit.kernel.name: kernel.name})[1]
            out.append((unit.kernel, block, None))
        else:
            out.append((recorded[owner].kernel, None, None))
    return out


# -- The public entry points. ----------------------------------------------- #
def build(kernel, directory, *, mode: str = "float64", targets=DEFAULT_TARGETS,
          kind=None, layout_sizes_override=None, defines=(), cache_dir=None,
          device_arch: str = "", name: str | None = None,
          derivative: dict | None = None, host_profile: str = "",
          opt_level: str = "", literal_table: bool = False,
          embedded_profile=None, options: Mapping | None = None,
          settings: BuildSettings | None = None) -> Artifact:
    """Emit, build and publish ONE kernel into ``directory``.

    ``kernel`` is anything carrying ``.name``/``.sinks``/``.walk`` (a :class:`hawk.trace.Kernel`). ``layout_sizes_override=`` is a
    test-only door threaded to the export block.

    This is the PRIMITIVE, not the deployment unit: no ``manifest.json``; :func:`build_bundle` publishes a unit (one manifest per
    bundle). ``opt_level`` is the optimisation level asked of every backend, as it spells it (empty: its own default).

    Refuses a ``segmented`` dispatch, which needs K artifacts: call :func:`build_bundle` with ``[kernel]`` instead."""
    name = name or kernel.name
    targets, sourced = _split_source(_target_ids(targets))
    options = _user_options(options, literal_table, embedded_profile, device_arch, host_profile)
    cfg = _resolved_settings(settings, targets)
    root = Path(cache_dir) if cache_dir else default_cache_dir()
    written = {t: _source_unit(kernel, name, mode=mode, kind=kind, target=t, options=options, opt_level=opt_level, cfg=cfg, root=root)
               for t in sourced}
    source_files = tuple(f for files, _ in written.values() for f in files)
    if sourced and not targets:
        _publish(source_files, Path(directory))
        return _source_artifact(name, Path(directory), {t: builds for t, (_, builds) in written.items()})
    answer, unit, kind, machines = _emitted(kernel, name, mode, kind, targets, "build() publishes", "build_bundle", cfg, options,
                                            opt_level, layout_sizes_override, root, exports_block=False)
    _require_tools(machines)
    built = _build_units([answer], targets=targets, machines=machines, options=options, defines=defines, opt_level=opt_level,
                         block=None if cfg.launch_bounds is None else cfg.launch_bounds[0], kinds=[kind], root=root)[0][0]
    draft = _draft(kernel, unit, answer["units"], built, mode=mode, targets=targets, machines=machines, derivative=derivative,
                   block=None if cfg.launch_bounds is None else cfg.launch_bounds[0], records=answer)
    # one kernel is a set of one: its library is named for its unit
    library = _link_set([draft], [answer], [built], targets=targets, stem=name, exports=layout_sizes_override, root=root)
    _publish((*draft.files, *library.files, *source_files), Path(directory))
    artifact = _artifact_of(draft, Path(directory), library)
    entries, _, later = _source_launches(Path(directory), {t: builds for t, (_, builds) in written.items()}) if written else ({}, None, ())
    return replace(artifact, entries={**artifact.entries, **entries}, later=later)


@dataclass(frozen=True)
class EmitUnit:
    """What :func:`emit_source` returns: ``sources`` (target name to the text record its backend wrote, with ``.text``, of each as
    :func:`build` would write it), the ``sidecar`` dict without the figures only a build gives, and ``unit``, the kernel as it
    was emitted."""

    sources: dict
    sidecar: dict
    unit: object


def describe(kernels, *, targets=None, mode: str = "float64", options: Mapping | None = None, opt_level: str = "") -> dict:
    """``{kernel name: the sidecar a build of it would write}``, answered before any build and with no compiler run.

    The document has the sidecar's own shape, less the members that exist only after a compile (the unit files, each tool's
    figures and the unit's measured launch figures), so one reader serves a kernel before and after its build. It asks each target's
    backend for its machine and the lowering and nothing more, so it answers on a machine whose tools are absent. ``targets`` left
    unset is every target a backend serves, as :func:`build` chooses; the refusals are :func:`build`'s up to the compile. A kernel
    that splits into several units answers with its first unit, which lists the stages (``stages``) of the others: each stage
    carries ``sidecar``, the document of its own unit, the one :func:`build` writes beside that unit.
    """
    kernels = list(kernels)
    targets = _target_ids(DEFAULT_TARGETS if targets is None else targets)
    names = [k.name for k in kernels]
    _refuse_targets(names[0] if names else "", targets)
    _refuse_segmented_position(kernels, names)
    if not kernels:
        raise HawkError("no kernel to describe: name at least one")
    options = _user_options(options, False, None, "", "")
    cfg = _resolved_settings(None, targets)
    derivative = _per_kernel_derivative(kernels, names, None)
    _kinds, machines, answers = _lowered(kernels, names, None, mode=mode, targets=targets, cfg=cfg, options=options, opt_level=opt_level,
                                         root=default_cache_dir(), sizes=None, tools_needed=False)
    return {k.name: _with_stage_documents(k, answer, mode=mode, targets=targets, machines=machines, derivative=d)
            for k, answer, d in zip(kernels, answers, derivative)}


def _with_stage_documents(kernel, answer, *, mode, targets, machines, derivative) -> dict:
    """The sidecar of the first unit of ``kernel`` with, in each of its ``stages``, the document of that stage's own unit
    (``sidecar``): the one :func:`build` writes beside the unit, made by the same :func:`_sidecar`. The first stage's own
    document is the first unit's, so it states the stages without a ``sidecar`` in them: the nesting ends there."""
    documents = {u["meta"]["name"]: _sidecar(kernel, u, answer["units"], mode=mode, targets=targets, machines=machines,
                                             derivative=derivative, block=None, records=answer)
                 for u in answer["units"] if u["texts"]}
    first = next(u for u in answer["units"] if u["texts"])["meta"]["name"]
    document = documents[first]
    if "stages" not in document:
        return document
    return {**document, "stages": [{**stage, "sidecar": documents[stage["kernel"]]} for stage in document["stages"]]}


def emit_source(kernel, *, name: str | None = None, mode: str = "float64", targets=DEFAULT_TARGETS, kind=None,
                device_arch: str = "", literal_table: bool = False, options: Mapping | None = None,
                settings: BuildSettings | None = None) -> EmitUnit:
    """Emit ONE kernel's source text and sidecar for ``targets`` without building or writing anything.

    The sidecar is what :func:`build` publishes less the figures a build gives. The host text is the one a build publishes with the
    exports block in it (a build states that block once, in the text of its set), so it is a whole translation unit a consumer can
    build alone. Honours ``settings`` (:class:`hawk.build_settings.BuildSettings`). Refuses what :func:`build` refuses; a machine that
    with no tools raises ``ToolchainAbsent`` only for a build."""
    name = name or kernel.name
    targets = _target_ids(targets)
    options = _user_options(options, literal_table, None, device_arch, "")
    cfg = _resolved_settings(settings, targets)
    answer, unit, kind, machines = _emitted(kernel, name, mode, kind, targets, "emit_source returns", "build_bundle", cfg, options, "",
                                            None, default_cache_dir(), exports_block=True)
    bounds = cfg.launch_bounds
    sidecar = _sidecar(kernel, unit, answer["units"], mode=mode, targets=targets, machines=machines, derivative=None,
                       block=None if bounds is None else bounds[0], records=answer)
    return EmitUnit({t: SimpleNamespace(**text) for t, text in _texts(unit, targets).items()}, sidecar, kernel)


def build_bundle(kernels, directory, *, mode: str = "float64",
                 targets=DEFAULT_TARGETS, kind=None, layout_sizes_override=None,
                 defines=(), cache_dir=None, device_arch: str = "",
                 name: str | None = None,
                 derivative: Mapping[str, str] | None = None,
                 host_profile: str = "", opt_level: str = "",
                 literal_table: bool = False, embedded_profile=None, options: Mapping | None = None,
                 emit_form: str | None = None, linalg_form: str | None = None, wide_form: str | None = None,
                 launch_bounds: tuple[int, int] | None = None,
                 settings: BuildSettings | None = None, record: int | None = None, reverse: bool = False,
                 refine: bool = False) -> Bundle:
    """Build every kernel into ``directory`` and write ONE ``manifest.json`` over them.

    ``record`` is a window of steps (a positive whole number): every kernel is then built recordable, in the same library as the
    taping twin that keeps that many steps and the vjp of its step (and of its ``K`` steps), and its sidecar's ``derived`` lists
    them, each with its ``role``, ``kernel`` name and ``digest`` (a twin also states its ``window``). See
    :func:`hawk.diff.recording.recording`. ``refine=True`` (with ``record``) adds the units of a refined run, each listed with
    ``events: "refine"`` (:func:`hawk.diff.recording.refine_recording`). ``reverse=True`` builds every kernel with its vjp in the same library instead, the unit
    :func:`hawk.reverse` takes for a launch of the kernel in a graph (:func:`hawk.diff.recording.graph_reverse_unit`).

    An ``emit_form``/``linalg_form``/``wide_form``/``launch_bounds`` left unset is the value of ``settings`` (a
    :class:`hawk.build_settings.BuildSettings`; the default: ``"auto"``, no bound); an explicit argument wins. ``emit_form`` is how a
    product, dot, sum or norm is spelled: ``"auto"`` unrolls a site of at most 16 elements and writes a longer one as a loop,
    ``"static"`` unrolls every site, ``"rolled"`` writes every site as a loop, the fast-compile mode. ``linalg_form`` is how
    per-lane linear algebra is worked: ``"auto"`` keeps one thread per matrix up to ``n = 32`` and uses a team of threads per
    matrix above it, ``"team"`` uses a team at every size, ``"thread"`` refuses a matrix above 32 by name. ``wide_form`` is where a
    per-lane value wider than a thread's registers lives: ``"auto"`` builds a kernel as a warp per lane when every target is a
    device and the kernel has a rule in that form, else places the value; ``"thread"`` keeps every value in the lane's registers and
    local memory; ``"team"`` asks for the warp form (device targets only). ``launch_bounds=(threads, blocks_per_sm)`` bounds every
    device kernel and records ``launch.block = threads`` in the sidecar. Every member must agree on the execution axis (a
    manifest-level declaration): a set that does not agree is two bundles.

    This is the DEPLOYMENT UNIT. The backends store what they build under ``cache_dir`` (default :func:`default_cache_dir`), so a
    repeat build of an unchanged definition runs no compiler.

    ``derivative`` names each derivative kernel's primal, per kernel: ``{kernel_name: primal_name}``, or leave it (``None``) to use a
    :func:`hawk.diff.vjp`/:func:`~hawk.diff.jvp` kernel's own recorded primal. A primal outside this bundle is named by
    ``{kernel_name: (primal_name, primal_unit_digest)}`` via its :attr:`Bundle.digest`.

    ``host_profile``, ``device_arch`` and ``literal_table`` are the old spellings of the target options ``host.profile``,
    ``cuda.arch`` and ``cuda.literal_table`` (:mod:`hawk.options`); ``opt_level`` is the optimisation level asked of every backend.
    Only the targets a backend serves are built: any other target is refused by name, and the old word ``"c"`` of the embedded C target names the word to write."""
    options = _user_options(options, literal_table, embedded_profile, device_arch, host_profile)
    kernels = list(kernels)
    directory = Path(directory)
    targets, sourced = _split_source(_target_ids(targets))
    names = [name or k.name for k in kernels]
    _refuse_targets(names[0] if names else "", targets or sourced)
    _refuse_segmented_position(kernels, names)
    if not kernels:
        raise HawkError("no kernel to build: a bundle holds at least one")
    cfg = _resolved_settings(settings, targets, emit_form=emit_form, linalg_form=linalg_form, wide_form=wide_form,
                             launch_bounds=launch_bounds)
    block = None if cfg.launch_bounds is None else cfg.launch_bounds[0]
    per_kernel_derivative = _per_kernel_derivative(kernels, names, derivative)
    recordings = _recordings(kernels, record, reverse, refine)
    root = Path(cache_dir) if cache_dir else default_cache_dir()
    written = [{t: _source_unit(k, n, mode=mode, kind=kind, target=t, options=options, opt_level=opt_level, cfg=cfg, root=root)
                for t in sourced} for k, n in zip(kernels, names)]
    source_files = tuple(f for each in written for files, _ in each.values() for f in files)
    if sourced and not targets:
        _publish(source_files, directory)
        return Bundle(directory, None, None,
                      tuple(_source_artifact(n, directory, {t: builds for t, (_, builds) in each.items()}) for n, each in zip(names, written)),
                      digest=_unit_digest(source_files))
    kinds, machines, answers = _lowered(kernels, names, kind, mode=mode, targets=targets, cfg=cfg, options=options, opt_level=opt_level,
                                        root=root, sizes=layout_sizes_override, tools_needed=True, recordings=recordings)
    built = _build_units(answers, targets=targets, machines=machines, options=options, defines=defines, opt_level=opt_level,
                         block=block, kinds=kinds, root=root)
    families = [[_draft(own, unit, answer["units"], got, mode=mode, targets=targets, machines=machines, derivative=own_derivative,
                        block=block, records=answer, derived=listed)
                 for (own, own_derivative, listed), unit, got in zip(_owners(k, d, answer, recorded),
                                                                     (u for u in answer["units"] if u["texts"]), family)]
                for k, answer, family, d, recorded in zip(kernels, answers, built, per_kernel_derivative, recordings)]
    drafts = [d for family in families for d in family]
    library = _link_set(drafts, answers, [got for family in built for got in family], targets=targets, stem=name or "units",
                        exports=layout_sizes_override, root=root)
    files = tuple(f for d in drafts for f in d.files) + library.files + source_files
    doc = _manifest_of(families, library)
    manifest_blob = text_blob(json.dumps(doc, indent=2) + "\n")
    files += (UnitFile("manifest.json", digest_bytes(manifest_blob), blob=manifest_blob),)
    _publish(files, directory)
    sourced = {n: _source_launches(directory, {t: builds for t, (_, builds) in each.items()}) for n, each in zip(names, written) if each}
    artifacts = []
    for d in drafts:
        artifact = _artifact_of(d, directory, library)
        entries, _, later = sourced.get(d.name, ({}, None, ()))
        artifacts.append(replace(artifact, entries={**artifact.entries, **entries}, later=later))
    return Bundle(directory, directory / "manifest.json", doc, tuple(artifacts), digest=_unit_digest(files))
