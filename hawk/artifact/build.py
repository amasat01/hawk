# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""From a traced kernel to a stored build: the walk of the backends' plan.

hawk does not compile and does not decide what a build is made of. A build asks the binding for the plan of the targets, asks
each step's backend for its machine and its lowering, hands the answers to the linking backend's merge, runs the builds the merged
answer lists, links them and publishes what came back. Each entry here walks the plan and hands texts on. What a build holds
(its units' descriptions, its library, its files) is stated by the folder's ``published.json``; :class:`Artifact` and
:class:`Bundle` are views over it.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import NoReturn

import numpy as np

from .. import _ir
from .. import options as _options_mod
from .. import backends
from .._place import as_target
from ..build_settings import (
    BuildSettings,
    check as _check_settings,
    default_settings,
    refuse_choice,
    settings_of as _settings_of,
)
from ..errors import HawkError, refuse_moved_keywords
from ..retired import RETIRED, refuse_retired
from ..ext import DEFAULT_KIND, _check_index_set, _index_set_of
from ..targets import DEFAULT_TARGETS, TARGETS
from ..trace.kernel import Kernel
from . import request as _request
from .derivative import _member_digests, _per_kernel_derivative

PUBLISHED = "published.json"


@dataclass(frozen=True)
class Artifact:
    """One unit of a stored build: its ``name``; ``directory``, the folder the build was asked into (a work folder, or the cache
    root); ``place``, the build's own folder under it, as the backend answered it; its ``description`` (the dict the lowering
    stated and the build completed); ``library``, the set library under ``place`` that holds it; ``hit``, its build's
    :attr:`Bundle.hit`; ``image``, the file of the unit's device image under ``place`` as the record states it (``None`` for a
    unit whose targets make no image, such as a host unit); and, read from the record, :attr:`seconds` and :attr:`complaint`
    per target. What a build made of the
    unit for each target is ``description["targets"][id]``."""

    name: str
    directory: Path
    place: Path
    description: dict
    library: Path
    hit: bool
    image: Path | None

    @property
    def seconds(self) -> dict:
        """``{target id: seconds}``: how long the compile of this unit for each target took. On a repeat answered from the
        build's place these are the seconds of the build that made the place, not of this call (which compiled nothing)."""
        return {t: row["seconds"] for t, row in self.description["targets"].items()}

    @property
    def complaint(self) -> dict:
        """``{target id: text}``: what the compiler said while compiling this unit for each target (its warnings), empty when
        it said nothing, cut at 4,000 characters. On a repeat these are the words of the build that made the place."""
        return {t: row["complaint"] for t, row in self.description["targets"].items()}

    @property
    def entries(self) -> NoReturn:
        """Refused by name: the facts a build entry held are :attr:`hit`, :attr:`seconds`, :attr:`complaint` and
        ``description["targets"]``."""
        refuse_retired("Artifact.entries")


@dataclass(frozen=True)
class Bundle:
    """A stored build: ``directory``, the folder it was asked into (a work folder, or the cache root); ``place``, the build's
    own folder under it, as the backend answered it; ``key`` (the build's identity, which another unit's derivative names this
    one by), the set ``library`` under ``place`` and the ``artifacts``, one per unit in the answer's order. A work folder holds
    many builds: ``hawk.load(directory, name)`` loads the build that last published ``name``, and ``place`` this one.
    ``hit`` is whether the call that returned it compiled nothing: ``False`` when a compiler ran for any of its units,
    ``True`` when the backends' store answered every unit or the build was already at its place (a read is ``True``).
    :attr:`seconds` and :attr:`complaint` gather its artifacts' own, by unit name."""

    directory: Path
    place: Path
    key: str
    library: Path
    artifacts: tuple
    hit: bool

    @property
    def seconds(self) -> dict:
        """``{unit name: {target id: seconds}}`` of every artifact (:attr:`Artifact.seconds`): for a build for ``host`` and
        ``cuda``, ``{"axpb": {"host": 0.21, "cuda": 1.4}}``. A repeat states the seconds of the build that made the place."""
        return {a.name: a.seconds for a in self.artifacts}

    @property
    def complaint(self) -> dict:
        """``{unit name: {target id: text}}`` of every artifact (:attr:`Artifact.complaint`), empty text where the compiler
        said nothing. A repeat states the words of the build that made the place."""
        return {a.name: a.complaint for a in self.artifacts}

    def files(self) -> list:
        """Every file of the build's place, the record included, each once."""
        record = json.loads((self.place / PUBLISHED).read_text())
        return [
            self.place / PUBLISHED,
            *(self.place / name for name in record["files"]),
        ]


def _bundle_of(directory: Path, record: dict, hit: bool = True) -> Bundle:
    """The :class:`Bundle` of the published ``record`` (with its ``place``) of a build asked into ``directory``; ``hit`` is
    ``False`` only from the publish of a call whose builds ran a compiler. Its artifacts are the units entered on a target: the
    unit a split kernel's stages name, which no target enters, is loaded by name only."""
    place = Path(record["place"])
    library = place / record["library"]
    return Bundle(
        directory,
        place,
        record["key"],
        library,
        tuple(
            Artifact(
                u["name"],
                directory,
                place,
                u["description"],
                library,
                hit,
                place / u["image_file"] if "image_file" in u else None,
            )
            for u in record["units"]
            if u["description"][
                "targets"
            ]  # the entry-less unit a split kernel's stages name is no artifact
        ),
        hit,
    )


def read_published(
    directory, *, key: str | None = None, unit: str | None = None
) -> Bundle:
    """The :class:`Bundle` of a build in the folder ``directory``, read through the binding (which checks every file against its
    digest): the build of ``key``, the build that last published the unit ``unit``, or, naming neither, the one build the folder
    holds (``directory`` may be a build's place). A build that is not there is refused by name."""
    directory = Path(directory)
    ask = (
        {"key": key} if key is not None else {"unit": unit} if unit is not None else {}
    )
    record = json.loads(backends.published(directory, ask))
    if record["place"] is None:
        raise HawkError(f"{directory}: holds no build of the key {key}")
    return _bundle_of(directory, record)


def _reads_map(kind) -> bool:
    """Whether ``kind`` reads an index map: a thinning guard or a index set."""
    return bool(
        getattr(getattr(kind, "guard", None), "active_set", False)
        or getattr(kind, "samples", None) is not None
    )


def default_cache_dir() -> Path:
    """The folder the backends store built units under: ``$HAWK_CACHE_DIR``, else ``$XDG_CACHE_HOME/hawk``, else ``~/.cache/hawk``."""
    override = os.environ.get("HAWK_CACHE_DIR")
    if override:
        return Path(override)
    xdg = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(xdg) / "hawk"


def cache_stats(cache_dir=None) -> dict:
    """``{backend name as a user reads it: the counters of its store}`` under ``cache_dir`` (default: :func:`default_cache_dir`), as the libraries state them."""
    root = Path(cache_dir) if cache_dir else default_cache_dir()
    return {backend.name: backend.stats(root) for backend in backends.found().values()}


def reset(cache_dir=None) -> None:
    """Empty every backend's store under ``cache_dir`` (default: :func:`default_cache_dir`)."""
    root = Path(cache_dir) if cache_dir else default_cache_dir()
    backends._reset_store(root)


def _refuse_segmented_position(kernels, names) -> None:
    """Refuse a kernel with a segmented dispatch that reads the launch slot: the units of a segmented kernel address their samples through
    the run's offsets."""
    for kernel, name in zip(kernels, names):
        reads_position = any(
            _ir.is_a(n, "sample_position") for n in _ir.walk_order(kernel.walk)
        )
        if reads_position and any(
            d.strategy == "segmented" for d in _ir.dispatch_groups(kernel.walk)
        ):
            raise HawkError(
                f"{name!r}: hawk.sample_position() is the launch slot, and a segmented unit addresses its samples through the "
                "run's offsets; use sample_index() there"
            )


def _target_ids(targets) -> tuple:
    """``targets`` as a tuple of the exact ids of the served targets they name (:func:`hawk.backends.exact_id`, a class word
    included): the spelling every lookup below uses."""
    return tuple(backends.exact_id(target) for target in targets)


def _refuse_targets(name: str, targets) -> None:
    """Refuse an empty ``targets`` and a target no backend serves (by name, with the served ones, sorted by id)."""
    if not targets:
        raise HawkError(
            f"{name!r}: no target to build; the served targets are {tuple(sorted(TARGETS)) or 'none'}"
        )
    for target in targets:
        backends.serving(target)


def _only_samples(kind) -> bool:
    """Whether ``kind`` declares a index set and nothing else: the kind of a derivative of a kernel over one."""
    return kind.samples is not None and kind == replace(
        DEFAULT_KIND, samples=kind.samples
    )


def resolve_kind(name: str, kernel_kind, explicit_kind):
    """The ``build(kernel, kind=None)`` rule: ``None`` takes ``kernel.kind``;
    an explicit ``kind`` differing from a non-default ``kernel.kind``
    refuses. A bare-``@kernel`` :data:`DEFAULT_KIND` accepts any explicit
    ``kind``, and a kind that declares a index set alone any ``kind`` running
    samples of that form."""
    kernel_kind = kernel_kind if kernel_kind is not None else DEFAULT_KIND
    if explicit_kind is None:
        return kernel_kind
    if _only_samples(kernel_kind):
        _check_index_set(name, kernel_kind.samples, explicit_kind)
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
    declares a index set alone agrees with another member's kind that
    declares the same set, or that an active-set kind reads as a map."""
    tagged = [
        (n, getattr(k, "kind", None) or DEFAULT_KIND) for n, k in zip(names, kernels)
    ]
    tagged = [(n, k) for n, k in tagged if k is not DEFAULT_KIND]
    if explicit_kind is not None:
        for n, k in tagged:
            if _only_samples(k):
                _check_index_set(n, k.samples, explicit_kind)
        conflicting = [
            (n, k) for n, k in tagged if k != explicit_kind and not _only_samples(k)
        ]
        if conflicting:
            n, k = conflicting[0]
            raise HawkError(
                f"hawk.build(): kind={explicit_kind!r} was given but {n!r} "
                f"was traced under kind={k!r}; an explicit kind differing "
                "from the kernel's own is refused — no silent override"
            )
        return explicit_kind
    whole = [k for _n, k in tagged if not _only_samples(k)]
    distinct: list = []
    for _n, k in tagged:
        if _only_samples(k) and any(_index_set_of(w) == k.samples for w in whole):
            continue
        if not any(k == d for d in distinct):
            distinct.append(k)
    if len(distinct) > 1:
        raise HawkError(
            "hawk.build(): member kernels declare different kinds "
            f"{[d.slug for d in distinct]}; a bundle renders under ONE kind "
            "— pass kind= explicitly to pick one"
        )
    return distinct[0] if distinct else DEFAULT_KIND


def _member_kind(kernel, kind, explicit: bool):
    """The kind one bundle member renders under: the bundle's, except that a
    member traced without a kind of its own skips the active-set index map
    from another member's guard unless ``kind=`` was given explicitly, and a
    member that is a derivative of a kernel over the map lists its samples."""
    own = getattr(kernel, "kind", None) or DEFAULT_KIND
    guard = getattr(kind, "guard", None)
    if explicit or not _reads_map(kind):
        return kind
    if _only_samples(own):
        # a derivative of a kernel over the map runs the map's samples as a listed set: there is no mask to follow
        return replace(
            kind, samples=own.samples, guard=replace(guard, active_set=False)
        )
    if own is not DEFAULT_KIND:
        return kind
    return replace(kind, samples=None, guard=replace(guard, active_set=False))


#: the build settings an earlier release took as keywords of their own, which ``settings=`` holds now
_SETTING_KEYWORDS = ("emit_form", "linalg_form", "wide_form", "launch_bounds")


def precision_word(precision, who: str) -> str:
    """The word of the precision ``precision`` names: ``"emulated"``, or ``"float32"`` or ``"float64"`` for anything
    ``numpy.dtype`` reads as one of them (``np.float32``, ``"f4"``, ``"single"``, ``float``, ``"d"``, ...). Any other value is
    refused by name, the earlier word ``"banded"`` with the word that replaced it."""
    if isinstance(precision, str) and precision == "banded":
        refuse_retired("precision banded", who=who)
    if isinstance(precision, str) and precision == "emulated":
        return precision
    try:
        dtype = None if precision is None else np.dtype(precision)
    except (TypeError, ValueError):
        dtype = None
    if dtype is None or dtype.name not in ("float32", "float64"):
        raise HawkError(
            f"{who}: precision={precision!r} is no precision: write 'float64', 'float32' or 'emulated'"
        )
    return dtype.name


def _resolved_settings(settings, targets):
    """The :class:`~hawk.build_settings.Settings` of a build: ``settings`` over the defaults. Values the targets cannot take are
    the library's refusal."""
    given = _settings_of(settings, default_settings())
    for key, value in (
        ("emit_form", given.form),
        ("linalg_form", given.linalg_form),
        ("wide_form", given.wide_form),
    ):
        refuse_choice(key, value)
    return _check_settings(given)


def _user_options(options) -> dict:
    """The user's ``options`` as plain data, checked (:mod:`hawk.options`)."""
    merged = _options_mod.plain(options)
    _options_mod.check(merged)
    return merged


def _recordings(kernels, window, reverse: bool = False, refine: bool = False) -> list:
    """The derived units of each kernel for a build asked to record with ``window`` steps, or with the vjp of the kernel for a
    graph's reverse (none when it is not asked)."""
    if reverse:
        if window is not None:
            raise HawkError(
                "a kernel is built for a recorded run (record=) or for a graph's reverse (reverse=), not both"
            )
        from ..diff.recording import graph_reverse_unit

        return [
            tuple(unit for unit in (graph_reverse_unit(k),) if unit is not None)
            for k in kernels
        ]
    if window is None:
        return [()] * len(kernels)
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise HawkError(
            f"window= is the number of steps a recorded run keeps, a positive whole number, got {window!r}"
        )
    from ..diff.recording import recording

    return [recording(k, window, refine) for k in kernels]


# -- One build, described before anything is asked of a backend. ------------------------------------------------------------ #
@dataclass(frozen=True)
class _Job:
    """What a build of ``kernels`` is made of: the plan of its targets, each step's machine and each kernel's base request with
    the text of the nodes it names."""

    kernels: list
    names: list
    kinds: list
    ids: tuple
    plan: dict
    machines: dict
    bases: list
    cfg: object
    root: Path


def _machines(targets, options, opt_level: str, root: Path) -> dict:
    """``{target: the machine answer of its backend}``, stored as given; a machine with no tools still states itself.

    ``root`` is the folder the backend may keep what it finds out about the machine in (the store of the build).
    """
    return {
        t: backends.serving(t).machine(
            {
                "target": t,
                "options": _options_mod.of_target(options, t),
                "opt_level": opt_level,
                "root": str(root),
            }
        )
        for t in targets
    }


def _require_tools(machines: dict) -> None:
    """Raise ``ToolchainAbsentError`` for the first target whose machine says its tools are absent: a build needs them."""
    for target, machine in machines.items():
        backends.serving(target).require_tools(machine)


def _base_requests(
    kernels,
    names,
    kinds,
    *,
    precision,
    cfg,
    exports_block: bool,
    recordings,
    derivatives,
    build,
) -> list:
    """``(request, dump)`` of each kernel: the request every step of the build is asked (:func:`request.for_step`) and the text of the nodes it names (the
    lowering loads it into an empty context, where a node's handle is its position in the text: so the roots are copied into one
    first, and the request names the copies' numbers). ``recordings`` are the derived units of each kernel."""
    out = []
    for kernel, name, kind, derived, derivative in zip(
        kernels, names, kinds, recordings, derivatives
    ):
        roots = _request.sinks_of(kernel) + [
            sink for unit in derived for sink in _request.sinks_of(unit.kernel)
        ]
        copies = _ir.adopt(_ir.new_context(), roots)
        position = dict(zip(roots, _ir.dump_numbers(copies)))
        request = _request.request(
            kernel,
            name=name,
            precision=precision,
            kind=kind,
            settings=cfg,
            position=position,
            exports_block=exports_block,
            derived=derived,
            derivative=derivative,
            build=build,
        )
        out.append((request, _ir.dump_text(copies)))
    return out


def _job(
    kernels,
    names,
    *,
    targets,
    precision,
    kind,
    options,
    opt_level,
    defines,
    cfg,
    recordings,
    derivatives,
    root: Path,
    exports_block: bool,
    tools_needed: bool,
) -> _Job:
    """The :class:`_Job` of a build; every refusal that needs no lowering is made here. The plan states the steps, a build of
    targets built alone as source among them: a target built alone beside a linked one is refused by name."""
    explicit = kind is not None
    kind = _resolve_bundle_kind(names, kernels, kind)
    kinds = [_member_kind(k, kind, explicit) for k in kernels]
    plan = backends._plan(targets)
    if plan["alone"]:
        raise HawkError(
            f"{plan['alone'][0]['target']!r} is built alone, as source, and cannot be asked for with "
            f"{plan['steps'][0]['target']!r}, which is linked"
        )
    machines = _machines(targets, options, opt_level, root)
    if tools_needed:
        _require_tools(machines)
    # the level is the machine's to state, resolved: a request that repeated the asked one would key a default stated and
    # a default left out apart; a launch's block is its target's, read from the settings by the library that lowers it
    build = {"defines": list(defines)} if defines else {}
    bases = _base_requests(
        kernels,
        names,
        kinds,
        precision=precision,
        cfg=cfg,
        exports_block=exports_block,
        recordings=recordings,
        derivatives=derivatives,
        build=build,
    )
    return _Job(kernels, names, kinds, targets, plan, machines, bases, cfg, root)


def _lower(job: _Job, request: dict, dump: str) -> dict:
    """The merged answer to one kernel's request: each step's backend lowers its own target from the same request, none
    reading another's answer; the linking backend merges the answers by the plan."""
    answers = [
        backends.found()[step["backend"]].lower(_request.for_step(request, step, job.machines), dump, "")
        for step in job.plan["steps"]
    ]
    return backends.found()[job.plan["linker_backend"]].merge(job.plan, answers)


def _lower_all(job: _Job) -> list:
    """The merged answer of every kernel of the job, with every refusal the lowering and the set make."""
    answers = [_lower(job, request, dump) for request, dump in job.bases]
    seen = {}
    for kernel, answer in zip(job.kernels, answers):
        for unit in answer["units"]:
            if unit["texts"]:
                name = unit["meta"]["name"]
                if name in seen:
                    raise HawkError(
                        f"the kernels {seen[name]!r} and {kernel.name!r} both write a unit named {name!r}: the units of one "
                        "build have unique names"
                    )
                seen[name] = kernel.name
    return answers


def _description(unit: dict) -> dict:
    """The description a lowered unit states, as a dict."""
    description = unit["description"]
    return json.loads(description) if isinstance(description, str) else description


def build_inputs(job: _Job) -> dict:
    """The inputs of the build's key: each step's backend identity and machine key, each kernel's request for each step and the
    text of its nodes. Everything a build is made of is in a request."""
    steps = [
        {
            "identity": backends.found()[s["backend"]].identity(),
            "machine_key": job.machines[s["target"]]["key"],
        }
        for s in job.plan["steps"]
    ]
    requests = [
        json.dumps(_request.for_step(request, step, job.machines), sort_keys=True)
        for request, _dump in job.bases
        for step in job.plan["steps"]
    ]
    return {
        "steps": steps,
        "requests": requests,
        "dumps": [dump for _request_, dump in job.bases],
    }


def _run_builds(job: _Job, answers: list) -> list:
    """The build answer of every build call the merged ``answers`` list, in their order: each call runs on its own thread and the
    backends bound how many compiles run at once; a failure is the first one in order, raised after every started call finished."""
    calls = [call for answer in answers for call in answer["builds"]]
    if not calls:
        return []

    def one(call: dict) -> dict:
        built = backends.found()[call["backend"]].build(call["ask"], job.root)
        if not built[
            "hit"
        ]:  # the backend states whether the store answered; only a build that ran a tool is announced
            logging.getLogger("hawk").info(
                "building %s in %s — delete the directory to rebuild",
                call["unit"],
                job.root,
            )
        return built

    with ThreadPoolExecutor(
        max_workers=len(calls), thread_name_prefix="hawk-build"
    ) as pool:
        futures = [pool.submit(one, call) for call in calls]
        for future in futures:
            future.exception()
    return [future.result() for future in futures]


def _publish(
    job: _Job, answers: list, root: Path, where: str, stem: str, key: str
) -> Bundle:
    """Build, link and publish the merged ``answers`` under ``root`` (``where`` states whether it is the cache root or a work
    folder) and return the stored build at the place the backend answered."""
    builds = _run_builds(job, answers)
    linker = backends.found()[job.plan["linker_backend"]]
    library = linker.link(builds, answers, stem, job.root)
    whole = {
        "units": [u for answer in answers for u in answer["units"]],
        "builds": [b for answer in answers for b in answer["builds"]],
    }
    record = linker.publish(
        {
            "where": where,
            "key": key,
            "name": stem,
            "answer": whole,
            "builds": builds,
            "link": library,
        },
        root,
    )
    return _bundle_of(root, record, all(built["hit"] for built in builds))


def _setup(
    kernels,
    *,
    precision,
    targets,
    kind,
    defines,
    cache_dir,
    names,
    derivative,
    opt_level,
    options,
    cfg,
    record,
    reverse,
    refine,
    tools_needed: bool = True,
) -> _Job:
    """The :class:`_Job` of a build, with every refusal that needs no backend. The targets were refused by the caller when no
    backend serves one."""
    options = _user_options(options)
    ids = targets
    _refuse_segmented_position(kernels, names)
    if not kernels:
        raise HawkError("no kernel to build: a bundle holds at least one")
    root = Path(cache_dir) if cache_dir else default_cache_dir()
    return _job(
        kernels,
        names,
        targets=ids,
        precision=precision,
        kind=kind,
        options=options,
        opt_level=opt_level,
        defines=defines,
        cfg=cfg,
        recordings=_recordings(kernels, record, reverse, refine),
        # a source unit has no stored build to name a primal's unit in, so it states no derivative tag
        derivatives=[None] * len(kernels)
        if not backends._plan(ids)["stored"]
        else _per_kernel_derivative(kernels, names, derivative),
        root=root,
        exports_block=False,
        tools_needed=tools_needed,
    )


def _kernels_of(kernels, who: str) -> list:
    """The kernels of a call that takes one kernel or a list of them, in order: a :class:`~hawk.trace.kernel.Kernel` alone, or
    a list or tuple of one or more. Anything else is refused by name before any backend call; a generator or a set is refused,
    not read, because the order of the units is the order the caller wrote."""
    if isinstance(kernels, Kernel):
        return [kernels]
    if not isinstance(kernels, (list, tuple)):
        raise HawkError(f"{who} takes a kernel or a list of kernels, got {type(kernels).__name__}")
    if not kernels:
        raise HawkError(f"{who} needs at least one kernel")
    for index, item in enumerate(kernels):
        if not isinstance(item, Kernel):
            raise HawkError(f"{who} takes a kernel or a list of kernels, got {type(item).__name__} at index {index}")
    return list(kernels)


# -- The public entry points. ----------------------------------------------- #
def build_bundle(
    kernels,
    directory=None,
    *,
    precision="float64",
    targets=DEFAULT_TARGETS,
    kind=None,
    defines=(),
    cache_dir=None,
    name: str | None = None,
    derivative: Mapping[str, str] | None = None,
    opt_level: str = "",
    options: Mapping | None = None,
    settings: BuildSettings | None = None,
    record: bool = False,
    window: int | None = None,
    reverse: bool = False,
    refine: bool = False,
    **moved,
) -> Bundle:
    """Build one kernel, or a list or tuple of kernels in its order, into ``directory``: one library holding every unit, and
    ``published.json`` stating them; :attr:`Bundle.artifacts` holds the built units, the one of a kernel alone at index 0.
    ``hawk.build(k, d)`` and ``hawk.build([k], d)`` are the same build. A build that is already stored, in ``directory`` or, with none given, in the cache folder its key names, is returned with no lowering, build
    or link call.

    ``record=True`` builds every kernel recordable, in the same library as the taping twin that keeps ``window`` steps (a
    positive whole number, default 16) and the vjp of its step (and of its ``K`` steps), and its description's ``derived``
    lists them, each with its ``role``, ``kernel`` name and ``digest``. See :func:`hawk.diff.recording.recording`. ``window``
    without ``record`` is refused, and so is a window given as ``record``. ``refine=True`` (with ``record``) adds the units of
    a refined run. ``reverse=True`` builds every kernel with its vjp in the same library
    instead, the unit :func:`hawk.reverse` takes for a launch of the kernel in a graph.

    ``settings`` (a :class:`hawk.build_settings.BuildSettings`; the default: ``"auto"``, no bound) holds the build settings,
    each refused by name as a keyword of its own: ``emit_form`` is how a
    product, dot, sum or norm is spelled: ``"auto"`` unrolls a site of at most 16 elements and writes a longer one as a loop,
    ``"static"`` unrolls every site, ``"rolled"`` writes every site as a loop, the fast-compile mode. ``linalg_form`` is how
    per-sample linear algebra is worked: ``"auto"`` keeps one thread per matrix up to ``n = 32`` and uses a team of threads per
    matrix above it, ``"team"`` uses a team at every size, ``"thread"`` refuses a matrix above 32 by name. ``wide_form`` is where a
    per-sample value wider than a thread's registers lives: ``"auto"`` builds a kernel as a warp per sample when every target is a
    device and the kernel has a rule in that form, else places the value; ``"thread"`` keeps every value in the sample's registers and
    local memory; ``"team"`` asks for the warp form (device targets only). ``launch_bounds=(threads, blocks_per_sm)`` bounds every
    device kernel.

    The backends store what they build under ``cache_dir`` (default :func:`default_cache_dir`), so a repeat build of an unchanged
    definition runs no compiler.

    ``derivative`` names each derivative kernel's primal, per kernel: ``{kernel_name: primal_name}`` for a member of this build,
    or ``{kernel_name: (primal_name, primal_unit_digest)}`` for a primal built before, by its :attr:`Bundle.key`. Left out, a
    :func:`hawk.diff.vjp`/:func:`~hawk.diff.jvp` kernel states its own recorded primal; built without it, the record names the
    primal and no unit. No unit named means the primal is the unit of that name in the same build (the same key), if that
    build has one; it is never looked up elsewhere in a folder or the cache.

    ``options`` are the target options, ``{"<target id>.<key>": value}`` (:mod:`hawk.options`); ``opt_level`` is the optimisation
    level asked of every backend. Only the targets a backend serves are built: any other target is refused by name."""
    return _bundle(
        kernels,
        directory,
        precision=precision,
        targets=targets,
        kind=kind,
        defines=defines,
        cache_dir=cache_dir,
        name=name,
        derivative=derivative,
        opt_level=opt_level,
        options=options,
        settings=settings,
        record=_recorded_window(record, window),
        reverse=reverse,
        refine=refine,
        **moved,
    )


def _recorded_window(record, window):
    """The window of steps of a build asked ``record=``, ``window=``, or ``None`` for a build that records nothing."""
    if not isinstance(record, bool):
        refuse_retired("build record window", who="hawk.build", window=record)
    if window is not None and not record:
        raise HawkError("hawk.build: window= is the steps a recorded run keeps, so it goes with record=True")
    return (16 if window is None else window) if record else None


def _bundle(
    kernels,
    directory=None,
    *,
    precision="float64",
    targets=DEFAULT_TARGETS,
    kind=None,
    defines=(),
    cache_dir=None,
    name: str | None = None,
    derivative: Mapping[str, str] | None = None,
    opt_level: str = "",
    options: Mapping | None = None,
    settings: BuildSettings | None = None,
    record: int | None = None,
    reverse: bool = False,
    refine: bool = False,
    **moved,
) -> Bundle:
    """:func:`hawk.build`. A build setting given as a keyword of its own (``moved``) is refused by name, naming ``settings=``,
    and so is what is not a kernel or a list of kernels, before any backend call."""
    refuse_moved_keywords(
        "hawk.build",
        moved,
        {
            "mode": RETIRED["precision keyword"],
            **{
                key: RETIRED["build setting keyword"].format(key=key)
                for key in _SETTING_KEYWORDS
            },
        },
    )
    precision = precision_word(precision, "hawk.build")
    kernels = _kernels_of(kernels, "hawk.build")
    names = [name or k.name for k in kernels]
    ids = _target_ids(targets)
    # a target nobody serves is refused before the plan is asked, with where the search looked
    _refuse_targets(names[0] if names else "", ids)
    plan = backends._plan(ids)
    if plan["alone"] or not plan["stored"]:
        raise HawkError(
            f"{(plan['alone'] or plan['steps'])[0]['target']!r} is built alone, as source, and a build of it is not published "
            "as a stored build"
        )
    cfg = _resolved_settings(settings, ids)
    job = _setup(
        kernels,
        precision=precision,
        targets=ids,
        kind=kind,
        defines=defines,
        cache_dir=cache_dir,
        names=names,
        derivative=derivative,
        opt_level=opt_level,
        options=options,
        cfg=cfg,
        record=record,
        reverse=reverse,
        refine=refine,
    )
    key = backends.build_key(build_inputs(job))
    _refuse_member_digests(kernels, names, derivative, key)
    root, where = (
        (job.root, "store") if directory is None else (Path(directory), "folder")
    )
    try:
        stored = json.loads(backends.published(root, {"key": key}))
    except HawkError:  # a build whose file changed is published again; the publish refuses by name what it may not replace
        stored = {"place": None}
    if stored["place"] is not None:
        return _bundle_of(root, stored)
    answers = _lower_all(job)
    return _publish(job, answers, root, where, name or "units", key)


def _refuse_member_digests(kernels, names, derivative, key: str) -> None:
    """Refuse, naming both digests, a derivative whose primal is a member of this build but is named by another unit's digest:
    a member's unit is this build, whose key is ``key``."""
    for kernel, primal, digest in _member_digests(kernels, names, derivative):
        if digest != key:
            raise HawkError(
                f"{kernel!r} names primal {primal!r}, a member of this build, with the unit {digest}, but this build is "
                f"{key}: leave the digest out, or build {kernel!r} without {primal!r} to name that unit"
            )


@dataclass(frozen=True)
class SourceUnit:
    """One unit of a build of a target built alone: its ``name`` and the three files written into the folder, the source, the
    header and the report."""

    name: str
    source: Path
    header: Path
    report: Path


def build_source(
    kernel,
    directory,
    *,
    name: str | None = None,
    precision="float64",
    targets,
    kind=None,
    options: Mapping | None = None,
    opt_level: str = "",
    cache_dir=None,
    **moved,
) -> tuple:
    """Build ``kernel`` for ``targets``, which the plan states built alone, and copy each unit's files into ``directory``.

    Nothing is linked or published: a source target has no library. Returns the :class:`SourceUnit` of each unit, in run order (a
    kernel that reads a value reduced over samples runs as several)."""
    refuse_moved_keywords(
        "hawk.artifact.build_source", moved, {"mode": RETIRED["precision keyword"]}
    )
    precision = precision_word(precision, "hawk.artifact.build_source")
    ids = _target_ids(targets)
    # a target nobody serves is refused before the plan is asked, with where the search looked
    _refuse_targets(name or kernel.name, ids)
    plan = backends._plan(ids)
    if plan["stored"] and not plan["alone"]:
        raise HawkError(
            f"{ids[0]!r} is linked into a library and published as a stored build: build it with hawk.build"
        )
    job = _setup(
        [kernel],
        precision=precision,
        targets=ids,
        kind=kind,
        defines=(),
        cache_dir=cache_dir,
        names=[name or kernel.name],
        derivative=None,
        opt_level=opt_level,
        options=options,
        cfg=_resolved_settings(None, ids),
        record=None,
        reverse=False,
        refine=False,
    )
    answers = _lower_all(job)
    calls = [call for answer in answers for call in answer["builds"]]
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    units = []
    for call, built in zip(calls, _run_builds(job, answers)):
        copied = {
            file: shutil.copy2(path, directory / file)
            for file, path in built["files"].items()
        }
        report = next(
            Path(path)
            for file, path in copied.items()
            if file not in (built["artifact"], built["source"])
        )
        units.append(
            SourceUnit(
                call["unit"],
                Path(copied[built["artifact"]]),
                Path(copied[built["source"]]),
                report,
            )
        )
    return tuple(units)


@dataclass(frozen=True)
class EmitUnit:
    """What :func:`emit_source` returns: ``sources`` (target id to the text record its backend wrote, with ``.text``, of each as
    :func:`hawk.build` would build it), the ``description`` of the unit before any build, and ``unit``, the kernel as it was
    emitted."""

    sources: dict
    description: dict
    unit: object


def _one_unit(name: str, answer: dict, does: str) -> dict:
    """The one unit with a text of the lowering ``answer`` of the kernel ``name``, else a refusal naming why it runs as several:
    a split with a unit worked by a team is a team kernel, any other split a reduction over samples (the answer's records
    decide, not the name). ``does`` says what the caller publishes."""
    written = [unit for unit in answer["units"] if unit["texts"]]
    if len(written) == 1:
        return written[0]
    if any(_worked_by_a_team(unit) for unit in answer["units"]):
        cause = "is worked by a team per sample, so it runs as several stages, one launch each"
    else:
        cause = "reads a value reduced over samples, so it runs as several launches"
    raise HawkError(
        f"{name!r} {cause}: {does} ONE artifact — call hawk.build([kernel], ...) instead"
    )


def _worked_by_a_team(unit: dict) -> bool:
    """Whether the backend states a team for ``unit`` on any target: in a stage of the target's own stage list (a stage worked
    by a team per sample), or in the target's record (a library that writes the unit in a form of its own: a warp per sample)."""
    description = unit["description"]
    return any(
        record.get("team") is not None
        or any(
            stage.get("team") is not None
            for stage in as_target(description, target).get("stages") or ()
        )
        for target, record in description["targets"].items()
    )


def _lowered_units(
    kernels,
    names,
    *,
    targets,
    precision,
    kind,
    options,
    cfg,
    opt_level,
    exports_block: bool,
    derivatives,
) -> tuple:
    """``(job, answers)`` of kernels lowered and merged only: no tool is needed and nothing is built. ``derivatives`` holds
    each kernel's derivative tag or ``None``."""
    options = _user_options(options)
    ids = _target_ids(targets)
    _refuse_targets(names[0] if names else "", ids)
    _refuse_segmented_position(kernels, names)
    if not kernels:
        raise HawkError("no kernel to describe: name at least one")
    job = _job(
        kernels,
        names,
        targets=ids,
        precision=precision,
        kind=kind,
        options=options,
        opt_level=opt_level,
        defines=(),
        cfg=cfg,
        recordings=_recordings(kernels, None),
        derivatives=derivatives,
        root=default_cache_dir(),
        exports_block=exports_block,
        tools_needed=False,
    )
    return job, _lower_all(job)


def describe(
    kernels,
    *,
    targets=None,
    precision="float64",
    options: Mapping | None = None,
    opt_level: str = "",
    **moved,
) -> dict:
    """``{kernel name: the description a build of it would store}``, answered before any build and with no compiler run.

    It is the document the lowering states of the kernel's first unit, so one reader serves a kernel before and after its build;
    it asks each target's backend for its machine and the lowering and nothing more, so it answers on a machine whose tools are
    absent. ``targets`` left unset is every target a backend serves, as :func:`hawk.build` chooses. A kernel that splits into
    several units answers with its first unit, whose ``stages`` list the others, each with the ``description`` of its own unit.
    """
    refuse_moved_keywords(
        "hawk.artifact.describe", moved, {"mode": RETIRED["precision keyword"]}
    )
    precision = precision_word(precision, "hawk.artifact.describe")
    kernels = list(kernels)
    names = [k.name for k in kernels]
    _job_, answers = _lowered_units(
        kernels,
        names,
        targets=DEFAULT_TARGETS if targets is None else targets,
        precision=precision,
        kind=None,
        options=options,
        cfg=_resolved_settings(
            None, _target_ids(DEFAULT_TARGETS if targets is None else targets)
        ),
        opt_level=opt_level,
        exports_block=False,
        derivatives=_per_kernel_derivative(kernels, names, None),
    )
    return {
        k.name: _description(next(u for u in answer["units"] if u["texts"]))
        for k, answer in zip(kernels, answers)
    }


def emit_source(
    kernel,
    *,
    name: str | None = None,
    precision="float64",
    targets=DEFAULT_TARGETS,
    kind=None,
    options: Mapping | None = None,
    settings: BuildSettings | None = None,
    **moved,
) -> EmitUnit:
    """Emit ONE kernel's source text and description for ``targets`` without building or writing anything.

    The host text is the one a build publishes with the exports block in it (a build states that block once, in the text of its
    set), so it is a whole translation unit a consumer can build alone. Its description states no derivative tag: a source text
    alone publishes no unit a primal could be named in. Refuses what :func:`hawk.build` refuses otherwise; a machine with
    no tools raises ``ToolchainAbsentError`` only for a build."""
    refuse_moved_keywords(
        "hawk.artifact.emit_source", moved, {"mode": RETIRED["precision keyword"]}
    )
    precision = precision_word(precision, "hawk.artifact.emit_source")
    name = name or kernel.name
    ids = _target_ids(targets)
    job, (answer,) = _lowered_units(
        [kernel],
        [name],
        targets=ids,
        precision=precision,
        kind=kind,
        options=options,
        cfg=_resolved_settings(settings, ids),
        opt_level="",
        exports_block=True,
        derivatives=[None],
    )
    unit = _one_unit(name, answer, "emit_source returns")
    return EmitUnit(
        {text["key"]: SimpleNamespace(**text) for text in unit["texts"]},
        _description(unit),
        kernel,
    )
