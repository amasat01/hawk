# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The extension protocol: the seams a kind DECLARES.

Two words meet here, and hawk keeps them apart: a SAMPLE is one of the independent inputs in the caller's data (an index
along its batch axes), and a LANE is one execution slot of a launch, the thread or warp place that runs a sample. A plain
launch runs sample ``t`` on lane ``t``; the seams below change which sample a lane runs.

Each seam is a declaration consumed by the walk and the emitter, never a
post-hoc edit of generated text. This module lands two seams:

* **Sink contract** — how an accumulate sink commits. Built: ``plain``,
  ``atomic`` and ``compensated`` (Neumaier, correction committed to a
  companion array the declaration names). A scattered accumulate commits
  through the target's atomic add under ``plain``/``atomic`` alike — a
  scattered read-modify-write has no correct
  use under any parallel launch; ``atomic`` just names that commit
  explicitly. An own-column write is a store under ``plain``/``atomic``,
  but an accumulate into the array's prior value under ``compensated``
  (see :func:`compensated` for the host-side zeroing contract). ``emulated``
  is a named, unbuilt slot that refuses with its own message.
* **Guard policy** — which mask gates the sample, and whether one is
  present at all. A set mask skips the sample's whole body. The default
  gates on a bound ``terminated`` slot; ``Guard(mask=None)`` is the
  data-only seam, for a kind that must run every sample.
  ``Guard(active_set=True)`` additionally reads an active-set index map
  (``hawk.ActiveSet``): the index prologue maps launch position ``t``
  to sample ``active_map[t]`` and stops at ``active_count``, so live
  samples share warps; the body is unchanged.
* **Sample set** — ``Kind(..., samples=IndexSet())`` runs a caller-built list of
  samples of the kernel's own space: launch lane ``t`` runs sample
  ``map[t]``. It is the active-set prologue without the mask, so a kernel
  may accumulate or reduce under it (see :class:`IndexSet`).

A :class:`Kind` carries all of these plus its compile hook. A vocabulary is
extended by INHERITANCE: a :class:`KernelKind` subclass, or :meth:`Kind.extend`
for the instance form, carries a base's vocabulary and seam fields forward,
merging rather than shadowing — see :class:`KernelKind` for the rules.
"""

from __future__ import annotations

import inspect
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from types import MappingProxyType
from typing import Any

from .. import _ir
from ..errors import HawkError
from ..retired import RETIRED_EXT_NAMES, refuse_retired

__all__ = ["Guard", "IndexSet", "Kind", "Output", "PLAIN", "ATOMIC", "DEFAULT_GUARD",
           "PlaneType", "sink_contract", "compensated", "operation", "operands"]

#: The type of a plane or a traced value: ``PlaneType(shape, dtype, tag=None)``, read as ``.shape``, ``.dtype`` and
#: ``.tag`` (``None`` for a plain number, the tag a quaternion or an index declares otherwise). It is the type
#: :meth:`Output.returned` takes and ``Value.ttype`` returns: one class.
PlaneType = _ir.TensorType


def _traced(value: Any, caller: str) -> Any:
    """The node behind a traced value; any other argument, a Python number included, is refused by name."""
    from ..trace.value import Value

    if not isinstance(value, Value):
        raise HawkError(f"{caller}: {value!r} is not a traced value; pass a value a kernel body computed")
    return value.node


#: The contract words a user would have to look up, and the plain word :func:`operation` answers for each.
_PLAIN_WORDS = MappingProxyType({"vocab_read": "input", "at": "table_read", "table_read": "table"})


def operation(value: Any) -> str:
    """The operation that computed a traced value, as one word.

    The words are stable for the comparisons ``lt le gt ge eq ne``, ``abs``, ``add sub mul div neg``, an input read
    (``input``), a table read (``table_read``, over the table itself, whose word is ``table``) and a constant
    (``constant``); any other value answers the contract's own word for it (what the graph text prints).

    A host that lets its users write a condition (``r < r_min``, ``abs(x) < tol``) takes it apart with this and
    :func:`operands` into a signed function for its own root finder or constraint handler, for example::

        lhs, rhs = hawk.ext.operands(condition)   # condition = r < r_min
        residual = lhs - rhs                      # zero where the condition changes

    and, for ``abs(x) < tol``, the ``x`` of the ``abs`` side is ``operands(lhs)[0]`` when ``operation(lhs)`` is
    ``"abs"``.
    """
    word = _traced(value, "operation").field_text("kind")
    return _PLAIN_WORDS.get(word, word)


def operands(value: Any) -> tuple:
    """The values a traced value was computed from, in order, as traced values (``()`` for an input or a constant).

    The operands of a table read are the table itself (``operation`` of it is ``table``) and its index.
    Read-only: nothing is rebuilt."""
    from ..trace.value import Value

    return tuple(Value(operand) for operand in _traced(value, "operands").operands)


@dataclass(frozen=True)
class SinkContract:
    """How a sink commits, plus the accumulate target's companion role.
    ``id`` is the declared vocabulary value; ``compensation`` names the
    zeroed ``plane_out`` slot a ``compensated`` commit writes its correction to."""

    id: str
    compensation: str | None = None


#: The default. An own-column accumulate is a store; a scattered one
#: commits through the target's atomic add (see the module docstring).
PLAIN = SinkContract("plain")
#: The scattered commit ``plain`` already makes, named out loud.
ATOMIC = SinkContract("atomic")

SINK_CONTRACTS = {"plain": PLAIN, "atomic": ATOMIC}

#: The seam's NAMED unbuilt slot (the shape, applied to).
_UNBUILT_SINKS = {"emulated": "a kernel sums in the emulated precision when it is built with precision='emulated'"}


def compensated(into: str) -> SinkContract:
    """A Neumaier-compensated accumulate whose correction lands in ``into``.
    The total is always ``target + into``, but what's committed depends
    on the kernel's output: a scattered write commits through the
    target's atomic add, with ``into`` a zeroed ``plane_out`` array the kernel
    declares beside it. An own-column write stops being a store and
    becomes an accumulate into the array's prior value — each launch adds
    one more term on top of whatever it already held. The host must zero
    both the target and ``into`` before the first launch, or a leftover
    value silently adds onto this run's answer. ``into`` is a ``Mutable``
    the kind synthesises; never declare it yourself."""
    if not into:
        raise HawkError(
            "compensated(): a compensated commit needs the NAME of the companion "
            "accum array its correction term is committed to; declare it beside "
            "the target"
        )
    return SinkContract("compensated", into)


def sink_contract(name: str, **kw) -> SinkContract:
    """Resolve a sink contract by name. ``emulated`` is reserved and not built; ``banded``, its earlier spelling, is refused by name."""
    if name == "compensated":
        return compensated(kw.get("into", ""))
    if name in SINK_CONTRACTS:
        return SINK_CONTRACTS[name]
    if name == "banded":
        refuse_retired("sink banded")
    if name in _UNBUILT_SINKS:
        raise HawkError(
            f"sink contract {name!r} is a reserved sink contract name and is not built "
            f"yet ({_UNBUILT_SINKS[name]}). "
            f"Built contracts are {('plain', 'atomic', 'compensated')}"
        )
    raise HawkError(
        f"unknown sink contract {name!r}; the known contracts are "
        f"{tuple(SINK_CONTRACTS) + ('compensated',) + tuple(_UNBUILT_SINKS)}"
    )


def __getattr__(name: str):
    """Refuse, by name, an earlier spelling of an ``ext`` name; any other missing name is an ``AttributeError``."""
    if name in RETIRED_EXT_NAMES:
        refuse_retired(f"ext.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@dataclass(frozen=True)
class Guard:
    """Which masks gate the sample. ``mask`` is one bound slot name, or
    ``None`` for the data-only seam. ``masks`` names several (e.g.
    ``("terminated", "rejected")``): a sample runs only when none of them
    is set. Each name is a slot the kernel declares with the
    ``Terminated`` form.

    ``active_set=True`` makes the kernel read an active-set index map: the
    build binds ``active_map`` (``int32``, ascending live indices) and
    ``active_count`` (``uint32``), and the index prologue maps launch
    position ``t`` to sample ``active_map[t]``, exiting past
    ``active_count[0]`` (:class:`hawk.ActiveSet` fills both). Only the
    prologue changes, so a stale map is safe. It needs a mask, so
    ``Guard(mask=None, active_set=True)`` is refused; a kernel that
    accumulates or reduces across samples, and a segmented unit, are
    refused too (the map would reorder the sum, or the unit already owns
    the prologue)."""

    mask: str | None = "terminated"
    masks: tuple[str, ...] = ()
    active_set: bool = False

    def __repr__(self) -> str:
        # The pre-active-set spelling for every guard without it, so a kind's
        # repr (part of a unit's key) is unchanged for every existing kernel.
        text = f"Guard(mask={self.mask!r}, masks={self.masks!r}"
        if self.active_set:
            text += ", active_set=True"
        return text + ")"

    def __post_init__(self):
        if not isinstance(self.active_set, bool):
            raise HawkError(f"Guard(active_set=...) is a bool, got {self.active_set!r}")
        if self.active_set and not self.names:
            raise HawkError(
                "Guard(mask=None, active_set=True): an active-set index map is "
                "derived from a mask, and the data-only seam (no mask) must run "
                "every sample — name the mask the map follows"
            )
        if isinstance(self.masks, str):
            raise HawkError(f"Guard(masks=...) takes a tuple of slot names, got the "
                            f"string {self.masks!r}; write masks=({self.masks!r},)")
        if len(set(self.masks)) != len(self.masks) or not all(self.masks):
            raise HawkError(f"Guard(masks=...) names each mask once, non-empty: "
                            f"{self.masks!r}")
        if self.masks and self.mask not in (None, "terminated", *self.masks):
            raise HawkError(f"Guard: mask={self.mask!r} is not among masks="
                            f"{self.masks!r}; name every mask in `masks`")

    @property
    def names(self) -> tuple[str, ...]:
        """Every mask this guard gates on, in declaration order."""
        if self.masks:
            return self.masks
        return () if self.mask is None else (self.mask,)


@dataclass(frozen=True)
class IndexSet:
    """A caller-built set of samples: launch lane ``t`` runs sample
    ``map[t]`` of the kernel's own space (a flat grid, a ``Grid`` or a pair
    grid), and ``hawk.sample_position()`` reads ``t``.

    The build binds two ``lookup`` arrays, ``active_map`` (ascending or not,
    in range, each sample at most once) and ``active_count`` (``uint32``), the
    names :class:`hawk.ActiveSet` already fills. Unlike
    ``Guard(active_set=True)`` it needs no mask, and a kernel may commit keyed
    sums under it; those sums are rounded in the order the samples arrive, so
    they match a dense launch to the ULP contract, not bit for bit.

    ``width`` is the map word: ``"auto"`` (the default) is 32-bit, and the
    caller picks the 64-bit unit when the dense extent is past ``2**31 - 1``
    (:func:`hawk._sample_bind.index_width` makes the choice from the extent);
    ``32`` and ``64`` force it. Only the 64-bit unit's key differs.

    ``IndexSet(prefix=True)`` is the run-time sample count: launch lane ``t < count`` runs sample
    ``t``, no map is read, and the build binds the one-element ``uint32`` array ``active_count``
    alone, so a captured graph stays valid when only that array changes. One build bound at ``n``
    samples runs any count ``m <= n``; a count above ``n`` is refused at bind. Samples ``>= count`` are
    not touched: their outputs keep the values they held. A ``sample_sum`` (and ``hawk.sum`` of a
    value) and a keyed sum add the live samples only.

    A derivative (:func:`hawk.diff.vjp`, :func:`hawk.diff.jvp`, :func:`hawk.diff.step_vjp`) of a kernel
    with a sample set, or built under ``Guard(active_set=True)``, runs the same set, so its kernel binds the same
    ``active_map`` / ``active_count``.
    A sample outside the set does not run and writes nothing: a derivative output hawk makes holds zero
    there, one the caller binds keeps what it held, and it adds nothing to a keyed or summed gradient.
    A kind given for the derivative's kernel must declare samples of the same form."""

    width: int | str = "auto"
    prefix: bool = False

    def __post_init__(self):
        if self.width not in ("auto", 32, 64) or isinstance(self.width, bool):
            raise HawkError(f"IndexSet(width=...) is 'auto', 32 or 64, got {self.width!r}")
        if self.prefix and self.width != "auto":
            raise HawkError("IndexSet(prefix=True) reads no map, so it has no width")

    @property
    def bits(self) -> int:
        """The map word in bits: 64 only when asked for, else 32."""
        return 64 if self.width == 64 else 32

    def __repr__(self) -> str:
        # part of a unit's key: only the 64-bit unit spells its width, so the
        # 32-bit key is the same whether the width was left to "auto" or forced
        return ("IndexSet(prefix=True)" if self.prefix
                else "IndexSet(width=64)" if self.width == 64 else "IndexSet()")


def _index_set_of(kind: Kind) -> IndexSet | None:
    """The samples a unit of ``kind`` runs when a caller lists them: the kind's own set, else, for a kind reading an active-set
    map, the map form (the same ``active_map`` and ``active_count`` planes, with no mask to follow). ``None``: it runs every sample.
    A derivative of a kernel over a set runs the samples of this set."""
    if kind.samples is not None:
        return kind.samples
    return IndexSet() if kind.guard.active_set else None


def _check_index_set(name: str, samples: IndexSet, kind: Kind) -> None:
    """Refuse, for the kernel ``name`` that runs the samples of ``samples`` as the kernel it differentiates does, a ``kind``
    that runs every sample or the other form of set: its derivatives would be those of another function. The map word may
    differ, the bind checks the map against it."""
    held = _index_set_of(kind)
    if held is None or held.prefix != samples.prefix:
        raise HawkError(
            f"{name!r} runs the samples of {samples!r}, as the kernel it differentiates does, and kind {kind.slug!r} "
            f"declares samples={kind.samples!r}; drop kind=, or give a kind with samples={samples!r}")


#: What a kind declaring no guard gets: gate on a bound ``terminated``
#: slot. A kernel binding none is unguarded, trivially.
DEFAULT_GUARD = Guard("terminated")
#: The mask-free (data-only) seam value.
DATA_ONLY = Guard(None)


@dataclass(frozen=True)
class Output:
    """Which sink parameter(s) a kind's kernel treats as its output set —
    the set a ``compensated`` sink's target is resolved from
    (:func:`compensated_target`).

    ``Output.named()`` (no names) is today's behaviour: every sink
    parameter the body commits. ``Output.named(*names)`` restricts the set
    to the named parameters. ``Output.returned(ttype, slot=...)`` has the
    body end ``return <expr>`` instead of committing a declared sink, into
    a synthesised ``Mutable`` slot named ``slot``. Ordinary sink
    parameters may still be declared beside the ``return``, committing in
    parameter order ahead of the synthesised slot::

        ACCEL = Kind("drag", output=Output.returned(Vector[3], slot="acc"))

        @ACCEL
        def drag(velocity: Vector[3], speed: Mutable[Scalar]):
            speed = norm(velocity)          # a named sink, commits first
            return (-k * norm(velocity)) * velocity  # then the returned slot

    A ``compensated`` sink's target then resolves from the ``returned``
    slot alone.

    ``broadcast`` names the outputs the kind keeps per sample: a kernel that
    writes a whole reduction over the samples into one (``value = hawk.sum(x)``,
    or ``return hawk.sum(x)`` into the returned slot) gets the total in every
    sample, as an array the caller binds, where a standalone kernel stores it as
    a cell. A name that is no ``Mutable`` parameter of the kernel is refused
    at trace by name, and so is a reduction kept per key (``over=``)::

        Kind("action", output=Output.named("value", broadcast=("value",)))
        Kind("total", output=Output.returned(Scalar, slot="value", broadcast=True))"""

    names: tuple[str, ...] = ()
    #: The synthesised slot's ttype, or ``None`` for the ordinary
    #: ``Output.named`` form. Named ``returned_ttype`` rather than
    #: ``returned`` — the FIELD may not share the classmethod's own name, or
    #: the method definition below would overwrite the field's default.
    returned_ttype: _ir.TensorType | None = None
    slot: str | None = None
    #: The outputs kept per sample (see the class docstring).
    broadcast: tuple[str, ...] = ()

    @classmethod
    def named(cls, *names: str, broadcast: tuple[str, ...] = ()) -> Output:
        """Every name given is a Mutable/WideOut parameter the
        body commits; no names (the default) means every sink parameter.
        ``broadcast`` names the outputs kept per sample; with names given,
        each must be one of them."""
        if names and not set(broadcast) <= set(names):
            raise HawkError(
                f"Output.named(): broadcast {tuple(broadcast)} names outputs that are not among {names}")
        return cls(names=tuple(names), broadcast=tuple(broadcast))

    @classmethod
    def returned(cls, ttype: _ir.TensorType, *, slot: str, broadcast: bool = False) -> Output:
        """The body ends ``return <expr>``; ``slot`` names the synthesised
        Mutable the returned value commits to, kept per sample when ``broadcast``."""
        if not slot:
            raise HawkError(
                "Output.returned(): `slot` names the synthesised Mutable the "
                "returned value commits to — it cannot be empty"
            )
        return cls(returned_ttype=ttype, slot=slot, broadcast=(slot,) if broadcast else ())


@dataclass(frozen=True)
class Kind:
    """A kind's class-level vocabulary, its output set, its declared seams
    and its compile hook.

    ``vocabulary`` maps a parameter name to a declaration (anything
    :func:`hawk.trace.decl.resolve` accepts) — a declaration binds a slot
    whether or not a kernel's own signature names it. Every value is
    resolved here, at construction, so a bad one refuses before the first
    kernel ever sees it. Calling a ``Kind`` instance is the decorator
    form: ``@Kind(...)`` == ``hawk.kernel(fn, kind=that Kind)``.

    ``compile_hook(request) -> request`` returns the build request of one unit (plain data: the text, the options, the
    defines) a backend is asked to build."""

    slug: str
    vocabulary: Mapping[str, Any] | tuple = field(default_factory=dict)
    output: Output = field(default_factory=Output.named)
    sink: SinkContract = PLAIN
    guard: Guard = DEFAULT_GUARD
    quantities: Sequence[object] = field(default=())
    compile_hook: Callable | None = None
    samples: IndexSet | None = None
    #: the spelling of ``samples`` before 0.8: accepted as a keyword only so that it is refused by name
    lanes: Any = field(default=None, repr=False, compare=False)

    def __repr__(self) -> str:
        # the dataclass spelling for every kind without an index set, so a kind's
        # repr (part of a unit's key) is unchanged for every existing kernel
        shown = [f for f in fields(self) if f.name != "lanes" and (f.name != "samples" or self.samples is not None)]
        return (f"{type(self).__name__}("
                + ", ".join(f"{f.name}={getattr(self, f.name)!r}" for f in shown) + ")")

    def __post_init__(self) -> None:
        from ..trace.decl import Plane, resolve

        if self.lanes is not None:
            refuse_retired("Kind lanes=", slug=self.slug)
        if self.samples is not None:
            if not isinstance(self.samples, IndexSet):
                raise HawkError(f"Kind({self.slug!r}): samples= is an IndexSet, got {self.samples!r}")
            if self.guard.active_set:
                raise HawkError(
                    f"Kind({self.slug!r}): samples=IndexSet() and Guard(active_set=True) both "
                    "read active_map/active_count; declare one of them")

        resolved: dict[str, Any] = {}
        for name, decl in dict(self.vocabulary).items():
            try:
                resolved[name] = resolve(name, decl)
            except HawkError as exc:
                raise HawkError(
                    f"Kind({self.slug!r}): vocabulary entry {name!r} is not a "
                    f"valid declaration ({exc})"
                ) from exc
        object.__setattr__(self, "vocabulary", tuple(resolved.items()))
        if resolved:
            bad = [m for m in self.guard.names
                   if not (isinstance(resolved.get(m), Plane)
                           and resolved[m].form == "terminated")]
            if bad:
                raise HawkError(
                    f"Kind({self.slug!r}): guard mask(s) {bad} are not a "
                    f"`terminated`-form entry of this kind's own vocabulary "
                    f"({sorted(resolved)}) — a guard may only gate on a mask "
                    "the vocabulary itself declares"
                )

    def __call__(self, fn=None, **launch):
        """The decorator form: ``@kind`` == ``kernel(fn, kind=self)``, and
        ``@kind(compact_by=…, steps=…, time=…, time_step=…, jump=…)`` takes the
        keywords :func:`hawk.kernel` takes."""
        from ..trace.kernel import kernel

        return kernel(fn, kind=self, **launch)

    def apply(self, options):
        """Run the compile hook, if this kind declares one."""
        return options if self.compile_hook is None else self.compile_hook(options)

    def extend(self, slug: str, *, vocabulary: Mapping[str, Any] | None = None,
              **seams: Any) -> Kind:
        """The instance-form spelling of :class:`KernelKind` inheritance: a new
        ``Kind`` that carries THIS kind's vocabulary and seam fields forward.

        ``vocabulary``'s entries are merged into this kind's own: an equal
        RESOLVED re-declaration of an entry this kind already carries is fine
        (idempotent), a differing one refuses naming the entry, this kind's
        slug, and both declarations. ``seams`` overrides this kind's own seam
        fields (``output``/``sink``/``guard``/``quantities``/``compile_hook``);
        one left out keeps this kind's own value, never the bare ``Kind``
        default. This is the SAME merge :meth:`KernelKind.__init_subclass__`
        runs for the class form — ``base_kind.extend(...)`` and
        ``class X(SomeClassFormOfBaseKind, ...): ...`` produce the same
        ``Kind`` for the same inputs, one object, two spellings."""
        merged_vocabulary = _merge_vocabulary(
            [(self.slug, dict(self.vocabulary)), (slug, dict(vocabulary or {}))],
            owner=f"Kind({self.slug!r}).extend({slug!r})")
        merged_seams = {name: getattr(self, name) for name in _KIND_SEAM_FIELDS}
        merged_seams.update(seams)
        return Kind(slug, vocabulary=merged_vocabulary, **merged_seams)


#: The kind every kernel emitted without one gets: plain commits, the
#: default mask guard, no compile hook, no vocabulary.
DEFAULT_KIND = Kind("default")
__all__.append("DEFAULT_KIND")


def _merge_vocabulary(layers: Sequence[tuple[str, Mapping[str, Any]]],
                      *, owner: str) -> dict[str, Any]:
    """Merge vocabulary layers in priority order (most-base first): a name
    repeated across layers must resolve to an EQUAL declaration, or the merge
    refuses naming the entry, the layer that first declared it, and both
    (differing) resolved declarations. Returns resolved (``Plane``/``Quantity``)
    values, ready for :class:`Kind` (whose own ``__post_init__`` resolves them
    again — :func:`~hawk.trace.decl.resolve` is idempotent on an already-
    resolved value, see there)."""
    from ..trace.decl import resolve as _resolve_decl

    merged: dict[str, Any] = {}
    declared_by: dict[str, str] = {}
    for label, raw in layers:
        for name, value in dict(raw).items():
            decl = _resolve_decl(name, value)
            if name in merged:
                if merged[name] != decl:
                    raise HawkError(
                        f"{owner}: vocabulary entry {name!r} is declared "
                        f"differently by {declared_by[name]!r} "
                        f"({merged[name]!r}) and {label!r} ({decl!r}) — an "
                        "inherited entry may only be re-declared with an "
                        "EQUAL resolved declaration"
                    )
                continue
            merged[name] = decl
            declared_by[name] = label
    return merged


#: Every :class:`Kind` field the class form's body may set directly
#: (``output = ...``), by plain assignment — every field except ``slug``
#: (the class-statement keyword) and ``vocabulary`` (built from the class
#: body's own annotations instead).
_KIND_SEAM_FIELDS = ("output", "sink", "guard", "quantities", "compile_hook", "samples")


def _class_scope() -> dict[str, Any]:
    """The globals + locals of the frame that ran the ``class X(KernelKind,
    ...):`` statement — the scope a string annotation resolves in. A class
    statement is never wrapped the way a decorated function can be, so the
    caller's immediate frame IS that scope."""
    frame = sys._getframe(2)  # this function's caller's caller: __init_subclass__
    return {**frame.f_globals, **frame.f_locals}


def _resolve_annotation(cls: type, name: str, ann: Any, scope: dict[str, Any]) -> Any:
    """A class-body annotation (a real declaration, or a string one under
    ``from __future__ import annotations``) resolved to a vocabulary value."""
    if not isinstance(ann, str):
        return ann
    try:
        return eval(ann, scope)  # the author's own annotation
    except Exception as exc:                      # pragma: no cover - author error
        raise HawkError(
            f"class {cls.__name__!r}(KernelKind, ...): annotation {name!r}={ann!r} "
            f"does not resolve in the class statement's own scope ({exc})"
        ) from exc


class KernelKind:
    """The class-form spelling of :class:`Kind`: sugar, not a second kind.

    ``class X(KernelKind, slug=...): ...`` builds the same ``Kind`` object
    an equivalent instance-form call would, and ``@X`` on a kernel
    function is exactly ``hawk.kernel(fn, kind=X.kind)``: one object, two
    spellings, no second code path downstream.

    A ``KernelKind`` subclass INHERITS the vocabulary entries and seam
    fields (``output``/``sink``/``guard``/``quantities``/``compile_hook``)
    of every ``KernelKind`` base in its MRO, most-base first, so a
    vocabulary is extended the ordinary Python way — subclass it — and
    the extended kind works end to end like any other: trace, compile,
    run on host and device, derivatives. Re-declaring an inherited
    vocabulary entry is fine with an EQUAL resolved declaration; a
    differing one refuses, naming the entry, the base, and both
    declarations — a diamond where two bases disagree on the same entry
    refuses the same way. A class body's own seam-field assignment
    overrides every base's; one left unset keeps whatever the nearest
    base that DID set it carries, never silently reverting to the bare
    ``Kind`` default. The resulting ``cls.kind`` is a plain ``Kind`` — one
    object, no second code path, whatever the depth of the hierarchy.

    The class body is read at class-creation time
    (``__init_subclass__``), so a bad one refuses before the first kernel
    ever sees it here too. Every class attribute must be either an
    annotation carrying no value (a vocabulary entry) or a plain
    assignment naming one of :class:`Kind`'s own remaining fields
    (``output``, ``sink``, ``guard``, ``quantities``, ``compile_hook`` or ``samples``); anything else refuses by name — the
    class form is sugar over :class:`Kind`, never a second, arbitrary
    namespace an author can add code to."""

    def __init_subclass__(cls, *, slug: str | None = None, **kwargs) -> None:
        if kwargs:
            raise HawkError(
                f"class {cls.__name__!r}(KernelKind, ...): unknown class-"
                f"statement keyword(s) {sorted(kwargs)} — only slug=... is "
                "accepted here"
            )
        super().__init_subclass__()
        if not slug:
            raise HawkError(
                f"class {cls.__name__!r}(KernelKind, slug=...): the class "
                "form needs slug=..., the same NAME the instance form's "
                "Kind(slug=...) takes"
            )
        own_annotations = inspect.get_annotations(cls)   # the class's own; Python 3.14 evaluates them lazily, not in its __dict__
        scope = _class_scope()
        own_vocabulary = {name: _resolve_annotation(cls, name, ann, scope)
                         for name, ann in own_annotations.items()
                         if not name.startswith("_")}
        own_seams: dict[str, Any] = {}
        for name, value in cls.__dict__.items():
            if name.startswith("_") or name in own_vocabulary:
                continue
            if name not in _KIND_SEAM_FIELDS:
                raise HawkError(
                    f"class {cls.__name__!r}(KernelKind, ...): class attribute "
                    f"{name!r} is neither an ANNOTATION (a vocabulary entry) "
                    f"nor one of Kind's own fields ({', '.join(_KIND_SEAM_FIELDS)}) "
                    "— the class form is sugar over Kind, never a second "
                    "code path an author can add to"
                )
            own_seams[name] = value

        # Every proper KernelKind ancestor's OWN declarations (never an
        # already-inherited copy — `__dict__` holds only what THAT class's
        # own body wrote), most-base first. Python's own C3 MRO already
        # resolves a diamond to one deterministic order, each ancestor
        # appearing exactly once.
        bases = [c for c in reversed(cls.__mro__[1:]) if "_own_vocabulary" in c.__dict__]
        layers = [(base.__name__, base.__dict__["_own_vocabulary"]) for base in bases]
        layers.append((cls.__name__, own_vocabulary))
        merged_vocabulary = _merge_vocabulary(
            layers, owner=f"class {cls.__name__!r}(KernelKind, ...)")
        merged_seams: dict[str, Any] = {}
        for base in bases:
            merged_seams.update(base.__dict__["_own_seams"])
        merged_seams.update(own_seams)

        cls._own_vocabulary = own_vocabulary
        cls._own_seams = own_seams
        cls.kind = Kind(slug, vocabulary=merged_vocabulary, **merged_seams)

    def __new__(cls, fn=None, **launch):
        """``@X`` / ``X(fn)`` == ``kernel(fn, kind=X.kind)`` — the SAME
        decorator :meth:`Kind.__call__` gives the instance form, launch
        keywords included (``@X(compact_by=32)``)."""
        return cls.kind(fn, **launch)


__all__.append("KernelKind")


def compensated_target(kind: Kind, sinks: Sequence[Any]) -> tuple[str, bool] | None:
    """The compensated sink's resolved target, out of ``kind.output`` and the kernel's committed ``sinks``.

    ``None`` when the kind's sink contract is not ``compensated``; otherwise ``(name, own_column)``
    (the library's rule, shared by the tracer and the writer).
    """
    output = kind.output
    return _ir.compensated_target(
        kind.sink.id,
        kind.sink.compensation,
        output.slot if output.returned_ttype is not None else None,
        output.names,
        sinks,
    )
