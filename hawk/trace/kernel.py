# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``@kernel`` — the decorator that traces a Python function body into IR.

Tracing is one pass: resolve each parameter's declaration
(:mod:`hawk.trace.decl`), mint its leaf or write-side ref, run the body's
source through the ``ast`` pass (:mod:`hawk.trace.astpass`), then EXECUTE it
so the DAG builds through :class:`~hawk.trace.value.Value`'s operator
overloads. The sinks a body commits, in PARAMETER order, are handed to
``canonical()``, whose products (``arg_spec``, ``slot_of``, ``access``,
``digest``) are the only thing any consumer reads. A ``Quantity`` parameter
binds through :meth:`~hawk._ir.Quantity.read_with`, binding every
wire of that quantity at once.
"""

from __future__ import annotations

import ast
import functools
import hashlib
import inspect
import sys
import textwrap
import threading
import types as types_module
import typing
from collections.abc import Callable
from typing import Any, NoReturn

from .. import _integers, _ir
from ..errors import HawkError, refuse_moved_keywords
from ..retired import RETIRED, refuse_retired
from . import astpass, helpers, reduce
from .ir_view import KernelIR
from .decl import (
    Plane,
    Fields,
    RecordView,
    Rows,
    correction_name,
    resolve,
    role_of,
    spell,
)
from .sample_axes import (
    SampleAxes,
    check_compact_by,
    current_context,
    sample_space,
    placed_on_axes,
    trace_context,
    tracing,
)
from .value import (
    INDEX,
    INDEX32,
    INT32,
    _FinishRefusal,
    MutableRef,
    RowsView,
    SharedValue,
    TableRef,
    DISPATCH_STRATEGIES,
    TerminatedRef,
    Value,
    WideOutRef,
    widened,
)

#: How an input plane's ROLE picks the leaf KIND it mints.
_LEAF_KIND = {
    "plane_in": "vocab_read",
    "uniform": "uniform",
    "terminated": "terminated",
}
_SINK_FORMS = ("mutable", "wide_out")


class Kernel:
    """A traced kernel: its sink set, its canonical walk and its declarations.

    ``hawk.Kernel(name, sinks)`` names the derived kernel that :func:`hawk.diff.vjp` or :func:`hawk.diff.jvp` returns (the
    second argument) and gives back a kernel you deploy and call like one made with ``@hawk.kernel``:
    ``hawk.Kernel("g_vjp", hawk.diff.vjp(g, wrt=("x",)))``. The other arguments are keywords a derivative does not need."""

    __slots__ = (
        "name",
        "sinks",
        "walk",
        "arrays",
        "kind",
        "step",
        "one_step",
        "time",
        "time_step",
        "source_digest",
        "jump",
        "index_width",
        "returns",
        "sample_space",
        "compact_by",
        "members",
        "gradients",
        "cotangents",
        "priors",
        "winner_planes",
        "companions",
        "next_values",
        "tangents",
        "steps",
        "broadcast",
        "team",
        "_twins",
        "_plan",
        "_lock",
    )

    def __init__(
        self,
        name: str,
        sinks: tuple[Any, ...],
        arrays: dict[str, Any] | None = None,
        *,
        kind: Any = None,
        step: Kernel | None = None,
        one_step: Kernel | None = None,
        steps: int | str = 1,
        source_digest: str | None = None,
        returns: Any = None,
        index_width: int | None = None,
        **moved: Any,
    ) -> None:
        from ..ext import DEFAULT_KIND, _check_index_set

        refuse_moved_keywords("Kernel", moved, {"planes": RETIRED["Kernel planes="]})

        stated = getattr(sinks, "_kernel_kind", None)
        if kind is not None and stated is not None and stated.samples is not None:
            _check_index_set(name, stated.samples, kind)
        self.name = name
        self.kind = kind if kind is not None else stated or DEFAULT_KIND
        sinks = _scattered_companion(self.kind, sinks)
        self.sinks = sinks
        self.arrays = {} if arrays is None else arrays
        #: ``@hawk.kernel(index_width=...)``: 32 or 64, the width the kernel states for its sample index and addresses; ``None``
        #: when the extents decide. A kernel made from another (a derivative, a twin, a step) is given its parent's; a
        #: derivative's sinks state it too (:func:`hawk.diff.vjp`), so a kernel built from them alone keeps it.
        self.index_width: int | None = (
            index_width
            if index_width is not None
            else getattr(sinks, "index_width", None)
        )
        for count, appended in getattr(sinks, "counts", {}).items():
            self.arrays[count] = Plane(
                "accum", INT32, axes=(("count", 1),), counts=appended
            )
        try:
            corrections = correction_slots(
                self.arrays, getattr(sinks, "companions", {}), sinks
            )
            self.walk: _ir.Walk = _ir.cells_walk(
                sinks,
                (*_declared(self.arrays), *(slot for slot, _ in corrections)),
                index_width=self.index_width,
            )
        except HawkError as refusal:
            if str(refusal).startswith(f"kernel {name!r}"):
                raise
            named = HawkError(f"kernel {name!r}: {refusal}")
            named.code = getattr(refusal, "code", None)
            raise named from refusal
        #: The launch shape, ``((label|None, extent|None), ...)`` row-major with the
        #: fastest axis last: the ``Grid[...]`` declared, else one unlabelled
        #: runtime axis. Read by the description and the bind doors.
        #: A derivative (:func:`hawk.diff.vjp`) declares no arrays and launches over its primal's.
        self.sample_space = sample_space(self.arrays)
        if self.sample_space[0][0] is None:
            self.sample_space = getattr(sinks, "sample_space", self.sample_space)
        #: The compaction count in samples (``@hawk.kernel(compact_by=...)``): 1.
        self.compact_by = getattr(sinks, "compact_by", 1)
        #: The kernels a chain (:func:`hawk.chain`) or the derivative of one runs in sequence; ``None`` otherwise.
        self.members = getattr(sinks, "members", None)
        #: For a reverse derivative: its gradient planes (``{plane: the input it is the gradient of}``) and its cotangent
        #: planes (``{plane: the forward output it seeds}``), as the transform named them, and for the vjp of a graph launch the planes
        #: of what its stores leave of a cotangent (``priors``); empty otherwise.
        self.gradients: dict[str, str] = getattr(sinks, "gradients", {})
        self.cotangents: dict[str, str] = getattr(sinks, "cotangents", {})
        self.priors: dict[str, str] = getattr(sinks, "priors", {})
        #: For a derivative of keyed stores: ``{winner plane: (the plane it ranks, the plane of the derivative that sizes it,
        #: whether the run makes the ranked plane too)}``, the planes the kernel fills and reads itself and the run makes.
        self.winner_planes: dict[str, tuple[str, str, bool]] = getattr(
            sinks, "winner_planes", {}
        )
        #: For a derivative whose gradients are compensated: ``{correction plane: the plane it corrects}``, as the transform named
        #: them; empty otherwise (a traced kernel states them on its planes).
        self.companions: dict[str, str] = getattr(sinks, "companions", {})
        #: For a step as a pure map (:func:`hawk.diff.step_function`) and the derivative of one: ``{next-value plane: the
        #: carried plane it holds the value of after the step}``; empty otherwise.
        self.next_values: dict[str, str] = getattr(sinks, "next_values", {})
        #: For a forward derivative: ``{tangent plane: the primal plane it is the tangent of}``, inputs and outputs
        #: alike, as the transform named them; empty otherwise.
        self.tangents: dict[str, str] = getattr(sinks, "tangents", {})
        #: The planes this kernel reads broadcast, with their patterns (a twin, see
        #: :mod:`hawk._broadcast`), and the twins made of it by pattern.
        self.broadcast: dict[str, tuple] = {}
        self._twins: dict = {}
        #: The single step a default automatic kernel was derived from (see
        #: :func:`kernel`); ``None`` otherwise, used by ``vjp``/``jvp``.
        self.step = step
        #: The single step an automatic kernel runs when ``fused_steps`` is
        #: ``1`` (entry branches once per launch between this body and the
        #: fused loop); ``None`` otherwise. Emission only.
        self.one_step = one_step
        #: The steps one launch takes, an int or ``"auto"``: ``1`` unless :func:`hawk.steps` fused the kernel. Read by the
        #: description of a kernel that finishes its sample.
        self.steps = steps
        #: The time plane and step-size parameter the author named
        #: (``@hawk.kernel(time="t", time_step="dt")``), else ``None``: read
        #: by the taping twin, never by the plain kernel's emission.
        self.time: str | None = None
        self.time_step: str | None = None
        #: The sha256 of the traced function's dedented source (see
        #: :func:`source_digest`); ``None`` for a hand-built kernel or one
        #: whose source cannot be read. Traceability only.
        self.source_digest = source_digest
        #: The width of the derivative through the kernel's switches
        #: (``@hawk.kernel(jump=...)``): a number, ``"auto"`` or a Param
        #: name; ``None`` (a switch has derivative zero) otherwise. Read by
        #: :mod:`hawk.diff`, never by the kernel's own emission.
        self.jump: Any = None
        #: What the body ``return``s, as the same tree of tuples / lists /
        #: dicts with each leaf replaced by its ``Mutable`` slot name (a bare
        #: name for one array); ``None`` for a kernel that commits through
        #: its parameters and for a hand-built one.
        self.returns = returns
        self._plan = None
        self._lock = threading.Lock()

    @property
    def context(self) -> Any:
        """The context every sink of this kernel lives in (the first sink's: a kernel's sinks share one)."""
        return self.sinks[0].ctx

    @property
    def body_digest(self) -> str:
        """The identity of the traced body alone, 64 hex digits: the same operations in the same order give the same digest
        whatever the kernel is called or its kind, and a changed operation changes it. What a kind adds when the unit is lowered
        is not in it; the ``digest`` that ``hawk.artifact.describe`` and the description state identifies the lowered unit."""
        return _ir.digest(self.walk)

    @property
    def ir(self) -> KernelIR:
        """The traced body as text: ``print(kernel.ir)`` shows it in the words the kernel is written with, with the
        types as traced (a build's ``precision=`` is applied after); ``kernel.ir.as_text()`` is the exact text a build
        hands the backend. A chain shows its composed body and names its stages, each with its own ``ir``. The reading
        form may change in any release: never parse it."""
        return KernelIR(self)

    @property
    def reduces_over_samples(self) -> bool:
        """Whether the kernel reduces over samples: it holds a sum, minimum, maximum or block sum over the samples of a run,
        whether the result is stored as a cell, kept per key (``over=``) or read back in the body. A scatter by key
        (``hawk.scatter(p)[k] += v``) is not a reduction."""
        return _ir.reduces_over_samples(self.walk)

    @property
    def arg_spec(self) -> tuple[tuple[str, str], ...]:
        """The walk's ``(role, name)`` slot order — every consumer's source."""
        return _ir.arg_spec(self.walk)

    @property
    def reads_first(self) -> frozenset[str]:
        """The arrays the user's single step reads before it writes: a run must be given them, none is made as zeros."""
        return frozenset(_ir.prior_reads((self.step or self).walk))

    @property
    def lane_space(self) -> NoReturn:
        """The spelling of :attr:`sample_space` before 0.8, refused by name."""
        refuse_retired("Kernel.lane_space")

    @property
    def planes(self) -> NoReturn:
        """Refused by name: the declarations of the kernel's arrays are :attr:`arrays`."""
        refuse_retired("Kernel.planes")

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Run one launch where the arrays live: ``hawk.deploy(self)(*args, **kwargs)``, the plan built on the first call
        (cached on disk) and kept. See :meth:`hawk.plans.Plan.__call__`."""
        if self._plan is None:
            from ..plans import (
                deploy,
            )  # plans builds on the kernel, so it is imported when a call needs it

            with self._lock:
                if self._plan is None:
                    self._plan = deploy(self)
        return self._plan(*args, **kwargs)

    def __repr__(self) -> str:  # pragma: no cover - diagnostics only
        return f"<Kernel {self.name} slots={len(self.arg_spec)}>"


def kernel(
    fn: Callable[..., None] | None = None,
    *,
    kind: Any = None,
    steps: Any = None,
    time: str | None = None,
    time_step: str | None = None,
    jump: Any = None,
    compact_by: int | str = 1,
    name: str | None = None,
    types: tuple | None = None,
    index_width: int | None = None,
) -> Any:
    """Trace ``fn`` into a :class:`Kernel`. Refusals fire here.

    ``fn`` is a ``def`` or a ``lambda``. A lambda is one expression whose value is the output ``out`` (a tuple: ``out0``,
    ``out1``, ...); it holds no statement, and a branch on a traced value inside it (``a if c else b``, ``and``, ``or``) is
    refused by name: use ``hawk.math.where`` or a ``def``. The parameters' declarations come from the annotations or, when
    the function has none, from ``types=`` (one declaration per parameter, in order); both together are refused.
    ``name=`` is the kernel's name in errors, files and the cache: it is required when the function's own name is not an
    identifier (every lambda) and refused otherwise::

        add = hawk.kernel(lambda a, b: a + b, name="add", types=(hawk.Scalar, hawk.Scalar))

    ``kind`` supplies the kernel's :class:`hawk.ext.Kind` (vocabulary,
    output set, seams); omitted, it gets :data:`hawk.ext.DEFAULT_KIND`.

    ``steps`` is how many steps one launch advances a kernel that finishes
    its own sample (``terminated = cond``)::

        @hawk.kernel(steps=16)
        def oscillator_step(...): ...

    is ``hawk.steps(<kernel>, 16)``, named ``oscillator_step_x16`` with state
    kept in registers across the steps. ``steps="auto"`` makes ONE kernel
    whose launch reads the step count from the reserved ``fused_steps`` word
    (at most ``hawk.trace.steps.AUTO_K_MAX``); an invalid ``steps`` refuses
    at decoration.

    Without ``steps=``, a kernel :func:`hawk.steps` admits for ``"auto"`` is
    built as the automatic kernel instead, paced by :func:`hawk.until_done`.
    ``steps=1`` is the explicit opt-out: the plain kernel, always.

    ``time_step`` names the step-size parameter (a declared scalar input)
    and ``time`` the time array (default ``"t"`` once ``time_step`` is
    given). The plain kernel is unchanged; :func:`hawk.diff.tape` reads
    them to promote the step size to a per-sample array and to write the
    time array in index form. A time array the body updates must update as
    ``t = t + dt`` (checked here, at decoration); one the body does not
    declare is minted by the twin.

    ``jump`` makes :func:`hawk.diff.vjp`/:func:`~hawk.diff.jvp` differentiate
    the kernel's parameter-dependent ``if``/``where`` switches as the
    smoothed loss: a comparison ``l < r`` passes on the jump between its
    branches, spread over ``|l - r| < sqrt(5) * jump`` (Epanechnikov kernel
    of standard deviation ``jump``). ``jump=`` is the width in the units of
    the compared values (about 2% of their span), or the name of a
    ``Param[Scalar]`` holding it; ``"auto"`` picks it per batch from the
    spread of the compared values. The primal kernel is unchanged.

    ``compact_by`` is the unit in which finished samples are compacted away: a sample count (``compact_by=32``) or the label of
    a ``Grid`` axis (``compact_by="sample"``: that axis and every axis after it). A
    run that drops finished samples keeps whole units together. The default, 1,
    compacts sample by sample.

    ``index_width`` is 32 or 64, the width of the kernel's sample index and of the addresses of its units: a kernel that runs
    over more than 2147483647 samples states 64, and the build refuses 32 where an extent needs 64. Omitted, the extents decide."""
    if fn is None:

        def decorate(f: Callable[..., None]) -> Any:
            return kernel(
                f,
                kind=kind,
                steps=steps,
                time=time,
                time_step=time_step,
                jump=jump,
                compact_by=compact_by,
                name=name,
                types=types,
                index_width=index_width,
            )

        return decorate
    fn = _named_form(fn, name, types)
    if index_width not in (None, 32, 64) or isinstance(index_width, bool):
        raise HawkError(
            f"kernel {fn.__name__!r}: index_width is 32 or 64, got {index_width!r}"
        )
    if time is not None and time_step is None:
        raise HawkError(
            f"kernel {fn.__name__!r}: time={time!r} needs time_step=, the "
            "parameter the time array advances by"
        )
    built = _kernel(fn, kind, steps, index_width)
    count = check_compact_by(fn.__name__, compact_by, built.arrays)
    for k in (built, built.step, built.one_step):
        if k is not None:
            k.compact_by = count
    if jump is not None:
        from ..diff.jump import check_jump

        planes = (built.step or built).arrays
        checked = check_jump(fn.__name__, jump, planes)
        for k in (built, built.step, built.one_step):
            if k is not None:
                k.jump = checked
    if time_step is not None:
        from ..diff.tape import check_time

        check_time(built, time or "t", time_step)
        for k in (built, built.step, built.one_step):
            if k is not None:
                k.time, k.time_step = time or "t", time_step
    return built


def resolve_dispatch(kernel: Kernel, strategies: dict[str, str]) -> Kernel:
    """``kernel`` with each ``"auto"`` dispatch group lowered as
    ``strategies[group]`` (``"switch"``, ``"segmented"`` or ``"predicated"``):
    how a launching runtime applies the strategy it chose. A group the author
    declared a strategy for is refused — the author's choice is never
    overridden — as is an unknown group or strategy. An automatic kernel is
    resolved on its single step and re-derived, under the same name — except
    to ``"segmented"``, which splits the step into one kernel per branch and
    so returns the single step itself: its units run one step per launch."""
    from ..passes.segment import with_strategies
    from .steps import default_steps

    step = kernel.step if kernel.step is not None else kernel
    groups = {found.name: found for found in _ir.dispatch_groups(step.walk)}
    chosen = {}
    for group, strategy in strategies.items():
        found = groups.get(group)
        if found is None:
            raise HawkError(
                f"resolve_dispatch({kernel.name!r}): {group!r} is not a dispatch "
                f"group of this kernel; its groups are {sorted(groups)}"
            )
        node = found.node
        if found.strategy != "auto":
            raise HawkError(
                f"resolve_dispatch({kernel.name!r}): {group!r} was declared "
                f"strategy={found.strategy!r}; only an 'auto' group is resolved — the "
                "author's strategy is kept"
            )
        if _ir.in_loop_body(step.walk, node):
            raise HawkError(
                f"resolve_dispatch({kernel.name!r}): {group!r} sits inside a loop "
                "body, where a strategy cannot be swapped yet; declare its strategy "
                "in the kernel instead"
            )
        if strategy == "auto" or strategy not in DISPATCH_STRATEGIES:
            raise HawkError(
                f"resolve_dispatch({kernel.name!r}): {group!r} resolves to one of "
                f"'switch', 'segmented', 'predicated', got {strategy!r}"
            )
        chosen[node] = strategy
    resolved = Kernel(
        step.name,
        with_strategies(
            step.sinks, chosen, correction_declarations(step), step.index_width
        ),
        step.arrays,
        kind=step.kind,
        source_digest=step.source_digest,
        returns=step.returns,
        index_width=step.index_width,
    )
    resolved.time, resolved.time_step = step.time, step.time_step
    resolved.jump = step.jump
    if kernel.step is None or "segmented" in chosen.values():
        return resolved
    fused = default_steps(resolved)
    fused.time, fused.time_step = step.time, step.time_step
    fused.jump = step.jump
    return fused


def _is_lambda(fn: Callable[..., Any]) -> bool:
    """Whether ``fn`` is a ``lambda``: Python gives every lambda's code the name ``<lambda>``, and that is the only mark."""
    return fn.__code__.co_name == "<lambda>"


def _named_form(
    fn: Callable[..., Any], name: str | None, types: tuple | None
) -> Callable[..., Any]:
    """``fn`` as the kernel entry traces it: itself, or a copy that carries ``name=`` and the declarations of ``types=``.

    The copy leaves the author's function untouched. Refuses by name: a function whose name is not an identifier and no
    ``name=``; ``name=`` on a function that has an identifier for a name; ``types=`` beside annotations; a wrong number
    of types."""
    own = fn.__name__
    if name is None and not own.isidentifier():
        raise HawkError(
            f'kernel {own!r}: a lambda has no name of its own; give one: hawk.kernel(fn, name="add", types=...)'
        )
    if name is not None and own.isidentifier():
        raise HawkError(
            f"kernel {own!r}: name= is for a function whose own name is not an identifier (a lambda); "
            f"this function is already named {own!r}, so leave name= out"
        )
    if name is not None and not (isinstance(name, str) and name.isidentifier()):
        raise HawkError(f"kernel {own!r}: name= is an identifier, got {name!r}")
    if name is None and types is None:
        return fn
    label = name or own
    params = list(inspect.signature(fn).parameters)
    annotated = _annotations(fn)
    if types is not None:
        if annotated:
            raise HawkError(
                f"kernel {label!r}: the parameters {sorted(annotated)} are annotated and types= is given too; "
                "state each declaration once, in the annotations or in types="
            )
        if not isinstance(types, (tuple, list)) or len(types) != len(params):
            raise HawkError(
                f"kernel {label!r}: types= holds one declaration per parameter, in order: "
                f"{len(params)} for {params}, got {types!r}"
            )
    copy = types_module.FunctionType(
        fn.__code__, fn.__globals__, label, fn.__defaults__, fn.__closure__
    )
    copy.__kwdefaults__ = fn.__kwdefaults__
    copy.__module__, copy.__doc__ = fn.__module__, fn.__doc__
    copy.__annotations__ = (
        dict(zip(params, types)) if types is not None else dict(annotated)
    )
    return copy


def _kernel(
    fn: Callable[..., None], kind: Any, steps: Any, index_width: int | None
) -> Any:
    """:func:`kernel`'s build, before the time declaration is recorded."""
    from .steps import check_steps
    from .steps import steps as derive_steps

    if steps is None:
        from .steps import default_steps

        return default_steps(_trace(fn, kind, index_width))
    check_steps(fn.__name__, steps)
    traced = _trace(fn, kind, index_width)
    return traced if steps == 1 else derive_steps(traced, steps)


def _trace(
    fn: Callable[..., None], kind: Any, index_width: int | None = None
) -> Kernel:
    """The trace :func:`kernel` runs: ``fn`` under ``kind`` (or the default
    kind) into one :class:`Kernel`. A body ending ``return <expr>`` is traced
    as a VALUE tree whose leaves commit into synthesised ``Mutable`` slots.
    ``index_width`` 64 types the body's sample index and index literals 64-bit."""
    with trace_context(_ir.new_context()):
        from ..ext import DEFAULT_KIND

        resolved_kind = kind if kind is not None else DEFAULT_KIND
        forced = resolved_kind.output.returned_ttype
        vocab, scope, own, params = _declarations(fn, resolved_kind)
        if forced is not None:
            slot = resolved_kind.output.slot
            if slot in params:
                raise HawkError(
                    f"kernel {fn.__name__!r}: Output.returned's synthesised slot "
                    f"{slot!r} may not also be a parameter name"
                )
            if slot in vocab:
                raise HawkError(
                    f"kernel {fn.__name__!r}: Output.returned's synthesised slot "
                    f"{slot!r} collides with kind {resolved_kind.slug!r}'s own vocabulary"
                )
        planes, args, sink_names, mutables, finishes = _bound_planes(
            fn, params, own, vocab, resolved_kind
        )
        scope[astpass.REFS] = args
        if _is_lambda(fn):
            traced, returning, shape = (
                fn,
                True,
                None,
            )  # one expression: nothing for the ast pass to rewrite
        else:
            traced, returning, shape = _retrace(
                fn,
                scope,
                sink_names,
                mutables,
                finishes=finishes,
                returns_value=True if forced is not None else None,
            )
        with tracing(
            sample_space(planes), fn.__name__, _integers.sample_index_dtype(index_width)
        ) as reads:
            try:
                out = _call_finishing(
                    traced, fn, {**args, **_group_views(planes, args)}
                )
            except HawkError as refusal:
                helpers.forget()
                if not _is_lambda(fn):
                    raise
                raise HawkError(f"kernel {fn.__name__!r}: {refusal}") from refusal
            except BaseException:
                helpers.forget()
                raise
        _declare_counts(planes, args)
        _declare_winners(planes, args)
        _retag_by_key(planes, args)
        _check_axis_sinks(fn.__name__, planes, args)
        finished = _finished(fn.__name__, params, args, finishes, resolved_kind)
        if returning:
            refs, returns = _commit_returns(
                fn, out, shape, forced, resolved_kind, planes, vocab, scope
            )
            named = (
                _collect(fn.__name__, params, args, sink_names) if sink_names else ()
            )
            sinks = named + tuple(s for r in refs for s in r.sinks) + finished
        else:
            returns = None
            sinks = (
                _collect(
                    fn.__name__, params, args, sink_names, finishing=bool(finished)
                )
                + finished
            )
        sinks += tuple(
            s
            for name, ref in args.items()
            if _is_count(ref)
            for s in ref.sinks
            if s not in sinks
        )  # a group is the one sink of everything its scope wrote
        extra = _compensated_companion(resolved_kind, planes, vocab, sinks)
        if extra is not None:
            sinks = sinks + (extra,)
        sinks = placed_on_axes(
            sinks + _contract_companions(fn.__name__, planes, sinks),
            reads,
            sample_space(planes),
        )
        return Kernel(
            fn.__name__,
            sinks,
            planes,
            kind=resolved_kind,
            source_digest=source_digest(fn),
            returns=returns,
            index_width=index_width,
        )


def source_digest(fn: Callable[..., Any]) -> str | None:
    """The sha256 hex digest of ``fn``'s dedented source, as
    :func:`inspect.getsource` returns it (decorators included), or ``None``
    when the source cannot be read."""
    try:
        text = textwrap.dedent(inspect.getsource(fn))
    except (OSError, TypeError):
        return None
    return hashlib.sha256(text.encode()).hexdigest()


def _is_count(ref: Any) -> bool:
    """Whether ``ref`` is the count plane ``hawk.append`` made, which no parameter declares."""
    return bool(getattr(ref, "counts", ""))


def _declare_counts(planes: dict[str, Any], args: dict[str, Any]) -> None:
    """The plane of each count ``hawk.append`` made in the body: a one-element integer plane written by an add, so the run zeroes
    it, that states the plane it counts."""
    for name, ref in args.items():
        if _is_count(ref):
            planes[name] = Plane("accum", ref.ttype, axes=ref.axes, counts=ref.counts)


def _declare_winners(planes: dict[str, Any], args: dict[str, Any]) -> None:
    """The plane of winner samples each ordered minimum or maximum made in the body: a written plane of the ranked plane's axes that
    states the plane it ranks."""
    for name, ref in args.items():
        if getattr(ref, "winner_of", ""):
            planes[name] = Plane(
                "accum", ref.ttype, axes=ref.axes, winner_of=ref.winner_of
            )


def _retag_by_key(planes: dict[str, Any], args: dict[str, Any]) -> None:
    """A plane a body wrote by key (``hawk.scatter(y)[key] (+)= v``, or
    ``y = hawk.sum(x, over=...)``) is shared, so its declaration becomes the
    matching accumulate / store plane."""
    for name, ref in args.items():
        kind = getattr(ref, "by_key_kind", None)
        if kind is not None:
            planes[name] = Plane(
                kind,
                planes[name].ttype,
                axes=planes[name].axes,
                counts=planes[name].counts,
                winner_of=planes[name].winner_of,
                companion_of=planes[name].companion_of,
            )


def _check_axis_sinks(name: str, planes: dict[str, Any], args: dict[str, Any]) -> None:
    """A sink with named axes is bound ``(*payload, *axes)``, not one value per
    sample: a body that assigns it on its own column is refused."""
    for p, plane in planes.items():
        if (
            isinstance(plane, Plane)
            and plane.form == "mutable"
            and plane.axes
            and p in args
            and any(_ir.is_a(s, "assign") for s in args[p].sinks)
        ):
            axes = ", ".join(
                f'"{label}"' if size is None else f'"{label}":{size}'
                for label, size in plane.axes
            )
            raise HawkError(
                f"kernel {name!r}: {p!r} is declared with the axes [{axes}], so it is "
                f"written by key (hawk.scatter({p})[key] += v, or {p} = hawk.sum(x, "
                "over=...)), not assigned per sample"
            )


def _declarations(fn: Callable[..., Any], kind: Any) -> tuple:
    """``(vocabulary, scope, own declarations, parameter names)`` for ``fn``
    traced under ``kind``."""
    vocab = dict(kind.vocabulary)
    defining = _defining_frame(fn)
    scope = _scope(fn, defining.f_locals if defining is not None else {})
    own, params = _own_declarations(fn, scope)
    if "buffer" in params:
        raise HawkError(
            f"kernel {fn.__name__!r}: `buffer` is a reserved parameter name; "
            "rename the parameter"
        )
    return vocab, scope, own, params


def _bound_planes(
    fn: Callable[..., Any],
    params: list[str],
    own: dict[str, Any],
    vocab: dict[str, Any],
    kind: Any,
) -> tuple:
    """``(planes, args, sink names, mutable names, finish names)``: every
    parameter's resolved plane (plus the kind's ``terminated`` vocabulary
    planes) and the traced value bound to each parameter.

    ``mutables`` names every Mutable AND WideOut OWN-COLUMN parameter: both
    forms get the SAME plain-variable ast-front-end treatment
    (:mod:`hawk.trace.astpass`) — a WideOut's SCATTER write
    (``hawk.scatter(buf)[k] = v``) is a subscript store, untouched either way."""
    planes = _resolve_planes(fn, params, own, vocab, kind)
    for name, plane in vocab.items():
        if (
            name not in planes
            and isinstance(plane, Plane)
            and plane.form == "terminated"
        ):
            planes[name] = plane
    _check_grid(fn.__name__, params, planes)
    _check_broadcast(fn.__name__, params, planes, kind)
    args = {
        name: _bind(name, planes[name], name in kind.output.broadcast)
        for name in params
    }
    sink_names = frozenset(n for n in params if _is_sink(planes[n]))
    mutables = frozenset(
        n for n in sink_names if planes[n].form in ("mutable", "wide_out")
    )
    finishes = _finish_names(params, planes)
    return planes, args, sink_names, mutables, finishes


def _check_broadcast(
    name: str, params: list[str], planes: dict[str, Any], kind: Any
) -> None:
    """Refuse a name the kind states as a broadcast output that is no ``Mutable`` parameter of the kernel (the slot
    ``Output.returned`` synthesises is no parameter and is not asked)."""
    output = kind.output
    synthesised = output.slot if output.returned_ttype is not None else None
    for output_name in output.broadcast:
        if output_name != synthesised and (
            output_name not in params
            or getattr(planes[output_name], "form", None) != "mutable"
        ):
            raise HawkError(
                f"kernel {name!r}: kind {kind.slug!r} states {output_name!r} as a broadcast output, and the kernel "
                f"has no Mutable parameter of that name; declare `{output_name}: Mutable[...]`"
            )


def _check_grid(name: str, params: list[str], planes: dict[str, Any]) -> None:
    """Refuse a second ``Grid[...]`` and a Grid label that is also a parameter name (a bind keyword
    would name two things); likewise a bare first label of a ``Table``/``Mutable`` that no Grid axis
    shares."""
    grids = [p for p in params if isinstance(planes[p], Plane) and planes[p].grid]
    sample_labels = {label for g in grids for label, _ in planes[g].grid}
    for p in params:
        plane = planes[p]
        if (
            isinstance(plane, Plane)
            and plane.axes
            and plane.axes[0][1] is None
            and plane.form in ("mutable", "table", "accum")
            and plane.axes[0][0] not in sample_labels
            and plane.axes[0][0] in params
        ):
            raise HawkError(
                f"kernel {name!r}: the axis label {plane.axes[0][0]!r} of {p!r} is also a "
                "parameter name, so a launch could not tell which one a keyword binds; "
                "rename the label"
            )
    if not grids:
        return
    if len(grids) > 1:
        raise HawkError(
            f"kernel {name!r}: {grids} are all Grid[...] declarations; a kernel has "
            "ONE launch shape"
        )
    axes = planes[grids[0]].grid
    clash = [label for label, _ in axes if label in params]
    if clash:
        raise HawkError(
            f"kernel {name!r}: the Grid axis label(s) {clash} are also parameter "
            "names, so a launch could not tell which one a keyword binds; rename the label"
        )


class _Leaf:
    """One returned array: its slot name (``None`` until named) and its value."""

    __slots__ = ("name", "value")

    def __init__(self, name: str | None, value: Value) -> None:
        self.name, self.value = name, value


def _commit_returns(
    fn: Callable[..., Any],
    out: Any,
    shape: Any,
    forced: Any,
    kind: Any,
    planes: dict[str, Any],
    vocab: dict[str, Any],
    scope: dict[str, Any],
) -> tuple[list[MutableRef], Any]:
    """Commit what the body returned into one ``Mutable`` slot per leaf.
    Returns the refs (leaf order) and the ``Kernel.returns`` tree. ``forced``
    is the ttype of the slot a kind synthesises (``Output.returned``): a
    single value, written to that slot."""
    where = f"kernel {fn.__name__!r}"
    leaves: list[_Leaf] = []
    if forced is not None:
        tree = _leaves(out, None, None, where, leaves)
        if not isinstance(tree, _Leaf):
            raise HawkError(
                f"{where}: kind {kind.slug!r} returns one value into "
                f"{kind.output.slot!r}, not a tuple/list/dict"
            )
        tree.name = kind.output.slot
        ttypes = [forced]
    else:
        tree = _leaves(out, shape, None, where, leaves)
        taken = set(planes) | set(vocab)
        for k, leaf in enumerate(leaves):
            if leaf.name is None:
                leaf.name = "out" if len(leaves) == 1 else f"out{k}"
            if leaf.name in taken:
                raise HawkError(
                    f"{where}: the return names an output {leaf.name!r} after a "
                    f"parameter or another output; use another name "
                    f"({leaf.name}_next)"
                )
            taken.add(leaf.name)
        ann = _return_annotation(fn, scope)
        if ann is not inspect.Signature.empty:
            _check_annotation(where, ann, tree, "")
        ttypes = [leaf.value.ttype for leaf in leaves]
    refs = []
    for leaf, ttype in zip(leaves, ttypes):
        if isinstance(leaf.value, reduce.Reduced):
            axes = tuple(leaf.value.kept)
            ref = MutableRef(leaf.name, ttype, axes)
            ref.write(leaf.value)
            planes[leaf.name] = Plane("accum", ttype, axes=axes)
        else:
            ref = MutableRef(
                leaf.name, ttype, broadcast=leaf.name in kind.output.broadcast
            )
            ref.write(leaf.value)
            planes[leaf.name] = Plane("mutable", ttype)
        refs.append(ref)
    return refs, _names(tree)


def _leaves(
    out: Any, shape: Any, hint: str | None, where: str, leaves: list[_Leaf]
) -> Any:
    """``out`` with every traced value replaced by a :class:`_Leaf`, named by
    the dict key or variable the static ``shape`` (``astpass.return_shape``)
    gives it."""
    kind = type(out)
    if kind is tuple or kind is list:
        kids = (
            shape[1]
            if isinstance(shape, tuple)
            and shape[0] == kind.__name__
            and len(shape[1]) == len(out)
            else (None,) * len(out)
        )
        return kind(_leaves(o, k, None, where, leaves) for o, k in zip(out, kids))
    if kind is dict:
        if not (
            isinstance(shape, tuple)
            and shape[0] == "dict"
            and dict(shape[1]).keys() == out.keys()
        ):
            raise HawkError(
                f"{where}: a returned dict is written in the return "
                'statement with string-literal keys (`return {"pos": p}`)'
            )
        named = dict(shape[1])
        return {k: _leaves(out[k], named[k], k, where, leaves) for k in out}
    if not isinstance(out, (Value, reduce.Reduced)):
        what = (
            "a class instance is not supported — return a value, a tuple/list, "
            "or a dict of them"
            if hasattr(out, "__dict__")
            else "the returned expression must depend on at least one parameter"
        )
        raise HawkError(
            f"{where}: the body returned {type(out).__name__} {out!r}, "
            f"not a traced value; {what}"
        )
    leaf = _Leaf(hint or (shape if isinstance(shape, str) else None), out)
    leaves.append(leaf)
    return leaf


def _names(tree: Any) -> Any:
    """``tree`` with each leaf replaced by its slot name."""
    if isinstance(tree, _Leaf):
        return tree.name
    if isinstance(tree, dict):
        return {k: _names(v) for k, v in tree.items()}
    return type(tree)(_names(v) for v in tree)


def _return_annotation(fn: Callable[..., Any], scope: dict[str, Any]) -> Any:
    ann = getattr(fn, "__annotations__", {}).get("return", inspect.Signature.empty)
    if isinstance(ann, str):
        try:
            return eval(ann, scope)  # the author's own annotation
        except Exception as exc:  # pragma: no cover - author error
            raise HawkError(
                f"kernel {fn.__name__!r}: the return annotation {ann!r} "
                f"does not resolve in the function's scope ({exc})"
            ) from exc
    return ann


def _spelled(ann: Any) -> str:
    """A return annotation as the author wrote it: payload types by name
    (``Scalar``, ``Vector[3]``), containers around them."""
    if isinstance(ann, _ir.TensorType):
        return spell(ann)
    org, args = typing.get_origin(ann), typing.get_args(ann)
    if org in (tuple, list, dict) and args:
        return f"{org.__name__}[{', '.join('...' if a is Ellipsis else _spelled(a) for a in args)}]"
    return getattr(ann, "__name__", repr(ann))


def _check_annotation(where: str, ann: Any, tree: Any, at: str) -> None:
    """Refuse a ``-> T`` the traced ``tree`` does not match: container kind,
    item count, then each leaf's type."""
    org = typing.get_origin(ann) or (ann if ann in (tuple, list, dict) else None)
    args = typing.get_args(ann)
    got = (
        spell(tree.value.ttype)
        if isinstance(tree, _Leaf)
        else f"a {type(tree).__name__}"
    )
    if org is None:
        if not isinstance(ann, _ir.TensorType):
            raise HawkError(
                f"{where}: `-> {_spelled(ann)}` is not a payload type "
                "(Scalar, Vector[W], ...) or a tuple/list/dict of them"
            )
        if not isinstance(tree, _Leaf) or tree.value.ttype != ann:
            raise HawkError(f"{where}: `-> {spell(ann)}`, but the return{at} is {got}")
        return
    if type(tree) is not org:
        raise HawkError(
            f"{where}: `-> {_spelled(ann)}` declares a {org.__name__}, but the "
            f"return{at} is {got}"
        )
    if org is dict:
        items = [
            (f"{at}[{k!r}]", v, args[1] if args else None) for k, v in tree.items()
        ]
    else:
        many = org is list or (len(args) == 2 and args[1] is Ellipsis)
        if args and not many and len(args) != len(tree):
            raise HawkError(
                f"{where}: `-> {_spelled(ann)}` declares {len(args)} items, but the "
                f"return{at} has {len(tree)}"
            )
        items = [
            (f"{at}[{i}]", v, (args[0] if many else args[i]) if args else None)
            for i, v in enumerate(tree)
        ]
    for loc, v, a in items:
        if a is not None:
            _check_annotation(where, a, v, loc)


def _own_declarations(
    fn: Callable[..., None], scope: dict[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    """A body's own annotated declarations and its parameter names, in
    signature order."""
    declared = {
        name: _annotation(fn, name, ann, scope)
        for name, ann in _annotations(fn).items()
    }
    own: dict[str, Any] = {}
    params: list[str] = []
    for name in inspect.signature(fn).parameters:
        if isinstance(declared.get(name), (Fields, Rows)):
            expanded = declared[name].arrays(name)
            clash = sorted(
                set(expanded) & (set(inspect.signature(fn).parameters) | set(own))
            )
            if clash:
                raise HawkError(
                    f"kernel {fn.__name__!r}: record {name!r} expands to {clash}, "
                    "which another parameter already names"
                )
            own.update(expanded)
            params.extend(expanded)
            continue
        params.append(name)
        if name in declared:
            own[name] = resolve(name, declared[name])
    return own, params


def _resolve_planes(
    fn: Callable[..., None],
    params: list[str],
    own: dict[str, Any],
    vocab: dict[str, Any],
    kind: Any,
) -> dict[str, Any]:
    """A parameter's declaration: its OWN annotation, or the kind's
    vocabulary entry — precedence is NOT "own wins". A vocabulary parameter
    carries no annotation, or one EQUAL to the vocabulary's; a parameter
    outside it must carry its own."""
    mismatched = [n for n in params if n in own and n in vocab and own[n] != vocab[n]]
    if mismatched:
        raise HawkError(
            f"kernel {fn.__name__!r}: parameter(s) {mismatched} carry an "
            f"annotation that disagrees with kind {kind.slug!r}'s vocabulary "
            "— a vocabulary parameter carries no annotation of its own, or one "
            "equal to the vocabulary's"
        )
    planes: dict[str, Any] = {}
    for name in params:
        if name in own:
            planes[name] = own[name]
        elif name in vocab:
            planes[name] = vocab[name]
    missing = [p for p in params if p not in planes]
    if missing:
        raise HawkError(
            f"kernel {fn.__name__!r}: parameter(s) {missing} carry no declaration — "
            "every parameter IS its vocabulary declaration. If it is a helper "
            "defined in this kernel's own module, it was traced as a kernel: "
            "move it to another module, or call it with traced values so it is inlined"
            + (
                f" or a member of kind {kind.slug!r}'s own vocabulary {sorted(vocab)}"
                if vocab
                else ""
            )
        )
    return planes


def _compensated_companion(
    kind: Any, planes: dict[str, Any], vocab: dict[str, Any], sinks: tuple[Any, ...]
) -> Any:
    """The sink that declares a compensated own-column target's companion plane
    (:func:`hawk.ext.compensated_target`'s own-column case), or ``None``
    for a non-compensated kind or the SCATTERED form.

    Refuses if the companion name collides with a parameter or vocabulary
    name — it belongs to the KIND, never the author."""
    from ..ext import compensated_target

    resolved = compensated_target(kind, sinks)
    if resolved is None:
        return None
    name, own_column = resolved
    if not own_column:
        return None
    comp = kind.sink.compensation
    if comp in planes or comp in vocab:
        raise HawkError(
            f"Kind({kind.slug!r}): the compensated companion {comp!r} collides "
            "with a parameter or vocabulary name — the companion is synthesised "
            "by the KIND for the own-column form and may not be declared by the "
            "author"
        )
    target_sink = next(s for s in sinks if s.field_text("name") == name)
    # A real Assign sink, shaped like an author's own Mutable commit (never
    # rendered: the library's writer skips `kind.sink.compensation`).
    # The dummy value is a structural zero of the target's rank — a bare
    # rank>=1 `Const` has no aether spelling, so it is splatted instead.
    ttype = _ir.type_of(target_sink)
    zero = _ir.const(target_sink.ctx, 0.0, _ir.TensorType((), ttype.dtype))
    value = zero if not ttype.shape else _ir.make("splat", (zero,), ttype.shape)
    return _ir.make_node("Assign", ttype, [value], name=comp)


def _zero_accumulate(name: str, like: Any) -> Any:
    """An accumulate of a zero into the plane ``name``, at the key and of the type of the sink ``like``."""
    ttype = _ir.type_of(like)
    zero = _ir.const(like.ctx, 0.0, _ir.TensorType((), ttype.dtype))
    return _ir.make_node(
        "Update",
        ttype,
        [zero, *like.operands[1:]],
        name=name,
        op="add",
        reduced=None,
        edge=like.field_text("edge"),
        axes=_ir.field_pairs(like, "axes"),
    )


def _scattered_companion(kind: Any, sinks: tuple[Any, ...]) -> tuple[Any, ...]:
    """``sinks`` plus the companion of a compensated SCATTERED target when no
    sink commits it yet: ``kind.sink.compensation`` accumulated at the target's
    own key, a zero never rendered (the library's writer skips it), so
    the kernel declares and binds the plane. How a ``vjp``'s ``bar_<p>`` scatter
    gets its ``bar_<p>_c``. A tagged sink tuple (``Derived``) keeps its tags."""
    from ..ext import compensated_target

    resolved = compensated_target(kind, sinks)
    if (
        resolved is None
        or resolved[1]
        or any(s.field_text("name") == kind.sink.compensation for s in sinks)
    ):
        return sinks
    target = next(s for s in sinks if s.field_text("name") == resolved[0])
    extra = _zero_accumulate(kind.sink.compensation, target)
    out = (*sinks, extra)
    if hasattr(sinks, "__dict__"):
        out = tuple.__new__(type(sinks), out)
        out.__dict__.update(vars(sinks))
    return out


def _with_group_bodies(sinks: tuple[Any, ...]) -> tuple[Any, ...]:
    """The kernel's sinks with each group replaced by the sinks of its body, as the library lists them: what a scan for
    the updates a kernel makes (their companion planes, their zero commits) must read, since a group is one sink."""
    return tuple(
        inner
        for s in sinks
        for inner in (_ir.group_body(s) if _ir.is_a(s, "group") else (s,))
    )


def _contract_companions(
    name: str, planes: dict[str, Any], sinks: tuple[Any, ...]
) -> tuple:
    """The correction plane of each ``contract="compensated"`` accumulate, named by :func:`~hawk.trace.decl.correction_name`,
    declared to correct that plane, and bound by a zero commit at the same key (the commit's correction
    lands there; the target writes it, not this sink). Declared like its plane.
    An accumulate in the body of a group has its companion and zero commit as one outside the group would, the commit
    beside the group."""
    sinks = _with_group_bodies(sinks)
    out: dict = {}
    for s in sinks:
        if _ir.compensates(s):
            comp = correction_name(s.field_text("name"))
            if (
                comp in planes
                and comp not in out
                and not any(
                    _ir.is_accumulate(c) and c.field_text("name") == comp for c in sinks
                )
            ):
                raise HawkError(
                    f"kernel {name!r}: {s.field_text('name')!r} is added under contract='compensated', "
                    f"whose correction lands in {comp!r}, which names a parameter; "
                    "rename the parameter"
                )
            out.setdefault(comp, []).append(_zero_accumulate(comp, s))
            planes[comp] = Plane(
                "accum",
                planes[s.field_text("name")].ttype,
                axes=planes[s.field_text("name")].axes,
                companion_of=s.field_text("name"),
            )
    return tuple(c for group in out.values() for c in group)


def trace_value(fn: Callable[..., Any], bindings: dict[str, Any]) -> Value:
    """Trace ``fn`` — a body that RETURNS one value and commits nothing — and
    return that value: how a host builds a kernel from an authored EXPRESSION
    (an event predicate, a loss term). ``bindings`` maps every parameter of
    ``fn`` to its declaration, so ``fn`` needs no annotations. The body must
    end with ``return <expr>``.
    """
    with trace_context(_ir.new_context()):
        params = list(inspect.signature(fn).parameters)
        missing = [p for p in params if p not in bindings]
        extra = [n for n in bindings if n not in params]
        if missing or extra:
            raise HawkError(
                f"trace_value({fn.__name__!r}): bindings must name every parameter "
                f"exactly; missing {missing}, not a parameter {extra}"
            )
        planes = {name: resolve(name, decl) for name, decl in bindings.items()}
        sinks = [n for n in params if _is_sink(planes[n])]
        if sinks:
            raise HawkError(
                f"trace_value({fn.__name__!r}): {sinks} declare an output; a traced "
                "value commits nothing — return the value and commit it in the kernel "
                "that uses it"
            )
        args = {name: _bind(name, planes[name]) for name in params}
        traced = _retrace(
            fn, _scope(fn, {}), frozenset(), frozenset(), returns_value=True
        )[0]
        out = _call(traced, fn, args)
        if not isinstance(out, Value):
            raise HawkError(
                f"trace_value({fn.__name__!r}): the body returned {type(out).__name__} "
                f"{out!r}, not a traced value; the returned expression must depend on "
                "at least one parameter"
            )
        return out


def _call(
    traced: Callable[..., Any], fn: Callable[..., Any], args: dict[str, Any]
) -> Any:
    """Call the re-traced body by parameter KIND: positional parameters
    positionally, keyword-only ones by name. The slot order is the traced walk's,
    so how a parameter is passed never changes the artifact."""
    positional, keyword = [], {}
    for name, p in inspect.signature(fn).parameters.items():
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            raise HawkError(
                f"{fn.__name__!r}: *{name} / **{name} cannot be traced — every "
                "parameter is one declared array"
            )
        if p.kind is p.KEYWORD_ONLY:
            keyword[name] = args[name]
        else:
            positional.append(args[name])
    return traced(*positional, **keyword)


def _call_finishing(
    traced: Callable[..., Any], fn: Callable[..., Any], args: dict[str, Any]
) -> Any:
    """:func:`_call`, with a finish refusal raised mid-body re-raised NAMING
    the kernel (the body runs before the refusal knows which kernel it is in)."""
    try:
        return _call(traced, fn, args)
    except _FinishRefusal as exc:
        raise HawkError(f"kernel {fn.__name__!r}: {exc}") from None


def _finish_names(params: list[str], planes: dict[str, Any]) -> frozenset[str]:
    """The parameters a body may FINISH: every ``Terminated`` it declares."""
    return frozenset(
        n
        for n in params
        if isinstance(planes[n], Plane) and planes[n].form == "terminated"
    )


def _finished(
    name: str,
    params: list[str],
    args: dict[str, Any],
    finishes: frozenset[str],
    kind: Any,
) -> tuple[Any, ...]:
    """The kernel's ``Finish`` sinks, refusing a mask its
    kind's guard does not gate on (a finished sample the guard never skips
    would run again on the next launch and count twice) and a second finished
    mask (the counter and the description's ``finish`` name ONE)."""
    out: list[Any] = []
    for p in params:
        if p not in finishes:
            continue
        committed = args[p].sinks
        if not committed:
            continue
        if p not in kind.guard.names:
            raise HawkError(
                f"kernel {name!r}: finishes the mask {p!r}, which kind "
                f"{kind.slug!r}'s guard does not gate on "
                f"({list(kind.guard.names)}); a kernel finishes only a mask its "
                "guard skips"
            )
        out.extend(committed)
    if len(out) > 1:
        raise HawkError(
            f"kernel {name!r}: finishes {len(out)} masks "
            f"({[s.field_text('name') for s in out]}); a kernel finishes its sample through ONE"
        )
    return tuple(out)


def _declared(planes: dict[str, Any]) -> tuple:
    """The slots a DECLARATION binds whether or not the body reads them.

    Today exactly one form: the reserved ``terminated`` MASK. The guard seam
    gates on it, so it must be a slot of the kernel's ``arg_spec`` even in a
    body that never names it."""
    return tuple(
        _ir.Slot(role_of(p), name, p.ttype)
        for name, p in planes.items()
        if isinstance(p, Plane) and p.form == "terminated"
    )


def correction_slots(
    planes: dict[str, Any], companions: dict[str, str], sinks: tuple[Any, ...]
) -> list:
    """``[(slot, axes)]`` of the correction arrays a kernel declares, each slot stating the array it corrects: those its arrays
    state (a traced kernel's), and those of the gradients a derivative compensates (``companions``), whose type and axes are
    those of their zero commit among ``sinks``."""
    out = [
        (_ir.Slot("plane_out", name, p.ttype, p.companion_of, tuple(p.axes)), p.axes)
        for name, p in planes.items()
        if isinstance(p, Plane) and p.companion_of
    ]
    if companions:
        commits = {
            s.field_text("name"): s
            for s in _with_group_bodies(sinks)
            if _ir.is_accumulate(s)
        }
        out += [
            (
                _ir.Slot(
                    "plane_out",
                    name,
                    _ir.type_of(commits[name]),
                    corrected,
                    tuple(_ir.field_pairs(commits[name], "axes")),
                ),
                _ir.field_pairs(commits[name], "axes"),
            )
            for name, corrected in companions.items()
        ]
    return out


def correction_declarations(owner: Any) -> tuple:
    """The slots that state the correction arrays of ``owner`` (a kernel, a chain or a derivative), for a walk over its sinks to
    check: a compensated accumulate whose correction array is not among them is refused."""
    sinks = tuple(getattr(owner, "sinks", owner))
    found = correction_slots(
        getattr(owner, "arrays", None) or {},
        getattr(owner, "companions", None) or {},
        sinks,
    )
    return tuple(slot for slot, _ in found)


def _is_sink(plane: Plane | _ir.Quantity) -> bool:
    return isinstance(plane, Plane) and plane.form in _SINK_FORMS


def _annotations(fn: Callable[..., None]) -> dict[str, Any]:
    return {
        k: v for k, v in getattr(fn, "__annotations__", {}).items() if k != "return"
    }


def _annotation(
    fn: Callable[..., None], name: str, ann: Any, scope: dict[str, Any]
) -> Any:
    """A string annotation (``from __future__ import annotations``) is resolved
    in the function's own scope; anything else is already the declaration."""
    if not isinstance(ann, str):
        return ann
    try:
        return eval(ann, scope)  # the author's own annotation
    except Exception as exc:  # pragma: no cover - author error
        raise HawkError(
            f"kernel {fn.__name__!r}: parameter {name!r}'s annotation {ann!r} does "
            f"not resolve in the function's scope ({exc})"
        ) from exc


def _defining_frame(fn: Callable[..., None]) -> Any:
    """The frame that executed the ``def`` (or ``lambda``) producing ``fn``:
    walk OUTWARD from this call, stopping at the first frame whose OWN code
    embeds ``fn.__code__`` as a literal constant (what a nested ``def`` leaves
    in its enclosing scope's ``co_consts``), skipping decorator-wrapper
    frames. ``None`` if no such frame is reachable — the caller falls back to
    globals + closure only.

    THE ONE PLACE hawk touches the call stack."""
    frame = sys._getframe(1)
    while frame is not None:
        if fn.__code__ in frame.f_code.co_consts:
            return frame
        frame = frame.f_back
    return None


def _scope(fn: Callable[..., None], defining: dict[str, Any]) -> dict[str, Any]:
    """The function's globals, the locals of the scope it is DEFINED in and its
    closure cells — so a kernel defined inside another function sees the names
    its body reads, and a declaration held in a local still resolves when
    ``from __future__ import annotations`` makes the annotation a string."""
    scope = dict(fn.__globals__)
    scope.update(defining)
    cells = fn.__closure__ or ()
    for name, cell in zip(fn.__code__.co_freevars, cells):
        try:
            scope[name] = cell.cell_contents
        except ValueError:  # pragma: no cover - unbound cell
            pass
    return scope


def _group_views(planes: dict[str, Any], args: dict[str, Any]) -> dict[str, Any]:
    """The body's view of each ``Fields`` and ``Rows`` parameter: the traced planes it expanded to."""
    fields: dict[str, dict[str, Any]] = {}
    forms: dict[str, str] = {}
    for name, plane in planes.items():
        if isinstance(plane, Plane) and plane.group:
            parameter, field, form = plane.group
            fields.setdefault(parameter, {})[field] = args[name]
            forms[parameter] = form
    return {
        parameter: RowsView(parameter, **traced)
        if forms[parameter] == "rows"
        else RecordView(parameter, traced)
        for parameter, traced in fields.items()
    }


def _bind(name: str, plane: Plane | _ir.Quantity, broadcast: bool = False) -> Any:
    """The traced argument one declaration binds to (its leaves live in the context being traced). ``broadcast`` states
    the output a kind keeps per sample (:class:`hawk.ext.Output`): a ``Mutable`` then repeats a whole reduction in every sample."""
    context = current_context()
    if isinstance(plane, _ir.Quantity):
        return plane.read_with(context, Value)
    role = role_of(plane)
    if plane.grid:
        return SampleAxes(plane.grid)
    if plane.form == "mutable":
        return MutableRef(name, plane.ttype, plane.axes, broadcast=broadcast)
    if plane.form == "wide_out":
        return WideOutRef(name, plane.ttype, plane.axes)
    if plane.form == "terminated":
        return TerminatedRef(_ir.leaf(context, "terminated", role, name, plane.ttype))
    if plane.shared and plane.ttype.shape:
        # Param[Vector[W]] / Param[Matrix[R,C]]: one value, read cell by cell from its plane
        return SharedValue(name, plane.shared, plane.axes)
    if plane.form in ("table", "wide"):
        # one READ form for both roles: pins `lookup` and `wide_in` to the
        # same 32-byte ScalarHandle, so the access is the at(expr) either way.
        return TableRef(name, plane.ttype, role=role, axes=plane.axes)
    if plane.ttype == INDEX and role == "plane_in":
        return Value(
            widened(
                _ir.leaf(
                    context, _LEAF_KIND[role], role, name, INDEX32, sorted=plane.sorted
                )
            )
        )
    return Value(
        _ir.leaf(
            context, _LEAF_KIND[role], role, name, plane.ttype, sorted=plane.sorted
        )
    )


@functools.lru_cache(maxsize=512)
def _rewrite(
    name: str,
    source: str,
    first: int,
    filename: str,
    sink_names: frozenset[str],
    mutables: frozenset[str],
    returns_value: bool | None,
    finishes: frozenset[str],
) -> tuple[Any, bool, Any]:
    """The ``ast`` pass on one definition: parse, rewrite, compile. A pure
    function of exactly its arguments, so it is memoised on them: the source
    text (which holds every constant, name, default expression and annotation
    the rewrite reads), where it starts, its file name, and the sink, mutable
    and return declarations. Nothing else of the function object enters the
    rewrite (its closure cells, globals and default VALUES reach the body only
    through the scope it is executed in), so a reloaded or edited definition
    has a new key and never meets a stale entry. A refusal raises and is never
    stored. Gives ``(code, whether it returns, the static return shape)``; ``returns_value``
    ``None`` lets the body decide: it returns when some ``return`` carries a value."""
    tree = ast.parse(textwrap.dedent(source), filename=filename)
    ast.increment_lineno(tree, first - 1)
    fn_def = tree.body[0]
    if not isinstance(fn_def, ast.FunctionDef):
        raise HawkError(f"kernel {name!r}: only a `def` can be traced")
    returning = (
        returns_value if returns_value is not None else astpass.returns_a_value(fn_def)
    )
    final = astpass.final_return(fn_def)
    shape = (
        astpass.return_shape(final.value, filename)
        if returning and final is not None
        else None
    )
    rewritten = astpass.transform(
        fn_def, filename, sink_names, mutables, returning, finishes=finishes
    )
    module = ast.Module(body=[rewritten], type_ignores=[])
    return compile(module, filename, "exec"), returning, shape  # the author's body


def _retrace(
    fn: Callable[..., None],
    scope: dict[str, Any],
    sink_names: frozenset[str],
    mutables: frozenset[str],
    returns_value: bool | None = False,
    finishes: frozenset[str] = frozenset(),
) -> tuple[Callable[..., None], bool, Any]:
    """Parse, rewrite and re-materialise the body (the ``ast`` pass) — the
    transform runs once PER DEFINITION; the trace itself, below
    in :func:`kernel`, still runs on every call, since the values it produces
    differ per call. ``returns_value=None`` lets the body decide: it returns
    when its last statement is ``return <expr>``. Gives ``(function, whether
    it returns, the static shape of its return)``."""
    filename = inspect.getsourcefile(fn) or "<kernel>"
    source, first = _source_lines(fn)
    compiled, returning, shape = _rewrite(
        fn.__name__,
        "".join(source),
        first,
        filename,
        sink_names,
        mutables,
        returns_value,
        finishes,
    )
    helpers.install(scope)
    exec(compiled, scope)  # the author's rewritten body
    return scope[fn.__name__], returning, shape


def _source_lines(fn: Callable[..., None]) -> tuple[list[str], int]:
    """``inspect.getsourcelines(fn)``; the text of a kernel defined under
    ``python -c`` is lifted through :mod:`hawk.trace.flow`, and any other source
    that is not on disk is refused with the way out."""
    try:
        return inspect.getsourcelines(fn)
    except (OSError, TypeError):
        from . import flow

        if flow.lift_dash_c(fn):
            return inspect.getsourcelines(fn)
        raise HawkError(
            f"kernel {fn.__name__!r}: its source is not on disk (python -c with "
            "other code, exec, the REPL before Python 3.13) — hawk traces the "
            "source text. Put the kernel in a .py file, or use IPython / Jupyter, "
            "which keep cell sources; to define it from a string, run it with "
            "`hawk.trace.flow.exec_source(text, namespace)`, or register the text "
            "yourself: `linecache.cache[filename] = (len(text), None, "
            "text.splitlines(True), filename)` and compile under that filename"
        ) from None


def _collect(
    name: str,
    params: list[str],
    args: dict[str, Any],
    sink_names: frozenset[str],
    *,
    finishing: bool = False,
) -> tuple[Any, ...]:
    """The sink set, in PARAMETER order — the walk's declaration order."""
    sinks: list[Any] = []
    for p in params:
        if p not in sink_names:
            continue
        committed = args[p].sinks
        if not committed:
            raise HawkError(
                f"kernel {name!r}: the output {p!r} is declared but never committed "
                "— every declared sink must be written (an array this kernel only "
                "reads is an input — declare it Scalar/Vector[W])"
            )
        sinks.extend(
            k for k in committed if k not in sinks
        )  # a group is the sink of every output its scope commits
    if not sinks and not finishing:
        raise HawkError(
            f"kernel {name!r}: declares no output; a kernel commits through a "
            "Mutable / WideOut parameter"
        )
    return tuple(sinks)
