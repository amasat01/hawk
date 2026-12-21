# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Exact sensitivities at one located event: a block for a program that integrates for itself.

A program integrates ``x' = f(x, t, p)``, finds the time ``t*`` where an event condition ``g(x, t, p)`` changes sign,
may reset the state there, ``x+ = R(x-, t, p)``, and goes on with the rate ``f+``. Between events it carries the
derivatives of its state itself. At the event it needs the correction, which :func:`event_jvp` (forward) and
:func:`event_vjp` (its transpose) build as ONE ordinary kernel, to be called once per fired event, in time order.

With ``gdot = g_x . f- + g_t`` (the condition's rate along the incoming flow) the forward block computes, for tangents
``dot_x-``, ``dot_p`` on the incoming side::

    dot_t_event = -(g_x . dot_x- + g_t dot_t- + g_p . dot_p) / gdot
    dot_x+      = R_x dot_x- + R_t dot_t- + R_p dot_p + (R_x f- + R_t - f+) * dot_t_event

and the reverse block applies the transpose: with ``s = bar_x+ . (R_x f- + R_t - f+) + bar_t_event (+ bar_t+)``,
``bar_w = (R_w)^T bar_x+ - g_w^T * s / gdot`` for every differentiated input ``w``. No reset (``R`` the identity) and an
unchanged rate leave only the term of the moving event time; an event that ends the run (``f+ = 0``) is the total
derivative of the state at the event. The block never checks that ``g`` is zero at the state it is given: the event is
the caller's statement.

The block is stateless and per launch (nothing is carried); its tangent planes are named ``dot_<name>`` and its
cotangent planes ``bar_<name>``, the names the step derivatives of :mod:`hawk.diff.tape` carry across launches. The
condition and the reset are read through :func:`~hawk.diff.jvp` and :func:`~hawk.diff.vjp`, so every rule of the
derivative of a kernel applies unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

from .. import _ir
from ..errors import HawkError
from .event import _FLOAT, as_plain_reads, event_guard
from .tape import EVENT_ULPS
from .transform import ADJOINT_PREFIX, TANGENT_PREFIX, _single_step, jvp, vjp

__all__: list[str] = []  # spelled hawk.diff.event_jvp and hawk.diff.event_vjp

#: The planes the block names beside the tangents and cotangents of the state.
EVENT_TIME = "t_event"
GRAZING = "event_grazing"

_PRIMAL_G = "hawk_event_g"
_PRIMAL_R = "hawk_event_r"


class _Plan(NamedTuple):
    """Everything both directions share: the pieces of the formulas as expressions of plain plane reads."""

    name: str
    kind: Any
    #: the index width the condition's kernel states (``None``: its extents decide)
    index_width: int | None
    wrt: tuple
    states: tuple
    time: str | None
    #: ``dot_<input>`` leaves of the tangent of ``g`` and of each ``R_i`` (one tangent expression per body output)
    tangent_g: Any
    tangent_r: tuple
    #: the guard's rate ``gdot``, the jump ``R_x f- + R_t - f+`` per state, and the grazing flag
    gdot: Any
    jump: tuple
    grazing: Any
    guard: Any
    reset: tuple
    types: Mapping  # the type of every plane the condition and the reset read


def _refuse(name: str, text: str) -> HawkError:
    return HawkError(f"{name}: {text}")


def _leaves(roots: Sequence[Any]) -> dict:
    """The leaves under ``roots`` by plane name (the first of each)."""
    out: dict = {}
    for node in _ir.post_order(tuple(roots)):
        if _ir.is_a(node, "leaf"):
            out.setdefault(node.field_text("name"), node)
    return out


def _plane_leaf(ctx: Any, name: str, ttype: Any) -> Any:
    return _ir.leaf(ctx, "vocab_read", "plane_in", name, ttype)


def _assigned(kernel: Any, role: str, ctx: Any) -> dict:
    """The plane each ``Assign`` of ``kernel`` commits, mapped to its value as an expression of plain reads (a node
    of ``ctx``, the condition's document: every body is one expression graph)."""
    step = _single_step(kernel)
    sinks = [s for s in step.sinks if _ir.is_a(s, "assign")]
    others = [s for s in step.sinks if not _ir.is_a(s, "assign")]
    if others or not sinks:
        raise _refuse(
            step.name,
            f"the {role} must only commit planes (it commits none, or also finishes or stores); "
            "give a kernel of plain assignments",
        )
    values = _ir.adopt(ctx, as_plain_reads(tuple(s.operands[0] for s in sinks)))
    return {s.field_text("name"): v for s, v in zip(sinks, values)}


def _scalar_sum(node: Any) -> Any:
    """``node`` summed over its own components (itself when it is a scalar)."""
    return _ir.make("sum", (node,)) if _ir.type_of(node).shape else node


def _zero(like: Any) -> Any:
    return _ir.zero_like(like.ctx, _ir.type_of(like))


def _replace(roots: Sequence[Any], by_name: Mapping[str, Any]) -> tuple:
    """``roots`` with every leaf named in ``by_name`` replaced by that expression."""
    mapping = {
        n: by_name[n.field_text("name")]
        for n in _ir.post_order(tuple(roots))
        if _ir.is_a(n, "leaf") and n.field_text("name") in by_name
    }
    return _ir.substitute(tuple(roots), mapping) if mapping else tuple(roots)


def _carried(ctx: Any, name: str, ttype: Any) -> Any:
    """The value a plane holds at the start of the launch, for a plane the block also overwrites."""
    return _ir.leaf(ctx, "prior_read", "mutable", name, ttype)


def _sink(name: str, value: Any) -> Any:
    return _ir.make_node("Assign", _ir.type_of(value), [value], name=name)


def _rates(
    name: str,
    state: Mapping[str, str],
    types: Mapping,
    ctx: Any,
    kernel: Any,
    side: str,
) -> dict:
    """The rate of every state plane on one side: the value of ``kernel``'s commit when it is given, else a read of
    the rate plane named ``side`` (a plane the caller holds as numbers)."""
    if kernel is None:
        return {s: _plane_leaf(ctx, r + side, types[s]) for s, r in state.items()}
    committed = _assigned(kernel, "rate kernel", ctx)
    if set(committed) != set(state.values()):
        raise _refuse(
            name,
            f"the rate kernel {getattr(kernel, 'name', '?')!r} must commit exactly the rate planes named by "
            f"state= ({sorted(state.values())}), it commits {sorted(committed)}",
        )
    return {s: committed[r] for s, r in state.items()}


def _plan(
    condition: Any,
    state: Mapping[str, str],
    time: str | None,
    reset: Any,
    rate_switches: bool,
    rate_before: Any,
    rate_after: Any,
    wrt: Sequence[str] | None,
    name: str | None,
    form: str,
) -> _Plan:
    """The shared pieces of both directions; every refusal of the arguments is here."""
    label = name or f"{getattr(_single_step(condition), 'name', 'condition')}_{form}"
    if not state:
        raise _refuse(
            label,
            "state= names no plane; map each state plane to the plane holding its rate",
        )
    guard = event_guard(condition)
    if len(guard.guards) != 1:
        raise _refuse(
            label,
            f"the condition of {guard.kernel!r} has {len(guard.guards)} guards ({guard.rules}); one block per "
            "event: call it once per fired event, in time order",
        )
    (g,) = as_plain_reads(guard.guards)
    ctx = g.ctx
    resets = _assigned(reset, "reset", ctx) if reset is not None else {}
    stray = sorted(set(resets) - set(state))
    if stray:
        raise _refuse(
            label,
            f"the reset commits {stray}, which state= does not name; add them or drop them",
        )
    bodies = [g, *resets.values()]
    if rate_before is not None:
        bodies += list(_assigned(rate_before, "rate kernel", ctx).values())
    if rate_after is not None:
        bodies += list(_assigned(rate_after, "rate kernel", ctx).values())
    known = _leaves(bodies)
    types = {}
    for s in state:
        found = known.get(s)
        if found is None:
            raise _refuse(
                label,
                f"state plane {s!r} is declared by no body (condition, reset, rate kernels)",
            )
        types[s] = _ir.type_of(found)
    r_values = tuple(resets.get(s, _plane_leaf(ctx, s, types[s])) for s in state)
    reads = _leaves([g, *r_values])
    ptypes = {n: _ir.type_of(leaf) for n, leaf in reads.items()}
    real = {n for n, t in ptypes.items() if t.dtype in _FLOAT}
    wrt = tuple(sorted(real)) if wrt is None else tuple(wrt)
    unread = [w for w in wrt if w not in real]
    if unread:
        raise _refuse(
            label,
            f"wrt names {unread} are read by neither the condition nor the reset; its real inputs are {sorted(real)}",
        )
    if time is not None and time not in real:
        time = None
    switches = rate_switches or rate_after is not None
    f_before = _rates(
        label, state, types, ctx, rate_before, "_before" if switches else ""
    )
    f_after = (
        _rates(label, state, types, ctx, rate_after, "_after") if switches else f_before
    )

    primal = (
        _sink(_PRIMAL_G, g),
        *(_sink(f"{_PRIMAL_R}{i}", r) for i, r in enumerate(r_values)),
    )
    derived = jvp(primal)
    tangent_name = {
        primal_name: t
        for t, primal_name in derived.tangents.items()
        if primal_name in real
    }
    expressions = [s.operands[0] for s in derived]
    own = {t: _ir.zero_like(ctx, ptypes[n]) for n, t in tangent_name.items()}
    along = dict(f_before)
    if time is not None:
        along[time] = _ir.const(ctx, 1.0, ptypes[time])

    def directed(expression: Any, direction: Mapping[str, Any]) -> Any:
        by_name = dict(own)
        by_name.update(
            {tangent_name[n]: v for n, v in direction.items() if n in tangent_name}
        )
        return _replace((expression,), by_name)[0]

    kept = {tangent_name[n] for n in wrt}
    # the tangent of a state plane (or of the time) is read and overwritten by the block: the same plane in and out
    carried = {
        t: _carried(ctx, t, ptypes[n])
        for n, t in tangent_name.items()
        if t in kept and (n in state or n == time)
    }
    by_name = {t: z for t, z in own.items() if t not in kept} | carried
    tangent = [_replace((e,), by_name)[0] for e in expressions]
    gdot = directed(expressions[0], along)
    jump = tuple(
        _ir.make("sub", (directed(expressions[1 + i], along), f_after[s]))
        for i, s in enumerate(state)
    )
    terms = [directed(expressions[0], {n: v}) for n, v in along.items()]
    scale = None
    for t in terms:
        ulp = _ir.make("spacing", (_ir.make("abs", (t,)),))
        scale = ulp if scale is None else _ir.make("add", (scale, ulp))
    ulps = _ir.const(ctx, EVENT_ULPS, _ir.type_of(gdot))
    grazing = _ir.make("le", (_ir.make("abs", (gdot,)), _ir.make("mul", (ulps, scale))))
    kind = getattr(_single_step(condition), "kind", None)
    return _Plan(
        label,
        kind,
        getattr(_single_step(condition), "index_width", None),
        wrt,
        tuple(state),
        time,
        tangent[0],
        tuple(tangent[1:]),
        gdot,
        jump,
        grazing,
        g,
        r_values,
        ptypes,
    )


def _guarded(plan: _Plan, value: Any) -> Any:
    """``value``, or zero where the event grazes (the correction is singular there)."""
    return _ir.make_node(
        "Select", _ir.type_of(value), [plan.grazing, _zero(value), value]
    )


def _kernel(plan: _Plan, sinks: Sequence[Any]) -> Any:
    from ..trace.kernel import Kernel

    return Kernel(
        plan.name, tuple(sinks), {}, kind=plan.kind, index_width=plan.index_width
    )


def event_jvp(
    condition: Any,
    *,
    state: Mapping[str, str],
    time: str | None = None,
    reset: Any = None,
    rate_switches: bool = False,
    rate_before: Any = None,
    rate_after: Any = None,
    wrt: Sequence[str] | None = None,
    name: str | None = None,
) -> Any:
    """The forward correction at one event, as one kernel (see the module docstring for the formulas).

    ``condition`` is a kernel stating the event, ``terminated = <one comparison>``, read as
    :func:`~hawk.diff.event.event_guard` reads a stop rule; a condition with several guards is refused (one block
    per event). ``state`` maps each state plane to the plane holding its rate; ``time`` is the time plane (its rate
    is 1; ``None`` when neither the condition nor the reset reads it); ``reset`` is an optional kernel committing
    the state after the event (a state plane it does not commit is unchanged).

    The rates are read from the planes ``state`` names, or from ``<rate>_before`` and ``<rate>_after`` when
    ``rate_switches`` is true. ``rate_before=`` / ``rate_after=`` are kernels committing exactly those rate
    planes; given, the block evaluates them itself (their inputs join the block's) and reads no rate plane on that
    side; ``rate_after`` implies the rates switch. ``wrt`` names the differentiated inputs (default: every real
    input the condition and the reset read).

    The block reads ``dot_<name>`` for each ``wrt`` name and commits ``dot_<plane>`` after the event for every state
    plane (and the time plane when it is in ``wrt``: ``dot_<time>`` plus the event time's tangent),
    ``dot_t_event`` and ``event_grazing``. Where the condition's rate along the incoming flow is zero to within a few
    units in the last place the correction is singular: the block flags the sample in ``event_grazing`` and commits
    zero corrections there, so a caller must read the flag.

    Example::

        @hawk.kernel
        def floor(height: Scalar, terminated: Terminated):
            terminated = height <= 0.0

        @hawk.kernel
        def bounce(speed: Mutable[Scalar], restitution: Param):
            speed = -restitution * speed

        block = hawk.diff.event_jvp(floor, state={"height": "rate_height", "speed": "rate_speed"}, reset=bounce)
    """
    plan = _plan(
        condition,
        state,
        time,
        reset,
        rate_switches,
        rate_before,
        rate_after,
        wrt,
        name,
        "event_jvp",
    )
    t_event = _guarded(
        plan, _ir.make("div", (_ir.make("neg", (plan.tangent_g,)), plan.gdot))
    )
    sinks = [
        _sink(
            f"{TANGENT_PREFIX}_{s}",
            _ir.make(
                "add", (plan.tangent_r[i], _ir.make("mul", (plan.jump[i], t_event)))
            ),
        )
        for i, s in enumerate(plan.states)
    ]
    if plan.time is not None and plan.time in plan.wrt:
        before = _carried(
            plan.guard.ctx, f"{TANGENT_PREFIX}_{plan.time}", plan.types[plan.time]
        )
        sinks.append(
            _sink(f"{TANGENT_PREFIX}_{plan.time}", _ir.make("add", (before, t_event)))
        )
    sinks += [
        _sink(f"{TANGENT_PREFIX}_{EVENT_TIME}", t_event),
        _sink(GRAZING, plan.grazing),
    ]
    return _kernel(plan, sinks)


def event_vjp(
    condition: Any,
    *,
    state: Mapping[str, str],
    time: str | None = None,
    reset: Any = None,
    rate_switches: bool = False,
    rate_before: Any = None,
    rate_after: Any = None,
    wrt: Sequence[str] | None = None,
    name: str | None = None,
) -> Any:
    """The transpose of :func:`event_jvp` (same arguments), as one kernel.

    The block reads ``bar_<plane>`` (the cotangent of each state plane after the event, and of the time plane when it
    is in ``wrt``) and ``bar_t_event`` (the cotangent of the event time), and commits ``bar_<name>`` for every
    ``wrt`` name: the cotangent of that input before the event, in place for a state plane or the time plane, summed
    over the samples for a ``Param`` as any reverse derivative does. ``event_grazing`` is committed as in the forward
    block, with zero event-time contributions where it is set.
    """
    plan = _plan(
        condition,
        state,
        time,
        reset,
        rate_switches,
        rate_before,
        rate_after,
        wrt,
        name,
        "event_vjp",
    )
    ctx = plan.guard.ctx
    in_time = plan.time is not None and plan.time in plan.wrt

    def cotangent(plane: str) -> Any:
        make = _carried if plane in plan.wrt else _plane_leaf
        return make(ctx, f"{ADJOINT_PREFIX}_{plane}", plan.types[plane])

    seeds = {s: cotangent(s) for s in plan.states}
    if in_time:
        seeds[plan.time] = cotangent(plan.time)
    t_seed = _plane_leaf(ctx, f"{ADJOINT_PREFIX}_{EVENT_TIME}", _ir.type_of(plan.gdot))
    # s = bar_x+ . (R_x f- + R_t - f+) + bar_t_event (+ bar_t+): what the event time's cotangent collects
    pushed = t_seed
    for i, s in enumerate(plan.states):
        pushed = _ir.make(
            "add", (pushed, _scalar_sum(_ir.make("mul", (seeds[s], plan.jump[i]))))
        )
    if in_time:
        pushed = _ir.make("add", (pushed, seeds[plan.time]))
    through_time = _guarded(plan, _ir.make("div", (pushed, plan.gdot)))

    # the reverse of  sum_i bar_i . R_i - (s / gdot) * g  with the seeds and s / gdot held as inputs: its gradient with
    # respect to w is exactly bar_w; the placeholders are replaced by the real planes and by s / gdot afterwards
    placeholders = {f"hawk_event_cot_{s}": seeds[s] for s in seeds}
    held = _plane_leaf(ctx, "hawk_event_rate", _ir.type_of(plan.gdot))
    objective = _ir.make("mul", (held, plan.guard))
    objective = _ir.make("neg", (objective,))
    for i, s in enumerate(plan.states):
        slot = _plane_leaf(ctx, f"hawk_event_cot_{s}", plan.types[s])
        objective = _ir.make(
            "add", (objective, _scalar_sum(_ir.make("mul", (slot, plan.reset[i]))))
        )
    if in_time:
        slot = _plane_leaf(ctx, f"hawk_event_cot_{plan.time}", plan.types[plan.time])
        objective = _ir.make(
            "add",
            (
                objective,
                _ir.make(
                    "mul", (slot, _plane_leaf(ctx, plan.time, plan.types[plan.time]))
                ),
            ),
        )
    derived = vjp((_sink("hawk_event_objective", objective),), wrt=plan.wrt)
    (seed_plane,) = derived.cotangents
    leaves = _leaves([o for s in derived for o in s.operands])
    by_name = {**placeholders, "hawk_event_rate": through_time}
    by_name[seed_plane] = _ir.const(ctx, 1.0, _ir.type_of(plan.gdot))
    swapped = _ir.swap(
        tuple(derived), {leaf: by_name[n] for n, leaf in leaves.items() if n in by_name}
    )
    return _kernel(plan, [*swapped, _sink(GRAZING, plan.grazing)])
