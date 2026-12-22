# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The kernels a recorded run takes beside its primal, and what hawk states of each.

A step kernel that finishes its samples is recorded with its taping twin (:func:`~hawk.diff.tape.tape`) and the vjp of its
step (:func:`~hawk.diff.tape.step_vjp`); a kernel that takes a fixed ``K`` steps per launch also has the vjp of all ``K`` in one
launch. :func:`recording` makes them and states, for each, the facts only the differentiation knows: which of its slots is the
tape, the step counter and the switch of the tape, which primal slot every other slot is, and in which form (a value, a cotangent
arriving, a cotangent leaving, a gradient, a row of the tape). The build hands them to the library with the primal, which checks
them and writes the derived record of each unit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .. import _ir
from .event import GUARD_PREFIX, state_guard
from .transform import graph_vjp as _graph_vjp, jvp as _jvp, vjp as _vjp
from .tape import (
    APPLIED_STEPS,
    REFINED_SUFFIX,
    T0_SUFFIX,
    TAPE_ON,
    TAPE_PLANE,
    refine_entry,
    refine_plane_names,
    step_vjp,
    tape,
    taped_planes,
    tape_width,
)

__all__ = ["DerivedUnit", "graph_reverse_unit", "recording"]

#: The planes a derived unit holds that no link names: the tape and its switch, the step counter, the word of fused steps and the
#: finished counter the library owns.
_UNLINKED = (
    TAPE_PLANE,
    TAPE_ON,
    APPLIED_STEPS,
    _ir.FUSED_STEPS_PLANE,
    _ir.FINISHED_PLANE,
)


@dataclass(frozen=True)
class DerivedUnit:
    """One kernel of a recording: ``role`` is ``"tape"``, ``"tape_fused"``, ``"step_vjp"`` or ``"fused_vjp"``, ``kernel`` the
    kernel to build and ``facts`` what is stated of it (the members of the request's derived entry, by their request names).
    ``window`` is the steps a taping twin keeps, ``None`` for a vjp. ``events`` is ``"refine"`` for a unit of a refined run
    (its twin has the closed stop test and keeps one step), ``"step"`` for the units of a plain recorded run. ``over`` is the
    samples the unit runs when its primal reads a set: ``"primal"``, the primal's own set, which the runner makes (a taping twin);
    ``"listed"``, the samples the launch ran, which the caller listed (the vjp of a launch in a recorded graph); ``"picked"``, the
    samples the runner picks for each step, so the unit reads no set (the units a runner reverses with)."""

    role: str
    kernel: Any
    facts: dict
    window: int | None = None
    events: str = "step"
    over: str = "primal"


def _link(
    slot: str, what: str, form: str, of: str | None, reduced: bool = False
) -> dict:
    """One link of a derived unit's slot, in the request's words."""
    return {"slot": slot, "what": what, "form": form, "of": of, "reduced": reduced}


def _time_of(step: Any) -> str | None:
    """The name of the time plane of a kernel declaring ``time_step=``, else ``None``."""
    return step.time if getattr(step, "time_step", None) else None


def _twin_facts(step: Any, twin: Any, fused: bool) -> dict:
    """What is stated of a taping twin: its tape, its taped planes, the start copy of the time plane when the kernel has one, and
    one value link for every other slot."""
    taped = [
        {"plane": name, "rows": _ir.element_count(ttype)}
        for name, ttype in taped_planes(step)
    ]
    names = [name for _, name in _ir.arg_spec(twin.walk)]
    facts = {
        "tape": TAPE_PLANE,
        "tape_rows": tape_width(step),
        "taped": taped,
        "steps_slot": APPLIED_STEPS,
        "tape_on": TAPE_ON,
        "links": [],
    }
    time = _time_of(step)
    for name in names:
        if name in _UNLINKED:
            continue
        if time is not None and name == time + T0_SUFFIX:
            facts["time0"] = name
            facts["links"].append(_link(name, "Time0", "Value", time))
        else:
            facts["links"].append(_link(name, "PrimalSlot", "Value", name))
    if fused:
        facts["fused_steps"] = _ir.FUSED_STEPS_PLANE
    return facts


def _vjp_facts(primal: Any, step: Any, vjp: Any) -> dict:
    """What is stated of the vjp of a step: a cotangent arriving at a state plane, a cotangent leaving it, a gradient of any
    other differentiated input (summed over samples when the input is one uniform), a row of the tape for a taped state read, and
    a value for the rest. The step's ``next_values`` and the vjp's ``cotangents`` and ``gradients`` carry the pairing."""
    role_of = {name: role for role, name in _ir.arg_spec(primal.walk)}
    taped = {name for name, _ in taped_planes(step)}
    states = set(vjp.next_values.values())
    time = _time_of(step)
    links = []
    for _, name in _ir.arg_spec(vjp.walk):
        if name in vjp.cotangents:
            links.append(
                _link(
                    name,
                    "PrimalSlot",
                    "AdjointIn",
                    vjp.next_values[vjp.cotangents[name]],
                )
            )
        elif name in vjp.gradients:
            of = vjp.gradients[name]
            if time is not None and of == time + T0_SUFFIX:
                links.append(_link(name, "Time0", "Grad", time))
            elif of in states:
                links.append(_link(name, "PrimalSlot", "AdjointOut", of))
            else:
                links.append(
                    _link(
                        name, "PrimalSlot", "Grad", of, reduced=role_of[of] == "uniform"
                    )
                )
        elif name == APPLIED_STEPS:
            links.append(_link(name, "Steps", "Value", APPLIED_STEPS))
        elif name in taped:
            links.append(_link(name, "TapeRow", "Value", name))
        else:
            links.append(_link(name, "PrimalSlot", "Value", name))
    return {"links": links}


def _slots_of(sinks: tuple) -> tuple:
    """The ``(role, name)`` slots of the kernel over ``sinks``, in the order the library lists them."""
    from ..trace.kernel import Kernel

    return _ir.arg_spec(Kernel("derived", tuple(sinks), {}).walk)


def _refine_links(entry: Any, derived: Any, step: Any, beside: tuple = ()) -> list:
    """The links of a unit over ``entry`` (the refine entry as a plain kernel): every slot of the kernel made of ``beside`` and
    ``derived`` (its derivative in the partial step, or its vjp) in the request's words. The partial step, the time plane's start copy, the step size, the stop
    index and the guards are told apart by the names the entry states."""
    time, time_step = step.time or "t", step.time_step
    refine = refine_plane_names(step)
    taped = {name for name, _ in taped_planes(step)}
    states = {
        name[: -len(REFINED_SUFFIX)]
        for _, name in _ir.arg_spec(entry.walk)
        if name.endswith(REFINED_SUFFIX)
    }
    guards = {
        f"{GUARD_PREFIX}{i}"
        for i in range(
            sum(name.startswith(GUARD_PREFIX) for _, name in _ir.arg_spec(entry.walk))
        )
    }
    tangents = getattr(derived, "tangents", {})
    cotangents, gradients = (
        getattr(derived, "cotangents", {}),
        getattr(derived, "gradients", {}),
    )
    role_of = {
        name: kind for kind, name in _ir.arg_spec(step.walk)
    }  # a parameter of the step is summed over samples
    links = []
    for _, name in _slots_of(beside + tuple(derived)):
        base = tangents.get(name, name)
        if name in cotangents:
            out = cotangents[name]
            links.append(
                _link(name, "Guard", "AdjointIn", out[len(GUARD_PREFIX) :])
                if out in guards
                else _link(name, "Refined", "AdjointIn", out[: -len(REFINED_SUFFIX)])
            )
        elif name in gradients:
            of = gradients[name]
            if of == refine["tau"]:
                links.append(_link(name, "Tau", "Discard", None))
            elif of == refine["t0"]:
                links.append(_link(name, "Time0", "Grad", time))
            elif of == time_step:
                links.append(
                    _link(
                        name,
                        "TimeStep",
                        "Grad",
                        time_step,
                        reduced=role_of[of] == "uniform",
                    )
                )
            elif of in states:
                links.append(_link(name, "PrimalSlot", "AdjointOut", of))
            else:
                links.append(
                    _link(
                        name, "PrimalSlot", "Grad", of, reduced=role_of[of] == "uniform"
                    )
                )
        elif name in tangents:
            if base == refine["tau"]:
                links.append(_link(name, "Tau", "Seed", None))
            elif base in guards:
                links.append(_link(name, "Guard", "Dot", base[len(GUARD_PREFIX) :]))
            else:
                links.append(
                    _link(name, "Refined", "Dot", base[: -len(REFINED_SUFFIX)])
                )
        elif name in guards:
            links.append(_link(name, "Guard", "Value", name[len(GUARD_PREFIX) :]))
        elif name.endswith(REFINED_SUFFIX) and name[: -len(REFINED_SUFFIX)] in states:
            links.append(_link(name, "Refined", "Value", name[: -len(REFINED_SUFFIX)]))
        else:
            links.append(_entry_input_link(name, refine, time, time_step, taped))
    return links


def _entry_input_link(
    name: str, refine: dict, time: str, time_step: str, taped: set
) -> dict:
    """The link of a slot the refine entry reads: the partial step, the stop step's index, the start copy of the time plane,
    the accepted step size, a row of the tape for a taped state, and the primal's slot of that name for the rest."""
    if name == refine["tau"]:
        return _link(name, "Tau", "Value", None)
    if name == APPLIED_STEPS:
        return _link(name, "Steps", "Value", APPLIED_STEPS)
    if name == refine["t0"]:
        return _link(name, "Time0", "Value", time)
    if name == time_step:
        return _link(name, "TimeStep", "Value", time_step)
    return _link(name, "TapeRow" if name in taped else "PrimalSlot", "Value", name)


def _guard_vjp_links(guard_vjp: Any, step: Any) -> list:
    """The links of the vjp of the state guard: the state read at the located time, the cotangent arriving at each guard, and
    the gradient of each state (leaving) and of every other input."""
    states = {s.field_text("name") for s in step.sinks if _ir.is_a(s, "assign")}
    role_of = {name: kind for kind, name in _ir.arg_spec(step.walk)}
    links = []
    for _, name in _slots_of(tuple(guard_vjp)):
        if name in guard_vjp.cotangents:
            links.append(
                _link(
                    name,
                    "Guard",
                    "AdjointIn",
                    guard_vjp.cotangents[name][len(GUARD_PREFIX) :],
                )
            )
        elif name in guard_vjp.gradients:
            of = guard_vjp.gradients[name]
            links.append(
                _link(name, "Refined", "AdjointOut", of)
                if of in states
                else _link(
                    name, "PrimalSlot", "Grad", of, reduced=role_of[of] == "uniform"
                )
            )
        else:
            links.append(
                _link(
                    name, "Refined" if name in states else "PrimalSlot", "Value", name
                )
            )
    return links


def refine_recording(kernel: Any) -> tuple:
    """The kernels of a refined run of ``kernel`` (one declaring ``time_step=`` and a stop rule with a smooth crossing) and what
    is stated of each, as :class:`DerivedUnit` of ``events="refine"``: the taping twin with the closed stop test that keeps one
    step, the refine entry with its derivative in the partial step (``refine_newton``), the vjp of the state guard and the vjp of
    the refine entry. The refusals are those of :func:`~hawk.diff.tape.tape`, :func:`~hawk.diff.tape.refine_entry` and
    :func:`~hawk.diff.event.event_guard`."""
    from ..trace.kernel import Kernel

    step = getattr(kernel, "step", None) or getattr(kernel, "one_step", None) or kernel
    twin = tape(kernel, 1, events="refine")
    fused = step is not kernel
    # the refine kernels run over every sample, whatever the step's kind
    entry = Kernel(
        f"{step.name}_refine",
        tuple(refine_entry(kernel).sinks),
        {},
        index_width=kernel.index_width,
    )
    along_tau = _jvp(entry, wrt=(refine_plane_names(step)["tau"],))
    newton = Kernel(
        f"{step.name}_newton",
        tuple(entry.sinks) + tuple(along_tau),
        {},
        index_width=entry.index_width,
    )
    entry_vjp_sinks = _vjp(entry)
    entry_vjp = Kernel(
        f"{entry.name}_vjp", entry_vjp_sinks, index_width=entry.index_width
    )
    guard = Kernel(
        f"{step.name}_state_guard",
        tuple(state_guard(kernel).sinks),
        {},
        index_width=kernel.index_width,
    )
    guard_vjp_sinks = _vjp(guard)
    guard_vjp = Kernel(
        f"{guard.name}_vjp", guard_vjp_sinks, index_width=guard.index_width
    )
    return (
        DerivedUnit(
            "tape_fused" if fused else "tape",
            twin,
            _twin_facts(step, twin, fused),
            1,
            "refine",
        ),
        DerivedUnit(
            "refine_newton",
            newton,
            {"links": _refine_links(entry, along_tau, step, tuple(entry.sinks))},
            None,
            "refine",
            "picked",
        ),
        DerivedUnit(
            "state_guard_vjp",
            guard_vjp,
            {"links": _guard_vjp_links(guard_vjp_sinks, step)},
            None,
            "refine",
            "picked",
        ),
        DerivedUnit(
            "refine_vjp",
            entry_vjp,
            {"links": _refine_links(entry, entry_vjp_sinks, step)},
            None,
            "refine",
            "picked",
        ),
    )


def recording(kernel: Any, window: int, refine: bool = False) -> tuple:
    """The kernels of a recorded run of ``kernel`` and what is stated of each, as a tuple of :class:`DerivedUnit`: the taping
    twin that keeps ``window`` steps, the vjp of one step, and, for a kernel that takes a fixed ``K`` steps per launch, the vjp of
    ``K`` steps in one launch. With ``refine`` the units of a refined run follow (:func:`refine_recording`).

    A kernel declaring ``time_step=`` has the start copy of its time array in the twin (a ``Time0`` value link) and its gradient
    in the vjp (a ``Time0`` gradient link, which the library adds to the gradient of the time array). The refusals are
    :func:`~hawk.diff.tape.tape`'s and :func:`~hawk.diff.tape.step_vjp`'s."""
    from ..trace.kernel import Kernel
    from ..trace.steps import _fused_steps_of

    step = getattr(kernel, "step", None) or getattr(kernel, "one_step", None) or kernel
    twin = tape(kernel, window)
    fused = step is not kernel
    units = [
        DerivedUnit(
            "tape_fused" if fused else "tape",
            twin,
            _twin_facts(step, twin, fused),
            window,
        )
    ]
    vjp = Kernel(
        f"{kernel.name}_step_vjp", step_vjp(kernel), index_width=kernel.index_width
    )
    units.append(
        DerivedUnit("step_vjp", vjp, _vjp_facts(kernel, step, vjp), over="picked")
    )
    if _fused_steps_of(kernel) is not None:
        many = Kernel(
            f"{kernel.name}_fused_vjp",
            step_vjp(kernel, steps_reverse="fused"),
            index_width=kernel.index_width,
        )
        units.append(
            DerivedUnit(
                "fused_vjp", many, _vjp_facts(kernel, step, many), over="picked"
            )
        )
    return tuple(units) + (refine_recording(kernel) if refine else ())


def graph_reverse_unit(kernel: Any) -> DerivedUnit | None:
    """The vjp of ``kernel`` and what is stated of it, for a launch of the kernel in a graph that is reversed; ``None`` for a kernel
    that writes no float array (a counter, a flag) or reads none through an array, through which no gradient flows.

    The unit takes the kernel's own arrays as values, the cotangent of each array the kernel writes, and writes the gradient of
    each float array it reads. A value passed by number (a ``Param``) has no array to write its gradient to: the unit writes one
    row per sample for it, linked ``reduced``, and the library sums the rows into the parameter's gradient when the reverse asks
    for it. A kernel that reads an array and writes it back, or a time step, is a step of a recorded run and is refused by
    :func:`~hawk.diff.transform.vjp`'s own reasons.
    """
    from ..trace.kernel import Kernel
    from .transform import _DIFFERENTIABLE

    if not any(_ir.type_of(sink).dtype in _DIFFERENTIABLE for sink in kernel.sinks):
        return None
    role_of = {name: role for role, name in _ir.arg_spec(kernel.walk)}
    wrt = tuple(_vjp(kernel).gradients.values())
    if not wrt:
        return None
    vjp = Kernel(
        f"{kernel.name}_vjp",
        _graph_vjp(kernel, wrt=wrt),
        index_width=kernel.index_width,
    )
    links = []
    finished = {
        ranked for ranked, _, makes in vjp.winner_planes.values() if not makes
    }  # the planes the primal run finished
    for _, name in _ir.arg_spec(vjp.walk):
        if name in vjp.cotangents:
            links.append(_link(name, "PrimalSlot", "AdjointIn", vjp.cotangents[name]))
        elif name in vjp.gradients:
            of = vjp.gradients[name]
            links.append(
                _link(name, "PrimalSlot", "Grad", of, reduced=role_of[of] == "uniform")
            )
        elif name in vjp.priors:
            links.append(_link(name, "PrimalSlot", "AdjointOut", vjp.priors[name]))
        elif name in finished:
            links.append(_link(name, "PrimalSlot", "Finished", name))
        elif (
            role_of.get(name) == "nsamples"
        ):  # the sample count is the runtime's: it passes it, and no link names it
            continue
        elif (
            name in role_of
        ):  # a plane of the vjp that is no slot of the kernel (a sum's companion) is the library's
            links.append(_link(name, "PrimalSlot", "Value", name))
    return DerivedUnit("step_vjp", vjp, {"links": links}, over="listed")
