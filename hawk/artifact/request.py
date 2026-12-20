# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The request one kernel sends to a lowering library, built from the kernel, the settings of the build and the machines the
libraries stated.

Every member is read from the objects the build holds; nothing is guessed from a record and nothing is retried. The members the
library defaults (a group of one, no planes, settings at their defaults) are left out, as the library's own writer leaves them
out. The machine answers travel as given. :func:`sinks_of` lists the nodes a request names; their
positions in the dump come from :func:`hawk._ir.dump_numbers`."""

from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType

from .. import _ir
from ..errors import HawkError
from ..ext import PLAIN, DEFAULT_GUARD, DATA_ONLY, DEFAULT_KIND, listed_lanes
from ..trace import steps as _steps
from ..trace.decl import Plane, role_of
from ..trace.kernel import _declared, correction_slots
from ..diff import Derived
from ..diff.tape import refine_plane_names, time_plane_names


def _camel(word: str) -> str:
    """``plane_in`` as ``PlaneIn``: the way the request spells a name of a closed set."""
    return "".join(part.capitalize() for part in word.split("_"))


def _slot(slot, axes=()) -> dict:
    """The request's spelling of a declared slot; ``axes`` are those of the plane the slot binds."""
    out = {
        "role": _camel(slot.role),
        "name": slot.name,
        "dtype": _camel(slot.ttype.dtype),
        "shape": list(slot.ttype.shape),
    }
    if slot.ttype.tag is not None:
        out["tag"] = slot.ttype.tag
    if axes:
        out["axes"] = _axes(axes)
    if slot.companion_of:
        out["companion_of"] = slot.companion_of
    return out


#: The request's spelling of the form of a grouped parameter.
_GROUP_FORMS = MappingProxyType({"record": "Record", "rows": "Rows"})


def _plane_facts(plane) -> dict:
    """The members a declared plane states for a binder only: whether it is a sorted index input, its notes and the parameter
    group it is a field of."""
    out = {}
    if plane.sorted:
        out["sorted"] = True
    if plane.meta:
        out["notes"] = dict(plane.meta)
    if plane.group:
        parameter, field, form = plane.group
        out["group"] = {
            "parameter": parameter,
            "field": field,
            "form": _GROUP_FORMS[form],
        }
    return out


def _refine(kernel) -> dict:
    """The request's ``refine`` member: the four planes of the refine entry of a kernel that declares a time step, bound or not,
    else nothing."""
    time = time_plane_names(kernel)
    if time is None:
        return {}
    return {
        "refine": {
            "time": time["plane"],
            "step": time["step"],
            **refine_plane_names(kernel),
        }
    }


def _stated(body, declared: list) -> list:
    """``declared`` with what the body's planes state for a binder (:func:`_plane_facts`), the index planes the walk binds
    (tagged ``index``)."""
    walk = body.walk
    held = {slot["name"]: slot for slot in declared}
    bound = {
        name: (role, _ir.slot_type(walk, role, name))
        for role, name in _ir.arg_spec(walk)
        if role in _ir.LEAF_ROLES
    }
    for name, (role, ttype) in bound.items():
        if ttype.tag == "index":
            held.setdefault(name, _slot(_ir.Slot(role, name, ttype)))
    planes = getattr(body, "planes", None) or {}
    for name, plane in planes.items():
        if isinstance(plane, Plane) and (facts := _plane_facts(plane)):
            held.setdefault(name, _slot(_ir.Slot(role_of(plane), name, plane.ttype)))
            held[name] = {**held[name], **facts}
    return list(held.values())


def _leaf_axes(walk) -> dict:
    """``{(role, name): the axes the walk's plane leaf states}`` for each plane with axes."""
    leaves = (n for n in _ir.walk_order(walk) if _ir.is_a(n, "leaf"))
    return {
        (n.field_text("role"), n.field_text("name")): _ir.field_pairs(n, "axes")
        for n in leaves
        if _ir.field_pairs(n, "axes")
    }


def _own_planes(walk, claims: dict) -> list:
    """The slots of the planes a kernel's winners (:attr:`~hawk.trace.kernel.Kernel.winner_planes`) are made of: the winner plane,
    which states the plane it ranks, and the plane it ranks. The run makes them, so each states the plane of the derivative whose
    extents it takes (``like``), unless the ranked plane is the caller's own: a plane the reverse of a recorded run reads as the run
    finished it. Every launch the kernel is cut into states a plane it makes as written, a launch that only reads one included,
    for the cut of a winner plane is checked against the plane it ranks."""
    made = {}
    for winners, (ranked, sized_by, makes) in claims.items():
        made[winners] = (sized_by, ranked)
        made[ranked] = (sized_by if makes else "", "")
    axes = _leaf_axes(walk)
    out = []
    for name, (sized_by, ranked) in made.items():
        roles = {
            role
            for role, bound in _ir.arg_spec(walk)
            if bound == name and role in _ir.LEAF_ROLES
        }
        roles |= {"plane_out"} if name in claims or sized_by else set()
        for role in sorted(roles):
            slot = _slot(
                _ir.Slot(role, name, _ir.slot_type(walk, role, name)),
                axes.get(("lookup", name), ()),
            )
            out.append(
                {
                    **slot,
                    **({"like": sized_by} if sized_by else {}),
                    **({"winner_of": ranked} if ranked else {}),
                }
            )
    return out


def _corrections(body) -> list:
    """The slots of the correction planes a body declares, each stating the plane it corrects."""
    found = correction_slots(
        getattr(body, "planes", None) or {},
        getattr(body, "companions", None) or {},
        body.sinks,
    )
    return [_slot(slot, axes) for slot, axes in found]


def _whole_sinks(body) -> list:
    """The slots of the sink planes a body binds with fewer dimensions than the kernel declares: the walk binds the payload and
    the named axes apart, and the slot states the plane's whole type (the payload shape, then the extent of every axis, in
    order) with no ``axes`` member, so the description splits payload from axes by the declared rank."""
    planes = getattr(body, "planes", None) or {}
    found = []
    for role, name in _ir.arg_spec(body.walk):
        plane = planes.get(name)
        if role != "plane_out" or not isinstance(plane, Plane):
            continue
        bound = _ir.slot_type(body.walk, role, name)
        if len(plane.ttype.shape) > len(bound.shape):
            found.append(
                _slot(_ir.Slot(role, name, replace(bound, shape=plane.ttype.shape)))
            )
    return found


def _mixes(body) -> tuple:
    """The branch-mix plane of each ``auto`` dispatch the body's walk binds."""
    bound = _ir.slot_of(body.walk)
    found = (("lookup", name) for name in _ir.mix_slots(body.walk).values())
    return tuple(
        _ir.Slot(role, name, _ir.slot_type(body.walk, role, name))
        for role, name in found
        if (role, name) in bound
    )


def _member(body, name: str, position: dict) -> dict:
    """A body of the request: the nodes it writes and how its walk is taken. A kernel declares its terminated planes and the
    branch-mix plane of each ``auto`` dispatch and the correction plane of each compensated add (the library derives the
    companion plane of a compensated sum over samples from the walk); a body with no planes of its own declares the slots its walk binds."""
    planes = getattr(body, "planes", None)
    if planes is not None:
        declared = [_slot(slot) for slot in _declared(planes)]
        declared += _whole_sinks(body)
        declared += [_slot(slot) for slot in _mixes(body)]
        declared += [
            {
                **_slot(_ir.Slot("plane_out", name, plane.ttype), plane.axes),
                "counts": plane.counts,
            }
            for name, plane in planes.items()
            if getattr(plane, "counts", "")
        ]
        declared += [
            {
                **_slot(_ir.Slot("plane_out", name, plane.ttype), plane.axes),
                "winner_of": plane.winner_of,
            }
            for name, plane in planes.items()
            if getattr(plane, "winner_of", "")
        ]
    else:
        axes = _leaf_axes(body.walk)
        declared = [
            _slot(
                _ir.Slot(role, slot, _ir.slot_type(body.walk, role, slot)),
                axes.get((role, slot), ()),
            )
            for role, slot in _ir.arg_spec(body.walk)
            if role in _ir.LEAF_ROLES
        ]
    declared += _corrections(body)
    declared = _stated(body, declared)
    claims = getattr(body, "winner_planes", None)
    if claims:
        own = _own_planes(body.walk, claims)
        declared = [
            s for s in declared if s["name"] not in {o["name"] for o in own}
        ] + own
    return {
        "name": name,
        "sinks": [position[sink] for sink in body.sinks],
        "declared": declared,
        "exempt": [_ir.FUSED_STEPS_PLANE],
    }


def _kind(kind) -> dict:
    """The kind of the kernel as the request states it; a policy of another form is refused."""
    guard = kind.guard
    if guard is DEFAULT_GUARD:
        out = "Default"
    elif guard is DATA_ONLY:
        out = "DataOnly"
    else:
        out = {"Masks": list(guard.names)}
    if kind.sink is PLAIN or (
        kind.sink.id == "plain" and kind.sink.compensation is None
    ):
        sink = "Plain"
    elif kind.sink.compensation is None:
        raise HawkError(
            f"kind {kind.slug!r}: a sink policy of another form ({kind.sink.id!r}) is not built"
        )
    else:
        sink = {
            "Compensated": {
                "plane": kind.sink.compensation,
                "output_names": list(kind.output.names),
                **(
                    {}
                    if kind.output.slot is None
                    else {"output_slot": kind.output.slot}
                ),
            }
        }
    return {
        "guard": out,
        "active_set": bool(guard.active_set),
        "sink": sink,
        "lanes": None
        if kind.samples is None
        else {"bits": kind.samples.bits, "prefix": kind.samples.prefix},
    }


def _axes(pairs) -> list:
    return [
        {
            **({} if label is None else {"label": label}),
            **({} if extent is None else {"extent": extent}),
        }
        for label, extent, *_ in pairs
    ]


def _table_payload(plane, pattern) -> dict:
    """The ``payload`` member of a broadcast row whose plane is a table: the extents of the table's own leading dimensions.

    A broadcast table is stored as (its own components, then the sample axes it varies along), so its dimensions beyond those
    sample axes are the payload: empty for a table of scalars. A plane that is not a table states none.
    """
    if not isinstance(plane, Plane) or plane.form != "table":
        return {}
    kept = sum(flag is True for flag in pattern)
    own = plane.axes[: max(len(plane.axes) - kept, 0)]
    return {"payload": [extent for _, extent, *_ in own]}


def _settings(settings) -> dict:
    """The settings of the build that differ from the library's defaults."""
    out = {}
    for key, value in (
        ("fold_form", settings.form),
        ("wide_form", settings.wide_form),
        ("linalg_form", settings.linalg_form),
    ):
        if value != "auto":
            out[key] = _camel(value)
    if settings.launch_bounds is not None:
        out["launch_bounds"] = [int(n) for n in settings.launch_bounds]
    if settings.fold_rows:
        out["fold_rows"] = settings.fold_rows
    if settings.warps != 1:
        out["warps"] = settings.warps
    if settings.team_threads:
        out["team_threads"] = settings.team_threads
    if settings.fast_entries:
        out["fast_entries"] = True
    if settings.auto_segmented_set:
        out["auto_segmented_set"] = True
    return out


def sinks_of(kernel) -> list:
    """Every node the kernel's request can name or the lowering reads: the sinks of the kernel, of its single step and of its
    members, and of theirs in turn."""
    out = list(kernel.sinks)
    one = getattr(kernel, "one_step", None)
    if one is not None:
        out += sinks_of(one)
    for member in getattr(kernel, "members", None) or ():
        if hasattr(member, "sinks") and hasattr(member, "walk"):
            out += sinks_of(member)
    return out


#: The request's spelling of each role of a derived unit.
_ROLE_WORDS = MappingProxyType(
    {
        "tape": "Tape",
        "tape_fused": "TapeFused",
        "step_vjp": "StepVjp",
        "fused_vjp": "FusedVjp",
        "refine_newton": "RefineNewton",
        "refine_vjp": "RefineVjp",
        "state_guard_vjp": "StateGuardVjp",
    }
)


def _part(kernel, *, settings, position: dict) -> dict:
    """The members of a kernel's request that belong to the kernel alone, which a derived kernel states for itself as well: its
    single step, group, planes, build settings, steps, sample space, shared planes and broadcast pattern."""
    out = {}
    one = getattr(kernel, "one_step", None)
    if one is not None:
        out["one_step"] = _member(one, one.name, position)
    if getattr(kernel, "group", 1) != 1:
        out["group"] = kernel.group
    planes = getattr(kernel, "planes", None) or {}
    if planes:
        out["planes"] = list(planes)
    out |= _refine(kernel)
    if getattr(kernel, "index_width", None) is not None:
        out["index_width"] = kernel.index_width
    stated = _settings(settings)
    if stated:
        out["settings"] = stated
    steps = getattr(kernel, "steps", None)
    if isinstance(steps, int) and steps >= 1:
        out["steps"] = steps
    elif steps == "auto":
        out["steps"], out["steps_max"] = "auto", _steps.AUTO_K_MAX
    lanes = _axes(
        getattr(kernel, "sample_space", ((None, None),))
    )  # the default the sidecar writer takes
    if lanes:
        out["lane_space"] = lanes
    shared = [n for n, p in planes.items() if isinstance(p, Plane) and p.shared]
    if shared:
        out["shared"] = shared
    bound = {name for _, name in _ir.arg_spec(kernel.walk)}
    broadcast = [
        {
            "plane": n,
            "axes": [flag is True for flag in pattern],
            **_table_payload(planes.get(n), pattern),
        }
        for plane, pattern in (getattr(kernel, "broadcast", None) or {}).items()
        for n in (plane, *(t for t, p in kernel.tangents.items() if p == plane))
        if n in bound
    ]
    if broadcast:
        out["broadcast"] = broadcast
    return out


def relations(kernel, names: set) -> list:
    """The rows of the request's ``relations``: every plane of ``names`` that is derived from another plane, with that plane's name
    (``of``: the primal of a cotangent is not bound by its reverse kernel) and how it is derived. A gradient accumulated at a lookup plane's indices is read as an adjoint of it."""
    walk = kernel.walk
    reads = {name for role, name in _ir.arg_spec(walk) if role in ("lookup", "wide_in")}
    writes = {name for role, name in _ir.arg_spec(walk) if role == "plane_out"}
    # a next value whose cotangent the kernel binds is stated though the kernel binds no plane of it: a step's reverse reads it
    seeded = set(kernel.cotangents.values())
    rows = {}
    for kind, derived in (
        ("tangent", kernel.tangents),
        ("cotangent", kernel.cotangents),
        ("next", kernel.next_values),
        ("gradient", kernel.gradients),
    ):
        for plane, of in derived.items():
            if plane in names or (kind == "next" and plane in seeded):
                rows[plane] = {
                    "plane": plane,
                    "of": of,
                    "kind": "adjoint_like"
                    if kind == "gradient" and plane in writes and of in reads
                    else kind,
                }
    return sorted(rows.values(), key=lambda row: row["plane"])


def _lanes(kernel) -> list:
    """The ``lanes`` of a fused entry as the request states them."""
    return [
        {
            "name": lane.name,
            "slots": [list(pair) for pair in lane.slots],
            "digest": lane.digest,
        }
        for lane in getattr(kernel, "lanes", None) or ()
    ]


def request(
    kernel,
    *,
    name: str,
    scalar: str,
    kind,
    settings,
    position: dict,
    exports_block: bool = True,
    derived=(),
    derivative=None,
    build=None,
) -> dict:
    """The request of ``kernel`` as a dict, stating no target (:func:`for_step` states it): ``name`` the unit name wanted, ``scalar``
    the scalar mode's name, ``kind`` the kind the kernel is built under, ``settings`` the :class:`hawk.build_settings.Settings` of
    the build, ``position`` the handle of each node (:func:`hawk._ir.dump_numbers`). The texts carry the
    self-check block of a library unit unless ``exports_block`` is false, which a build asks: its units are linked with the text of the
    set, which carries the block once. ``derived`` are the :class:`hawk.diff.recording.DerivedUnit` built with ``kernel`` in one
    library, each stated by its own kernel members and its facts. ``derivative`` is the kernel's tag as its primal's
    unit states it (:func:`hawk.artifact.derivative._per_kernel_derivative`), ``build`` the defines and block every
    unit build is asked."""
    kind = kind if kind is not None else DEFAULT_KIND
    members = getattr(kernel, "members", None)
    if members and hasattr(members[0], "sinks"):
        body = {"Chain": [_member(m, m.name, position) for m in members]}
    else:
        body = {"Plain": _member(kernel, name, position)}
    out = {
        "name": name,
        "scalar": _camel(scalar),
        "kind": _kind(kind),
        "body": body,
    }
    out |= _part(kernel, settings=settings, position=position)
    bound = {plane for _role, plane in _ir.arg_spec(kernel.walk)} | set(
        getattr(kernel, "planes", None) or ()
    )
    if rows := relations(kernel, bound):
        out["relations"] = rows
    if reads := sorted(kernel.reads_first):
        out["reads_first"] = reads
    if stores := sorted(
        {sink.field_text("name") for sink in sinks_of(kernel) if _ir.is_run_store(sink)}
    ):
        out["run_stores"] = stores
    if lanes := _lanes(kernel):
        out["lanes"] = lanes
    if derivative is not None:
        tag = {
            key: derivative[key]
            for key in ("kind", "wrt", "primal", "primal_unit", "jump", "steps_reverse")
            if derivative.get(key) is not None
        }
        out["derivative"] = {**tag, "kind": _camel(tag["kind"])}
    if build:
        out["build"] = build
    if derived:
        out["derived"] = [
            _derived_entry(unit, kind=kind, settings=settings, position=position)
            for unit in derived
        ]
    if not exports_block:
        out["exports_block"] = False
    return out


def for_step(
    request: dict, step: dict, machines: dict, writers: dict, peer=None
) -> dict:
    """``request`` as the backend of the plan step ``step`` is asked it: the step's target id, the machine answer of that target
    (``machines`` is ``{target id: answer}``, handed on unread but for the names it reserves), the ids of the targets that follow
    a leader, the writer record of each companion, a follower's leader among them (``writers`` is ``{target id: the text its
    library answered}``, handed on unread), and, for a step that follows, ``peer`` (the leader's answer's peer member) under the
    leader's id."""
    machine = machines[step["target"]]
    mine = {**request, "target": step["target"], "machine": machine}
    stated = machine.get("stated")
    if isinstance(stated, dict) and "reserved_names" in stated:
        mine["reserved_names"] = stated["reserved_names"]
    if step["follows"] is None and step["companions"]:
        mine["companions"] = list(step["companions"])
    if step["companions"]:
        mine["writers"] = {t: writers[t] for t in step["companions"]}
    if step["follows"] is not None:
        mine["peer"] = {step["follows"]: peer}
    return mine


def _unit_kind(unit, kind):
    """The kind a derived unit is built under, given its primal's ``kind``: with the set it runs (:attr:`DerivedUnit.over`)."""
    if unit.over == "primal" or (kind.samples is None and not kind.guard.active_set):
        return kind
    guard = replace(kind.guard, active_set=False)
    return replace(
        kind, samples=listed_lanes(kind) if unit.over == "listed" else None, guard=guard
    )


def _derived_entry(unit, *, kind, settings, position: dict) -> dict:
    """One entry of the request's ``derived`` list: the unit's own body and kernel members, its role and its facts, under the
    primal's kind, as far as the set it runs is concerned. A vjp states its derivative tag (the inputs it differentiates and its
    primal), and a unit of a refined run says so."""
    kind = _unit_kind(unit, kind)
    entry = {
        "member": _member(unit.kernel, unit.kernel.name, position),
        "role": _ROLE_WORDS[unit.role],
        "kind": _kind(kind),
    }
    sinks = unit.kernel.sinks
    if isinstance(sinks, Derived) and sinks.kind == "vjp" and sinks.primal is not None:
        entry["derivative"] = {
            "kind": _camel(sinks.kind),
            "wrt": list(sinks.wrt),
            "primal": sinks.primal,
        }
    if unit.events != "step":
        entry["events"] = _camel(unit.events)
    entry |= _part(unit.kernel, settings=settings, position=position)
    return entry | {
        key: value for key, value in unit.facts.items() if value is not None
    }
