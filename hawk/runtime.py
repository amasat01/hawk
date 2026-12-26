# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Loading a built kernel and running it over the runtime of the backend that serves the memory its arrays live in (host or
device, :mod:`hawk._place`): the one-call :func:`run`, and the :class:`BoundPlan` that :func:`hawk.plan` makes, which both end
in the same runtime calls.

hawk's part is what no target decides: it resolves an array's name to its slot from the kernel's description,
classifies each array's layout, infers and checks the sample count and refuses a wrong argument by name, all
the failures of one call together. Everything that runs is the library's, reached through one
:class:`_aerie.Door` (:meth:`hawk.backends.Backend._runtime_door`): the unit is loaded, each array is wrapped as an array,
a plan is made over the range, the arrays are bound and the plan is launched. The scratch arrays a kernel
owns (the finished counter, the active set of a runner's plans, the compensation companions, the rows of a sum over samples, the
arrays between the stages of a split kernel) are made and folded by the runtime, so no array library is needed
here.

Arrays are NumPy arrays or anything else that exports DLPack and the buffer protocol; the array is the caller's
memory, written in place. A plain buffer (``array.array``, ``bytes``) exports no DLPack and is refused by name.
Every bound argument is validated against the description's declaration before the runtime is called
(:meth:`LoadedKernel.arguments`, which :func:`run` and :meth:`hawk.plans.Plan.bind` both call): dtype is exact and fixed by role (every integer-valued role rides a 64-bit wire, and
``Terminated`` is always ``bool``), a per-sample array holds exactly ``n_samples`` samples, every array is
C-contiguous and a sink role's array writable, except a sample-major array whose transpose is C-contiguous,
which binds as that view (the rule is ``hawk._plane_layout``'s). A ``(w, w)`` array reads both ways and is refused unless
``layout="samples_first"``/``"samples_last"`` (per call) or ``hawk.samples_first(x)``/``hawk.samples_last(x)``
(per array, which wins) says which axis holds the samples.

The shape a caller passes and the shape the runtime is handed, by role (``w`` the declared width, ``P`` the payload axes the unit
states for the slot, ``N`` the samples; the runtime binds by the unit's declared shape):

==============================  ==========================================  ==================================
role                            the caller passes                           the runtime is handed
==============================  ==========================================  ==================================
per-sample array, scalar        ``(N,)``                                    ``(N,)`` as passed
per-sample array, width ``w``   ``(w, N)``, or ``(N, w)`` whose transpose   ``(*P, N)``: ``(w, N)``; a matrix
(``plane_in``, ``mutable``,     is contiguous; ``layout=`` / markers        payload ``(R, C)`` gets
``out``,                         settle ``N == w``                           ``(R, C, N)``; ``(N, w)`` as its
``terminated``)                                                              transpose view, no copy
one sample                      the head alone: ``()``, ``(w,)``            ``(*P, 1)``, a batch of one
a matrix read at sample indices   ``(R*C, m)`` compact                        ``(R, C, m)``
(``gather_mats``)
table (``lookup``)              any contiguous array; a shared parameter    as passed
                                in its declared shape
wide array (``wide_in``,        any contiguous array; a flat ``(W*N,)``     as passed, never reshaped (the
``plane_out``)                  holds element ``(e, c)`` at ``e*W + c``     runtime's handle takes its trailing
                                                                            extent)
cell of a sum over samples      ``(columns,)``, one value per column        one ``(1,)`` view per column slot
(``cells``)
zeroed scatter target           ``(*payload, *axes)`` as declared           as passed
uniform                         a Python number or a 0-d array              its number, converted by the library
==============================  ==========================================  ==================================

The library makes and the caller does not bind: the sample count, the finished counter, a dispatch group's branch counters, compensation arrays, a cell's rows and the arrays between the stages of a split kernel.

Threading. The runtime's context admits one calling thread at a time: a second thread calling while another is
inside the runtime waits for it and then runs, so threads may share one plan and each call returns its own correct result.
"""

from __future__ import annotations

import functools
import json
import math
import sys
import threading
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple, NoReturn

import _aerie

from . import _broadcast, _integers, _ir, _place, _sample_bind, backends
from ._bind_checks import (
    _PER_SAMPLE_ROLES,
    _check_adjoint_arg,
    _check_axes_arg,
    _check_bind,
    _n_from,
    _refuse_sample_count,
    extent_is_the_callers,
    made_by_a_call,
    narrow_index,
)
from ._place import Maker
from ._plane_layout import (
    _NO_CHOICE,
    MARK_ATTR,
    LayoutChoice,
    _native_extent,
    plane_layout,
    is_ndarray,
    is_real_number,
    number_as_cell,
    samples_last,
    split_marks,
)
from .errors import HawkError
from .retired import refuse_retired

__all__ = [
    "BoundPlan",
    "LoadedKernel",
    "PlaneStore",
    "check_scatter_status",
    "dispatch_costs",
    "steps_reverse_table",
]

#: The two planes a kernel built under ``Guard(active_set=True)`` reads: the live samples and their count. A plain plan
#: takes the caller's; a runner makes and compacts its own, and refuses a plan that holds the caller's.
ACTIVE_SET_PLANES = ("active_map", "active_count")


#: The door's role code of each derived unit a recorded run takes, by the word the description's ``derived`` records state it.
_DERIVED_ROLE_CODES = MappingProxyType(
    {
        "tape": _aerie.EG_DERIVED_TAPE,
        "tape_fused": _aerie.EG_DERIVED_TAPE_FUSED,
        "step_vjp": _aerie.EG_DERIVED_STEP_VJP,
        "fused_vjp": _aerie.EG_DERIVED_FUSED_VJP,
        "refine_newton": _aerie.EG_DERIVED_REFINE_NEWTON,
        "refine_vjp": _aerie.EG_DERIVED_REFINE_VJP,
        "state_guard_vjp": _aerie.EG_DERIVED_STATE_GUARD_VJP,
    }
)


#: The calls of a door that queue device work, by name. ``Graph.launch`` and :meth:`BoundPlan.launch` ask before they order
#: their stream, so a capture another library holds is not ended by the ordering.
_QUEUING_CALLS = frozenset(
    (
        "launch",
        "launch_block",
        "clear",
        "set_count",
        "copy",
        "compact",
        "scan",
        "reduce",
        "reorder",
        "order_by_key",
        "fft_run",
        "gemm_run",
        "run",
        "run_events",
        "reverse",
        "graph_reverse",
    )
)


def _through_door(call, *args, **kwargs):
    """Return ``call(*args, **kwargs)``; a refusal of the runtime (its own exception types) is raised as
    :class:`~hawk.errors.HawkError`, its reason as given. Any other exception, one a step of the user's raised included, passes
    unchanged. A call that queues device work is refused by name while another library's stream capture is open
    (:func:`~hawk._place.refuse_open_capture`)."""
    if getattr(call, "__name__", None) in _QUEUING_CALLS:
        door = getattr(call, "__self__", None)
        if door is not None:
            _place.refuse_open_capture(door)
    try:
        return call(*args, **kwargs)
    except (_aerie.NotWritten, _aerie.BadRequest, _aerie.Fault) as refusal:
        raise HawkError(str(refusal)) from refusal


def _number(value) -> bool | int | float:
    """The caller's uniform ``value`` as the Python number of its own kind: a NumPy scalar or a 0-d array gives its ``item()``.
    The backend converts it to the slot's type or refuses it by name."""
    return value if isinstance(value, (bool, int, float)) else value.item()


class _Arguments(NamedTuple):
    """One call's arguments, checked and ready to wrap: what :meth:`LoadedKernel.arguments` returns."""

    n_samples: int
    #: ``{name: the caller's value}``, the outputs the call made included; a marked array stays marked.
    given: dict
    #: ``{slot name: the array the slot's plane wraps}``.
    planes: dict
    #: ``{name: the number of a uniform}``.
    uniforms: dict
    #: ``{name: the caller's writable counter array}``, filled after each launch.
    counters: dict
    #: ``{label: extent}`` of the runtime axes the caller stated by label; a rebind states them again.
    extents: dict


class SlotFacts(NamedTuple):
    """One array slot a call binds, as the kernel declares it."""

    name: str
    index: int
    role: str
    width: int
    payload: tuple
    #: a per-sample plane whose native trailing extent is the sample count
    votes: bool
    #: a per-sample plane of several components, bound as the view its layout makes
    viewed: bool


class CellFacts(NamedTuple):
    """One cell a call binds by its own name: a kernel that reduces over samples writes ``columns`` values into it, and the
    unit binds one one-element array per column (``columns``, the slots of the column arrays in order)."""

    name: str
    width: int
    columns: tuple


class Held(NamedTuple):
    """The facts of a kernel a call never binds itself: the arrays the library makes or hawk fills, the names the body
    never reads (dropped), the jump seed a call may leave out (``0``) and whether the kernel reads the step word (one
    step, made once for each place). A made array is no slot of the program: a call that gives one, other than a
    counter, binds by the general path."""

    made: frozenset
    unused: frozenset
    seed: str | None
    step: bool


class CallState(NamedTuple):
    """What the steps of a bind thread, in order: the arrays to bind by name, the arrays the bound plan reports
    (:attr:`BoundPlan.arrays`), and the sample count."""

    arrays: dict
    given: dict
    n: int


class _Call(NamedTuple):
    """What one call states to the steps: whether its planes stay bound, whether it makes the outputs left out, the maker
    of its place and its table of answers."""

    keep: bool
    outputs: bool
    make: Maker
    asked: _place.Asked


class KernelProgram(NamedTuple):
    """What a bind of one kernel needs from its declaration, resolved once at load: the bind program.

    A call binds by it when ``general`` is ``None`` and the call states nothing the program leaves to the general path
    (:meth:`LoadedKernel.program_call`); a feature that transforms a call adds its step, in order."""

    #: every name a call may state
    names: frozenset
    #: the planes and cells a call may bind (every stage's, for a split kernel)
    bindable: frozenset
    #: the planes a call binds as given, the made ones and the cells' columns left out
    planes: tuple
    #: the cells a call binds by name (:class:`CellFacts`)
    cells: tuple
    #: the slot and name of each plane an accepted call binds, in order: :attr:`planes`, each cell's columns, the step word
    indices: list
    slot_names: tuple
    #: ``{name: cells}`` of each counter the library fills after a launch (the finished count, a group's branch counts)
    counters: dict
    #: the names a call gives a cell or a counter of the kernel by: the walk asks these after the planes
    by_name: tuple
    #: the planes the kernel only reads, which a Python number binds as a one-cell array on the general path
    read_only: frozenset
    #: ``{name: SlotFacts}`` of :attr:`planes`
    plane_named: dict
    #: ``{name: slot}`` of each uniform
    uniforms: dict
    outputs: tuple
    held: Held
    #: ``step(kernel, state, call) -> state``, run after the count; a step that returns ``None`` leaves the program
    steps: tuple
    #: whether a step changes a call that gives every plane (any step but the made outputs, or the step word)
    transforms: bool
    #: why the kernel binds only by the general path, else ``None``
    general: str | None
    #: what the declaration says of the kernel's samples (:class:`~hawk._sample_bind.SampleFacts`), which the samples step reads;
    #: ``None`` for a kernel with no ``Grid``, no runtime axis of its own and no index set
    samples: _sample_bind.SampleFacts | None
    #: whether a parameter is a ``Fields`` or ``Rows``, given by its own name and expanded by the records step
    records: bool
    #: the most samples the kernel's sample index holds
    most_samples: int
    #: whether the kernel declares inputs sorted by sample: the opt-in order check (``HAWK_CHECK_SORTED``) is hawk's alone
    sorted_inputs: bool


def _general_reason(kernel: LoadedKernel) -> str | None:
    """The feature that keeps ``kernel`` on the general path, by name, else ``None``."""
    declared = kernel.declared
    if declared.get("param_shapes"):
        return "shared"
    return None


def _narrowed(kernel: LoadedKernel, state: CallState, call: _Call) -> CallState:
    """The index step: a call that binds once narrows a 64-bit ``Index`` column whose values fit; a kept bind takes the
    planes as given, and the runtime refuses another width."""
    if call.keep:
        return state
    declared = kernel.declared
    return state._replace(
        arrays=narrow_index(
            declared["index_planes"], state.arrays, declared.get("kernel", "")
        )
    )


def _axes_checked(
    kernel: LoadedKernel, state: CallState, call: _Call
) -> CallState | None:
    """The axes step: a plane declared with named axes is held to them here, since the runtime checks only its element
    count; ``None`` (the general path words it) when one is not."""
    declared, errors = kernel.declared, []
    for name in declared["plane_axes"]:
        if name in state.arrays:
            _check_axes_arg(
                declared,
                name,
                state.arrays[name],
                state.arrays,
                state.n,
                errors,
                call.asked,
            )
    return None if errors else state


def _adjoints_checked(
    kernel: LoadedKernel, state: CallState, call: _Call
) -> CallState | None:
    """The adjoint step: the gradient of a lookup plane is scattered into by that plane's own index, so it holds as many
    elements as that plane; the runtime checks no plane against another, so this is checked here. ``None`` (the general path
    words it) when one holds fewer."""
    errors = []
    for name in kernel.declared["adjoint_like"]:
        if name in state.arrays:
            _check_adjoint_arg(
                kernel.declared,
                name,
                state.arrays[name],
                state.arrays,
                errors,
                call.asked,
            )
    return None if errors else state


def _made_outputs(kernel: LoadedKernel, state: CallState, call: _Call) -> CallState:
    """The made-planes step of a run: the outputs the caller left out, zeroed, in the place's memory."""
    if call.outputs and any(
        name not in state.arrays for name in kernel.program.outputs
    ):
        made = kernel._made_outputs(state.arrays, state.n, call.make, call.asked)
        # an output of several components is made marked samples-last: the plane is its array, read natively; a plane of a
        # Grid is bound as its flat view
        views = kernel._sample_views(made, call.make)
        return state._replace(
            arrays={
                **state.arrays,
                **{name: _place.unmarked(plane) for name, plane in views.items()},
            },
            given={**state.given, **made},
        )
    return state


def _made_counts(kernel: LoadedKernel, state: CallState, call: _Call) -> CallState:
    """The made-planes step of appended counts: the count planes the caller left out."""
    made = kernel._made_counts(state.arrays, call.make)
    return state._replace(
        arrays={**state.arrays, **made}, given={**state.given, **made}
    )


def _made_jump_cells(kernel: LoadedKernel, state: CallState, call: _Call) -> CallState:
    """The made-planes step of a ``jump=`` derivative: the report cells the caller left out."""
    made = kernel._made_jump_cells(state.arrays, call.make)
    return state._replace(
        arrays={**state.arrays, **made}, given={**state.given, **made}
    )


def _made_winners(kernel: LoadedKernel, state: CallState, call: _Call) -> CallState:
    """The made-planes step of winner samples: the winner planes the caller left out, each as large as its ranked plane."""
    made = kernel._made_winners(state.arrays, call.make, call.asked)
    return state._replace(
        arrays={**state.arrays, **made}, given={**state.given, **made}
    )


def _program_of(kernel: LoadedKernel) -> KernelProgram:
    """The bind program of ``kernel``, from its declaration and its slot table."""
    from .diff.jump import SEED  # the derivatives import this module

    declared = kernel.declared
    widths = declared.get("arg_shapes") or {}
    payloads = declared.get("slot_shapes") or {}
    compact = declared.get("gather_mats") or {}
    cell_specs = declared.get("cells") or {}
    made = frozenset(kernel._made | kernel._filled)
    columns = {
        cell: tuple(_ir.planes(cell, spec["columns"]))
        for cell, spec in cell_specs.items()
    }
    in_cells = {plane for planes in columns.values() for plane in planes}
    bindable = frozenset(
        _stage_names(kernel)
        if declared.get("stages")
        else {name for _, name in kernel.bind_spec} | set(cell_specs)
    )
    unused = frozenset(declared.get("unused_planes") or ()) - bindable
    planes = tuple(
        SlotFacts(
            name,
            kernel._slot_named[name],
            role,
            int(widths.get(name) or 1),
            tuple(payloads.get(name) or ()),
            role in _PER_SAMPLE_ROLES and name not in compact,
            role in _PER_SAMPLE_ROLES
            and (int(widths.get(name) or 1) != 1 or bool(payloads.get(name))),
        )
        for role, name in kernel.bind_spec
        if role not in ("uniform", "nsamples")
        and name not in made
        and name not in in_cells
        and name != _ir.FUSED_STEPS_PLANE
    )
    cells = tuple(
        CellFacts(
            cell,
            len(planes_of),
            tuple(kernel._slot_named[plane] for plane in planes_of),
        )
        for cell, planes_of in columns.items()
        if all(plane in kernel._slot_named for plane in planes_of)
    )
    step = (
        [kernel._slot_named[_ir.FUSED_STEPS_PLANE]]
        if _ir.FUSED_STEPS_PLANE in kernel._slot_named
        else []
    )
    counters = {kernel._FINISHED: 1}
    for entry in declared.get("dispatch", ()):
        if entry.get("mix") is not None:
            counters[entry["mix"]] = int(entry["K"])
    steps = []
    if declared.get("index_planes"):
        steps.append(_narrowed)
    steps.append(_made_outputs)
    if declared.get("plane_axes"):
        steps.append(_axes_checked)
    if declared.get("adjoint_like"):
        steps.append(_adjoints_checked)
    if declared.get("counts"):
        steps.append(_made_counts)
    if ((declared.get("derivative") or {}).get("jump") or {}).get("cells"):
        steps.append(_made_jump_cells)
    if declared.get("winners"):
        steps.append(_made_winners)
    samples = _sample_bind.sample_facts(declared, kernel.bind_spec, _PER_SAMPLE_ROLES)
    return KernelProgram(
        names=bindable | unused | (frozenset() if samples is None else samples.free),
        bindable=bindable,
        planes=planes,
        cells=cells,
        indices=[slot.index for slot in planes]
        + [index for cell in cells for index in cell.columns]
        + step,
        slot_names=tuple(slot.name for slot in planes)
        + tuple(plane for cell in cells for plane in columns[cell.name])
        + (_ir.FUSED_STEPS_PLANE,) * len(step),
        counters=counters,
        by_name=tuple(cell.name for cell in cells)
        + tuple(
            name
            for name in counters
            if name != kernel._FINISHED or name in kernel._slot_named
        ),
        read_only=frozenset(
            name for role, name in kernel.bind_spec if role == "plane_in"
        ),
        plane_named={slot.name: slot for slot in planes},
        uniforms={
            name: kernel._slot_named[name]
            for role, name in kernel.bind_spec
            if role == "uniform"
        },
        outputs=_outputs_of(kernel, made),
        held=Held(
            made=made,
            unused=unused,
            seed=SEED if SEED in kernel._slot_named else None,
            step=_ir.FUSED_STEPS_PLANE in kernel._slot_named,
        ),
        steps=tuple(steps),
        transforms=len(steps) > 1,
        general=_general_reason(kernel),
        most_samples=_integers.range_of(
            "i64"
            if declared.get("address_bytes", 4) * 8 == _integers.BITS["i64"]
            else "i32"
        )[1],
        sorted_inputs=bool(declared.get("sorted_inputs")),
        samples=samples,
        records=bool(declared.get("records") or declared.get("rows")),
    )


def _outputs_of(kernel: LoadedKernel, made: frozenset) -> tuple:
    """The names of the output planes a caller sees, in slot order: the sinks the library does not make (``made``), a cell
    by its own name (a cell of a kernel in stages is the caller's only when it binds it)."""
    cells = kernel.declared.get("cells") or {}
    rows = {
        plane
        for cell, spec in cells.items()
        for plane in _ir.planes(cell, spec["columns"])
    }
    named = [
        name
        for role, name in kernel.bind_spec
        if role in _ir.SINK_ROLES
        and name not in made
        and (name not in rows or name in cells)
    ]
    return tuple(
        dict.fromkeys(
            [*named, *(cell for cell in cells if not kernel.declared.get("stages"))]
        )
    )


def _cell_columns(
    kernel: str, cell: str, columns: int, value, asked: _place.Asked
) -> list:
    """The planes the unit binds for the cell ``cell`` of ``columns`` values given as ``value``: one one-element view per
    column, the array's own indexing, whatever library it comes from. Refuses, by name, a value of another size and one
    its library cannot view per column."""
    # a NumPy array states its shape itself; any other array is asked once
    numpy_array = type(value) is getattr(sys.modules.get("numpy"), "ndarray", None)
    shape = value.shape if numpy_array else tuple(asked.view(value).shape)
    held = math.prod(shape)
    if held != columns:
        raise HawkError(
            f"kernel {kernel!r}: the cell {cell!r} holds {held} value(s); it is one "
            f"value per column, {columns} here"
        )
    if columns == 1 and shape == (1,):
        return [value]  # the one-column cell of any array is its own one-element view
    # the runtime binds one one-element plane per column and takes no offset, so each column is the array's own view of
    # that element: its indexing, whatever library the array comes from
    try:
        column = value.reshape(-1)
        return [column[k : k + 1] for k in range(columns)]
    except (AttributeError, TypeError) as failure:
        raise HawkError(
            f"kernel {kernel!r}: the cell {cell!r} ({type(value).__name__}) cannot "
            f"be viewed per column: hawk reshapes it to one dimension and slices it, and its library "
            f"refuses ({failure})"
        ) from failure


def _offered(door, views: list, device: tuple) -> tuple:
    """``(arrays, stream)`` of the runtime call that binds ``views``, the caller's memory on ``device``: a NumPy array as it
    is, another library's through hawk's stand-in (:func:`~hawk._place.offered`), which makes its device current for the one
    export the runtime asks of it; the stream is the one :func:`~hawk._place.asked_stream` states for a hand-over."""
    stream = _place.asked_stream(door, device, _place.Export.HAND_OVER)
    if device == _place.HOST:
        ndarray = getattr(sys.modules.get("numpy"), "ndarray", None)
        return [
            view if type(view) is ndarray else _place.offered(view) for view in views
        ], stream
    return [_place.offered(view) for view in views], stream


#: what the door's one call of a bind raises when it refuses the call: its own sentences, and the call's own refusals
#: (two lengths, two places, counts that disagree, an object with no DLPack, a value that is no sequence)
_BIND_REFUSALS = (
    _aerie.NotWritten,
    _aerie.BadRequest,
    _aerie.Fault,
    ValueError,
    AttributeError,
    TypeError,
)


def _component_view(value, slot: SlotFacts) -> tuple | None:
    """``(plane, samples)`` of a NumPy array bound to the slot of several components ``slot``, read from its shape and
    order alone: ``(width, samples)`` is the plane itself, a Fortran-ordered ``(samples, width)`` its transpose, and a
    payload of several axes the reshape of either; ``None`` for any other form (the general path takes it)."""
    shape, width = value.shape, slot.width
    if len(shape) != 2:
        return None
    native, sample_major = shape[0] == width, shape[1] == width
    if native and not sample_major:
        plane = value
    elif sample_major and not native and value.flags.f_contiguous:
        plane = value.T
    else:
        return None
    if len(slot.payload) > 1:
        plane = plane.reshape(slot.payload + (plane.shape[1],))
    return plane, plane.shape[-1]


def _component_major(view, width: int, kind: str) -> bool:
    """Whether a plane of ``width`` components is ``(width, samples)`` as given (``native``) or as the transpose of a
    sample-major array (``view``): the two forms the program binds; any other goes to the general path."""
    shape = tuple(view.shape)
    return len(shape) == 2 and (
        (kind == "native" and shape[0] == width)
        or (kind == "view" and shape[1] == width)
    )


#: the Python values a plane is never bound from on the program path (a number becomes a cell on the general path)
_NOT_ARRAYS = (bool, int, float, complex, str, bytes, list, tuple, dict)


class ProgramCall(NamedTuple):
    """One call the kernel's program binds (:meth:`LoadedKernel.program_call`): where its arrays live, its sample count,
    the view of each array it binds in the program's order (:attr:`KernelProgram.slot_names`), its uniforms and its
    counters by name."""

    #: the place of the call's first array, which picks the door; the door refuses an array of another place
    device: tuple
    #: an array of the call's place, which names the library a made array is read by; ``None`` for NumPy's memory
    like: object
    #: the sample count hawk states (the caller's, or one a step settled); ``None``: the arrays at :attr:`votes` state it
    #: at the door call, which refuses counts that disagree
    n: int | None
    views: list
    #: the positions in :attr:`views` of the arrays whose leading extent is the sample count
    votes: list
    uniforms: dict
    #: ``{name: the caller's array}`` of the counters the library fills after each launch
    counters: dict
    #: the call's table of answers, made when an array is not NumPy's, else ``None``
    asked: _place.Asked | None
    #: whether the call gives every plane, cell and uniform and the kernel has no step that changes it: else the views
    #: are those of what was given, and :meth:`LoadedKernel.program_steps` completes the call
    complete: bool


def _place_of_value(value, ndarray, asked: _place.Asked) -> tuple | None:
    """Where ``value`` lives for the program, asked once (a NumPy array is host memory by NumPy's own statement); ``None``
    for a value that is no array or a marked array, which the general path takes."""
    if type(value) is ndarray:
        return _place.HOST
    if isinstance(value, _NOT_ARRAYS) or getattr(value, MARK_ATTR, None) is not None:
        return None
    return asked.device(value)


def _place_of_first(value, ndarray, asked: _place.Asked, device) -> tuple | None:
    """Where ``value`` lives for the program's runtime call: ``device``, the place of the call's first array, once there is one
    (the runtime refuses an array of another place, so none is asked here), else :func:`_place_of_value`; ``None`` for a value
    that is no array or a marked array, which the general path takes."""
    if device is None:
        return _place_of_value(value, ndarray, asked)
    if isinstance(value, _NOT_ARRAYS) or getattr(value, MARK_ATTR, None) is not None:
        return None
    return device


class LoadedKernel:
    """One built kernel: its description and its unit, loaded through the runtime of the backend the description says loads it.

    Construction is per kernel; it holds no bound arrays. :func:`hawk.plan` makes a plan over it, :func:`run` runs it once.
    """

    _FINISHED = _ir.FINISHED_PLANE

    def __init__(
        self, so_path, sidecar: dict, described: dict, door=None, target=None
    ) -> None:
        """Load the unit the description ``sidecar`` names from the library at ``so_path`` through ``door``, with the units of
        its stages; ``door`` defaults to the runtime of the backend the description says loads it. ``described`` is ``{unit
        name: description}`` of every unit of the build, from which the stages, the other units of a dispatch group and the
        derived units are read. Every fact the kernel holds is the unit as ``target`` describes it, by default the target
        ``door`` serves: a kernel bound over host arrays that a device's runtime makes again keeps its host form. The kernel
        on another runtime is :meth:`_on_runtime` that runtime."""
        self.path = Path(so_path)
        if door is None:
            door, target = _load_door(self.path, sidecar)
        elif target is None:
            target = _place.target_of(door.backend, sidecar["targets"])
        #: the one runtime this kernel talks to
        self._door = door
        #: the target whose form of the unit this kernel holds; ``None`` for a build with no target of the runtime's backend
        self.target = target
        #: the description as the build states it: its top level is the caller surface every target shares
        self._stated = sidecar
        #: ``{(door, target): this kernel on that runtime in that form}``, shared by the kernels :meth:`_on_runtime` makes of
        #: one load
        self._by_runtime = {(door, target): self}
        #: the unit as ``target`` sees it (:func:`hawk._place.as_target`): its slots, stages, scratch and digest are the ones
        #: that target's library runs. A build with no target of that backend leaves the top level, whose unit the runtime
        #: refuses by name when a plan is made of it there.
        self.sidecar = sidecar = (
            sidecar if target is None else _place.as_target(sidecar, target)
        )
        self._described = described
        self.arg_spec = tuple(tuple(pair) for pair in sidecar["arg_spec"])
        self.precision = sidecar["precision"]
        self._source = source = sidecar.get("source")
        #: the other units of the segmented dispatch group this unit is a branch of, as the target sees each; none for any
        #: other kernel
        members = self._members = [
            member if target is None else _place.as_target(member, target)
            for member in self._group_members(sidecar)
        ]
        #: the later stages of a split kernel, each on this kernel's door, which runs as the unit that lists its stages
        later = self._stages = _later_stages(
            self.path, sidecar, described, door, target
        )
        sidecars = [sidecar, *members, *(stage.sidecar for stage in later)]
        self.declared = (
            sidecar if source is None and not members else declared_over(sidecars)
        )
        #: the unit loaded through the door, which checks it
        self.unit = self._loaded_unit()
        #: the slot table of the loaded unit, in the library's own order: the one place that says which planes a unit has
        #: (a group's table holds the planes its members share, not the scratch each member makes for itself)
        self._slots = list(_through_door(self._door.unit_slot_names, self.unit))
        role_of = {}
        for record in sidecars:
            for pair in record["arg_spec"]:
                role_of.setdefault(pair[1], pair[0])
        #: the specification of the planes the unit takes: ``(role, name)`` per slot that has a role
        self.bind_spec = tuple(
            (role_of[name], name) for name in self._slots if name in role_of
        )
        self._slot_named = {name: i for i, name in enumerate(self._slots)}
        #: ``{(role, name): slot}``: a slot is the index of the plane in the unit's slot table.
        self.slot_of = {pair: self._slot_named[pair[1]] for pair in self.bind_spec}
        #: the names of the active map and count when the unit reads an active set the caller or a runner makes, else ()
        names = tuple(name for name in ACTIVE_SET_PLANES if name in self._slot_named)
        self.active_set = (
            ()
            if self.declared.get("launch", {}).get("index_set") is not None
            else names
        )
        #: the same names for a unit that reads them as a index set (a derivative of a kernel over an active set), else ()
        self.index_set = (
            names
            if self.declared.get("launch", {}).get("index_set") is not None
            else ()
        )
        self._one_step_words: dict = {}
        #: the names of the slots the loaded unit says its library makes; the caller need not bind them
        self._made = {
            self._slots[slot]
            for slot in _through_door(self._door.unit_made_slots, self.unit)
        }
        #: the cell planes of a kernel in stages that hawk makes zeroed when the caller binds none
        self._filled = _cells_hawk_fills(self.declared)
        #: what a bind of this kernel needs from its declaration, resolved once (:class:`KernelProgram`)
        self.program = _program_of(self)

    @property
    def derivative(self) -> MappingProxyType | None:
        """The derivative record of a kernel built as a derivative, read-only: its ``kind`` (``"vjp"`` or ``"jvp"``), the
        inputs ``wrt``, the ``primal`` kernel it is the derivative of, the ``primal_unit`` digest of the unit that kernel
        was built in when one is named, and the ``jump`` record of a ``jump=`` derivative, each as the description states
        it. ``primal_unit`` ``None`` means no unit is named: the primal is the unit of that name in the same build (the
        same key), if that build has one; it is never looked up elsewhere in a folder or the cache. ``None`` for a kernel
        that is no derivative."""
        record = self.sidecar.get("derivative")
        if record is None:
            return None
        return MappingProxyType(
            {
                **record,
                "kind": record["kind"].lower(),
                "primal_unit": record.get("primal_unit"),
            }
        )

    def _with_segmented_set(self) -> bool:
        """Whether this is the fused unit of an automatic dispatch group built with the units of its segmented form."""
        return any(
            entry.get("strategy") == "auto" and entry.get("group_units")
            for entry in self.sidecar.get("dispatch", ())
        )

    @property
    def surface(self) -> MappingProxyType:
        """The description's top level, read-only: the caller surface every target of the build shares. What a target's plan
        may state is read from the kernel on the runtime a call lands on, never from here."""
        return MappingProxyType(self._stated)

    def _on_runtime(self, door, target=None) -> LoadedKernel:
        """This kernel on ``door`` in the form of ``target``: the same unit loaded through that runtime, every fact read as that
        target describes the unit. ``target`` defaults to this kernel's own form on its own runtime and to the target ``door``
        serves on any other. Made once per runtime and form; ``self`` on its own."""
        if target is None:
            target = (
                self.target
                if door is self._door
                else _place.target_of(door.backend, self._stated["targets"])
            )
        held = self._by_runtime.get((door, target))
        if held is None:
            held = LoadedKernel(self.path, self._stated, self._described, door, target)
            held._by_runtime = self._by_runtime
            self._by_runtime[(door, target)] = held
        return held

    def _loaded_unit(self):
        """The unit loaded through the runtime: the group's other units and a split kernel's stages first, as its deps. A unit
        the library built for the other kind of memory is refused by the runtime, by name."""
        door = self._door
        # each member is loaded by the digest the target's own library states for it
        deps = [_load_unit(door, self.path, member) for member in self._members]
        if self._with_segmented_set():
            # the first branch plans the group over the other units, which the fused unit then names beside it
            deps = [
                _load_unit(door, self.path, self._members[0], deps=deps[1:]),
                *deps[1:],
            ]
        held = _load_unit(door, self.path, self.sidecar, deps=deps)
        source = self.sidecar.get("source")
        if source is not None:
            # a split kernel runs as the unit that lists its stages: the stage units are loaded first and named as its deps
            stages = [held, *(stage.unit for stage in self._stages)]
            held = _load_unit(
                door,
                self.path,
                {"kernel": source["name"], "digest": source["digest"]},
                deps=[*stages, *deps],
            )
        return held

    def derived_roles(
        self, steps_reverse: str = "per_step", events: str = "step", record: bool = True
    ) -> list:
        """The words of the derived units a run of this kernel takes, in the order :meth:`derived_units` loads them. A recorded run
        of ``events="step"`` takes the taping twin (the K-step one when the kernel takes other than one step per launch), the step
        vjp, and the K-step vjp for ``steps_reverse="fused"`` or, when the build has one, for ``"auto"`` (the library then chooses
        between the two). With ``events="refine"`` the twin is the refined run's, one more unit locates the stop and the vjp of
        the state guard follows; ``record`` adds the reverse's units, the step vjp and the vjp of the refine entry."""
        twin = (
            "tape" if self.sidecar.get("finish", {}).get("steps") == 1 else "tape_fused"
        )
        if events == "refine":
            return [
                twin,
                "refine_newton",
                "state_guard_vjp",
                *(["step_vjp", "refine_vjp"] if record else []),
            ]
        built = {record["role"] for record in self.sidecar.get("derived") or ()}
        many = steps_reverse == "fused" or (
            steps_reverse == "auto" and "fused_vjp" in built
        )
        return [twin, "step_vjp", *(["fused_vjp"] if many else [])]

    def _derived_records(self, roles, events: str = "step") -> list:
        """The description's ``derived`` records of ``roles``, in order, as the runtime's target states them (its plan states the
        digests of that target's library): the refined run's own units for ``events="refine"``, which share the step vjp with
        a plain recorded run. A role the build did not record is refused by name."""
        recorded = {
            (record["role"], record.get("events", "step")): record
            for record in self.sidecar.get("derived") or ()
        }
        wanted = [
            (role, events if events == "refine" and role != "step_vjp" else "step")
            for role in roles
        ]
        missing = [role for role, form in wanted if (role, form) not in recorded]
        if missing:
            what = (
                "the taping twin and the vjp of its step"
                if events == "step"
                else "the units of a refined run"
            )
            raise HawkError(
                f"{self.path.name}: its build records no derived unit for {missing}, which a run with events={events!r} "
                f"takes; the kernel's library must hold {what}, listed in the description's 'derived' (a kernel built "
                "with record=True that declares time_step= and a smooth stop rule holds them)"
            )
        return [recorded[key] for key in wanted]

    def recorded_window(self, events: str = "step") -> int:
        """The steps between the states a recorded run of this kernel keeps: the window its taping twin was built with, which the
        library takes as the one window of a recorded run."""
        (twin,) = self._derived_records(self.derived_roles(events=events)[:1], events)
        return int(twin["window"])

    def derived_units(self, roles, events: str = "step") -> list:
        """The units of ``roles`` (words of :meth:`derived_roles`) as ``(role code, unit)`` pairs, in order, each unit loaded
        through the runtime.

        The units are the ones the description's ``derived`` list names, ``{"role", "kernel", "digest"}`` each, loaded from this
        kernel's own library: the runtime takes a derived unit only from the library of its primal. Each is asked by the digest
        the description states for the runtime's target.
        """
        records = self._derived_records(roles, events)
        return [
            (_DERIVED_ROLE_CODES[role], _load_unit(self._door, self.path, record))
            for role, record in zip(roles, records)
        ]

    def graph_vjp(self):
        """The unit, loaded through the runtime, that reverses one launch of this kernel in a recorded graph, from this kernel's own
        library, or ``None`` when the build holds none (:func:`hawk.deploy` with ``reverse=True`` makes it). The library takes a
        vjp only from the library of its launch."""
        return self._graph_vjp_unit

    @functools.cached_property
    def _graph_vjp_unit(self):
        """:meth:`graph_vjp`, loaded at the first ask."""
        records = [
            record
            for record in self.sidecar.get("derived") or ()
            if record["role"] == "step_vjp"
        ]
        if not records:
            return None
        # a vjp of several units (cut into stages, or one per branch of a dispatch group) is loaded with the units it names
        vjp = self._described[records[0]["kernel"]]
        return LoadedKernel(
            self.path, vjp, self._described, self._door, self.target
        ).unit

    def gradient_names(self, events: str = "step") -> tuple:
        """The arrays a recorded run's reverse differentiates with respect to: the ``wrt`` of the step vjp's own description that are
        arrays of the kernel, and for a refined run those of the vjp of its refine entry too."""
        records = self._derived_records(
            ["step_vjp", *(["refine_vjp"] if events == "refine" else [])], events
        )
        wrt = {}
        for record in records:
            wrt |= dict.fromkeys(self._described[record["kernel"]]["derivative"]["wrt"])
        # the start copy of a time plane (a ``wrt`` of a time-stepped kernel) is no plane: its gradient joins the time plane's
        return tuple(name for name in wrt if name in self._slot_named)

    def _group_members(self, sidecar: dict) -> list:
        """The descriptions of the other units of the segmented dispatch group this unit is a branch of: its other branches and
        its selector, which the library plans together with it (the description's ``group_units`` names them). The fused unit of an
        automatic group built with its segmented set names the units of that set in the same way, and takes all of them."""
        members = []
        for entry in sidecar.get("dispatch", ()):
            group = entry.get("group_units") or ()
            if entry.get("strategy") == "auto" or any(
                member["name"] == sidecar["kernel"] for member in group
            ):
                members += [
                    self._described[member["name"]]
                    for member in group
                    if member["name"] != sidecar["kernel"]
                ]
        return members

    # -- per call ----------------------------------------------------------
    def arguments(
        self,
        arrays: dict,
        n_samples: int | None = None,
        layout: str | None = None,
        *,
        keep: bool,
        make: Maker,
        outputs: bool = False,
        running: bool = False,
        shown: dict | None = None,
        asked: _place.Asked | None = None,
    ) -> _Arguments:
        """Check ``arrays`` against the description and return what a plan wraps and binds.

        ``arrays`` maps an array's name to an array and a ``uniform``'s to a Python number. Refuses naming every failing
        argument, not just the first. A kernel that declares a ``Grid`` takes its runtime extent by label, and ``n_samples``
        is the count every per-sample array agrees on when it is not stated. The arrays stay the caller's memory.
        ``keep``: they stay bound after the call, so an ``int64`` column for an ``Index`` array is refused (a copy would stay
        behind when the caller changes the column); a call that binds once narrows one whose values fit.
        ``make`` makes, in the memory the arrays live in, every array the call needs and the caller left out.
        ``outputs``: an output array the caller left out is made, zeroed, in the shape and dtype the description declares.
        ``running``: the call runs its samples to done (a runner), so a ``terminated`` mask the caller left out starts
        all-false, and the active set and the step word are the runner's, not bound here.
        ``shown``: the caller's own arrays for the arrays of ``arrays`` that are views of them (a broadcast input's compact buffer);
        the result's ``given`` reports these.
        ``asked``: the bind's table of what its arrays answer (:class:`~hawk._place.Asked`), which every check and view asks
        in place of the array; a new one when not given.
        An automatic kernel's ``fused_steps`` word, a finishing kernel's ``finished_count`` counter and the other arrays the
        library owns are not bound.
        """
        sidecar = self.declared
        spec = self.bind_spec
        asked = _place.Asked() if asked is None else asked
        arrays = self._numbers_as_cells(arrays, make)
        arrays = _shared_shapes_checked(sidecar, arrays, asked)
        stated = _sample_bind.stated_extents(self.program.samples, arrays)
        given = {
            name: value
            for name, value in {**arrays, **(shown or {})}.items()
            if name not in stated
        }  # not sample-shaped or compact views
        arrays, sample_n = _sample_bind.bind(
            sidecar, spec, arrays, n_samples, _PER_SAMPLE_ROLES
        )
        plain, axes = split_marks(arrays, layout)
        choice = LayoutChoice(layout, axes)
        if sample_n is not None:
            n_samples = sample_n
        if n_samples is None:
            compact = sidecar.get("gather_mats") or {}
            n_samples = _n_from(
                [(r, n) for r, n in spec if n not in compact],
                plain,
                sidecar.get("arg_shapes", {}),
                choice,
                asked,
            )
            _sample_bind.check_total(sidecar, n_samples)
        if outputs:
            made = self._made_outputs(plain, n_samples, make, asked)
            given |= made
            arrays = {**arrays, **self._sample_views(made, make)}
            plain, axes = split_marks(arrays, layout)
            choice = LayoutChoice(layout, axes)
        if running:
            made = self._made_for_running(arrays, n_samples, make)
            given |= made
            arrays = {**arrays, **made}
        made = self._made_counts(arrays, make)
        given |= made
        arrays = {**arrays, **made}
        made = self._made_jump_cells(arrays, make)
        given |= made
        arrays = {**arrays, **made}
        made = self._made_winners(arrays, make, asked)
        given |= made
        arrays = {**arrays, **made}
        arrays = {
            name: value
            for name, value in arrays.items()
            if name not in self.program.held.unused
        }
        _refuse_unbound_names(self, arrays, self.program.bindable)
        return self._checked(
            arrays,
            n_samples,
            layout,
            keep=keep,
            running=running,
            make=make,
            asked=asked,
        )._replace(given=given, extents=stated)

    def program_samples(self, planes: dict, n_samples: int | None) -> tuple | None:
        """The samples step: ``(arrays, n_samples, extents)`` of a call of a kernel with :attr:`KernelProgram.samples`, its extent by
        label consumed, its sample-shaped arrays flattened to views and its sample count settled where the samples state it
        (:func:`~hawk._sample_bind.bind`; a ``Grid`` over flat arrays counts their extent here, which its rows must divide);
        ``extents`` are the extents stated by label, which the plan keeps. ``None`` when no array states the count of a
        ``Grid`` (the general path counts and words it); a refusal raises the general path's sentence."""
        facts = self.program.samples
        extents = _sample_bind.stated_extents(facts, planes)
        if facts.axes is not None and not facts.index_set and n_samples is None:
            ndarray = getattr(sys.modules.get("numpy"), "ndarray", None)
            exact = _sample_bind.bind_exact(facts, planes, ndarray)
            if exact is not None:
                return (*exact, extents)
        planes, n = _sample_bind.bind(
            self.declared, self.bind_spec, planes, n_samples, _PER_SAMPLE_ROLES
        )
        if facts.axes is not None and n is None:
            n = _sample_bind.flat_extent(
                self.declared, self.bind_spec, planes, _PER_SAMPLE_ROLES
            )
            if n is None:
                return None
            _sample_bind.check_total(self.declared, n)
        return planes, n_samples if n is None else n, extents

    def program_call(
        self,
        planes: dict,
        n_samples: int | None,
        asked: _place.Asked | None,
        device: tuple | None = None,
    ) -> ProgramCall | None:
        """The arrays given, as the kernel's program binds them, in one walk over its slots: the place of the first array, asked
        once, and each array's view, then each cell's columns and each counter; ``None`` when the call leaves the program for
        the general path (:meth:`arguments`), which words every refusal: a value that is no array, a name the program does
        not bind. A cell or counter hawk refuses raises its refusal. The runtime call that binds the views checks what no step
        here asks: one place, the sample count the arrays state alike, dtype, shape, contiguity and write access. A call
        that is not :attr:`ProgramCall.complete` is completed by :meth:`program_steps`. ``device`` is the place of the call's
        first array when the caller asked it already: no array is asked again."""
        program = self.program
        ndarray = getattr(sys.modules.get("numpy"), "ndarray", None)
        like = n = None
        views, votes = [], []
        for slot in program.planes:
            value = planes.get(slot.name)
            if value is None:
                continue
            if type(value) is ndarray and not slot.viewed:
                where, view, extent = _place.HOST, value, None
            else:
                if asked is None and type(value) is not ndarray:
                    asked = _place.Asked()
                where = _place_of_first(value, ndarray, asked, device)
                found = (
                    None
                    if where is None
                    else self._program_view(slot, value, ndarray, asked)
                )
                if found is None:
                    return None
                view, extent = found
            if like is None:  # the first array: its library reads a made array, also when the caller asked the place
                like = value
                device = where if device is None else device
            if extent is not None:  # a count a view settled: hawk states it
                if n is None:
                    n = extent
                elif extent != n:
                    return None
            elif slot.votes:
                votes.append(len(views))
            views.append(view)
        given = len(views)
        bound = given == len(program.planes)
        extra = {}  # the cells and counters given
        for name in program.by_name:
            if name in planes:
                value = extra[name] = planes[name]
                if asked is None and type(value) is not ndarray:
                    asked = _place.Asked()
                if (
                    name in program.counters
                ):  # no plane of the door call: its place is asked here
                    where = _place_of_value(value, ndarray, asked)
                else:
                    where = _place_of_first(value, ndarray, asked, device)
                if where is None:
                    return None
                if like is None:
                    like = value
                    device = where if device is None else device
                if where != device:
                    return None
        counters = {name: extra[name] for name in program.counters if name in extra}
        if counters:
            self._counters_checked(counters, asked)
        for cell in program.cells:
            if cell.name not in extra:
                bound = False
            elif bound:
                views.extend(
                    _cell_columns(
                        self.declared.get("kernel", "?"),
                        cell.name,
                        cell.width,
                        extra[cell.name],
                        asked,
                    )
                )
        if (
            program.held.step and bound
        ):  # the word of one step, made once for each place by the first call there
            word = self._one_step_words.get(_place.HOST if device is None else device)
            if word is None:
                bound = False
            else:
                views.append(word)
        uniforms = {}
        for name in program.uniforms:
            if name in planes:
                value = uniforms[name] = planes[name]
                if type(value) not in (bool, int, float):
                    return None
        if given + len(extra) + len(uniforms) != len(planes) and any(
            name not in program.plane_named
            and name not in program.uniforms
            and name not in extra
            and name not in program.held.unused
            and (program.samples is None or name not in program.samples.free)
            for name in planes
        ):
            return None
        if n_samples is not None:
            if n is not None and n != n_samples:
                return None
            n = n_samples
        if n is not None:
            votes = []  # the door checks every plane's extent against a count hawk states
            if not n:
                return None
            if n > program.most_samples:
                _refuse_sample_count(self.declared, n)
        elif not votes:
            return None
        if device is None:
            device = _place.HOST
        complete = (
            bound and not program.transforms and len(uniforms) == len(program.uniforms)
        )
        if type(like) is ndarray:
            like = None  # NumPy's memory: the host's maker makes NumPy arrays
        return ProgramCall(
            device, like, n, views, votes, uniforms, counters, asked, complete
        )

    def program_count(self, call: ProgramCall) -> int | None:
        """The sample count the arrays at ``call.votes`` state alike, asked here for a call whose steps or ranges need it before
        the runtime call: each array's leading extent, read from its layout; ``None`` when two disagree or one is not one
        array, which the general path words."""
        ndarray = getattr(sys.modules.get("numpy"), "ndarray", None)
        asked = _place.Asked() if call.asked is None else call.asked
        n = None
        for position in call.votes:
            view = call.views[position]
            shape = view.shape if type(view) is ndarray else asked.view(view).shape
            if len(shape) != 1 or (n is not None and shape[0] != n):
                return None
            n = shape[0]
        return n if n and n <= self.program.most_samples else None

    def program_steps(
        self,
        call: ProgramCall,
        planes: dict,
        given: dict,
        *,
        keep: bool,
        outputs: bool,
        make: Maker,
    ) -> tuple | None:
        """``(call, given)`` once the kernel's steps ran over ``call`` (:attr:`KernelProgram.steps`): every array and cell
        walked again as :meth:`program_call` walks them, the jump seed's default and the step word in place; ``given`` is
        what :attr:`BoundPlan.arrays` reports, the caller's arrays and those the steps made. ``None`` when a step leaves the
        program or an array is still missing."""
        program, held = self.program, self.program.held
        asked = _place.Asked() if call.asked is None else call.asked
        state = CallState(
            planes, given, call.n
        )  # a step replaces, never changes, the dicts it was given
        steps = _Call(keep, outputs, make, asked)
        for step in program.steps:
            state = step(self, state, steps)
            if state is None:
                return None
        arrays = state.arrays
        if held.step and _ir.FUSED_STEPS_PLANE not in arrays:
            arrays = {**arrays, _ir.FUSED_STEPS_PLANE: self._one_step(make)}
        ndarray = getattr(sys.modules.get("numpy"), "ndarray", None)
        views = []
        for slot in program.planes:
            value = arrays.get(slot.name)
            found = (
                None
                if value is None
                else self._program_view(slot, value, ndarray, asked)
            )
            if found is None or found[1] not in (None, call.n):
                return None
            views.append(found[0])
        for cell in program.cells:
            value = arrays.get(cell.name)
            if value is None:
                return None
            views.extend(
                _cell_columns(
                    self.declared.get("kernel", "?"),
                    cell.name,
                    cell.width,
                    value,
                    asked,
                )
            )
        if held.step:
            views.append(arrays[_ir.FUSED_STEPS_PLANE])
        uniforms = call.uniforms
        if held.seed is not None and held.seed not in uniforms:
            uniforms = {**uniforms, held.seed: 0}
        if len(uniforms) != len(program.uniforms):
            return None
        return call._replace(
            views=views, uniforms=uniforms, asked=asked, complete=True
        ), state.given

    def _program_view(
        self, slot: SlotFacts, value, ndarray, asked: _place.Asked
    ) -> tuple | None:
        """``(view, extent)`` of ``value`` bound to ``slot`` by the program: the plane the runtime wraps and, for a slot of
        several components, the sample count its view settles (``None`` for any other slot, whose extent the runtime call
        reads); ``None`` for a form the general path takes."""
        if not slot.viewed:
            return value, None
        if type(value) is ndarray:
            return _component_view(value, slot)
        view = asked.view(value, slot.name)
        kind = plane_layout(view, slot.width)
        if not _component_major(view, slot.width, kind):
            return None
        return self._plane_view(
            slot.role, slot.name, value, _NO_CHOICE, asked
        ), _native_extent(view, slot.width, kind)

    def _numbers_as_cells(self, arrays: dict, make: Maker) -> dict:
        """``arrays`` with each Python number bound to a plane the kernel only reads, and whose slot is one cell, made a 0-d
        array of the slot's dtype in the memory of ``make``, where the call's arrays live. A number for any other plane (one
        the kernel writes, or a vector or per-sample slot) is left for the bind checks to refuse."""
        sidecar = self.declared
        widths, payloads = (
            sidecar.get("arg_shapes") or {},
            sidecar.get("slot_shapes") or {},
        )
        read_only = self.program.read_only
        converted = {}
        for name, value in arrays.items():
            one_cell = int(widths.get(name) or 1) == 1 and not payloads.get(name)
            if name in read_only and one_cell and is_real_number(value):
                converted[name] = make.copy_of(
                    number_as_cell(name, value, sidecar["arg_dtypes"][name])
                )
            else:
                converted[name] = value
        return converted

    def output_names(self) -> tuple:
        """The names of the output arrays a caller sees, in slot order: the sinks the library does not make, a cell by its own
        name (a cell of a kernel in stages is the caller's only when it binds it)."""
        return self.program.outputs

    def _made_outputs(
        self, arrays: dict, n_samples: int, make: Maker, asked: _place.Asked
    ) -> dict:
        """The zeroed arrays, made by ``make``, of the outputs ``arrays`` leaves out, by name, each as long as the samples unless the
        description declares its axes, and the gradient of a lookup plane as large as that plane. A wide plane whose axes the description
        does not declare, whose extent only the caller knows, is refused by name: the caller binds it."""
        sidecar = self.declared
        cells = sidecar.get("cells") or {}
        samples = self.program.samples
        extents = {
            label: arrays[label]
            for label in (() if samples is None else samples.free)
            if label in arrays
        }
        roles = {name: role for role, name in self.bind_spec}
        plane_axes = sidecar.get("plane_axes") or {}
        adjoint = sidecar.get("adjoint_like") or {}
        made = {}
        winners = sidecar.get("winners") or {}
        for name in self.output_names():
            if name in arrays or name in winners:
                continue
            if name in cells:
                made[name] = make.owned((cells[name]["columns"],), self.precision)
                continue
            if name in (
                sidecar.get("run_stores") or ()
            ):  # one value for the run, stored once
                made[name] = make.owned(
                    (math.prod(sidecar["slot_shapes"][name]),),
                    sidecar["arg_dtypes"][name],
                )
                continue
            if (
                adjoint.get(name) in arrays
            ):  # the gradient of a lookup plane is as large as that plane
                made[name] = make.owned(
                    asked.view(arrays[adjoint[name]]).shape, sidecar["arg_dtypes"][name]
                )
                continue
            if extent_is_the_callers(sidecar, roles[name], name):
                raise HawkError(
                    f"kernel {sidecar.get('kernel', '?')!r}: argument {name!r}: the extent of a wide array is the "
                    "caller's, so it is not made; bind it"
                )
            width = int(sidecar.get("arg_shapes", {}).get(name) or 1)
            shape = (
                ((width,) if width > 1 else ()) + (n_samples,)
                if (samples is None or samples.axes is None) and name not in plane_axes
                else _sample_bind.output_shape(sidecar, name, width, n_samples, extents)
            )  # a flat plane of ``n_samples``, else the shape of its samples or of its declared axes
            plane = make.owned(shape, sidecar["arg_dtypes"][name])
            if (sidecar.get("slot_shapes") or {}).get(name):
                plane = make.returned(
                    plane
                )  # a plane of payload axes is bound as ``(*payload, samples)`` by the library array's own reshape
            made[name] = (
                samples_last(plane) if width > 1 and shape[0] == width else plane
            )
        return made

    def _sample_views(self, made: dict, make: Maker) -> dict:
        """``made`` (:meth:`_made_outputs`) as the unit binds it: each plane of a kernel that declares a ``Grid`` flattened to
        ``(*component axis, samples)``, a view of the same memory; a plane the unit declares the axes of, a cell and the gradient of
        a lookup plane stay as they are."""
        sidecar = self.declared
        if self.program.samples is None or self.program.samples.axes is None:
            return made
        kept = {
            *(sidecar.get("plane_axes") or ()),
            *(sidecar.get("cells") or ()),
            *(sidecar.get("adjoint_like") or ()),
        }
        views = {}
        for name, plane in made.items():
            marked = hasattr(plane, "array")
            array = make.returned(
                plane.array if marked else plane
            )  # a view needs the library's array
            width = int(sidecar.get("arg_shapes", {}).get(name) or 1)
            view = (
                array
                if name in kept
                else array.reshape((*array.shape[:1][: width > 1], -1))
            )
            views[name] = samples_last(view) if marked else view
        return views

    def _made_counts(self, arrays: dict, make: Maker) -> dict:
        """The count planes of the lists ``hawk.append`` fills, one zeroed element each, that the caller did not bind: the run
        counts into them and :meth:`BoundPlan.count` reads them."""
        counts = self.declared.get("counts") or {}
        return {
            name: make.owned((1,), self.declared["arg_dtypes"][name])
            for name in counts
            if name not in arrays
        }

    def _made_jump_cells(self, arrays: dict, make: Maker) -> dict:
        """The cells of a ``jump=`` derivative's switch counts that the caller did not bind, zeroed, one value each:
        :meth:`BoundPlan.jump_report` reads them."""
        record = (self.declared.get("derivative") or {}).get("jump") or {}
        return {
            name: make.owned((1,), self.precision)
            for name in record.get("cells", ())
            if name not in arrays
        }

    def _made_winners(self, arrays: dict, make: Maker, asked: _place.Asked) -> dict:
        """The planes of winner samples that the caller did not bind, each as large as the plane it ranks and all ones (no winner):
        the run records into them and :meth:`BoundPlan.winner` reads them. A plane whose ranked plane is not bound is left out;
        the refusal of an unbound name comes with the ranked plane. A bound one of another shape than its ranked plane is
        refused: the run would drop the winners of the elements it does not hold."""
        import numpy

        made = {}
        for name, ranked in (self.declared.get("winners") or {}).items():
            if ranked not in arrays:
                continue
            shape = asked.view(arrays[ranked]).shape
            dtype = _integers.winner_dtype(8 * self.declared.get("address_bytes", 4))
            if name not in arrays:
                made[name] = make.copy_of(
                    numpy.full(shape, _integers.no_winner(dtype), dtype=dtype)
                )
            elif asked.view(arrays[name]).shape != shape:
                raise HawkError(
                    f"{self.path.name}: {name!r} records one winner per element of {ranked!r}, which has shape {tuple(shape)}; "
                    f"got shape {tuple(asked.view(arrays[name]).shape)}. Bind a {dtype} array of that shape, or leave it out"
                )
        return made

    def _made_for_running(self, arrays: dict, n_samples: int, make: Maker) -> dict:
        """What a runner starts from when the caller left it out: an all-false ``terminated`` mask."""
        return {
            name: make.owned((n_samples,), "bool")
            for role, name in self.bind_spec
            if role == "terminated" and name not in arrays
        }

    def _checked(
        self,
        arrays: dict,
        n_samples: int,
        layout,
        *,
        keep: bool,
        running: bool,
        make: Maker,
        asked: _place.Asked,
    ) -> _Arguments:
        """Validate ``arrays`` and return the views and uniform values a plan binds.

        ``keep`` and ``asked``: see :meth:`arguments`.
        """
        sidecar = self.declared
        given = arrays
        arrays, axes = split_marks(arrays, layout)
        choice = LayoutChoice(layout, axes)
        arrays = self._with_seed(arrays)
        arrays, counters = self._split_counters(arrays, asked)
        if (
            _ir.FUSED_STEPS_PLANE in self._slot_named
            and _ir.FUSED_STEPS_PLANE not in arrays
            and not running
        ):
            arrays = {**arrays, _ir.FUSED_STEPS_PLANE: self._one_step(make)}
        if not keep and sidecar.get("index_planes"):
            # a per-call run narrows an int64 column that fits; a kept bind takes the planes as given
            arrays = narrow_index(
                sidecar["index_planes"], arrays, sidecar.get("kernel", "")
            )
        arrays = self._with_cell_columns(arrays, asked)
        made = self.program.held.made
        if running:
            made |= {*self.active_set, _ir.FUSED_STEPS_PLANE}  # a runner makes both
        spec = tuple(
            pair for pair in self.bind_spec if pair[1] in arrays or pair[1] not in made
        )
        _check_bind(
            sidecar,
            spec,
            arrays,
            n_samples,
            choice,
            asked,
            made_by_a_call(sidecar, self.bind_spec, self.output_names(), arrays),
        )
        planes, uniforms = {}, {}
        for role, name in spec:
            if name not in arrays or role == "nsamples":
                continue
            if role == "uniform":
                uniforms[name] = _number(arrays[name])
            else:
                planes[name] = self._plane_view(role, name, arrays[name], choice, asked)
        return _Arguments(n_samples, given, planes, uniforms, counters, {})

    def _one_step(self, make: Maker):
        """The one-cell step word of ``1`` an automatic-step kernel reads when the caller binds none: a launch
        outside a runner takes one step. Made once for each place."""
        if make.device not in self._one_step_words:
            import numpy as np

            dtype = self.declared["arg_dtypes"][_ir.FUSED_STEPS_PLANE]
            self._one_step_words[make.device] = make.copy_of(np.ones(1, dtype=dtype))
        return self._one_step_words[make.device]

    def _split_counters(self, arrays: dict, asked: _place.Asked) -> tuple:
        """``(arrays without the counters, {name: array})``: the finished counter and a dispatch group's branch counters
        a caller binds are the library's to count, so they are not bound as planes; they are checked here
        (:meth:`_counters_checked`) and filled from the plan's counters after the launch."""
        counters = self.program.counters
        given = {name: arrays[name] for name in counters if name in arrays}
        self._counters_checked(given, asked)
        return {
            name: value for name, value in arrays.items() if name not in counters
        }, given

    def _counters_checked(self, given: dict, asked: _place.Asked) -> None:
        """Refuse, naming each, a counter of ``given`` that is not one writable array of the declared length."""
        cells = self.program.counters
        errors = []
        ndarray = getattr(sys.modules.get("numpy"), "ndarray", None)
        for name, value in given.items():
            try:
                view = value if type(value) is ndarray else asked.view(value)
            except TypeError:
                view = None
            if view is None:
                errors.append(
                    f"argument {name!r}: the library fills this counter after the launch; pass a writable array, "
                    f"numpy.zeros({cells[name]}, dtype=numpy.uint32)"
                )
            elif (not view.flags.writeable) if view is value else view.readonly:
                errors.append(
                    f"argument {name!r}: the library fills this counter after the launch, so it must be "
                    f"writable, got a read-only array"
                )
            elif tuple(view.shape) != (cells[name],):
                errors.append(
                    f"argument {name!r}: this counter has {cells[name]} cell(s), got shape {tuple(view.shape)}"
                )
        if errors:
            raise HawkError(
                f"kernel {self.declared.get('kernel', '?')!r}: " + "; ".join(errors)
            )

    def _with_seed(self, arrays: dict) -> dict:
        """``arrays`` plus a ``jump_seed`` of ``0`` when the kernel reads one and the caller left it out (an
        alternate-path ``jump=`` derivative runs with seed 0 unless told otherwise)."""
        from .diff.jump import SEED

        if SEED in arrays or SEED not in self._slot_named:
            return arrays
        return {**arrays, SEED: 0}

    def _with_cell_columns(self, arrays: dict, asked: _place.Asked) -> dict:
        """``arrays`` with each cell the caller bound replaced by its columns, one one-cell view for each row plane.

        A kernel that reduces over samples names a cell (``(columns,)``, one value per column); the unit's slot
        for column ``k`` is the plane ``name`` or ``name_k``, one element.
        """
        cells = self.declared.get("cells") or {}
        if not cells:
            return arrays
        missing = [c for c in cells if c not in arrays]
        if missing and not self.declared.get("stages"):
            raise HawkError(
                f"{self.path.name}: this kernel reduces over samples into the cells "
                f"{sorted(cells)}; bind {missing} (one value per column), not its rows"
            )
        out = {name: value for name, value in arrays.items() if name not in cells}
        for cell, spec in cells.items():
            if cell in arrays:
                columns = _cell_columns(
                    self.declared.get("kernel", "?"),
                    cell,
                    spec["columns"],
                    arrays[cell],
                    asked,
                )
                out.update(zip(_ir.planes(cell, spec["columns"]), columns))
        return out

    def _plane_view(self, role: str, name: str, value, choice, asked: _place.Asked):
        """The array ``value`` as the plane the unit's slot ``name`` takes (the table in the module docstring): the
        caller's memory, never a copy.

        A sample-major plane whose transpose is contiguous is bound as that transpose, one sample as a batch of one,
        and a plane of per-sample payload axes (a vector, a matrix) as ``(*payload, samples)``. Any other role is
        handed over as the caller passed it. An array that exports DLPack and is not a NumPy array (whether or not it
        also exports a buffer) is viewed by its own ``T`` and ``reshape``, the members NumPy's arrays are viewed by:
        hawk has no array library to make a view with, so an array without the one it needs is refused by name.
        """
        if role not in _PER_SAMPLE_ROLES:
            return value
        sidecar = self.declared
        width = int(sidecar.get("arg_shapes", {}).get(name) or 1)
        payload = tuple((sidecar.get("slot_shapes") or {}).get(name) or ())
        view = asked.view(value, name)
        kind = choice.of(name, view, width)
        shape = tuple(view.shape)
        native = (*payload, shape[0] if kind == "view" else shape[-1]) if shape else ()
        members = {"view": ("T", "reshape"), "single": ("reshape",)}.get(kind)
        if not is_ndarray(value) and not (
            members and all(hasattr(value, member) for member in members)
        ):
            reshaped = (
                shape != native
                and shape[-1:] == native[-1:]
                and math.prod(shape) == math.prod(native)
            )
            if kind == "native" and payload and reshaped and hasattr(value, "reshape"):
                # component-major memory in another shape: the array's own reshape views it, as NumPy's does below
                return value.reshape(native)
            if kind != "native" or (payload and shape != native):
                want = (*payload, "N") if payload else ("N",)
                raise HawkError(
                    f"kernel {sidecar.get('kernel', '?')!r}: argument {name!r} exports DLPack and is not a NumPy array, and has no "
                    f"view of its own that serves this array ({kind}, shape {shape}); pass it as {want}, or wrap it with "
                    f"numpy.asarray({name})"
                )
            return value
        if kind == "single":
            return value.reshape(payload + (1,)) if payload else value.reshape((1,))
        if kind == "view":
            value = value.T
        if payload:
            value = value.reshape(payload + (value.shape[-1],))
        return value

    def slot(self, name: str) -> int:
        """The index of the array ``name`` in the unit's slot table, which the library binds by."""
        return self._slot_named[name]

    def plane_view(self, name: str, value, layout: str | None = None) -> object:
        """``value`` as the array the unit's slot ``name`` takes, by the rules of a bind (the table in the module docstring):
        the caller's memory, never a copy. ``layout`` is that of :func:`run`."""
        role = next(role for role, plane in self.bind_spec if plane == name)
        return self._plane_view(
            role, name, value, LayoutChoice(layout, {}), _place.Asked()
        )

    @property
    def in_stages(self) -> bool:
        """Whether the unit runs in stages, as the target the runtime serves lowers it: a later stage reads a value reduced over
        every sample."""
        return bool(self.sidecar.get("stages"))

    def refuse_partial_stages(self, partial: bool) -> None:
        """Refuse a launch over part of the range of a kernel that reads a value reduced over every sample."""
        if partial and self.in_stages:
            raise HawkError(
                f"{self.path.name}: this kernel reads a value reduced over "
                "every sample, so it runs over every sample (no base= or count=)"
            )

    def _fill_counters(self, counted: dict, counters: dict) -> None:
        """Add what the last launch counted (``counted``, :meth:`BoundPlan.counters`) to the arrays the caller bound for the
        finished count and the branch counters: a cell holds its value before the launch plus what the launch counted. The
        adds run in the caller's array library, so the caller makes the counters' device current (:meth:`BoundPlan.settle_counters`)."""
        if self._FINISHED in counters and counted["finished"] is not None:
            counters[self._FINISHED][0] += counted["finished"]
        offset = 0
        for entry in self.declared.get("dispatch", ()):
            if entry.get("mix") is None:
                continue
            width = int(entry["K"])
            if entry["mix"] in counters:
                for i, value in enumerate(counted["mix"][offset : offset + width]):
                    counters[entry["mix"]][i] += value
            offset += width

    def _own_cell_planes(self, planes: dict) -> list:
        """The one-cell planes of a split kernel's cells the caller did not bind (a cell only a later stage reads
        is the kernel's own): the unit's slots for them are bound to planes the runtime makes, zeroed."""
        if not self.sidecar.get("stages"):
            return []
        return [
            plane
            for cell, spec in self.sidecar["cells"].items()
            for plane in _ir.planes(cell, spec["columns"])
            if plane not in planes and plane in self._slot_named
        ]


class PlaneStore:
    """The runtime arrays over the caller's arrays that the launches of one graph share: one array per region of memory.

    A graph is reversed over the arrays its launches name, and the library refuses two arrays over one region, so every launch
    of a graph is bound through the graph's store. An array handle frees itself when the store is collected; a plan bound
    through it holds the array, and the array it wraps, for as long as the plan lives.
    """

    def __init__(self, door) -> None:
        """Make an empty store over ``door``."""
        self._door = door
        self._held: dict = {}
        self._views: dict = {}

    @staticmethod
    def region(view) -> tuple:
        """What names the memory ``view`` covers: a NumPy array's address, shape, strides and dtype, else the object itself. Two
        views of the same region have one name."""
        if is_ndarray(view):
            interface = view.__array_interface__
            return (
                interface["data"][0],
                interface["shape"],
                interface["strides"],
                interface["typestr"],
            )
        return ("object", id(view))

    def view_of(self, given, view):
        """The view this store's plans take of the caller's array ``given`` in the layout of ``view``: ``view`` on the first ask,
        that one after. :meth:`region` names an array of another library by its object, so the plans that view one such array
        alike have to hold one view of it."""
        given = _place.unmarked(given)
        if view is given or is_ndarray(view):
            return view
        stated = _place.layout(self._door, view)
        return self._views.setdefault(
            (id(given), stated["shape"], stated["strides"]), (given, view)
        )[1]

    def entries(self) -> list:
        """The ``(plane, view)`` pairs the store holds, in the order the arrays were made."""
        return list(self._held.values())

    def plane(self, view, device: tuple | None = None):
        """The array over ``view``, made on the first ask for its region and the same one after; ``device`` is where ``view``
        lives when the caller knows it (:func:`~hawk._place.wrap`)."""
        key = self.region(view)
        held = self._held.get(key)
        if held is None:
            handle = _through_door(_place.wrap, self._door, view, device)
            held = self._held[key] = (handle, view)
        return held[0]


#: Held while a bound plan makes the state its reads need (:meth:`BoundPlan.__getattr__`); re-entrant, since making it reads
#: the plan.
_UNREAD = threading.RLock()


class BoundPlan:
    """A plan over one kernel with its arrays bound: launch it as often as needed, rebind arrays between launches.

    The arrays are the caller's memory, read and written in place; a launch moves no data. The plan's runtime handle lives until
    :meth:`close` or until this object is collected; a graph or runner that holds the plan keeps running it after
    :meth:`close`. ``with bound:`` closes it at the end of the block.
    """

    def __init__(
        self,
        kernel: LoadedKernel,
        arguments: _Arguments,
        structure: int,
        ranges: dict,
        *,
        place: Maker,
        n_samples: int | None = None,
        layout: str | None = None,
        broadcast: tuple | None = None,
        settings: dict | None = None,
        store: PlaneStore | None = None,
    ) -> None:
        """Make the library's plan, through the runtime of ``place`` (where the planes live), over ``arguments.n_samples`` samples
        under ``structure`` (a runtime structure code) and partitioned by ``ranges`` (the runtime's ``part_base`` / ``part_count`` or
        ``split_evenly``, else none: the whole range), then bind the planes. ``n_samples`` and ``layout`` are what the caller
        stated, kept for :meth:`rebind`.
        ``broadcast`` is ``(traced kernel, patterns)`` of a plan deployed from a kernel: the patterns the planes were bound in
        (none for the exact shapes), which a rebind keeps; ``None`` for a plan over a loaded artifact. ``store`` is the graph's
        :class:`PlaneStore` when the plan is bound for a graph being written: its planes are the store's. ``settings`` are the
        arguments :func:`hawk.deploy` was given for a plan deployed from a kernel, kept as they were; ``None`` otherwise.
        A call the kernel's program binds makes its plan by :meth:`of_program` instead."""
        self._kernel = kernel
        self._broadcast = broadcast
        self._settings = settings
        self._place = place
        self._held: dict = {}
        self._programmed = False
        self._wrapped: dict = {}
        self._structure = structure
        self._store = store
        self._stated = (n_samples, layout)
        self._n = arguments.n_samples
        self._ranges = ranges
        self._kernel, self._arguments = kernel, arguments
        if store is None or store._door is kernel._door:
            self._open(kernel, arguments)
        else:
            self._open_on(store._door)

    @classmethod
    def of_program(
        cls,
        kernel: LoadedKernel,
        call: ProgramCall,
        given: dict,
        place: Maker,
        structure: int,
        ranges: dict,
        kept: tuple,
    ) -> BoundPlan | None:
        """The plan of a call the kernel's program binds (:meth:`LoadedKernel.program_call`): made through the runtime of
        ``place`` (whose runtime is the kernel's) with every view bound, in one runtime call, which checks them and reads the
        sample count the arrays at ``call.votes`` state when hawk states none. ``given`` is what :attr:`arrays` reports;
        ``kept`` is what the plan holds of the call for a rebind: ``(stated, extents, broadcast, settings)``, the
        ``(n_samples, layout)`` the caller stated, the extents it stated by label, the ``(kernel, patterns)`` a deployed plan
        routed it by (else ``None``) and the deployment's settings (else ``None``). ``None`` when the runtime refuses the call:
        the general path then checks it and words the refusal."""
        door, device, program = place.door, place.device, kernel.program
        arrays, stream = _offered(door, call.views, device)
        uniform_slots = [program.uniforms[name] for name in call.uniforms]
        uniforms = list(call.uniforms.values())
        policy = _aerie.EG_REDUCE_COMPENSATED
        try:
            if ranges:  # the door's one call makes a plan of the whole range: a partitioned plan binds after it is made
                handle, n = (
                    door.plan_new(kernel.unit, structure, policy, call.n, **ranges),
                    call.n,
                )
                door.bind_arrays(
                    handle, program.indices, arrays, uniform_slots, uniforms, stream
                )
            else:
                handle, n, _, _ = door.plan_bind(
                    kernel.unit,
                    structure,
                    policy,
                    -1 if call.n is None else call.n,
                    program.indices,
                    arrays,
                    uniform_slots,
                    uniforms,
                    stream,
                    call.votes or None,
                )
        except _BIND_REFUSALS:
            return None
        if (
            not n or n > program.most_samples
        ):  # the general path words a count the program does not run
            door.plan_free(handle)
            return None
        self = cls.__new__(cls)
        self._kernel, self._place, self._door, self._plan, self._n = (
            kernel,
            place,
            door,
            handle,
            n,
        )
        # a plan routed by a broadcast pattern rebinds through the general rebind, which holds a rebind to that pattern
        routed = kept[2] is not None and bool(kept[2][1])
        self._programmed, self._store, self._counters = (
            not routed,
            None,
            call.counters,
        )
        self._producers = (
            () if device == _place.HOST else _place.foreign(call.views, device)
        )
        self._unread = (call, given, n, structure, ranges, kept)
        return self

    def __getattr__(self, name: str):
        """The state a plan :meth:`of_program` made holds as the bind kept it, made when first read: its arguments and what
        the caller stated. A launch reads none of it. One thread makes it; a thread that reads meanwhile waits for it."""
        with _UNREAD:
            unread = self.__dict__.get("_unread")
            if unread is not None:
                call, given, n, structure, ranges, kept = unread
                stated, extents, self._broadcast, self._settings = kept
                self._structure, self._ranges, self._stated = structure, ranges, stated
                self._held = {}
                names = self._kernel.program.slot_names
                self._arguments = _Arguments(
                    n,
                    given,
                    dict(zip(names, call.views)),
                    call.uniforms,
                    call.counters,
                    extents,
                )
                # last, so that a thread that finds it gone finds everything above made
                del self.__dict__["_unread"]
                return getattr(self, name)
        if name in self.__dict__ or isinstance(getattr(type(self), name, None), property):
            # another thread made the state while this one waited
            return object.__getattribute__(self, name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def _open(self, kernel: LoadedKernel, arguments: _Arguments) -> None:
        """Make the library's plan of ``kernel`` through its runtime and bind ``arguments``' planes, by name through that kernel's
        slots; the plan handle a refusal leaves frees itself."""
        self._kernel, self._door = kernel, kernel._door
        self._plan = _through_door(
            kernel._door.plan_new,
            kernel.unit,
            self._structure,
            _aerie.EG_REDUCE_COMPENSATED,
            self._n,
            **self._ranges,
        )
        self._wire(arguments)

    def _wire(self, arguments: _Arguments) -> None:
        """Wrap ``arguments``' planes and bind them with its uniforms, replacing the planes of the earlier bind. A plane over the
        caller's array comes from the graph's store when this plan has joined one, else it is this plan's own. The handles
        are held while bound, since a launch hands some of them to the library as the caller's (a stage's reduction); those of
        the earlier bind free themselves. Every plane lives where the plan's place is: no array is asked."""
        door, kernel, device = self._door, self._kernel, self._place.device
        wrapped, views = {}, dict(arguments.planes)
        for name, view in arguments.planes.items():
            if self._store is None:
                wrapped[name] = _through_door(_place.wrap, door, view, device)
                continue
            if name in arguments.given:
                views[name] = self._store.view_of(arguments.given[name], view)
            wrapped[name] = self._store.plane(views[name], device)
        for name in kernel._own_cell_planes(arguments.planes):
            wrapped[name] = _through_door(
                _place.zeroed,
                door,
                self._place.device,
                (1,),
                _place.dlpack_dtype(kernel.declared["arg_dtypes"][name]),
            )
        self._call(
            door.bind,
            self._plan,
            [kernel._slot_named[name] for name in wrapped],
            list(wrapped.values()),
            [kernel._slot_named[name] for name in arguments.uniforms],
            list(arguments.uniforms.values()),
        )
        self._wrapped = wrapped
        self._arguments = arguments._replace(planes=views)
        self._counters = arguments.counters
        self._producers = _place.foreign(views.values(), device)
        self._held = {}  # what ``planes`` handed out was of the arrays bound before

    def join(self, store: PlaneStore) -> None:
        """Bind this plan's arrays through ``store`` from now on, so that a graph over it shares one array per region of memory
        with the other launches of the graph. The caller's arrays and what a launch reads and writes do not change.

        A store over another runtime takes the plan there: it is made again through that runtime under the structure it had, which
        is what lets a kernel over host arrays run inside a graph of a device. Its arrays stay the caller's host memory."""
        if self._store is store:
            return
        self._store = store
        if store._door is self._door:
            self._wire(self._arguments)
            return
        self._open_on(store._door)

    def _open_on(self, door) -> None:
        """Make this plan again through ``door``: the kernel on that runtime checks the arrays again by name, through its own
        slots, and binds them in its target's slot order. A plan over host arrays keeps the form of the target it was bound
        for, whose units the bundle's library holds beside the device's."""
        kernel = self._kernel._on_runtime(
            door, self._kernel.target if self.in_host_memory else None
        )
        self._open(kernel, self._checked_by(kernel, {}))

    @property
    def in_host_memory(self) -> bool:
        """Whether the arrays of this plan live in host memory, whichever runtime it runs through."""
        return self._place.device == _place.HOST

    @property
    def backend(self) -> str:
        """The name of the backend (as :func:`hawk.backends.found` lists it) whose library runs this plan: the one that owns its
        runtime, which is where a launch goes whatever memory the arrays are in."""
        return self._door.backend

    @property
    def names(self) -> tuple:
        """The names of the kernel's arrays and values, in the order the kernel declares them."""
        return tuple(name for role, name in self._kernel.arg_spec if role != "extent")

    @property
    def n(self) -> int:
        """The sample count this plan was bound for."""
        return self._n

    @property
    def partitions(self) -> tuple:
        """The :class:`~hawk.plans.Partition` values this plan launches over, as they were stated to the library: the whole
        range as one partition when none was asked for, an explicit list as given, a launch over part of the range
        as its one partition. A plan made with ``npartitions=`` leaves the cut to the library, which does not report it, so
        it is refused by name."""
        from .plans import Partition  # plans imports this module at its top

        if "split_evenly" in self._ranges:
            raise HawkError(
                f"{self._kernel.path.name}: this plan was made with npartitions={self._ranges['split_evenly']}, "
                "so the library cuts the range and does not report where; state the partitions to read them back"
            )
        if not self._ranges:
            return (Partition.whole(self._n),)
        return tuple(
            Partition(base, count, self._n)
            for base, count in zip(
                self._ranges["part_base"], self._ranges["part_count"]
            )
        )

    @property
    def planes(self) -> NoReturn:
        """Refused by name: the arrays bound are :attr:`arrays`."""
        refuse_retired("planes attribute", owner="BoundPlan")

    @property
    def arrays(self) -> MappingProxyType:
        """The arrays bound, by name, as the caller gave them (an array made for an output left out included), read-only."""
        return MappingProxyType(
            {
                name: self._returned(name, getattr(value, "array", value))
                for name, value in self._arguments.given.items()
            }
        )

    def _returned(self, name: str, array):
        """``array`` as the caller's library holds it, the same object at every ask (:meth:`~hawk._place.Maker.returned`)."""
        if name not in self._held:
            self._held[name] = self._place.returned(array)
        return self._held[name]

    def count(self, appended: str) -> int:
        """The number of samples that asked to append to the list ``appended`` in the launches since its count was zeroed
        (``hawk.append``). It is the array the unit states as the count of ``appended``, whatever it is named. More than the
        list holds means values were dropped: compare it with the list's length."""
        counts = self._kernel.sidecar.get("counts") or {}
        found = [plane for plane, counted in counts.items() if counted == appended]
        if not found:
            raise HawkError(
                f"{self._kernel.path.name}: {appended!r} is not a list that hawk.append fills; "
                f"the lists are {sorted(set(counts.values()))}"
            )
        return int(self.arrays[found[0]][0])

    def winner(self, ranked: str):
        """The sample that won each element of the array ``ranked``, which an ordered minimum or maximum
        (``hawk.scatter(ranked, contract="ordered")[key].min(v)``) wrote: the lowest sample whose value equals the element's
        finished value. It is the array as the run wrote it, of the array's shape: ``uint32``, or ``uint64`` in a kernel
        stating ``index_width=64``, holding :func:`hawk.no_winner` of its dtype (every bit set) for an element no sample
        reached and for one that holds a NaN, which no sample's value equals; it binds unchanged into a derivative kernel.
        It is the array the unit states as the winners of ``ranked``, whatever it is named."""
        import numpy

        winners = self._kernel.sidecar.get("winners") or {}
        found = [plane for plane, ranks in winners.items() if ranks == ranked]
        if not found:
            raise HawkError(
                f"{self._kernel.path.name}: {ranked!r} is not an array with winners (an ordered minimum or maximum "
                f"records them); the arrays are {sorted(set(winners.values()))}"
            )
        plane = self.arrays[found[0]]
        return plane if isinstance(plane, numpy.ndarray) else _place.to_host(plane)

    def jump_report(self) -> tuple:
        """One :class:`~hawk.diff.jump.JumpSwitch` per switch of a ``jump=`` derivative, in the order the kernel states them,
        read from the last launch (``samples``, ``near``, ``width``; see there). Empty for a kernel with no switch.
        A cell the caller bound is read as bound."""
        import numpy

        from .diff.jump import switch_report

        def value(name: str) -> float:
            plane = self.arrays[name]
            if hasattr(plane, "__dlpack__") and not isinstance(plane, numpy.ndarray):
                plane = _place.to_host(plane)
            return float(numpy.ravel(plane)[0])

        return switch_report((self._kernel.derivative or {}).get("jump"), value)

    @property
    def kernel(self) -> LoadedKernel:
        """The loaded kernel this plan launches."""
        return self._kernel

    @property
    def traced(self):
        """The kernel (:class:`hawk.trace.kernel.Kernel`) this plan was deployed from, or ``None`` for a plan over a loaded artifact."""
        return None if self._broadcast is None else self._broadcast[0]

    @property
    def settings(self) -> dict | None:
        """The arguments the plan was deployed with (``targets``, ``precision``, ``cache_dir``, ``contraction``, ``record``,
        ``window``, ``reverse``), or ``None`` for a plan over a loaded artifact."""
        return self._settings

    @property
    def views(self) -> MappingProxyType:
        """The arrays the library reads and writes, by array name: the caller's memory as the plan takes it (a broadcast input
        compact, a sample-major array as its transpose), read-only. A graph's reverse seeds and gradients are in these shapes."""
        return MappingProxyType(dict(self._arguments.planes))

    @property
    def handle(self):
        """The library's handle of the plan, which a runner or a recording composes with others of its context."""
        if not self._plan.live:
            raise self._closed()
        return self._plan

    def _closed(self) -> HawkError:
        """The refusal of a call on this plan once it is closed."""
        return HawkError(
            f"{self._kernel.path.name}: this plan is closed; bind a new one"
        )

    def _call(self, call, *args):
        """``call(*args)``, a runtime call on this plan; a refusal is raised as :class:`~hawk.errors.HawkError`, naming the plan
        as closed when its handle is freed."""
        try:
            return call(*args)
        except (_aerie.NotWritten, _aerie.BadRequest, _aerie.Fault) as refusal:
            raise (
                self._closed() if not self._plan.live else HawkError(str(refusal))
            ) from refusal

    def _place_in_order(self) -> None:
        """Place the work this plan queues next: on the stream in scope, and behind the writes other libraries have pending on the
        bound arrays. Refused while a stream capture is open."""
        _place.refuse_open_capture(self._door)
        if _streams.in_scope():
            _streams.apply(self._door)
        if self._producers:
            _place.order_behind(self._door, self._producers)

    def launch(self, *, block: int | None = None) -> int:
        """Run the plan once over the bound arrays and return the host tiles the library ran (0 on a device). A launch over device
        memory is queued: :meth:`wait` or :func:`hawk.synchronize` returns when it has run. A counter array the caller bound
        (``finished_count``, a dispatch group's branch counters) is filled from the plan's counters.

        ``block=N`` runs this launch of a device plan with ``N`` threads per block in place of the plan's own, over the same
        samples; the library refuses an ``N`` the plan's kernel cannot launch with, and a plan that has no block to set (a
        plan of tiles, a split kernel) by its reason."""
        if block is not None and (
            isinstance(block, bool) or not isinstance(block, int) or block < 1
        ):
            raise HawkError(f"block must be a positive integer, got {block!r}")
        self._place_in_order()
        try:
            if block is None:
                tiles = self._door.launch(self._plan)
            else:
                tiles = self._door.launch_block(self._plan, block)
        except (_aerie.NotWritten, _aerie.BadRequest, _aerie.Fault) as refusal:
            raise (
                self._closed() if not self._plan.live else HawkError(str(refusal))
            ) from refusal
        if self._counters:
            self.settle_counters()
        return tiles

    def tile_count(self) -> int:
        """The tiles one launch of this plan will run, read before it runs: equal to what :meth:`launch` then returns. A
        serial plan runs each non-empty partition whole, as one tile. A plan whose tiles are known only when it runs (a kernel
        run in stages, segments or groups, or over a live count) and a plan on a device are refused by the library's reason."""
        return self._call(self._door.plan_tiles, self._plan)[0]

    def device_capacity(self) -> tuple:
        """``(resident, wave)``: the samples this plan's device function keeps resident on the device at its register count, and
        the samples one run launches at once (the smaller of that and the device's width). A plan on the host is refused by the
        library's reason."""
        return tuple(self._call(self._door.plan_device_capacity, self._plan))

    def entry_reports(self) -> dict:
        """What the library chose for this plan's device function, as it reported at load: ``regs`` and ``max_threads``
        (registers per thread, most threads per block), ``persist_regs`` and ``persist_max_threads`` (the same for the persist
        entry), ``local_bytes`` (spills and stack per thread), ``shared_bytes``, ``const_bytes`` and ``flags`` (the library's
        entry flags). A host plan, or a kernel with no device function, reports every figure ``0``."""
        return dict(self._call(self._door.plan_entry_figures, self._plan))

    def set_count(self, count: int) -> None:
        """Run ``count`` samples from the next launch on: write it into the count array of the kernel's prefix index set
        (``IndexSet(prefix=True)``), bound by you or made by ``bind(capacity=...)``. The write is ordered with the launches
        of this plan and behind the writes another library has queued on its arrays, so it is legal between replays of a
        recorded graph, which runs at the count last written.

        ``0`` is legal and runs nothing. A count above the plan's sample count, a kernel with no prefix index set and a call
        made while a graph is being recorded are refused by the library's reason.
        """
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise HawkError(
                f"{self._kernel.path.name}: set_count takes a whole number of samples, got {count!r}"
            )
        self._place_in_order()
        self._call(self._door.set_count, self._plan, count)

    def clear(self, *names: str) -> None:
        """Zero each named output array in place, and the compensation array the library keeps for it, so that the next launch
        starts from an empty sink: the call for a caller who begins a new epoch, or a new replay, over arrays that accumulate
        (a scatter, a sum over samples). Zeroing only the array would leave the old error terms to be folded into the next
        launch. A device plan queues the zeroing on the current stream, behind the writes another library has queued on
        its arrays; a host plan has done it when the call returns.

        Call it between launches or replays, never while a graph is being recorded. A name that is not an output array of the
        kernel, a name given twice and a call that names nothing are refused by name; an array the caller bound is theirs, and
        the compensation array of a name the caller bound is theirs to clear."""
        if not names:
            raise HawkError(
                f"{self._kernel.path.name}: clear takes the names of the output arrays to zero, got none"
            )
        outputs = self._kernel.output_names()
        stray = [name for name in names if name not in outputs]
        if stray:
            raise HawkError(
                f"{self._kernel.path.name}: clear: {stray} are not output arrays of the kernel; they are "
                f"{sorted(outputs)}"
            )
        if len(set(names)) != len(names):
            raise HawkError(
                f"{self._kernel.path.name}: clear names an array twice: {list(names)}"
            )
        self._place_in_order()
        self._call(
            self._door.clear, self._plan, [self._kernel.slot(name) for name in names]
        )

    def wait(self) -> None:
        """Return when every launch queued on this plan's runtime has run; a host launch has run when it returns."""
        _through_door(self._door.sync)

    def enqueue(self) -> None:
        """Queue one launch into the recording in progress: it runs at every replay of the recorded graph, and
        :meth:`settle_counters` after a replay adds what it counted."""
        self._call(self._door.launch, self._plan)

    def settle_counters(self, counted: dict | None = None) -> None:
        """Add what a run counted to the counter arrays the caller bound (``finished_count``, a dispatch group's branch
        counters); nothing when it bound none. ``counted`` has the shape of :meth:`counters` and defaults to it. The adds run
        with the device of the plan's place current."""
        if self._counters:
            counted = self.counters() if counted is None else counted
            with self._place.card_current():
                self._kernel._fill_counters(counted, self._counters)

    def counters(self) -> dict:
        """The library's counters of the plan: ``finished`` and ``steps`` (``None`` when the kernel has none) and ``mix``.

        A counter array the caller bound holds its value before a launch plus what that launch counted."""
        return self._call(self._door.plan_counters, self._plan)

    def rebind(self, **planes) -> BoundPlan:
        """Replace the named arrays (and uniforms) with new values, every other bound value staying, and return this plan.
        An extent stated by label at bind (``e=``) stays too; a rebind may state it again, and a value that contradicts a bound
        array is refused by name.

        Arrays the kernel's program binds are bound in one runtime call, which checks them; any other rebind runs
        the checks of :meth:`hawk.plans.Plan.bind` over the whole set. The sample count cannot change. An array bound
        broadcast keeps its pattern: it takes any shape of it, or the compact buffer it holds, and another pattern is refused.
        """
        if self._programmed and self._store is None and self._rebound(planes):
            return self
        self._wire(self._checked_by(self._kernel, planes))
        return self

    def _checked_by(self, kernel: LoadedKernel, planes: dict) -> _Arguments:
        """The bound arrays with ``planes`` replacing theirs, checked by ``kernel``'s rules as a bind checks them: the plan's
        own kernel for a rebind, the kernel on another runtime for a plan that joins a store there. The sample count cannot
        change."""
        n_samples, layout = self._stated
        held = self._arguments
        asked = _place.Asked()
        shown = merged = {**held.given, **planes}
        # the arrays given live where the bound ones do: a launch runs on one runtime
        _place.place_of(merged, kernel.path.name, asked)
        if self._broadcast is not None:
            traced, patterns = self._broadcast
            shown, merged = _broadcast.rebound(
                traced,
                patterns,
                held.given,
                planes,
                self._n,
                traced.name,
                self._place,
            )
        arguments = kernel.arguments(
            {**held.extents, **merged},
            n_samples,
            layout,
            keep=True,
            make=self._place,
            shown=shown,
            asked=asked,
        )
        if arguments.n_samples != self._n:
            raise HawkError(
                f"{kernel.path.name}: rebind cannot change the sample count, bound for {self._n}, "
                f"got {arguments.n_samples}; bind a new plan"
            )
        return arguments

    def _rebound(self, planes: dict) -> bool:
        """Rebind ``planes`` by the kernel's program: each given array viewed and the given slots bound in one runtime call, which
        checks each array's place and extent against the plan, the other slots staying as they are. ``False`` when a value
        leaves the program or the runtime refuses it (the general rebind then checks and words it); nothing has changed then."""
        kernel, door, device = self._kernel, self._door, self._place.device
        program = kernel.program
        ndarray = getattr(sys.modules.get("numpy"), "ndarray", None)
        asked = None
        indices, views, uniforms = [], [], {}
        for name, value in planes.items():
            slot = program.plane_named.get(name)
            if slot is None:
                if name not in program.uniforms or type(value) not in (
                    bool,
                    int,
                    float,
                ):
                    return False
                uniforms[name] = value
                continue
            if type(value) is ndarray and not slot.viewed:
                view = value
            else:
                if asked is None and type(value) is not ndarray:
                    asked = _place.Asked()
                found = (
                    kernel._program_view(slot, value, ndarray, asked)
                    if _place_of_first(value, ndarray, asked, device) is not None
                    else None
                )
                if found is None or found[1] not in (None, self._n):
                    return False
                view = found[0]
            indices.append(slot.index)
            views.append(view)
        arrays, stream = _offered(door, views, device)
        try:
            with self._place.card_current():  # a host place enters nothing
                door.bind_arrays(
                    self._plan,
                    indices,
                    arrays,
                    [program.uniforms[name] for name in uniforms],
                    list(uniforms.values()),
                    stream,
                )
        except _BIND_REFUSALS:
            return False
        held = self._arguments
        if (
            self.__dict__.get("_owned") is not held
        ):  # the held dicts are copied once, then this plan's own
            held = self._arguments = self._owned = held._replace(
                given=dict(held.given),
                planes=dict(held.planes),
                uniforms=dict(held.uniforms),
            )
        names = [name for name in planes if name not in uniforms]
        held.given.update(planes)
        held.planes.update(zip(names, views))
        held.uniforms.update(uniforms)
        if device != _place.HOST:
            self._producers = _place.foreign(held.planes.values(), device)
        self._held = {}
        return True

    def close(self) -> None:
        """Drop the caller's reference of the library's plan at once: every later call on this object is refused as closed, and a
        graph or runner that holds the plan keeps running it. Closing twice is harmless."""
        if self._plan.live:
            _through_door(self._door.plan_free, self._plan)

    def __enter__(self) -> BoundPlan:
        """The plan, closed when the ``with`` block is left."""
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        """Close the plan; an exception raised in the block passes on."""
        self.close()


def _load_door(path: Path, sidecar: dict) -> tuple:
    """``(door, target)``: the runtime a load of ``sidecar``'s unit is checked on, the runtime of the backend the description
    says loads it (the host's, or device 0 of a device backend), and the target of the description that backend serves.
    Refused by name when that backend's runtime cannot be made here."""
    backend = backends.found()[sidecar["loads"]]
    target = _place.target_of(backend.name, sidecar["targets"])
    if target is None:
        raise HawkError(
            f"{path}: the description says the {backend.name} backend loads the unit, and names no target that backend serves: "
            f"{sorted(sidecar['targets'])}"
        )
    if backend is backends.host():
        return backend._runtime_door(), target
    try:
        return _place.open_door(target, 0), target
    except HawkError as refusal:
        raise HawkError(
            f"{path}: the unit is loaded by the {backend.name} backend, which cannot be opened here: {refusal}"
        ) from refusal


def _later_stages(path: Path, seen: dict, described: dict, door, target) -> list:
    """The stages after the first of the split kernel whose unit ``target`` sees as ``seen``, each loaded through ``door`` as a
    kernel of its own from ``described``, in the form of that same target; none when that target runs the kernel as one unit."""
    if seen.get("source") is None:
        return []
    return [
        LoadedKernel(path, described[record["kernel"]], described, door, target)
        for record in seen["stages"][1:]
    ]


def _load_unit(door, path: Path, sidecar: dict, deps=()):
    """The unit ``sidecar`` names (``kernel``, ``digest``) from the library at ``path``; ``deps`` are the loaded units it runs."""
    return _through_door(
        door.unit_load,
        str(path),
        sidecar["kernel"],
        bytes.fromhex(sidecar["digest"]),
        deps=list(deps),
    )


#: The declarations of a split kernel's stages that are dicts keyed by plane name, lists of records named by plane, and lists of names.
_DICT_DECLARATIONS = (
    "arg_dtypes",
    "arg_shapes",
    "arg_widths",
    "slot_shapes",
    "param_shapes",
    "plane_axes",
    "gather_mats",
    "adjoint_like",
    "companions",
    "counts",
    "winners",
)
_RECORD_DECLARATIONS = ("mutables", "params")
_NAME_DECLARATIONS = ("index_planes", "sorted_inputs", "unused_planes", "run_stores")


def declared_over(sidecars: list) -> dict:
    """The first description with the array declarations of every stage merged in: a split kernel is bound as one, by the
    arrays of all its stages. Where stages state the same array, the first stage's word stands."""
    merged = dict(sidecars[0])
    for key in _DICT_DECLARATIONS:
        merged[key] = {
            name: value
            for sidecar in reversed(sidecars)
            for name, value in (sidecar.get(key) or {}).items()
        }
        merged[key].update(sidecars[0].get(key) or {})
    for key in _RECORD_DECLARATIONS:
        seen = {}
        for sidecar in sidecars:
            for record in sidecar.get(key) or ():
                seen.setdefault(record["name"], record)
        merged[key] = list(seen.values())
    for key in _NAME_DECLARATIONS:
        merged[key] = list(
            dict.fromkeys(
                name for sidecar in sidecars for name in sidecar.get(key) or ()
            )
        )
    return merged


def _cells_hawk_fills(sidecar: dict) -> set:
    """The cell planes of a kernel in stages that hawk makes zeroed when the caller binds none.

    This is hawk's rule, not the library's: the library keeps these planes bindable and makes none of them, so a caller who
    reads a cell binds it and a caller who does not is not asked to."""
    if not sidecar.get("stages"):
        return set()
    cells = sidecar.get("cells") or {}
    return {
        plane
        for cell, spec in cells.items()
        for plane in _ir.planes(cell, spec["columns"])
    }


def _require_description(sidecar: dict) -> None:
    """Refuse by name a ``sidecar=`` dict that is not a unit description: one that states ``schema_version`` is the document of a
    build of the 0.7 line, any other lacking ``loads`` is missing that member."""
    if "loads" in sidecar:
        return
    if "schema_version" in sidecar:
        raise HawkError(
            "sidecar= is the document of a build of the 0.7 line: it states schema_version "
            f"{sidecar['schema_version']} and a unit description of this release has no such member; build the unit again with "
            "this release and pass the description it publishes"
        )
    raise HawkError(
        "sidecar= is not a unit description: it has no member 'loads'; pass the description that hawk.build publishes for the unit"
    )


def load(directory, kernel: str, sidecar: dict | None = None) -> LoadedKernel:
    """Load the unit ``kernel`` from ``directory``: a work folder, where the build that last published ``kernel`` is read, or a
    build's place. The record of the build is the one the binding answers after checking every file against its digest, read
    once; ``sidecar`` defaults to the unit's description in it. A name the folder never built is refused by the binding's
    sentence, which lists the names it holds."""
    record = json.loads(backends.published(Path(directory), {"unit": kernel}))
    described = {unit["name"]: unit["description"] for unit in record["units"]}
    if sidecar is None:
        sidecar = described[kernel]
    else:
        _require_description(sidecar)
    return LoadedKernel(Path(record["place"]) / record["library"], sidecar, described)


def steps_reverse_table(sidecar: dict, target: str) -> dict:
    """The measured rows of ``steps_reverse="auto"`` that the description ``sidecar`` states for the target id ``target``; empty
    when the build measured none."""
    return dict(sidecar["targets"][target]["steps_reverse"] or {})


def dispatch_costs(sidecar: dict) -> dict:
    """The dispatch-cost record of the description, as the build stored it (empty when the answer stated none)."""
    return dict(sidecar.get("dispatch_costs") or {})


def check_scatter_status(kernel: str, team: dict, status, cells: int) -> None:
    """Refuse, by name, a run whose ordered scatter met a key outside ``[0, cells)`` that was not the skip key -1.

    ``kernel`` names the kernel in the refusal, ``team`` is the description's team record of the scatter (its ``of`` names the
    array the scatter adds into), ``status`` the array ``team["status"]`` after the run (flags from element 1) and ``cells``
    the extent of the array ``team["of"]``. Raises :class:`~hawk.errors.HawkError`; returns ``None`` when no key was dropped."""
    if any(int(f) for f in status[1:]):
        raise HawkError(
            f"{kernel}: hawk.scatter({team['of']}, contract='ordered') got a key outside [0, {cells}) "
            f"that is not the skip key -1; those adds were dropped, the rest are in {team['of']}"
        )


def run(
    kernel_artifact: LoadedKernel,
    *,
    base: int = 0,
    count: int | None = None,
    n_samples: int | None = None,
    layout: str | None = None,
    **arrays,
) -> None:
    """Bind ``arrays`` and run the WHOLE range in ONE serial launch (one device launch over arrays in device memory) and wait for it.

    Anything but a loaded kernel is run once in the order written and waited for: a kernel or a plan, a bound
    :func:`hawk.host_step`, a built :class:`hawk.Graph`, or an iterable of them, whose kernels and plans bind the ``arrays`` by
    name (``base=`` and ``count=`` are a loaded kernel's).

    ``count`` defaults to ``n_samples``, and ``n_samples`` to the count
    every bound per-sample array agrees on (:func:`_n_from`). Output
    arrays are the caller's, written in place; this returns nothing. A
    thread-box kernel (description ``launch.box``) and a kernel that reads an index set run over the
    whole range: the library refuses ``base=`` and ``count=`` for them.

    A per-sample array whose shape reads both as component-major ``(w, N)`` and
    as sample-major ``(N, w)`` (``(w, w)``) is refused unless the call says
    which axis holds the samples: ``layout="samples_first"`` or
    ``layout="samples_last"`` resolves every such array of the call, and
    ``hawk.samples_first(x)`` / ``hawk.samples_last(x)`` say it for one array
    (any shape; a contradiction is refused; the array's marker beats ``layout``).
    Neither copies.

    A kernel declaring ``hawk.Grid[...]`` takes its runtime extent by label
    (``run(k, x=x, y=y, channel=64)``) or from sample-shaped arrays, and refuses
    ``n_samples=``."""
    from .plans import DeviceKernel, HostSerial, Plan  # plans builds on this module

    if not isinstance(kernel_artifact, LoadedKernel):
        if base != 0 or count is not None:
            raise HawkError(
                "hawk.run: base= and count= are the range of a loaded kernel; a plan, a host step, a graph or a list "
                "of them runs whole"
            )
        from .runner import run_once  # runner builds on this module

        return run_once(kernel_artifact, arrays, n_samples, layout)
    asked = _place.Asked()
    found = _place.place_of(arrays, kernel_artifact.path.name, asked)
    structure = HostSerial if found is None or found[0] == _place.HOST else DeviceKernel
    bound = Plan(kernel_artifact, structure, None, None).bound(
        arrays,
        n_samples=n_samples,
        layout=layout,
        keep=False,
        span=(base, count),
        asked=asked,
    )
    try:
        bound.launch()
        bound.wait()
    finally:
        bound.close()


def _stage_names(first: LoadedKernel) -> set:
    """Every plane name a stage of the split kernel ``first`` declares."""
    names = {name for _, name in first.arg_spec}
    for stage in first._stages:
        names |= {name for _, name in stage.arg_spec}
    return names | set(first.sidecar.get("cells") or ())


def _shared_shapes_checked(sidecar: dict, arrays: dict, asked: _place.Asked) -> dict:
    """``arrays``, each ``Param[Vector/Matrix/Table]`` plane (description ``param_shapes``) checked against its declared
    shape: one value for every sample, bound in that natural shape."""
    for name, shape in (sidecar.get("param_shapes") or {}).items():
        if name not in arrays:
            continue
        got = tuple(asked.view(arrays[name]).shape)
        if got != tuple(shape):
            raise HawkError(
                f"kernel {sidecar.get('kernel', '?')!r}: {name!r} is a shared parameter of shape "
                f"{tuple(shape)} (one value for every sample), got shape {got}"
            )
    return arrays


def _refuse_unbound_names(
    kernel_artifact: LoadedKernel, arrays: dict, declared: set
) -> None:
    """Refuse a bound name the kernel declares no slot for, as ``Plan.bind`` does: a plane passed
    under a wrong name is otherwise never written, and its zeros read as a result."""
    unknown = sorted(
        set(arrays) - declared - kernel_artifact.program.names
    )  # ``<label>=N`` is no plane
    if not unknown:
        return
    name = kernel_artifact.sidecar.get("kernel", "?")
    raise HawkError(
        f"kernel {name!r}: {unknown} are not arrays it declares "
        f"(declared: {sorted(declared)}){_way_out(unknown)}"
    )


def _way_out(stray: list) -> str:
    """The sentence that names the way out for a stray name that was a spelling of an earlier release, else ``""``: a
    ``buffer=`` label, and a cotangent plane of an output that has none (an integer one)."""
    if "buffer" in stray:
        return (
            "; `buffer=` labels no array: make the array and pass it as the array the kernel writes (`y=np.zeros(n)`), "
            "and key a gradient by that array's name"
        )
    cotangents = [n for n in stray if n.startswith("bar_")]
    if cotangents:
        return (
            f"; a cotangent array exists for a float output only: omit {cotangents} for an integer output "
            "(it has no gradient), and check the spelling otherwise"
        )
    return ""


# hawk.streams imports this module for _through_door, so it is imported last: a launch reads the stream scope through it.
from . import streams as _streams  # noqa: E402


def __getattr__(name: str):
    """Refuse, by name, an earlier name of this module; any other missing name is an ``AttributeError``."""
    if name == "through_door":
        refuse_retired("runtime.through_door")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
