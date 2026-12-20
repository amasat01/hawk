# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""What every framework bridge reads off a hawk kernel: its planes, their shapes
and dtypes, the call's float mode, and the ``Param`` promotion.

Framework-neutral (NumPy and hawk only): every bridge reads a kernel the same way
through this module. The kernel is read from hawk's own description of it
(:func:`hawk.artifact.describe`), before any build.

Conventions, off the kernel's declaration:

* inputs are its per-sample planes, its promoted ``Param`` cells and its
  ``Terminated`` masks, in declaration order; outputs are its ``Mutable`` planes,
  then its reductions over samples (a cell: the finished value, one per column),
  then the mask itself (last) when the kernel's body finishes it;
* a plane of width ``w`` is ``(n,)`` when ``w == 1``, else ``(w, n)``
  (component-major); a promoted ``Param`` is ``(1,)``;
* the float MODE (``"float32"`` / ``"float64"``) is the dtype of the call's floating
  planes, selects the build, and every floating plane must agree.

What the door makes (the rows and companions of a reduction, the finished counter,
the step-count word) is not a bridge's concern and is absent from the names here.
"""

from __future__ import annotations

import math
from types import MappingProxyType

import numpy as np

from hawk import _integers
from hawk.errors import HawkError
from hawk.runtime import ACTIVE_SET_PLANES, declared_over

__all__ = [
    "FLOAT_MODES",
    "INPUT_ROLES",
    "OUTPUT_ROLES",
    "FloatModeError",
    "Signature",
    "call_mode",
    "describe_kernel",
    "promote",
]

#: The build modes, by the numpy dtype that selects them.
FLOAT_MODES = MappingProxyType(
    {"float64": np.dtype(np.float64), "float32": np.dtype(np.float32)}
)

#: Roles a bridge binds as inputs (``lookup`` is a promoted ``Param`` cell).
INPUT_ROLES = frozenset({"plane_in", "terminated", "lookup"})
#: Roles a bridge allocates and returns.
OUTPUT_ROLES = frozenset({"mutable", "out"})

#: hawk's slot dtype name -> numpy dtype, for the slots that are not floating.
_FIXED_DTYPE = MappingProxyType(
    {
        "bool": np.dtype(np.bool_),
        **{
            _integers.wire_dtype(dtype): np.dtype(_integers.wire_dtype(dtype))
            for dtype in _integers.BITS
        },
    }
)
_FLOAT_DTYPES = frozenset({"float", "float64", "float32"})

#: Roles that stay by value: a ``Param`` is promoted to a cell first
#: (:func:`promote`), and nothing else may stay a by-value scalar.
_BY_VALUE = frozenset({"uniform", "nsamples"})


def promote(kernel):
    """``kernel`` with every ``Param`` read as a one-cell plane
    (:func:`hawk.diff.param_planes`, loop bodies included), so a framework can
    trace a ``Param`` like any other array; ``kernel`` itself when it reads
    none."""
    from hawk.diff import param_planes

    if not any(role == "uniform" for role, _ in kernel.arg_spec):
        return kernel
    return param_planes(kernel)


def describe_kernel(kernel, *, primals=()) -> dict:
    """hawk's description of ``kernel``, stated before any build. A derivative is
    described beside ``primals``, the chain of kernels it is derived from, because
    hawk describes a derivative only together with its primal."""
    from hawk.artifact import describe

    return _whole(describe([*primals, kernel])[kernel.name])


def _whole(description: dict) -> dict:
    """``description`` as one kernel, the way a run binds it. A kernel built in stages is described by its first stage, which lists
    the others; the kernel a caller sees takes the planes of every stage that its unit's slot table (``source``) lists, so a plane
    written by one stage and read by a later one (the planes between the stages) is no slot of the caller's. Any other kernel is
    answered as it is."""
    if "source" not in description:
        return description
    later = [stage["description"] for stage in description["stages"][1:]]
    merged = declared_over([description, *later])
    role_of = {}
    for record in (description, *later):
        for role, name in record["arg_spec"]:
            role_of.setdefault(name, role)
    merged["arg_spec"] = [
        [role_of[name], name]
        for name in description["source"]["slots"]
        if name in role_of
    ]
    return merged


def _carried(kernel, primals) -> frozenset:
    """The ``Mutable`` names ``kernel`` reads before it writes them, per step: an
    automatic kernel's fused loop carries its outputs, its single step does not."""
    step = getattr(kernel, "step", None)
    single = step if step is not None and step.name == kernel.name else kernel
    description = describe_kernel(single, primals=primals)
    return frozenset(m["name"] for m in description["mutables"] if m.get("prior"))


class Signature:
    """One kernel's slots, as a bridge binds them.

    :ivar name: the kernel name shown in messages.
    :ivar arg_spec: ``((role, name), ...)``, the kernel's own slot order.
    :ivar role: ``{slot name: role}``.
    :ivar inputs: the bound input names (declaration order).
    :ivar outputs: the returned names: every output plane, then every cell, then
        the ``Terminated`` mask when :attr:`finishes`.
    :ivar cells: ``{name: op}`` of the reductions over samples; the bridge binds and
        reads the finished cell, one value per column.
    :ivar terminated: the mask's name (the finished one when the kernel has several), or
        ``None``.
    :ivar finishes: whether the kernel's body finishes the mask.
    :ivar state: the ``Mutable`` planes read before they are written (carried
        state); they are inputs too.
    :ivar per_cell: whether each sample reads its own cell of the ``Param`` planes
        (:func:`hawk.diff.param_planes` with ``per_cell=True`` and its derivatives):
        their lookups and scattered gradients are tables of one entry per cell.
    :ivar cell_plane: the per-sample cell-index plane of such a kernel, else ``None``;
        the bridge builds it, it is not an input.
    """

    def __init__(self, kernel, *, primals=(), who="hawk.frameworks", label=None):
        """Read ``kernel`` (described beside ``primals`` when it is a derivative).
        A slot a bridge cannot bind or finish is refused by name."""
        from hawk.diff import CELL_PLANE

        description = describe_kernel(kernel, primals=primals)
        self.name = label or kernel.name
        self.arg_spec = tuple(tuple(pair) for pair in description["arg_spec"])
        self.role = {name: role for role, name in self.arg_spec}
        shapes, self._dtypes = description["slot_shapes"], description["arg_dtypes"]
        self._widths = {name: math.prod(shape) for name, shape in shapes.items()}
        cells = {
            name: cell
            for name, cell in (description.get("cells") or {}).items()
            if not cell.get("internal")
        }
        self.cells = {name: cell["op"] for name, cell in cells.items()}
        self._columns = {name: cell["columns"] for name, cell in cells.items()}
        self.per_cell = ("plane_in", CELL_PLANE) in self.arg_spec
        # what the kernel stores once for the run (the gradient of a promoted Param) the bridge reads as a finished cell
        for stored in description.get("run_stores") or ():
            self.cells[stored], self._columns[stored] = "sum", self._widths[stored]
        self.cell_plane = CELL_PLANE if self.per_cell else None
        finish = description.get("finish") or {}
        door_made = {
            finish.get("counter"),
            description.get("steps_plane"),
            self.cell_plane,
            # the identity map and full count a bridge's plan owns for an active-set kernel
            *(n for _, n in self.arg_spec if n in ACTIVE_SET_PLANES),
        }
        self._refuse_unbindable(who, description, self.per_cell)
        self.state = tuple(
            n
            for r, n in self.arg_spec
            if r == "mutable" and n in _carried(kernel, primals)
        )
        self.inputs = tuple(
            n
            for r, n in self.arg_spec
            if (r in INPUT_ROLES or n in self.state) and n not in door_made
        )
        masks = [n for n in self.inputs if self.role[n] == "terminated"]
        # a kernel with several masks finishes the one its ``finish`` record names
        self.finishes = finish.get("mask") in masks
        self.terminated = finish["mask"] if self.finishes else next(iter(masks), None)
        scattered = [
            n
            for r, n in self.arg_spec
            if r == "plane_out" and self.per_cell and n not in cells
        ]
        planes = [n for r, n in self.arg_spec if r in OUTPUT_ROLES or n in scattered]
        outs = planes + list(self.cells)
        if not outs:
            raise ValueError(f"{who}: kernel {self.name!r} writes no output")
        self.outputs = tuple(outs + ([self.terminated] if self.finishes else []))

    def _refuse_unbindable(self, who, description, per_cell) -> None:
        """Refuse a by-value slot, a role no bridge binds, and a ``plane_out`` no
        reduction accounts for (a scatter the bridge cannot finish)."""
        has_cells = bool(description.get("cells"))
        known = INPUT_ROLES | OUTPUT_ROLES | {"plane_out"}
        bad = sorted(
            f"{n} ({r})"
            for r, n in self.arg_spec
            if r in _BY_VALUE
            or r not in known
            or (r == "plane_out" and not (has_cells or per_cell))
        )
        if bad:
            raise ValueError(
                f"{who}: kernel {self.name!r} declares {', '.join(bad)}; a framework "
                "bridge serves per-sample kernels (Scalar/Vector/Matrix planes, Param "
                "promoted to a plane, Terminated, Mutable outputs, reductions over "
                "samples); promote a Param with hawk.frameworks._kernel_planes.promote, "
                "and a scatter the bridge cannot finish is refused"
            )

    def width(self, name) -> int:
        """Components per sample of plane ``name`` (1 for a scalar plane)."""
        return self._widths[name]

    def is_cell(self, name) -> bool:
        """Whether ``name`` is a promoted ``Param`` (a one-cell lookup plane)."""
        return self.role[name] == "lookup"

    def is_float(self, name) -> bool:
        """Whether ``name`` holds floating values (selected by the call's mode)."""
        return self._dtypes[name] in _FLOAT_DTYPES

    def is_table(self, name) -> bool:
        """Whether ``name`` has one entry per parameter cell (a per-cell kernel's
        lookup or scattered gradient)."""
        return self.per_cell and self.role[name] in ("lookup", "plane_out")

    def shape(self, name, n, cells=1) -> tuple:
        """The array shape of slot ``name`` for ``n`` samples (``cells``: the entries
        of a per-cell kernel's tables)."""
        if name in self._columns:
            return (self._columns[name],)
        if self.is_table(name):
            return (cells,)
        if self.is_cell(name):
            return (1,)
        w = self.width(name)
        return (n,) if w == 1 else (w, n)

    def dtype(self, name, mode) -> np.dtype:
        """The array dtype of slot ``name`` in build ``mode``."""
        declared = self._dtypes[name]
        if declared in _FLOAT_DTYPES:
            return FLOAT_MODES[mode]
        try:
            return _FIXED_DTYPE[declared]
        except KeyError:
            raise ValueError(
                f"kernel {self.name!r}: slot {name!r} has the unsupported dtype {declared!r}"
            ) from None

    def differentiable(self, name) -> bool:
        """Whether ``name`` carries a derivative (a float plane or cell)."""
        return self.is_float(name) and self.role[name] != "terminated"


class FloatModeError(HawkError, TypeError, ValueError):
    """A call's floating planes name no single float32/float64 build."""


def call_mode(who, dtypes, *, promote=False) -> str:
    """The float mode of one call, read off ``dtypes`` (``[(name, dtype)]`` for its
    floating planes, in input order; a numpy or torch dtype): the first plane's, a
    disagreeing plane refused by name; with ``promote=True`` the widest plane's
    instead, the narrower ones being copied up by the caller. A plane that is not
    float32/float64 is refused by name. Plain string work, so a framework can trace
    it."""
    mode = None
    for name, dt in dtypes:
        found = str(dt).rsplit(".", 1)[-1]
        if found not in FLOAT_MODES:
            raise FloatModeError(
                f"{who}: plane {name!r} is {found}, which is not supported; a kernel "
                "runs float32 or float64 planes"
            )
        if mode is None:
            mode = found
        elif found != mode:
            if not promote:
                raise FloatModeError(
                    f"{who}: mixed floating dtypes in one call (plane {name!r} is "
                    f"{found}, the first plane is {mode}); pass every plane in one "
                    "float dtype (a call runs the float32 build or the float64 one, "
                    "never a mix)"
                )
            mode = "float64"
    if mode is None:
        raise FloatModeError(f"{who}: no floating plane bound")
    return mode
