# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Kernels written in native C++, raised into hawk kernels: :func:`raise_kernel`, and written back: :func:`write_kernel`.

The library of a target does the raising with the compiler and the headers it holds; hawk forwards the author's build
(the entry file, the roots, the include folders, the definitions, the language standard) and makes a kernel of the answer.
The library also writes a kernel as C++ text, which hawk returns as it is.
"""

from __future__ import annotations

import tempfile
from collections.abc import Mapping
from os import PathLike
from pathlib import Path

from types import MappingProxyType

from . import _ir, backends
from .artifact import default_cache_dir
from .diff.transform import Derived
from .errors import HawkError
from .targets import host_target
from .trace import decl
from .trace.kernel import Kernel


#: The element types a plane report states, by name: the scalar types of a plane taken by value and the types of a view
#: (an integer view is an index plane, reported as ``index``).
_ELEMENTS = MappingProxyType({"f64": "f64", "i32": "int32", "index": "i32"})
#: The roles a plane report line has for a plane raised into a kernel.
_ROLES = ("plane_in", "uniform", "mutable", "lookup", "plane_out")


def _element(plane: str, dtype: str, dims: str) -> decl.PayloadType:
    """The payload type of a plane line: the element type and its shape (``-``, ``3`` or ``3x3``)."""
    if dtype not in _ELEMENTS:
        raise HawkError(
            f"raise_kernel: the plane {plane!r} has the type {dtype!r}; the types hawk takes are {sorted(_ELEMENTS)}"
        )
    shape = () if dims == "-" else tuple(int(extent) for extent in dims.split("x"))
    return decl.PayloadType(shape, _ELEMENTS[dtype])


def _declaration(line: str):
    """The plane's name and declaration from one line of the plane report.

    A line is ``role plane type`` for a plane taken by value, or ``role plane type shape extent`` for a view, where
    ``shape`` is ``-`` or the extents of an element (``3``, ``3x3``) and ``extent`` is ``dyn`` for a lookup table and
    ``-`` otherwise. A terminated mask is ``terminated plane bool``.
    """
    fields = line.split()
    if len(fields) == 3 and fields[0] == "terminated" and fields[2] == "bool":
        return fields[1], decl.Terminated
    if len(fields) not in (3, 5) or fields[0] not in _ROLES:
        raise HawkError(
            f"raise_kernel: the plane report line {line!r} is not one hawk reads; "
            f"the roles hawk takes are {', '.join(_ROLES)}, as `role plane type` or `role plane type shape extent`"
        )
    role, plane, dtype, *view = fields
    dims, extent = view or ("-", "-")
    if extent != ("dyn" if role == "lookup" else "-"):
        raise HawkError(
            f"raise_kernel: the plane {plane!r} states the extent {extent!r}, wrong for the role {role!r}"
        )
    payload = _element(plane, dtype, dims)
    if role == "uniform" and payload.shape:
        raise HawkError(
            f"raise_kernel: the uniform {plane!r} is a value of one number, not of shape {dims}"
        )
    if role == "lookup":
        return plane, decl.Table[payload]
    if role == "mutable":
        return plane, decl.Mutable[payload]
    if role == "plane_out":
        return plane, decl.WideOut[payload]
    return plane, decl.Param if role == "uniform" else decl.Plane("in", payload)


def _axis(line: str) -> str | slice:
    """The launch axis of an ``axis label extent`` line: the label of a runtime extent, else ``slice(label, extent)``."""
    fields = line.split()
    if len(fields) != 3 or not (fields[2] == "dyn" or fields[2].isdigit()):
        raise HawkError(
            f"raise_kernel: the plane report line {line!r} is not an axis line, `axis label extent` with the extent "
            "`dyn` or a number"
        )
    return fields[1] if fields[2] == "dyn" else slice(fields[1], int(fields[2]))


def _planes(report: str) -> dict:
    """The declarations of the planes a plane report states, one line each.

    The axis lines of a group along an axis state the launch shape, which is one ``Grid`` declaration, held under the
    plane name ``lane`` ahead of the others.
    """
    lines = report.splitlines()
    axes = tuple(_axis(line) for line in lines if line.startswith("axis "))
    planes = dict(_declaration(line) for line in lines if not line.startswith("axis "))
    if not axes:
        return planes
    if "lane" in planes:
        raise HawkError(
            "raise_kernel: a kernel with launch axes cannot also have a plane named 'lane'"
        )
    return {"lane": decl.Grid[axes], **planes}


def raise_kernel(
    request: str | PathLike | Mapping, name: str, *, target: str | None = None
) -> Kernel:
    """The kernel ``name``, written in native C++, as a hawk kernel that differentiates, builds and runs like an authored one.

    ``request`` is the path of a compiler response file, or a mapping of the author's build: ``entry`` (the file that
    includes the kernels), ``roots``, ``include``, ``define`` and ``std``. ``name`` is the kernel's qualified C++ name.
    The library serving ``target`` (default: the one a build links its library with) raises it and states what
    it refuses, which is raised as :class:`~hawk.errors.HawkError` with its sentence.
    """
    if isinstance(request, Mapping):
        asked = dict(request)
    elif isinstance(request, (str, PathLike)):
        asked = {"response_files": [str(Path(request).resolve())]}
    else:
        raise HawkError(
            f"raise_kernel: the request is a response file path or a mapping, not {type(request).__name__}"
        )
    asked["kernels"] = [name]
    backend = backends.serving(host_target().id if target is None else target)
    work = default_cache_dir() / "raise"
    work.mkdir(parents=True, exist_ok=True)
    # The library builds and runs a program in the folder it is given, so every call gets a folder of its own: two
    # calls for one kernel at the same time would otherwise write the same files.
    with tempfile.TemporaryDirectory(dir=work) as out:
        asked["out"] = out
        [raised] = backend.raise_kernels(asked)["kernels"]
    roots = _ir.new_context().load(raised["ir"])
    return Kernel(name.replace("::", "_"), tuple(roots), _planes(raised["planes"]))


def write_kernel(
    kernel: Kernel | Derived, *, name: str | None = None, target: str | None = None
) -> str:
    """The C++ text of ``kernel`` as an author would write it: its includes and one function named ``name``.

    ``kernel`` is a kernel, or what :func:`~hawk.diff.jvp` or :func:`~hawk.diff.vjp` return for one. The function is
    named ``name``, which must be a C++ identifier; by default the kernel's own name, or the primal's name and the
    direction (``<primal>_jvp``, ``<primal>_vjp``) for a derivative.
    The library serving ``target`` (default: the one a build links its library with) writes the text, so that raising it
    with :func:`raise_kernel` gives a kernel of the same IR digest. A construct the library has no author spelling for
    refuses the call, as :class:`~hawk.errors.HawkError` naming the kernel and the construct; no partial text is returned.
    """
    if isinstance(kernel, Derived):
        named = name or f"{kernel.primal or 'derivative'}_{kernel.kind}"
        sinks = tuple(kernel)
    elif isinstance(kernel, Kernel):
        named = name or kernel.name
        sinks = tuple(kernel.sinks)
    else:
        raise HawkError(
            f"write_kernel: a kernel is required, not {type(kernel).__name__}"
        )
    if not named.isidentifier():
        raise HawkError(f"write_kernel: {named!r} is not a C++ identifier; pass name=")
    backend = backends.serving(host_target().id if target is None else target)
    return backend.author(sinks, named)
