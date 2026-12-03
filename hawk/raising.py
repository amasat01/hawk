# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Kernels written in native C++, raised into hawk kernels: :func:`raise_kernel`, and written back: :func:`write_kernel`.

The library of a target does the raising with the compiler and the headers it holds; hawk forwards the author's build
(the entry file, the roots, the include folders, the definitions, the language standard) and makes a kernel of the answer.
The library also writes a kernel as C++ text, which hawk returns as it is.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from os import PathLike
from pathlib import Path

from . import _ir, ospreys
from .artifact import default_cache_dir
from .errors import HawkError
from .targets import host_target
from .trace import decl
from .trace.kernel import Kernel


def _declaration(plane: str, role: str, dtype: str):
    """The declaration of one plane of a raised kernel, from its line of the plane report."""
    # The scalar types a raised kernel's planes can have, by the name the plane report states.
    scalars = {"f64": decl.Scalar, "i32": decl.Int32}
    if dtype not in scalars:
        raise HawkError(
            f"raise_kernel: the plane {plane!r} has the type {dtype!r}; the types hawk takes are {sorted(scalars)}"
        )
    scalar = scalars[dtype]
    if role == "plane_in":
        return decl.Plane("in", scalar)
    if role == "uniform":
        return decl.Param
    if role == "mutable":
        return decl.Mutable[scalar]
    raise HawkError(
        f"raise_kernel: the plane {plane!r} has the role {role!r}; the roles hawk takes are plane_in, uniform, mutable"
    )


def _planes(report: str) -> dict:
    """The declarations of the planes a plane report states, one ``role plane dtype`` line each."""
    planes = {}
    for line in report.splitlines():
        role, plane, dtype = line.split()
        planes[plane] = _declaration(plane, role, dtype)
    return planes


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
    asked.pop("out", None)
    key = hashlib.sha256(json.dumps(asked, sort_keys=True).encode()).hexdigest()
    asked["out"] = str(default_cache_dir() / "raise" / key)
    osprey = ospreys.serving(host_target().id if target is None else target)
    [raised] = osprey.raise_kernels(asked)["kernels"]
    roots = _ir.new_context().load(raised["ir"])
    return Kernel(name.replace("::", "_"), tuple(roots), _planes(raised["planes"]))


def write_kernel(kernel: Kernel, *, target: str | None = None) -> str:
    """The C++ text of ``kernel`` as an author would write it: its includes and one function named after the kernel.

    The library serving ``target`` (default: the one a build links its library with) writes the text, so that raising it
    with :func:`raise_kernel` gives a kernel of the same IR digest. A construct the library has no author spelling for
    refuses the call, as :class:`~hawk.errors.HawkError` naming the kernel and the construct; no partial text is returned.
    """
    if not isinstance(kernel, Kernel):
        raise HawkError(
            f"write_kernel: a kernel is required, not {type(kernel).__name__}"
        )
    osprey = ospreys.serving(host_target().id if target is None else target)
    return osprey.author(tuple(kernel.sinks), kernel.name)
