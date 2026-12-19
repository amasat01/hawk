# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Kernels written in native C++, raised into hawk kernels: :func:`raise_kernel`, and written back: :func:`write_kernel`.

:func:`write_derivative` is the two together for a build: it raises a kernel from source text or files, differentiates
it and returns the derivative as C++ text that records what it was derived from, which :func:`derivative_is_current`
checks against the source.

The library of a target does the raising with the compiler and the headers it holds; hawk forwards the author's build
(the entry file, the roots, the include folders, the definitions, the language standard) and makes a kernel of the answer.
The library also writes a kernel as C++ text, which hawk returns as it is.
"""

from __future__ import annotations

import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from os import PathLike
from pathlib import Path

from types import MappingProxyType

from . import _ir, backends
from .artifact import default_cache_dir
from .diff.transform import Derived, jvp, vjp
from .errors import HawkError
from .trace import decl
from .trace.kernel import Kernel, correction_slots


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
    ``-`` otherwise. A terminated mask is ``terminated plane bool``. A written plane that holds the correction of a compensated
    add ends its line with ``corrects <plane>``.
    """
    fields = line.split()
    corrects = ""
    if len(fields) > 2 and fields[-2] == "corrects":
        *fields, _, corrects = fields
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
    if corrects and role != "plane_out":
        raise HawkError(
            f"raise_kernel: the plane {plane!r} is a {role}, which holds no correction of {corrects!r}"
        )
    if role == "plane_out":
        return plane, replace(decl.WideOut[payload], companion_of=corrects)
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


def _raise(
    request: str | PathLike | Mapping, name: str, target: str | None
) -> tuple[Kernel, tuple[str, ...]]:
    """The kernel ``name`` raised from ``request`` as :func:`raise_kernel` does, and the project files the library says it read."""
    if isinstance(request, Mapping):
        asked = dict(request)
    elif isinstance(request, (str, PathLike)):
        asked = {"response_files": [str(Path(request).resolve())]}
    else:
        raise HawkError(
            f"raise_kernel: the request is a response file path or a mapping, not {type(request).__name__}"
        )
    asked["kernels"] = [name]
    backend = backends.serving(backends.host_id() if target is None else target)
    work = default_cache_dir() / "raise"
    work.mkdir(parents=True, exist_ok=True)
    # The library builds and runs a program in the folder it is given, so every call gets a folder of its own: two
    # calls for one kernel at the same time would otherwise write the same files.
    with tempfile.TemporaryDirectory(dir=work) as out:
        asked["out"] = out
        reply = backend.raise_kernels(asked)
    [raised] = reply["kernels"]
    roots = _ir.new_context().load(raised["ir"])
    # a raised body has no parent kernel and states no width: its extents decide
    kernel = Kernel(
        name.replace("::", "_"),
        tuple(roots),
        _planes(raised["planes"]),
        index_width=None,
    )
    return kernel, tuple(reply["project"])


def raise_kernel(
    request: str | PathLike | Mapping, name: str, *, target: str | None = None
) -> Kernel:
    """The kernel ``name``, written in native C++, as a hawk kernel that differentiates, builds and runs like an authored one.

    ``request`` is the path of a compiler response file, or a mapping of the author's build: ``entry`` (the file that
    includes the kernels), ``roots``, ``include``, ``define`` and ``std``. ``name`` is the kernel's qualified C++ name.
    The library serving ``target`` (default: the one a build links its library with) raises it and states what
    it refuses, which is raised as :class:`~hawk.errors.HawkError` with its sentence.
    """
    return _raise(request, name, target)[0]


def _function_name(kernel: Kernel | Derived) -> str:
    """The name a written kernel takes when none is asked: its own, or the primal's and the direction."""
    if isinstance(kernel, Derived):
        return f"{kernel.primal or 'derivative'}_{kernel.kind}"
    return kernel.name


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
    if not isinstance(kernel, (Derived, Kernel)):
        raise HawkError(
            f"write_kernel: a kernel is required, not {type(kernel).__name__}"
        )
    named = name or _function_name(kernel)
    sinks = tuple(kernel if isinstance(kernel, Derived) else kernel.sinks)
    if not named.isidentifier():
        raise HawkError(f"write_kernel: {named!r} is not a C++ identifier; pass name=")
    backend = backends.serving(backends.host_id() if target is None else target)
    found = correction_slots(
        getattr(kernel, "planes", None) or {}, kernel.companions, sinks
    )
    corrections = [(slot.name, slot.companion_of) for slot, _ in found]
    return backend.author(sinks, named, corrections)


#: The first line of a derivative written by :func:`write_derivative`: what it was derived from, in a fixed form.
_RECORD = re.compile(
    r"// derived by hawk: kernel=(?P<kernel>\S+) direction=(?P<direction>forward|reverse) wrt=(?P<wrt>\S+) "
    r"primal=(?P<primal>[0-9a-f]{64}) name=(?P<name>\w+)"
)
#: The differentiating transform of each direction.
_DIRECTIONS = MappingProxyType({"forward": jvp, "reverse": vjp})


@dataclass(frozen=True)
class DerivativeRecord:
    """What a written derivative says it was derived from: the kernel, the direction, the inputs differentiated, the
    digest of the raised primal and the name of the written function."""

    kernel: str
    direction: str
    wrt: tuple[str, ...]
    primal: str
    name: str


def derivative_record(text: str) -> DerivativeRecord | None:
    """The record on the first line of ``text`` as written by :func:`write_derivative`, or ``None`` when it has none."""
    found = _RECORD.fullmatch(text.split("\n", 1)[0])
    if found is None:
        return None
    fields = found.groupdict()
    return DerivativeRecord(**{**fields, "wrt": tuple(fields["wrt"].split(","))})


@dataclass(frozen=True)
class Portion:
    """Lines ``first`` to ``last`` (counted from 1, both included) of the file ``path``, taken as C++ text.

    A source of :func:`write_derivative` may be a portion of a file when a kernel sits among code that is not to be
    raised. The portion is read as a text of its own, so what it includes by a relative name is found in the folder of
    the file, which is a root and an include folder of the build as for a whole file, and a line a refusal names is
    counted from the first line of the portion.
    """

    path: str | PathLike
    first: int
    last: int

    def text(self) -> str:
        """The lines of the portion."""
        lines = Path(self.path).read_text().splitlines(keepends=True)
        if not 1 <= self.first <= self.last <= len(lines):
            raise HawkError(
                f"write_derivative: the portion {self.first}-{self.last} of {self.path} is not within its "
                f"{len(lines)} lines; a portion is first-last, counted from 1 with first <= last"
            )
        return "".join(lines[self.first - 1 : self.last])


def _raise_source(
    source: str | PathLike | Portion | Sequence[str | PathLike | Portion],
    kernel: str,
    include: Sequence[str | PathLike],
    define: Sequence[str],
    std: str | None,
    target: str | None,
) -> tuple[Kernel, tuple[str, ...]]:
    """The kernel ``kernel`` raised from ``source``: C++ texts and files, in order, as one translation unit, and the
    files of ``source`` and of the headers it includes that the library read.

    A text is written into a folder of its own under the cache and included from an entry file there; a file is
    included by its name, and its folder is a root and an include folder of the build (the library reads a file by the
    name its include is spelled with, which an absolute path would not match, so two files of one name are refused).
    """
    parts = [source] if isinstance(source, (str, PathLike, Portion)) else list(source)
    if not parts:
        raise HawkError(
            "write_derivative: the source is empty; pass C++ text, a file or a list of them"
        )
    work = default_cache_dir() / "raise"
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as folder:
        roots, includes = [], [str(Path(folder))]
        lines, named, watched = [], {}, []
        for at, part in enumerate(parts):
            if isinstance(part, PathLike):
                path = Path(part).resolve()
                clash = named.setdefault(path.name, path)
                if clash != path:
                    raise HawkError(
                        f"write_derivative: {clash} and {path} are both named {path.name}; "
                        "a file is included by its name, so give them different names"
                    )
                roots.append(str(path.parent))
                includes.append(str(path.parent))
                lines.append(f'#include "{path.name}"')
            elif isinstance(part, (str, Portion)):
                (Path(folder) / f"part{at}.h").write_text(
                    part if isinstance(part, str) else part.text()
                )
                lines.append(f'#include "part{at}.h"')
                if isinstance(part, Portion):
                    holder = Path(part.path).resolve()
                    watched.append(str(holder))
                    roots.append(str(holder.parent))
                    includes.append(str(holder.parent))
            else:
                raise HawkError(
                    f"write_derivative: a source is C++ text, a file path or a Portion, not {type(part).__name__}"
                )
        entry = Path(folder) / "entry.cpp"
        entry.write_text("\n".join(lines) + "\n")
        build = {
            "entry": str(entry),
            "roots": [str(Path(folder)), *roots],
            "include": [*includes, *map(str, include)],
            "define": list(define),
        }
        if std is not None:
            build["std"] = std
        primal, read = _raise(build, kernel, target)
        # the texts' own folder is gone when this returns: a build cannot watch it
        scratch = Path(folder).resolve()
        kept = {f for f in read if not Path(f).is_relative_to(scratch)}
        return primal, tuple(sorted(kept | set(watched)))


def derive_with_closure(
    source: str | PathLike | Portion | Sequence[str | PathLike | Portion],
    kernel: str,
    *,
    wrt: Sequence[str],
    direction: str = "forward",
    name: str | None = None,
    include: Sequence[str | PathLike] = (),
    define: Sequence[str] = (),
    std: str | None = None,
    target: str | None = None,
) -> tuple[str, tuple[str, ...]]:
    """:func:`write_derivative` and, with the text, the project files the raise read: the files a build must watch.

    The files are what the library states it read under the folders of the file sources and the ``include`` folders (absolute and sorted); the
    command line writes them as a dependency file. Not part of the public interface of the package.
    """
    if direction not in _DIRECTIONS:
        raise HawkError(
            f"write_derivative: the direction is 'forward' or 'reverse', not {direction!r}"
        )
    wrt = tuple(wrt)
    primal, closure = _raise_source(source, kernel, include, define, std, target)
    derived = _DIRECTIONS[direction](primal, wrt=wrt)
    named = name or _function_name(derived)
    body = write_kernel(derived, name=named, target=target)
    record = (
        f"// derived by hawk: kernel={kernel} direction={direction} wrt={','.join(wrt)} "
        f"primal={_ir.digest(primal.walk)} name={named}"
    )
    return f"{record}\n{body}", closure


def write_derivative(
    source: str | PathLike | Portion | Sequence[str | PathLike | Portion],
    kernel: str,
    *,
    wrt: Sequence[str],
    direction: str = "forward",
    name: str | None = None,
    include: Sequence[str | PathLike] = (),
    define: Sequence[str] = (),
    std: str | None = None,
    target: str | None = None,
) -> str:
    """The derivative of the C++ kernel ``kernel`` with respect to ``wrt``, as C++ text led by a record line.

    ``source`` is C++ text, the path of a file, a :class:`Portion` of a file, or a list of those, which together are one
    translation unit; files are included by their name, so two files of one name are refused. ``direction`` is ``"forward"`` or
    ``"reverse"``; the function is called ``name`` (default as :func:`write_kernel`). ``include``, ``define``
    (``N`` or ``N=V``) and ``std`` are the author's build.
    The text after the first line is what :func:`write_kernel` returns for the derivative; the first line records
    what it was derived from, so that :func:`derivative_is_current` can tell when the source has moved on. The same
    inputs give the same bytes. A refusal of the library is raised as :class:`~hawk.errors.HawkError` with its sentence.
    """
    return derive_with_closure(
        source,
        kernel,
        wrt=wrt,
        direction=direction,
        name=name,
        include=include,
        define=define,
        std=std,
        target=target,
    )[0]


def derivative_is_current(
    text: str,
    source: str | PathLike | Portion | Sequence[str | PathLike | Portion],
    *,
    include: Sequence[str | PathLike] = (),
    define: Sequence[str] = (),
    std: str | None = None,
    target: str | None = None,
) -> bool:
    """Whether the derivative ``text`` was derived from the kernel as ``source`` defines it now.

    The kernel named in the record is raised again and its IR digest compared with the recorded one, so an edit that
    changes no computation (a comment, the layout) leaves the derivative current. The text must carry the record
    :func:`write_derivative` writes.
    """
    record = derivative_record(text)
    if record is None:
        raise HawkError(
            "derivative_is_current: the text has no record line; write it with hawk.write_derivative"
        )
    primal = _raise_source(source, record.kernel, include, define, std, target)[0]
    return _ir.digest(primal.walk) == record.primal
