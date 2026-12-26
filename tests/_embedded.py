# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The harness that CALLS an exported C unit the way a caller would.

The report's ``interface`` rows (one per argument, in the header's order) describe the args struct field for field. The unit is
compiled into a shared library with the machine's C compiler and run over a whole range or a partition. Planes are SoA: component
``c`` of sample ``i`` of a plane of ``(W, n)`` is at ``c * n + i``, the layout a NumPy array of that shape has in C order, so the
same array goes to the C unit and to the host build.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
from math import prod
from pathlib import Path

import numpy as np

from hawk import _integers

_SUFFIX = ".dylib" if sys.platform == "darwin" else ".so"


def compiler() -> str:
    """The machine's C compiler: ``$HAWK_CC``, else ``$CC``, else ``cc``."""
    found = (
        os.environ.get("HAWK_CC")
        or (os.environ.get("CC") or "").split(" ")[0]
        or shutil.which("cc")
    )
    if not found:
        raise RuntimeError("no C compiler on this machine")
    return found


#: The standard and the warnings, every one an error, of a strict build: what a plain-C user's own build may ask of the text.
STRICT = ("-std=c11", "-Wall", "-Wextra", "-Werror", "-pedantic")


def cc_shared(artifact, directory: Path, strict: bool = False) -> Path:
    """The unit of ``artifact`` (an :class:`~hawk.embedded.EmbeddedArtifact`) compiled into a shared library under ``directory``,
    without floating-point contraction, so its results are the host build's; ``strict`` builds it under :data:`STRICT`."""
    library = Path(directory) / f"lib{artifact.name}{_SUFFIX}"
    subprocess.run(
        [
            compiler(),
            *(STRICT if strict else ("-std=c99",)),
            "-O2",
            "-ffp-contract=off",
            "-shared",
            "-fPIC",
            f"-I{artifact.directory}",
            str(artifact.c_path),
            "-lm",
            "-o",
            str(library),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return library


def planes(rows, n: int, given: dict, real=np.float64) -> dict:
    """``{field: array}`` for every plane row: a given one as a contiguous array of the unit's real type, an output zero-filled at
    ``(W, n)`` and a scalar plane at ``(n,)``."""
    out = {}
    for row in rows:
        if row["role"] == "uniform":
            continue
        shape = (n,) if not row["shape"] else (prod(row["shape"]), n)
        value = given.get(row["field"])
        kind = _array_type(row["dtype"], real)
        out[row["field"]] = (
            np.zeros(shape, dtype=kind)
            if value is None
            else np.ascontiguousarray(value, dtype=kind)
        )
    return out


def _array_type(dtype: str, real):
    """The NumPy type of a plane of ``dtype``: an integer at the width and sign of its row in the integer table, a bool one
    byte, else the unit's real."""
    if dtype in _integers.BITS:
        return np.dtype(_integers.wire_dtype(dtype))
    return np.uint8 if dtype == "bool" else real


def _uniform_type(row: dict, single: bool):
    """The C type of a by-value argument: an integer uniform at the width and sign of its row in the integer table, else
    the unit's real."""
    if row["dtype"] in _integers.BITS:
        return getattr(ctypes, f"c_{_integers.wire_dtype(row['dtype'])}")
    return ctypes.c_float if single else ctypes.c_double


def run_c(
    artifact,
    directory,
    n: int,
    *,
    base: int = 0,
    count: int | None = None,
    uniforms: dict | None = None,
    strict: bool = False,
    once: bool = False,
    **given,
) -> tuple:
    """Run the exported unit: ``(status, {field: plane})`` after ``<name>_c(args, base, count, n)``. ``given`` maps a field name to
    its input array; ``uniforms`` maps a uniform's field name to its value; ``strict`` builds the unit under :data:`STRICT`. A unit
    that runs once per run (``once``) is called as ``<name>_c(args)`` over planes of ``n`` cells."""
    rows = artifact.report["interface"]
    single = artifact.report["scalar_mode"] == "float32"
    held = planes(rows, n, given, np.float32 if single else np.float64)
    fields = []
    for row in rows:
        fields.append(
            (
                row["field"],
                _uniform_type(row, single)
                if row["role"] == "uniform"
                else ctypes.c_void_p,
            )
        )
        if "length" in row:
            fields.append((row["length"], ctypes.c_int64))

    class Args(ctypes.Structure):
        _fields_ = fields

    args = Args()
    for row in rows:
        name = row["field"]
        if row["role"] == "uniform":
            setattr(args, name, (uniforms or {})[name])
        else:
            setattr(args, name, held[name].ctypes.data)
        if "length" in row:
            setattr(args, row["length"], held[name].shape[-1])
    function = getattr(
        ctypes.CDLL(str(cc_shared(artifact, directory, strict))), f"{artifact.name}_c"
    )
    function.restype = ctypes.c_int
    if once:
        function.argtypes = [ctypes.c_void_p]
        return function(ctypes.byref(args)), held
    function.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
    ]
    status = function(ctypes.byref(args), base, n if count is None else count, n)
    return status, held
