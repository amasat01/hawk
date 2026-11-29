# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The Metal target's ABI: the ``<name>.metal`` translation unit around a rendered body.

THE KERNEL ABI (eagle's Metal launch packs to it). The kernel takes one argument table entry per slot of the
sidecar's ``arg_spec``, in that order, then three more:

* a ``uniform`` is a ``constant`` value: ``hawk_real_t`` (float), or ``hawk_int_t`` (long) for an integer one;
* a plane the sample index addresses through its pitch (``out``, ``vec_in``, ``mat_in``, a shaped ``mutable``) is
  one ``device`` buffer, SoA with pitch ``n_samples``;
* every other plane (``per_sample``, ``lookup``, ``terminated``, a scalar ``mutable``, ``wide_in``, ``wide_out``,
  ``accum_out``) is a ``device`` buffer followed by its ``constant long <binding>_len``, the plane's element count;
* ``nsamples`` takes no entry;
* then ``hawk_base``, ``hawk_count`` and ``n_samples`` (``constant long``), which the backend appends, and the
  thread's position in the grid. The thread at position ``t`` runs sample ``hawk_base + t``.

The unit is the MSL core closure (with the prelude that pins safe math and no contraction), the C target's type
names mapped to MSL types, hawk's helpers (their pointers in the address space they point into, their libm and core
calls in MSL), and the kernel. Every real literal is the float32 value the host build would round it to, written so
that MSL parses it to that same value.
"""

from __future__ import annotations

import math
import re
import struct

from aether_dsc import msl_core

from ..embedded.abi import _helper_fn, _helper_order
from ..embedded.spelling import LIBM_NAMES
from ..emit.spelling import _real_literal, binding_name, finish_binding, param_cell_binding
from ..ir import HawkError
from .writer import NO_MSL_LIBM

#: Element dtype -> its MSL type in a plane (the C target's names; the prelude maps them).
_ELEM = {"f64": "hawk_real_t", "f32": "hawk_real_t", "i32": "hawk_int_t", "i64": "hawk_int_t",
         "int32": "int32_t", "uint32": "uint32_t", "bool": "uint8_t"}
#: Roles addressed through the sample pitch: one buffer, no length.
_PITCHED = ("out", "vec_in", "mat_in")
#: Metal's argument table: buffer indices 0..30. The backend takes the last three (base, count, n_samples).
METAL_SLOTS = 31
KERNEL_SLOTS = METAL_SLOTS - 3

#: The C target's type names and literal macros, in MSL.
_SCALARS = """\
// hawk: the C target's scalar spellings, in MSL
typedef float hawk_real_t;
typedef long hawk_int_t;
typedef long int64_t;
typedef int int32_t;
typedef uint uint32_t;
typedef uchar uint8_t;
typedef float aether_c_f32_t;
#ifndef INT64_C
#define INT64_C(x) (x##L)
#endif
#ifndef INT32_C
#define INT32_C(x) (x)
#endif
#ifndef UINT32_C
#define UINT32_C(x) (x##U)
#endif
using metal::isnan;
using metal::isinf;
using metal::isfinite;"""

_STRUCT_NAME = re.compile(r"\baether_c_f(?:32|64)_((?:vec\d+)|(?:mat\d+x\d+))_t\b")
_REAL_LITERAL = re.compile(r"\(\(hawk_real_t\)(-?[0-9][\w.+\-]*)\)")
_C_CORE_CALL = re.compile(r"\baether_c_f(?:32|64)_(\w+?)\(")
_SIGNATURE_POINTER = re.compile(r"([(,]\s*)((?:const\s+)?[A-Za-z_]\w*\s*\*)")


# --------------------------------------------------------------------------------------------------------------
# the kernel's argument table


def _handle(role: str, shape) -> bool:
    """A plane passed with its element count (see the module docstring)."""
    if role in _PITCHED:
        return False
    return not (role == "mutable" and shape)


def params(walk) -> list[dict]:
    """The kernel's argument table, in ``arg_spec`` order: ``{"field", "decl", "kind", "role", "name"}`` per
    entry, ``kind`` one of ``buffer``, ``length``, ``value``."""
    out = []
    for role, name in walk.arg_spec:
        if role == "nsamples":
            continue
        t = walk.slot_types[(role, name)]
        field = binding_name(role, name)
        if role == "uniform":
            elem = "hawk_real_t" if t.dtype in ("f64", "f32") else "hawk_int_t"
            out.append({"field": field, "decl": f"constant {elem}& {field}", "kind": "value",
                        "role": role, "name": name})
            continue
        elem = "uint8_t" if role == "terminated" else _ELEM[t.dtype]
        out.append({"field": field, "decl": f"device {elem}* {field}", "kind": "buffer", "role": role,
                    "name": name})
        if _handle(role, t.shape):
            out.append({"field": f"{field}_len", "decl": f"constant long& {field}_len", "kind": "length",
                        "role": role, "name": name})
    return out


def _uses(body: str, ident: str) -> bool:
    return re.search(rf"\b{re.escape(ident)}\b", body) is not None


def _bindings(table: list[dict], body: str) -> list[str]:
    """A parameter cell loaded once, and the finish mask's writable twin."""
    lines = []
    for p in table:
        if p["kind"] != "buffer":
            continue
        if p["role"] == "lookup" and _uses(body, param_cell_binding(p["name"])):
            elem = p["decl"].split()[1].rstrip("*")
            lines.append(f"const {elem} {param_cell_binding(p['name'])} = {p['field']}[0];")
        if p["role"] == "terminated" and _uses(body, finish_binding(p["name"])):
            lines.append(f"device uint8_t* {finish_binding(p['name'])} = {p['field']};")
    return lines


def refuse_unbindable(name: str, table: list[dict]) -> None:
    """Refuse, by name, an argument table larger than Metal binds (:data:`KERNEL_SLOTS` for the kernel)."""
    if len(table) > KERNEL_SLOTS:
        raise HawkError(f"{name!r}: the kernel takes {len(table)} argument slots (a uniform or a pitched plane "
                        f"one, any other plane two: its buffer and length), and Metal binds {KERNEL_SLOTS} beside "
                        "the partition; the metal target refuses it. Pass related numbers as one table, or split "
                        "the kernel")


def _entry(name: str, table: list[dict], body: str) -> str:
    args = [f"{p['decl']} [[buffer({k})]]" for k, p in enumerate(table)]
    k = len(table)
    args += [f"constant long& hawk_base [[buffer({k})]]", f"constant long& hawk_count [[buffer({k + 1})]]",
             f"constant long& n_samples [[buffer({k + 2})]]", "uint hawk_t [[thread_position_in_grid]]"]
    lines = [f"kernel void {name}(" + ",\n    ".join(args) + ")", "{",
             "    if ((long)hawk_t >= hawk_count) {", "        return;", "    }",
             "    const long hawk_i = hawk_base + (long)hawk_t;"]
    lines += [f"    {b}" for b in _bindings(table, body)]
    lines += ["    {", body, "    }", "}"]
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------------------------
# hawk's helpers, in MSL


def _helper_text(fn, base: str, mode) -> str:
    """A C helper's text in MSL: each pointer parameter in its address space (a plane is ``device``, a local the
    linear algebra reads by address is ``thread``), libm and core calls in MSL."""
    space = "device" if base in ("load", "store") else "thread"
    text = []
    for line in fn.text.splitlines():
        if line.startswith("static inline "):
            line = _SIGNATURE_POINTER.sub(lambda m: f"{m.group(1)}{space} {m.group(2)}", line)
        text.append(line)
    text = "\n".join(text)
    for name in fn.libm:
        stem = name[:-1] if mode.id == "float32" and name.endswith("f") and name[:-1] in LIBM_NAMES else name
        if stem in NO_MSL_LIBM:
            raise HawkError(f"hawk helper {fn.name} calls {stem}, which has no Metal spelling")
        text = re.sub(rf"\b{re.escape(name)}\(", f"aether::msl::libm::{stem}(", text)
    return text


def helper_closure(writer) -> tuple[str, list[str]]:
    """hawk's helpers in dependency order, in MSL, and their names."""
    order = _helper_order(writer)
    texts = []
    for name in order:
        base, _shape = writer.helper_requests[name]
        texts.append(_helper_text(_helper_fn(writer, name), base, writer.mode))
    return "\n".join(texts), order


# --------------------------------------------------------------------------------------------------------------
# the translation unit


def _float32_literal(match) -> str:
    """``((hawk_real_t)x)`` with ``x`` replaced by the float32 value the host build rounds it to, written exactly,
    so MSL parses that value whether it reads the literal as a float or as a double."""
    value = float(match.group(1))
    try:
        rounded = struct.unpack("f", struct.pack("f", value))[0]
    except OverflowError:                       # past the float32 range: the host build rounds it to infinity
        rounded = math.copysign(math.inf, value)
    return f"((hawk_real_t){_real_literal(rounded)})"


def _shape_of(tag: str) -> tuple:
    if tag.startswith("vec"):
        return (int(tag[3:]),)
    r, c = tag[3:].split("x")
    return (int(r), int(c))


def tu_text(name: str, sidecar_walk, mode, body: str, writer) -> str:
    """The ``<name>.metal`` text. ``sidecar_walk`` is the walk the sidecar describes (its ``arg_spec`` is the
    kernel's argument table); ``body`` the body rendered through ``writer``."""
    from .. import __version__

    table = params(sidecar_walk)
    refuse_unbindable(name, table)
    helpers, _order = helper_closure(writer)
    kernel = _entry(name, table, body)
    code = "\n\n".join(t for t in (helpers, kernel) if t)
    # a helper's call into the C core is the MSL core's function of the same stem
    for stem in sorted(set(_C_CORE_CALL.findall(code))):
        if stem != "sign":
            raise HawkError(f"hawk helper core call aether_c_*_{stem} has no MSL mapping")
        writer.msl_core["sign"] = msl_core.function("sign")
    code = _C_CORE_CALL.sub(lambda m: f"aether::msl::{m.group(1)}(", code)
    tags = sorted(set(_STRUCT_NAME.findall(code)))
    structs = {msl_core.struct(_shape_of(t)).name for t in tags} | set(writer.structs)
    core = msl_core.emit(sorted(set(writer.msl_core) | structs))
    aliases = "\n".join(f"typedef aether::msl::{t} aether_c_f32_{t}_t;" for t in tags)
    head = f"// {name}.metal -- generated by hawk {__version__}; do not edit."
    text = "\n\n".join(t for t in (head, core.rstrip("\n"), _SCALARS, aliases, code) if t) + "\n"
    return _REAL_LITERAL.sub(_float32_literal, text)


__all__ = ["helper_closure", "params", "tu_text"]
