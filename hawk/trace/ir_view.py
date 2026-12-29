# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``kernel.ir``: a kernel's IR as text, for a person to read or to record.

``print(kernel.ir)`` shows the reading form: one line per value, loops and groups as blocks, each call in the words
a kernel is written with. The IR library writes it from hawk's words table below; hawk adds the header line. The
reading form may change in any release and is never parsed. ``kernel.ir.as_text()`` is the exact form, the text a
build hands the backend: its grammar is fixed by the IR contract named on its first line.
"""

from __future__ import annotations

import json
from typing import Any

from .. import _ir

_SAME_NAME = (
    "abs acos acosh asin asinh atan atan2 atanh cbrt ceil copysign cos cosh erf erfc exp exp2 expm1 fdim floor fma "
    "fmod hypot log log10 log1p log2 remainder rint round rsqrt sign sin sinh spacing sqrt tan tanh trunc clip isnan "
    "isinf isfinite dot cross norm sum vec outer transpose cho_solve lu_solve quat_mul quat_conj quat_recip "
    "quat_rotate as_pure as_vec3 ray_tri ray_aabb ray_sphere"
)

#: hawk's words for the reading form, by category: what a user of hawk reads where the IR has its own word. A key
#: with no word prints as the IR's key itself (``Op.chol(a)``), never as an invented name: so a key gets a word only
#: when hawk has a public spelling for it. Every word is a public name of hawk (a test resolves each one), except
#: ``array``, the word the documentation uses for an input array.
WORDS = json.dumps(
    {
        "role": {
            "plane_in": "array",
            "wide_in": "array",
            "lookup": "Table",
            "uniform": "Param",
            "terminated": "Terminated",
            "mutable": "Mutable",
            "plane_out": "Mutable",
        },
        "tag": {"index": "Index"},
        "dtype": {
            "f64": "float64",
            "f32": "float32",
            "i32": "index32",
            "i64": "index64",
            "int32": "int32",
            "uint32": "uint32",
            "uint64": "uint64",
            "bool": "bool",
        },
        "call": {
            "Select": "where",
            "Dispatch": "dispatch",
            "Group": "hawk.group",
            "GroupReduce.sum": "g.sum",
            "GroupReduce.min": "g.min",
            "GroupReduce.max": "g.max",
            "GroupReduce.any": "g.any",
            "GroupReduce.all": "g.all",
            "GroupScan.sum": "g.scan",
            "GroupRank": "g.rank",
            "GroupSize": "g.size",
            "Barrier": "g.barrier",
            "SampleSum.sum": "hawk.sum",
            "SampleSum.min": "hawk.min",
            "SampleSum.max": "hawk.max",
            "ReduceSamples.sum": "hawk.sum",
            "ReduceSamples.min": "hawk.min",
            "ReduceSamples.max": "hawk.max",
            "Op.min": "fmin",
            "Op.max": "fmax",
            "Op.minimum": "minimum",
            "Op.maximum": "maximum",
            "Op.land": "logical_and",
            "Op.lor": "logical_or",
            "Op.lnot": "logical_not",
            # the operations hawk.math spells with the IR's own name
            **{f"Op.{kind}": kind for kind in _SAME_NAME.split()},
        },
        "keyword": {"Group.count": "lanes", "Group.axes": "over"},
    }
)


class KernelIR:
    """The IR of one kernel as text: ``str`` (and ``repr``) is the reading form, :meth:`as_text` the exact form.

    A new view is made at each ``kernel.ir``; it holds the kernel's sinks, not a copy of the graph, and offers
    nothing else: no node access, no comparison, no parsing back.
    """

    __slots__ = ("_sinks", "_header")

    def __init__(self, kernel: Any) -> None:
        self._sinks = kernel.sinks
        self._header = _header(kernel)

    def as_text(self) -> str:
        """The exact form: the text a build hands the backend for this kernel's body, one line per node."""
        return _ir.dump_text(self._sinks)

    def __str__(self) -> str:
        """The reading form: the header line, then the body in hawk's words, four spaces per block."""
        return f"{self._header}\n{_ir.reading_text(self._sinks, WORDS).rstrip()}"

    __repr__ = __str__


def _header(kernel: Any) -> str:
    """The first line of the reading form: the kernel's name, what the types are, and a chain's stages."""
    head = f"kernel {kernel.name}, shapes per sample, types as traced (before a build's precision=)"
    members = kernel.members
    if members:
        head += f"; runs as stages {', '.join(m.name for m in members)} (each has its own .ir)"
    return head
