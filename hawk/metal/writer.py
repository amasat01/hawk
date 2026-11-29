# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The MSL writer: the Metal target's spelling of every text the body renderer produces.

It is the plain-C writer (:class:`hawk.embedded.writer.CWriter`) with the spellings MSL does not share:

* the core functions are aether's MSL core (:mod:`aether_dsc.msl_core`), ``aether::msl::<stem>``, built from the
  same rules as the C core, so both compute the same bits;
* rank-0 math is ``aether::msl::libm``, which is ``metal::precise``: a libm name Metal does not provide is refused
  by name;
* a write that other samples share (a keyed scatter, the finish counter, an ``auto`` branch-mix counter) is an
  atomic, because the samples run in parallel threads. A float atomic add is not ordered, so a scattered sum is
  not bit-identical to the serial host sum.

The type names stay the C target's (``hawk_real_t``, ``aether_c_f32_vec3_t``, ...); the translation unit maps
them to MSL types (:mod:`hawk.metal.abi`).
"""

from __future__ import annotations

from aether_dsc import msl_core

from ..embedded.spelling import ctype, libm_name
from ..embedded.writer import CWriter
from ..emit.spelling import SAMPLE_INDEX_IDENT, binding_name, finish_binding
from ..ir import HawkError
from ..ir.nodes import FACTOR_TAGS, FINISHED_PLANE
from ..types import TensorType

#: C libm names ``metal::precise`` does not provide.
NO_MSL_LIBM = frozenset({"expm1", "log1p", "cbrt", "erf", "erfc", "hypot"})
#: Element dtype -> the MSL atomic type a shared write goes through.
_ATOMIC = {"f64": "metal::atomic_float", "f32": "metal::atomic_float", "int32": "metal::atomic_int",
           "uint32": "metal::atomic_uint"}   # a real is float32 here whatever its IR dtype: the target builds float32


class MslWriter(CWriter):
    """The MSL spelling (see the module docstring)."""

    id = "msl"

    def __init__(self, mode, name: str, sites: dict, **kw) -> None:
        super().__init__(mode, name, sites, **kw)
        #: MSL core items by name (the closure the translation unit emits).
        self.msl_core: dict = {}

    def _ctype(self, ttype: TensorType) -> str:
        if ttype.tag in FACTOR_TAGS:
            return super()._ctype(ttype)
        if ttype.shape:
            self.shapes.add(tuple(ttype.shape))
            self.structs.add(msl_core.struct(tuple(ttype.shape)).name)
        return ctype(ttype, self.mode)

    def _core(self, kind: str, shape=None, shape2=None) -> str:
        fn = msl_core.function(kind, shape=shape, shape2=shape2)
        self.core.add(fn.name)
        self.msl_core[fn.name] = fn
        return f"aether::msl::{fn.name}"

    def _libm(self, fn: str) -> str:
        libm_name(fn, self.mode)                     # an unknown name is refused here
        if fn in NO_MSL_LIBM:
            raise HawkError(f"{self.name!r}: {fn} has no Metal spelling (metal::precise has no {fn}); "
                            "the metal target refuses it")
        self.libm.add(fn)
        return f"aether::msl::libm::{fn}"

    # -- writes other samples share -----------------------------------------------

    def _atomic(self, sink, what: str) -> str:
        atomic = _ATOMIC.get(sink.ttype.dtype)
        if atomic is None:
            raise HawkError(f"{self.name!r}: a {what} into a {sink.ttype.dtype} plane ({sink.name!r}) has no Metal "
                            "atomic (Metal has 32-bit atomics: a real, int32, uint32)")
        return atomic

    def accum_scattered(self, r, sink, target: str, index: str, value: str) -> None:
        """A scattered accumulate: an atomic add at the clamped computed row."""
        atomic = self._atomic(sink, "keyed accumulate")
        value = self._coerce(r, value, sink.value.ttype.dtype, sink.ttype.dtype)
        row = self._clamped(sink, index, f"{target}_len")
        r._emit(f"metal::atomic_fetch_add_explicit((device {atomic}*)&{target}[{row}], {value}, "
                "metal::memory_order_relaxed);")

    def or_scattered(self, r, sink, target: str, index: str, value: str) -> None:
        """A scattered OR: an atomic OR at the clamped computed row."""
        atomic = self._atomic(sink, "keyed OR")
        if atomic == _ATOMIC["f32"]:
            raise HawkError(f"{self.name!r}: a keyed OR into a float plane ({sink.name!r}) has no Metal atomic")
        value = self._coerce(r, value, sink.value.ttype.dtype, sink.ttype.dtype)
        row = self._clamped(sink, index, f"{target}_len")
        r._emit(f"metal::atomic_fetch_or_explicit((device {atomic}*)&{target}[{row}], {value}, "
                "metal::memory_order_relaxed);")

    def mix_count(self, mix: str, k: int, kname: str) -> str:
        """An ``auto`` dispatch's branch-mix count: an atomic add on the branch's ``uint32`` counter."""
        return (f"metal::atomic_fetch_add_explicit((device metal::atomic_uint*)&{mix}[{kname}], 1U, "
                "metal::memory_order_relaxed);")

    def finish(self, r, sink) -> None:
        """The finish epilogue: the sample's own mask through the writable twin, then an atomic add on the
        reserved counter (every finishing sample adds to the same cell)."""
        mask = binding_name("terminated", sink.name)
        cond = r._ref(sink.value)
        counter = binding_name("lookup", FINISHED_PLANE)
        r._emit(f"if (({mask}[{SAMPLE_INDEX_IDENT}] == (uint8_t)0) && {cond}) {{")
        r._emit(f"    {finish_binding(sink.name)}[{SAMPLE_INDEX_IDENT}] = (uint8_t)1;")
        r._emit(f"    metal::atomic_fetch_add_explicit((device metal::atomic_uint*)&{counter}[0], 1U, "
                "metal::memory_order_relaxed);")
        r._emit("}")
