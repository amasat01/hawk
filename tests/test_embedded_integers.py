# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Integer planes are read, computed on and written by the C target with NumPy's integer edges.

Every operator is run over all pairs of edge values (the ends of the range, zero, minus one, shifts of the width and more) and compared
with NumPy, the independent oracle for wrapping, floor division, the sign of a remainder and the zero a zero divisor gives.
"""

from __future__ import annotations

import _embedded as E
import numpy as np
import pytest

import hawk
from hawk import Int32, Mutable, Scalar, UInt32
from hawk import math as m
from hawk.embedded import export

INT32_EDGES = [0, 1, -1, 2, -2, 3, 7, -7, 31, 32, 33, 12345, -98765, 2**31 - 1, -(2**31)]
UINT32_EDGES = [0, 1, 2, 3, 7, 31, 32, 33, 12345, 2**31 - 1, 2**31, 4_000_000_000, 2**32 - 1]


def _ops(a, b, least, most, pick):
    """The operator set, spelled once for the traced body and for NumPy."""
    return {"add": a + b, "sub": a - b, "mul": a * b, "fdiv": a // b, "mod": a % b, "band": a & b, "bor": a | b,
            "bxor": a ^ b, "shl": a << b, "shr": a >> b, "inv": ~a, "neg": -a, "absv": abs(a), "mn": least(a, b),
            "mx": most(a, b), "lit": a * 3 + 1, "lt": pick(a < b, a, b), "eq": pick(a == b, a, b)}


@hawk.kernel
def ops_i32(a: Int32, b: Int32, add: Mutable[Int32], sub: Mutable[Int32], mul: Mutable[Int32], fdiv: Mutable[Int32],
            mod: Mutable[Int32], band: Mutable[Int32], bor: Mutable[Int32], bxor: Mutable[Int32], shl: Mutable[Int32],
            shr: Mutable[Int32], inv: Mutable[Int32], neg: Mutable[Int32], absv: Mutable[Int32], mn: Mutable[Int32],
            mx: Mutable[Int32], lit: Mutable[Int32], lt: Mutable[Int32], eq: Mutable[Int32]):
    add = a + b
    sub = a - b
    mul = a * b
    fdiv = a // b
    mod = a % b
    band = a & b
    bor = a | b
    bxor = a ^ b
    shl = a << b
    shr = a >> b
    inv = ~a
    neg = -a
    absv = abs(a)
    mn = m.minimum(a, b)
    mx = m.maximum(a, b)
    lit = a * 3 + 1
    lt = m.where(a < b, a, b)
    eq = m.where(a == b, a, b)


@hawk.kernel
def ops_u32(a: UInt32, b: UInt32, add: Mutable[UInt32], sub: Mutable[UInt32], mul: Mutable[UInt32], fdiv: Mutable[UInt32],
            mod: Mutable[UInt32], band: Mutable[UInt32], bor: Mutable[UInt32], bxor: Mutable[UInt32],
            shl: Mutable[UInt32], shr: Mutable[UInt32], inv: Mutable[UInt32], neg: Mutable[UInt32],
            absv: Mutable[UInt32], mn: Mutable[UInt32], mx: Mutable[UInt32], lit: Mutable[UInt32], lt: Mutable[UInt32],
            eq: Mutable[UInt32]):
    add = a + b
    sub = a - b
    mul = a * b
    fdiv = a // b
    mod = a % b
    band = a & b
    bor = a | b
    bxor = a ^ b
    shl = a << b
    shr = a >> b
    inv = ~a
    neg = -a
    absv = abs(a)
    mn = m.minimum(a, b)
    mx = m.maximum(a, b)
    lit = a * 3 + 1
    lt = m.where(a < b, a, b)
    eq = m.where(a == b, a, b)


@pytest.mark.parametrize(("kernel", "edges", "dtype"), [(ops_i32, INT32_EDGES, np.int32), (ops_u32, UINT32_EDGES, np.uint32)],
                         ids=["int32", "uint32"])
def test_every_integer_operator_matches_numpy_over_the_edge_values(kernel, edges, dtype, tmp_path, cache_dir):
    a, b = np.meshgrid(np.array(edges, dtype=dtype), np.array(edges, dtype=dtype))
    a, b = a.ravel(), b.ravel()
    art = export(kernel, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, a.size, psc_a=a, psc_b=b)
    with np.errstate(all="ignore"):
        want = _ops(a, b, np.minimum, np.maximum, np.where)
    assert status == 0
    for name, expected in want.items():
        got = held[f"mut_{name}"]
        assert got.dtype == dtype
        assert np.array_equal(got, np.asarray(expected, dtype=dtype)), name


@hawk.kernel
def casts(x: Scalar, n: Int32, u: UInt32, to_i: Mutable[Int32], to_u: Mutable[UInt32], back: Mutable[Scalar],
          wrap_u: Mutable[UInt32], wrap_i: Mutable[Int32]):
    to_i = m.int32(x)
    to_u = m.uint32(x)
    back = m.floating(n) * 0.5 + m.floating(u)
    wrap_u = m.uint32(n)
    wrap_i = m.int32(u)


XS = np.array([0.0, -0.0, 0.5, -0.5, 1.9, -1.9, 2147483647.0, 2147483647.9, 2147483648.0, -2147483648.0, -2147483648.9,
               -2147483649.0, 4294967295.0, 4294967295.5, 4294967296.0, 1e20, -1e20, np.inf, -np.inf, np.nan])


def _saturating(x, dtype):
    """The float to integer rule: truncate toward zero, saturate at the range, NaN to zero."""
    info = np.iinfo(dtype)
    return np.clip(np.where(np.isnan(x), 0.0, np.trunc(x)), info.min, info.max).astype(dtype)


def test_conversions_between_reals_and_integers_follow_the_saturating_rule(tmp_path, cache_dir):
    n = np.resize(np.array(INT32_EDGES, np.int32), XS.size)
    u = np.resize(np.array(UINT32_EDGES, np.uint32), XS.size)
    art = export(casts, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, XS.size, psc_x=XS, psc_n=n, psc_u=u)
    assert status == 0
    assert np.array_equal(held["mut_to_i"], _saturating(XS, np.int32))
    assert np.array_equal(held["mut_to_u"], _saturating(XS, np.uint32))
    assert np.array_equal(held["mut_back"], n.astype(np.float64) * 0.5 + u.astype(np.float64))
    assert np.array_equal(held["mut_wrap_u"], n.astype(np.uint32))
    assert np.array_equal(held["mut_wrap_i"], u.astype(np.int32))
