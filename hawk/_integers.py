# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""What an integer is, as the IR contract states it: the width and sign of each integer dtype.

hawk holds no width of its own. The library serves its integer table as two name lists through the binding, read once
here: ``INTEGER_BITS`` (dtype, width pairs) and ``INTEGER_SIGNED`` (the signed dtypes). Every range hawk checks (a
literal's type, a column narrowed to an ``Index`` plane, a sample count) is derived from them.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

import _aerie

from .errors import HawkError


def _table() -> tuple[Mapping[str, int], frozenset[str]]:
    """The library's integer table: each integer dtype's width, and the signed dtypes."""
    library = _aerie.Ctx()
    pairs = library.const_names("INTEGER_BITS")
    bits = MappingProxyType(
        {name: int(width) for name, width in zip(pairs[::2], pairs[1::2])}
    )
    return bits, frozenset(library.const_names("INTEGER_SIGNED"))


#: ``BITS``: dtype -> its width in bits, for every integer dtype of the IR; ``SIGNED``: the integer dtypes whose values
#: are signed (two's complement).
BITS, SIGNED = _table()


def _bits(dtype: str) -> int:
    """The width of the integer dtype ``dtype``; any other name is refused by name."""
    try:
        return BITS[dtype]
    except KeyError:
        raise HawkError(
            f"{dtype!r} is not an integer dtype; the integer dtypes are {sorted(BITS)}"
        ) from None


def range_of(dtype: str) -> tuple[int, int]:
    """The smallest and the largest value the integer dtype ``dtype`` holds."""
    bits = _bits(dtype)
    if dtype in SIGNED:
        return -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    return 0, 2**bits - 1


def index_dtype_for(value: int) -> str:
    """The index dtype of an integer literal: ``"i32"`` when ``value`` fits it, else ``"i64"``; a value past ``i64`` is
    refused by name."""
    for dtype in ("i32", "i64"):
        lo, hi = range_of(dtype)
        if lo <= value <= hi:
            return dtype
    lo, hi = range_of("i64")
    raise HawkError(
        f"the integer {value} is outside the 64-bit index range [{lo}, {hi}]"
    )


def sample_index_dtype(index_width: int | None) -> str:
    """The dtype of the sample index and the sample count of a kernel stating ``index_width`` (``None``: not stated):
    ``"i64"`` for 64, else ``"i32"``."""
    return "i64" if index_width == 64 else "i32"


def winner_dtype(index_width: int | None) -> str:
    """The dtype of a winner plane (the sample that won each element of a keyed store or of an ordered minimum or maximum) in a
    kernel stating ``index_width`` (``None``: not stated): ``"uint64"`` for 64, else ``"uint32"``. The plane is declared,
    filled, read and compared with the sample number in this one dtype."""
    return "uint64" if index_width == 64 else "uint32"


def no_winner(dtype) -> int:
    """The value of an element of a winner plane that no sample won: every bit of the plane's unsigned dtype set, the largest
    value, which the minimum of the sample numbers replaces with any sample. ``dtype`` is the plane's dtype, as a name
    (``"uint32"``, ``"uint64"``) or as the NumPy dtype of the array :meth:`hawk.runtime.BoundPlan.winner` returns, so that
    ``plan.winner("y") == hawk.no_winner(plan.winner("y").dtype)`` marks the elements no sample won; a signed dtype is refused
    by name."""
    name = getattr(dtype, "name", dtype)
    if name in SIGNED:
        raise HawkError(
            f"a winner array is unsigned; {name!r} is a signed integer dtype"
        )
    return 2 ** _bits(name) - 1


def wire_dtype(dtype: str) -> str:
    """The NumPy name of the integer dtype ``dtype`` on the wire: ``"int32"``, ``"int64"``, ``"uint32"`` or ``"uint64"``."""
    bits = _bits(dtype)
    return f"{'' if dtype in SIGNED else 'u'}int{bits}"
