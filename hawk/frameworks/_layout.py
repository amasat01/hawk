# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""How every bridge reads the layout of a call, and the warnings for the copies it
makes. Framework-neutral: it sees shapes only; each framework reorders its own arrays.

A per-sample vector or matrix plane of width ``w >= 2`` is component-major, ``(w, N)``,
as the kernel takes it, or sample-major, ``(N, w)``. All arrays of a call share one of
the two. Under ``layout="auto"`` it is read from the shapes of the call: an array that
fits only one of the two settles it, for the arrays that fit both (``N == w``) too;
arrays that settle it differently, and a call whose vector arrays all fit both, are
refused. ``"samples_last"`` (``(w, N)``) and ``"samples_first"`` (``(N, w)``) state it and
nothing is read; the older words ``"component"`` and ``"sample"`` are refused by name. A plane of
width 1, shape ``(N,)``, has one layout and settles none, but its length states
``N``: an array that fits both layouts only for another ``N`` fits neither.

A refusal of the shapes or the layout of a call is a :class:`ShapeError` on every
bridge: a ``HawkError`` that is also a ``ValueError``.

A warning is raised through the :mod:`warnings` module with the caller's location; a
filter turns it into an error before anything is copied. ``stacklevel`` counts frames up
from the caller of the warning function to the line that is the call site.
"""

from __future__ import annotations

import warnings
from types import MappingProxyType

from hawk.errors import HawkError, LayoutWarning, ShapeError
from hawk.retired import refuse_retired

__all__ = [
    "LAYOUTS",
    "CallLayout",
    "LayoutWarning",
    "ShapeError",
    "is_vector",
    "sample_shape",
    "scalar_plane",
    "warn_noncontiguous",
    "warn_promoted",
]

#: The values of a bridge's ``layout=``.
LAYOUTS = ("auto", "samples_last", "samples_first")

#: Each retired word of ``layout=`` and the row of :data:`hawk.retired.RETIRED` that refuses it.
_MAJOR = MappingProxyType(
    {"samples_last": "component-major", "samples_first": "sample-major"}
)

_RETIRED_WORDS = MappingProxyType(
    {"component": "layout component", "sample": "layout sample"}
)


def warn_promoted(name, have, want, *, stacklevel=1) -> None:
    """Warn that float plane ``name`` of dtype ``have`` is cast up to the call's
    ``want`` (dtype names), a copy on every call."""
    warnings.warn(
        f"array {name!r} is {have}; promoted to {want} (a copy each call): pass "
        f"{want}, or deploy in {have} with hawk.deploy(kernel, precision={have!r})",
        LayoutWarning,
        stacklevel=stacklevel + 1,
    )


def warn_noncontiguous(name, *, stacklevel=1) -> None:
    """Warn that input ``name`` is not contiguous and is copied, on every call."""
    warnings.warn(
        f"array {name!r} is not contiguous; copied (a copy each call): pass a "
        "contiguous array",
        LayoutWarning,
        stacklevel=stacklevel + 1,
    )


def is_vector(sig, name) -> bool:
    """Whether slot ``name`` of the :class:`~hawk.frameworks._kernel_planes.Signature`
    ``sig`` is a per-sample plane that has two layouts."""
    return name not in sig.cells and not sig.is_cell(name) and sig.width(name) > 1


def sample_shape(sig, name, n, layout, cells=1) -> tuple:
    """The shape of slot ``name`` for ``n`` samples in a call read as ``layout``."""
    shape = sig.shape(name, n, cells)
    return shape[::-1] if layout == "samples_first" and is_vector(sig, name) else shape


def scalar_plane(sig, shapes) -> tuple | None:
    """``(name, N)`` of the first array of ``shapes`` (``{name: shape}``) whose slot
    holds one value per sample, which states the call's sample count; ``None`` where
    the call has none of one dimension."""
    for name, shape in shapes.items():
        if len(shape) == 1 and sig.shape(name, -1) == (-1,):
            return name, shape[0]
    return None


def _fits(shape, width) -> str | None:
    """``"samples_last"``, ``"samples_first"``, ``"both"``, or ``None`` for a shape that is
    neither (the shape check refuses it)."""
    if len(shape) != 2:
        return None
    component, sample = shape[0] == width, shape[1] == width
    if component and sample:
        return "both"
    if component or sample:
        return "samples_last" if component else "samples_first"
    return None


class CallLayout:
    """The ``layout=`` of one bridged function: how each of its calls is read."""

    def __init__(self, who, stated) -> None:
        """``who`` names the bridge in refusals."""
        if stated in _RETIRED_WORDS:
            refuse_retired(
                _RETIRED_WORDS[stated],
                who=who,
                word=stated,
                new=LAYOUTS[1] if stated == "component" else LAYOUTS[2],
            )
        if stated not in LAYOUTS:
            raise HawkError(
                f"{who}: layout={stated!r} is not one of {', '.join(map(repr, LAYOUTS))}"
            )
        self.who = who
        self.stated = stated
        self._warned = False

    def read(self, kernel, sig, inputs, outs, *, stacklevel=1) -> str:
        """The layout, ``"samples_last"`` or ``"samples_first"``, of a call of ``kernel`` over
        the input shapes ``inputs`` and the ``out=`` shapes ``outs`` (``{name: shape}``).
        The inputs settle it, the ``out=`` arrays only where no input does. An ``out=``
        in the other layout is refused. The first call ``"auto"`` reads as sample-major
        warns, once for the function."""
        kinds, given = (
            {
                name: _fits(tuple(shape), sig.width(name))
                for name, shape in shapes.items()
                if is_vector(sig, name)
            }
            for shapes in (inputs, outs)
        )
        layout = self.stated
        if layout == "auto":
            counted = scalar_plane(sig, inputs)
            if counted is not None:
                for shapes, found in ((inputs, kinds), (outs, given)):
                    for name, kind in found.items():
                        if kind == "both" and shapes[name][0] != counted[1]:
                            found[name] = None
            layout, witness = self._detect(kernel, sig, inputs, kinds, outs, given)
        other = "samples_first" if layout == "samples_last" else "samples_last"
        wrong = sorted(name for name, kind in given.items() if kind == other)
        if wrong:
            raise ShapeError(
                f"{self.who}: {kernel!r}: out[{wrong[0]!r}] has shape "
                f"{tuple(outs[wrong[0]])}, {_MAJOR[other]}, in a call read as "
                f"{_MAJOR[layout]}; pass every array in one layout"
            )
        if self.stated == "auto" and layout == "samples_first" and not self._warned:
            name, shape = witness
            warnings.warn(
                f"{self.who}: {kernel!r}: {name!r} has shape {shape}, sample-major: "
                "arrays are copied into the component-major layout and results copied "
                'back; pass component-major arrays (layout="samples_last") to bind them '
                "without a copy (warned once for this function)",
                LayoutWarning,
                stacklevel=stacklevel + 1,
            )
            self._warned = True
        return layout

    def _detect(self, kernel, sig, inputs, kinds, outs, given) -> tuple:
        """``(layout, (name, shape) of an array that settles sample-major)`` of an
        ``"auto"`` call."""
        for shapes, found in ((inputs, kinds), (outs, given)):
            settled = {
                name: k
                for name, k in found.items()
                if k in ("samples_last", "samples_first")
            }
            if len(set(settled.values())) > 1:
                listed = ", ".join(
                    f"{n!r} {tuple(shapes[n])} is {_MAJOR[k]}"
                    for n, k in sorted(settled.items())
                )
                raise ShapeError(
                    f"{self.who}: {kernel!r}: the arrays of a call share one layout, "
                    f"but {listed}; reorder them, or state layout="
                )
            if settled:
                name, layout = sorted(settled.items())[0]
                return layout, (name, tuple(shapes[name]))
        for shapes, found in ((inputs, kinds), (outs, given)):
            for name, kind in found.items():
                if kind == "both":
                    shape = tuple(shapes[name])
                    raise ShapeError(
                        f"{self.who}: {kernel!r}: {name!r} has shape {shape}, which "
                        f"reads both as component-major ({sig.width(name)}, N) and as "
                        'sample-major (N, width); state layout="samples_last" or '
                        'layout="samples_first" on the function'
                    )
        return "samples_last", None
