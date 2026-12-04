# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""What a bridge decides when a caller's array is not in the layout or float mode the
kernel takes: the warnings it raises and the layout decision, framework-neutral.

A per-sample plane of width ``w >= 2`` is component-major, ``(w, N)``; a caller often
holds it sample-major, ``(N, w)``. hawk's own rule (:func:`hawk._plane_layout.plane_layout`)
classifies a shape, including the square ``(w, w)`` that reads both ways; this module
calls it and adds what a bridge needs beside it: the refusal as an exception, the
rule that one call keeps one layout, and the warnings for a copy the bridge makes.
The framework's own transpose or contiguous copy stays in each bridge.

A warning is raised through the :mod:`warnings` module with the caller's location, so
Python's own once-per-location rule makes it once per call site; a filter turns it
into an error before anything is copied.
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace

from hawk._plane_layout import layout_refusal, plane_layout
from hawk.errors import HawkError

__all__ = [
    "LayoutWarning",
    "one_layout",
    "sample_layout",
    "warn_copied",
    "warn_promoted",
]

#: The layouts a decision settles on that are not component-major, i.e. the caller's
#: samples lie on the first axis.
_SAMPLE_MAJOR = frozenset({"view", "copy"})


class LayoutWarning(UserWarning):
    """A bridge copied a caller's array to fit the kernel: a sample-major plane made
    component-major, or a float plane cast up to the call's mode. Filterable like any
    warning; ``warnings.filterwarnings("error", category=LayoutWarning)`` makes every
    such copy an error."""


def warn_promoted(name, have, want, *, stacklevel=1) -> None:
    """Warn that float plane ``name`` of dtype ``have`` is cast up to the call's
    ``want`` (dtype names), a copy on every call. ``stacklevel`` counts frames up from
    the caller of this function to the line that is the call site."""
    warnings.warn(
        f"plane {name!r} is {have}; promoted to {want} (a copy each call): pass "
        f"{want}, or deploy in {have} with hawk.deploy(kernel, scalar_type={have!r})",
        LayoutWarning,
        stacklevel=stacklevel + 1,
    )


def warn_copied(name, shape, width, *, stacklevel=1) -> None:
    """Warn that sample-major plane ``name`` of ``shape`` is copied into the
    component-major ``(width, N)`` layout, a copy on every call. ``stacklevel`` as in
    :func:`warn_promoted`."""
    warnings.warn(
        f"plane {name!r} has shape {tuple(shape)}, sample-major; copied to the "
        f"component-major ({width}, N) layout (a copy each call): pass a free transposed "
        f"view of a contiguous ({width}, N) array, or mark it with hawk.samples_first",
        LayoutWarning,
        stacklevel=stacklevel + 1,
    )


def sample_layout(name, shape, width, *, free_view, axis=None, layout=None) -> str:
    """How the bridge takes plane ``name`` of ``shape`` for a declared per-sample
    ``width``, by hawk's rule: ``"native"`` as it is, ``"view"`` as the transposed view
    (the array's transpose is already contiguous, ``free_view``), ``"copy"`` as a copy
    the bridge makes (sample-major, no free view), or ``"single"`` for one sample.

    ``axis`` is the plane's own marker (``"first"`` / ``"last"``) and ``layout`` the
    call's (``"samples_first"`` / ``"samples_last"``); the marker wins. A square shape
    that neither says how to read, and a marker the shape contradicts, are refused by
    name with the fix."""
    shape = tuple(int(extent) for extent in shape)
    stated = SimpleNamespace(shape=shape, f_contiguous=free_view)
    kind = plane_layout(stated, width, axis, layout)
    if kind in ("ambiguous", "conflict"):
        raise HawkError(layout_refusal(kind, name, shape, width, axis))
    return kind


def one_layout(who, kinds) -> None:
    """Refuse a call whose planes mix the two layouts: ``kinds`` is ``{plane name: the
    outcome of sample_layout}`` for the planes of width 2 or more. A call is component-major
    throughout or sample-major throughout, so a result is never read in two orders."""
    major = sorted(name for name, kind in kinds.items() if kind in _SAMPLE_MAJOR)
    native = sorted(name for name, kind in kinds.items() if kind == "native")
    if major and native:
        raise HawkError(
            f"{who}: mixed layouts in one call (component-major {native}, sample-major "
            f"{major}); pass every plane in one layout, or mark each with "
            "hawk.samples_first / hawk.samples_last"
        )
