# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The derivative record of each kernel of a build: what the kernel is (kind, wrt, jump, steps_reverse) and which kernel
it is the derivative of.

The record names the primal and, when it is not a member of the same build, the unit it was built in, if one is named.
No unit named means the primal is the unit of that name in the same build (the same key), if that build has one; it is
never looked up elsewhere in a folder or the cache. A derivative built without its primal keeps its record: the primal's
name, no unit."""

from __future__ import annotations

from collections.abc import Mapping

from ..diff import Derived
from ..errors import HawkError


# -- Per-kernel ``derivative`` resolution, including cross-unit primals. --- #
def _split_override(override) -> tuple:
    """One mapping VALUE as ``(primal_name, primal_unit_digest_or_None)``: a bare string names a member of this build, a
    ``(name, unit_digest)`` pair a primal built before, by its unit."""
    if override is None:
        return None, None
    if isinstance(override, str):
        return override, None
    if isinstance(override, tuple) and len(override) == 2:
        return override
    raise HawkError(
        f"a derivative mapping value names a primal as a string ({'<name>'!r}) "
        "or a (name, unit_digest) pair for a primal built before — "
        f"got {override!r}"
    )


def _per_kernel_derivative(kernels, names, derivative) -> list:
    """One ``derivative`` block per kernel of the build (``None`` for a kernel that is no derivative), never one value for
    every member.

    A kernel made by :func:`hawk.diff.vjp`/:func:`~hawk.diff.jvp` states its record (``.sinks`` is a
    :class:`~hawk.diff.transform.Derived`). Its primal is the name given in ``derivative``, else the recorded one. A member
    of this build is named with no unit, since the build's own unit list holds it; a primal built before is named with the
    digest given in ``derivative`` as ``(name, unit digest)`` or tagged ``primal_unit=`` at vjp/jvp; a recorded primal that
    is neither is named with no unit, and the kernel is built without it. A name typed in ``derivative`` with no digest
    that is no member is refused: it may be a typo, where a recorded name cannot be.

    Also refuses a ``derivative`` key naming no member, a name for a kernel that is no derivative, and a derivative whose
    primal was an unnamed sink set and is named nowhere."""
    if derivative is not None and not isinstance(derivative, Mapping):
        raise HawkError(
            "hawk.build's derivative= is per-kernel: a mapping "
            "{kernel_name: primal_name} (or {kernel_name: "
            "(primal_name, primal_unit_digest)}), or None for a bundle with "
            f"no derivative back-references — got {type(derivative).__name__}"
        )
    unknown_keys = [n for n in (derivative or {}) if n not in names]
    if unknown_keys:
        raise HawkError(
            f"derivative names {unknown_keys}, which "
            f"{'is' if len(unknown_keys) == 1 else 'are'} not a member of this "
            f"bundle; built are {names}"
        )
    out = []
    for k, n in zip(kernels, names):
        auto = k.sinks if isinstance(k.sinks, Derived) else None
        override_name, override_unit = _split_override(derivative.get(n) if derivative else None)
        if override_name is None and auto is None:
            out.append(None)
            continue
        if auto is None:
            raise HawkError(
                f"derivative names a primal for {n!r}, but {n!r} carries no "
                "recorded direction — it was not built by hawk.diff.vjp/jvp, "
                "so hawk has no kind/wrt to stamp for it even with a primal "
                "name in hand"
            )
        primal_name = override_name if override_name is not None else auto.primal
        if primal_name is None:
            raise HawkError(
                f"{n!r} is a {auto.kind} derivative but its primal was taken "
                f"from an unnamed sink set (hawk.diff.{auto.kind} was not "
                f"handed a named Kernel) — pass derivative={{{n!r}: <primal "
                "name>}} to name it explicitly"
            )
        primal_unit = (override_unit if override_unit is not None
                       else getattr(auto, "primal_unit", None))
        if primal_name in names:
            # a member of this build is named by the build's own unit list: its digest is not known before the build
            primal_unit = None
        elif primal_unit is None and override_name is not None:
            raise HawkError(
                f"derivative= names primal {primal_name!r} for {n!r}, which is not a member of this build; built are "
                f"{names}: pass derivative={{{n!r}: ({primal_name!r}, <unit digest>)}}, or leave derivative= out to "
                f"build {n!r} without its primal"
            )
        block = {"kind": auto.kind, "wrt": list(auto.wrt), "primal": primal_name,
                 "primal_unit": primal_unit}
        if getattr(auto, "jump", None) is not None:
            block["jump"] = auto.jump
        if getattr(auto, "_fused_steps", None) is not None:
            block["steps_reverse"] = {"choice": "fused", "steps": auto._fused_steps}
        out.append(block)
    return out


def _member_digests(kernels, names, derivative) -> list:
    """``[(kernel name, primal name, digest)]`` for each derivative whose primal is a member of this build and is also named by
    a unit digest (in ``derivative`` or tagged at vjp/jvp). A member's unit is this build, so the digest must be this build's
    key: the caller compares it once the key is known."""
    stated = []
    for k, n in zip(kernels, names):
        if not isinstance(k.sinks, Derived):
            continue
        override_name, override_unit = _split_override(derivative.get(n) if derivative else None)
        primal_name = override_name if override_name is not None else k.sinks.primal
        digest = override_unit if override_unit is not None else getattr(k.sinks, "primal_unit", None)
        if primal_name in names and digest is not None:
            stated.append((n, primal_name, digest))
    return stated
