# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The embedded C target: a kernel as freestanding C source, header and report, written by the backend that serves the
``embedded-c`` target. This module only asks for the build and names the files that come back; it knows nothing of how the text is written."""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from ..errors import HawkError, refuse_moved_keywords
from ..retired import RETIRED

#: The caps of a profile: ``None`` (no cap) or a non-negative ``int``.
_CAPS = ("max_trips", "max_ops", "max_stack_bytes")
#: The allowed values of each policy field.
_CHOICES = MappingProxyType(
    {
        "fp_domain": ("record", "refuse"),
        "index_policy": ("clamp", "refuse"),
        "c_std": ("c99", "c11"),
    }
)


@dataclass(frozen=True)
class EmbeddedProfile:
    """The caps and policies one C export is built under; the default profile refuses only what the C target cannot write.

    ``max_trips`` is the worst-case loop trips per sample, ``max_ops`` the arithmetic and libm operations per sample and
    ``max_stack_bytes`` the bytes of the body's locals. ``fp_domain="refuse"`` refuses a division or libm call whose operand is not
    proven in its domain; ``index_policy="refuse"`` an index not proven in range. ``require_cppcheck`` asks for the MISRA pass and is
    refused by name where cppcheck is not on the machine. ``c_std`` is the dialect the consumer compiles under; both C99 and C11
    are always checked.
    """

    max_trips: int | None = None
    max_ops: int | None = None
    max_stack_bytes: int | None = None
    fp_domain: str = "record"
    index_policy: str = "clamp"
    require_cppcheck: bool = False
    c_std: str = "c99"

    def __post_init__(self) -> None:
        for field in _CAPS:
            value = getattr(self, field)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise HawkError(
                    f"EmbeddedProfile({field}={value!r}): {field} is None (no cap) or a non-negative int"
                )
        for field, allowed in _CHOICES.items():
            if getattr(self, field) not in allowed:
                raise HawkError(
                    f"EmbeddedProfile({field}={getattr(self, field)!r}): {field} is one of {', '.join(map(repr, allowed))}"
                )


@dataclass(frozen=True)
class EmbeddedArtifact:
    """One exported C unit: the kernel name, the directory it was written to, the three file paths and the report as the backend
    wrote it. A kernel that reads a value reduced over samples runs as several units, one per launch, which the caller runs in
    sequence: ``later`` holds the units after this one, in run order."""

    name: str
    directory: Path
    c_path: Path
    h_path: Path
    report_path: Path
    report: dict
    later: tuple = ()


@dataclass(frozen=True)
class EmbeddedSource:
    """The texts of one C unit: the source, the header, and the report as a dict."""

    name: str
    c: str
    h: str
    report: dict


def export(
    kernel,
    directory,
    *,
    precision="float64",
    kind=None,
    name: str | None = None,
    options=None,
    opt_level: str = "",
    profile: EmbeddedProfile | None = None,
    cache_dir=None,
    **moved,
) -> EmbeddedArtifact:
    """Write ``<name>.c``, ``<name>.h`` and ``<name>.embedded.json`` of ``kernel`` into ``directory``.

    The backend checks the source with the machine's C compiler before anything is published, and refuses by name a construct it
    has no C spelling for. A re-export of the same kernel writes the same bytes. ``profile`` states the caps and policies the unit is
    built under (:class:`EmbeddedProfile`); a cap the unit exceeds is refused by name.
    """
    from ..artifact import build_source
    from ..artifact.build import precision_word

    refuse_moved_keywords(
        "hawk.embedded.export", moved, {"mode": RETIRED["precision keyword"]}
    )
    precision = precision_word(precision, "hawk.embedded.export")

    # This module exists to call the embedded C backend, so it is the one place that spells its target; the id the build
    # answers by is the binding's canonical form of that spelling.
    target = "embedded-c"
    if profile is not None:
        options = {**(options or {}), f"{target}.profile": profile}

    units = build_source(
        kernel,
        directory,
        precision=precision,
        targets=(target,),
        kind=kind,
        name=name,
        options=options,
        opt_level=opt_level,
        cache_dir=cache_dir,
    )
    return _artifact_of(units)


def _artifact_of(units: tuple) -> EmbeddedArtifact:
    """The exported unit of the first launch, with the units of its later launches."""
    first, *later = units
    return EmbeddedArtifact(
        first.name,
        first.source.parent,
        first.source,
        first.header,
        first.report,
        json.loads(first.report.read_text()),
        tuple(_artifact_of((unit,)) for unit in later),
    )


def render(kernel, **options) -> EmbeddedSource:
    """The texts :func:`export` would write for ``kernel``, without keeping the files (the keywords are those of :func:`export`
    but the directory)."""
    with tempfile.TemporaryDirectory() as scratch:
        done = export(kernel, scratch, **options)
        return EmbeddedSource(
            done.name, done.c_path.read_text(), done.h_path.read_text(), done.report
        )


__all__ = ["EmbeddedArtifact", "EmbeddedSource", "export", "render"]
