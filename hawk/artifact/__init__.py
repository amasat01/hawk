# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Building a kernel into a stored build, and reading one back: the entries of :mod:`hawk.artifact.build`."""

from __future__ import annotations

from ..retired import refuse_retired

from .build import (
    Artifact,
    Bundle,
    SourceUnit,
    build,
    build_bundle,
    build_source,
    cache_stats,
    default_cache_dir,
    describe,
    emit_source,
    read_published,
    reset,
)

__all__ = ["Artifact", "Bundle", "SourceUnit", "build", "build_bundle", "build_source", "cache_stats", "default_cache_dir", "describe", "emit_source",
           "read_published", "reset"]


def __getattr__(name: str):
    """Refuse by name a record of the package that is gone, with the sentence saying where its facts are now."""
    if name == "Entry":
        refuse_retired("hawk.artifact.Entry")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
