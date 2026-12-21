# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Building a kernel into a stored build, and reading one back: the entries of :mod:`hawk.artifact.build`."""

from __future__ import annotations

from ..retired import RETIRED_ONE_KERNEL_BUILDS, refuse_retired

from .build import (
    Artifact,
    Bundle,
    SourceUnit,
    build_source,
    cache_stats,
    default_cache_dir,
    describe,
    emit_source,
    read_published,
    reset,
)

# the import above binds the submodule ``build`` here; it leaves the package's names so that the old function name
# ``hawk.artifact.build`` is refused by name (the submodule stays importable as ``hawk.artifact.build``)
del build  # noqa: F821 the import binds the submodule here

__all__ = ["Artifact", "Bundle", "SourceUnit", "build_source", "cache_stats", "default_cache_dir", "describe", "emit_source",
           "read_published", "reset"]


def __getattr__(name: str):
    """Refuse by name a name of the package that is gone, with the sentence naming its one spelling now."""
    if name == "Entry":
        refuse_retired("hawk.artifact.Entry")
    if name in RETIRED_ONE_KERNEL_BUILDS:
        refuse_retired("hawk.artifact.build one kernel", name=f"hawk.artifact.{name}")
    if name == "build_bundle":
        refuse_retired("hawk.artifact.build_bundle")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
