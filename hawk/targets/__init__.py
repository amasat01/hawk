# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The targets table: one row per thing ``hawk.build(targets=...)`` can build.

A row pairs a writer (how the language spells each construct) with a wrapper
(how a kernel is wrapped for one execution model) and carries what the build
and the package step need: how it compiles, what eagle enters it as, its
file suffixes and the features it builds. The build and the compile drivers
read the row; none of them compares a target's name.

A row without a wrapper is written whole by its writer; one without a
compiler is exported, not built. Adding a target is adding a row to
:data:`TARGETS`.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

from .. import embedded, metal
from ..embedded.writer import CWriter
from ..emit.cuda import CUDA
from ..emit.host import HOST
from ..emit.writer_aether import AETHER
from ..emit.wrapper import Wrapper
from ..metal.writer import MslWriter
from .features import FEATURES as FEATURES

#: The toolchains a row compiles with: the device compiler or the host one.
GPU = "gpu"
CPU = "cpu"
#: How eagle enters a built kernel (the manifest's ``exec_targets`` words).
ENTRY_KINDS = ("device", "host")
ENTRY_DEVICE, ENTRY_HOST = ENTRY_KINDS


@dataclass(frozen=True)
class Target:
    """One row of :data:`TARGETS`.

    ``wrapper`` is ``None`` when the writer produces the whole file;
    ``compile`` is ``None`` when hawk does not compile the row, and then
    ``export`` is the module that renders the unit (:mod:`hawk.embedded`,
    :mod:`hawk.metal`); ``entry`` is ``None`` when eagle never enters it. A
    row with an entry and no compiler is source eagle's backend compiles at
    load (``metal``): it is in the manifest, as a compiled row is.
    ``artifact`` and ``source`` are the file suffixes, ``format`` the
    manifest format, ``about`` the words that say what the row builds, and
    ``features`` the names from :data:`FEATURES` it builds (plus ``vectorise``
    when its loop over samples may be vectorised). ``backend`` is the eagle
    backend kind that runs a device entry, ``modes`` the scalar modes the
    row builds (``None``: both), and ``platforms`` the ``sys.platform`` values
    it is a default target on (``None``: every one)."""

    id: str
    about: str
    writer: object
    wrapper: Wrapper | None
    compile: str | None
    entry: str | None
    format: str
    artifact: str
    source: str
    features: frozenset
    export: object = None
    backend: str | None = None
    modes: tuple | None = None
    platforms: frozenset | None = None


TARGETS: dict[str, Target] = {t.id: t for t in (
    Target("cuda", "builds for the GPU", AETHER, CUDA, GPU, ENTRY_DEVICE, "ptx",
           ".ptx", ".cu", frozenset(FEATURES), backend="cuda", platforms=frozenset({"linux", "win32"})),
    Target("host", "for the CPU", AETHER, HOST, CPU, ENTRY_HOST, "host",
           ".so", ".cpp", frozenset(FEATURES) | {"vectorise"}),
    Target("c", "a standalone MISRA C unit for an embedded build", CWriter, None,
           None, None, "c", ".h", ".c", frozenset({"linalg"}), export=embedded),
    Target("metal", "MSL source for an Apple GPU", MslWriter, None,
           None, ENTRY_DEVICE, "msl", ".metal", ".metal", frozenset({"linalg"}), export=metal,
           backend="metal", modes=("float32",), platforms=frozenset({"darwin"})),
)}

#: The rows hawk compiles: what :func:`~hawk.artifact.emit_source` emits when ``targets`` is not given.
DEFAULT_TARGETS = tuple(t for t, row in TARGETS.items() if row.compile is not None)


def default_targets(mode: str = "float64") -> tuple:
    """What ``build`` builds when ``targets`` is not given, for a ``mode`` build here: every row eagle enters that
    is a default on this platform (``sys.platform``) and builds ``mode``. On Linux that is ``cuda`` and ``host``;
    on a Mac ``host``, and ``metal`` for a float32 build (Metal has no float64, and there is no CUDA on macOS)."""
    mode = getattr(mode, "id", mode)
    return tuple(t for t, row in TARGETS.items()
                 if row.entry is not None
                 and (row.platforms is None or sys.platform in row.platforms)
                 and (row.modes is None or mode in row.modes))
