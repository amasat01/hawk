# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Deliberately broken builds a row makes for itself, to prove that its comparison can fail.

A comparison that has only ever seen two equal arms certifies nothing until something that really is wrong is run through
it. The library writes the text of a unit and compiles it through one door of its backend; :func:`build_planted` wraps that
door for one build, so the library compiles the text a row edited, and every later step (linking, loading, planning,
running) is the ordinary one. The edit is a surgery on text: hawk has no way to write the broken body, which is why a row
has to.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from hawk import backends
from hawk.artifact import build_bundle

#: What the unit's body reads for the true number of samples, and the width of the partition it is handed instead, each as
#: the 32-bit index of a kernel that states no width.
TRUE_TOTAL = "static_cast<std::int32_t>(nsm_n_samples)"
PARTITION_WIDTH = "static_cast<std::int32_t>(count)"


def build_planted(
    monkeypatch: pytest.MonkeyPatch,
    kernels: list,
    directory,
    edit: Callable[[str], str],
    **settings,
):
    """The host build of ``kernels`` (``build_bundle`` with ``settings``) whose unit texts are passed through ``edit``
    before the library compiles them; the bundle it returns is an ordinary one."""
    door = backends.Backend.build

    def planted(self, unit, root):
        return door(self, {**unit, "text": edit(unit["text"])}, root)

    with monkeypatch.context() as patch:
        patch.setattr(backends.Backend, "build", planted)
        return build_bundle(kernels, directory, targets=("host",), **settings)


def count_reading(text: str) -> str:
    """``text`` of a unit whose body divides by its partition's own width where it read the true number of samples: the
    mistake that gives a plausible number rather than a crash, equal to the right body over the whole range."""
    assert text.count(TRUE_TOTAL) == 1, (
        "the unit text does not read the number of samples as expected"
    )
    return text.replace(TRUE_TOTAL, PARTITION_WIDTH)
