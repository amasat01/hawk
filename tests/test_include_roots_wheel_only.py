# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The public header roots on a wheel-only install.

With no real header tree reachable (no override, no prefix, no checkout, no
source-distribution copy), ``hawk.compile.aether_include()`` and
``eagle_include()`` return the sealed payload's served root like
``include_flags()``; the strict resolvers still refuse, and the provenance
marker still reads ``sealed:`` there. What hawk's emitted sources include is
all in that payload, and a banded reduction over samples builds against it.
"""

from __future__ import annotations

import re
from pathlib import Path

import aether_dsc
import pytest

import hawk
import hawk.compile as hc
from hawk import _roots
from hawk.artifact import build_bundle
from hawk.artifact.sidecar import _root_or_sealed_marker
from hawk.compile import toolchain as tc

#: A literal include of a header of the stack, as an emitted source spells it.
_STACK_INCLUDE = re.compile(r'#\s*include\s*[<"]((?:aether|eagle|plugin)/[\w./-]+\.h)[>"]')


@pytest.fixture
def wheel_only(monkeypatch, tmp_path):
    for var in ("CONDA_PREFIX", "PREFIX", "HAWK_AETHER_INCLUDE", "HAWK_EAGLE_INCLUDE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(_roots, "_prefixes", lambda: [])
    monkeypatch.setattr(_roots, "WORKSPACE", tmp_path)
    monkeypatch.setattr(_roots, "SDIST_INCLUDE", tmp_path / "no_sdist")


def test_public_roots_fall_back_to_the_sealed_root(wheel_only):
    with pytest.raises(_roots.RootError):
        _roots.aether_include()
    aether, eagle = hc.aether_include(), hc.eagle_include()
    assert (Path(aether) / "aether" / "typedefs.h").is_file()
    assert (Path(eagle) / "plugin" / "gref_abi.h").is_file()
    assert tc.include_flags() == ["-I", aether, "-I", eagle]


def test_the_provenance_marker_still_reads_sealed(wheel_only):
    assert _root_or_sealed_marker(lambda: tc._resolve(_roots.aether_include)).startswith("sealed:")


def test_every_stack_header_hawks_sources_include_is_in_the_sealed_payload():
    included = {header for source in Path(hawk.__file__).parent.rglob("*.py")
                for header in _STACK_INCLUDE.findall(source.read_text(encoding="utf-8"))}
    assert "eagle/cuda/WarpShuffle.h" in included, "the census reads the emit templates"
    assert included <= set(aether_dsc.payload().headers), sorted(included - set(aether_dsc.payload().headers))


@hawk.kernel
def banded_total(x: hawk.Scalar, s: hawk.Mutable[hawk.Scalar]):
    s = hawk.sum(x)


@hawk.kernel
def banded_peak(x: hawk.Scalar, s: hawk.Mutable[hawk.Scalar]):
    s = hawk.max(x)


@hawk.kernel
def banded_trough(x: hawk.Scalar, s: hawk.Mutable[hawk.Scalar]):
    s = hawk.min(x)


@pytest.mark.parametrize("kernel", (banded_total, banded_peak, banded_trough), ids=("sum", "max", "min"))
def test_a_banded_reduction_over_samples_builds_for_the_device_from_the_sealed_payload(wheel_only, kernel, tmp_path):
    built = build_bundle([kernel], tmp_path / "bundle", mode="banded", targets=("cuda",), cache_dir=tmp_path / "cache")
    assert [artifact.name for artifact in built.artifacts] == [kernel.name]
