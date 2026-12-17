# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
"""hawk compares the binding's release with the range its own metadata states, on the first use of the binding."""

from __future__ import annotations

import subprocess
import sys
from importlib import metadata
from types import SimpleNamespace

import pytest

from hawk import _pairing, backends
from hawk.errors import HawkError

RANGE = "raptor-backend>=0.8.0.dev0,<0.9"


class _Wheel:
    """The part of an installed distribution the check reads: its version and its requirement lines."""

    version = "0.8.0.dev3"

    def __init__(self, *requirements: str) -> None:
        self.requires = list(requirements)


def _installed(monkeypatch, *requirements: str) -> None:
    monkeypatch.setattr(
        _pairing.metadata, "distribution", lambda name: _Wheel(*requirements)
    )


def _binding(release) -> SimpleNamespace:
    return SimpleNamespace(RELEASE=release)


@pytest.mark.parametrize(
    "release", ["0.8.0.dev0", "0.8.0.dev67", "0.8.0", "0.8.7", "0.8.99"]
)
def test_a_release_inside_the_range_and_at_its_lower_edge_passes(monkeypatch, release):
    _installed(monkeypatch, RANGE)
    _pairing.require(_binding(release))


@pytest.mark.parametrize("release", ["0.7.99", "0.7.0", "0.9", "0.9.0.dev0", "1.0"])
def test_a_release_outside_the_range_and_just_beyond_each_edge_is_refused_by_name(
    monkeypatch, release
):
    _installed(monkeypatch, RANGE)
    with pytest.raises(
        HawkError,
        match=rf"hawk 0\.8\.0\.dev3 is released for raptor-backend .*<0\.9.*the installed binding is {release}: install a matching raptor-backend",
    ):
        _pairing.require(_binding(release))


@pytest.mark.parametrize("release", [None, 8, ""])
def test_a_binding_with_no_release_or_an_empty_one_is_refused(monkeypatch, release):
    _installed(monkeypatch, RANGE)
    with pytest.raises(HawkError, match="binding states no release|no version"):
        _pairing.require(_binding(release))


def test_a_binding_without_a_release_attribute_is_refused(monkeypatch):
    _installed(monkeypatch, RANGE)
    with pytest.raises(HawkError, match="states no release"):
        _pairing.require(SimpleNamespace())


@pytest.mark.parametrize("release", ["banana", "0.8.x", "v 1"])
def test_a_malformed_release_is_refused_naming_it(monkeypatch, release):
    _installed(monkeypatch, RANGE)
    with pytest.raises(HawkError, match=f"release {release!r}, which is no version"):
        _pairing.require(_binding(release))


def test_metadata_without_a_range_for_the_binding_is_refused(monkeypatch):
    _installed(
        monkeypatch,
        "numpy>=2",
        "raptor-backend-cpu>=0.8.0.dev0,<0.9",
        'raptor-backend>=0.8; extra == "x"',
    )
    with pytest.raises(HawkError, match="states no raptor-backend range"):
        _pairing.require(_binding("0.8.1"))


def test_a_checkout_without_installed_metadata_passes(monkeypatch):
    def absent(name):
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(_pairing.metadata, "distribution", absent)
    _pairing.require(_binding("9.9"))


def test_the_first_use_of_the_binding_refuses_a_release_outside_the_range(monkeypatch):
    _installed(monkeypatch, "raptor-backend>=99,<100")
    backends._paired.cache_clear()
    backends._manifest_ctx.cache_clear()
    try:
        with pytest.raises(HawkError, match="is released for raptor-backend"):
            backends._manifest_ctx()  # the binding's first use; a target id may already be remembered
    finally:
        backends._paired.cache_clear()
        backends._manifest_ctx.cache_clear()


def test_importing_hawk_does_not_run_the_check():
    code = "import sys, hawk; sys.exit(int('hawk._pairing' in sys.modules or 'packaging' in sys.modules))"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
