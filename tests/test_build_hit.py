# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A build that is stored is found by its key and answers with no lowering, build or link call."""

from __future__ import annotations

import pytest

import hawk
from hawk import Scalar, backends


@hawk.kernel
def doubled(x: Scalar) -> Scalar:
    return x * 2.0


@pytest.fixture
def calls(monkeypatch) -> list:
    """The names of the lowering, build and link calls made by the backends, in order."""
    made = []
    for name in ("lower", "build", "link"):
        original = getattr(backends.Backend, name)

        def counted(self, *args, _name=name, _original=original):
            made.append(_name)
            return _original(self, *args)

        monkeypatch.setattr(backends.Backend, name, counted)
    return made


def test_a_warm_deploy_makes_no_lower_build_or_link_call(tmp_path, calls):
    hawk.deploy(doubled, targets=("host",), cache_dir=str(tmp_path))
    assert {"lower", "build", "link"} <= set(calls)
    calls.clear()
    hawk.deploy(doubled, targets=("host",), cache_dir=str(tmp_path))
    assert calls == []


def test_a_build_into_a_directory_that_holds_the_same_build_makes_no_lower_build_or_link_call(
    tmp_path, calls
):
    from hawk.artifact import build_bundle

    first = build_bundle(
        [doubled],
        tmp_path / "out",
        targets=("host",),
        cache_dir=str(tmp_path / "store"),
    )
    calls.clear()
    again = build_bundle(
        [doubled],
        tmp_path / "out",
        targets=("host",),
        cache_dir=str(tmp_path / "store"),
    )
    assert calls == [] and again.key == first.key


def test_a_stored_build_of_another_request_is_not_answered_for_this_one(tmp_path):
    from hawk.artifact import build_bundle

    def ask(opt_level):
        return build_bundle(
            [doubled],
            tmp_path / "out",
            targets=("host",),
            cache_dir=str(tmp_path / "store"),
            opt_level=opt_level,
        )

    first = ask("O3")
    try:
        second = ask("O0")
    except hawk.HawkError:
        return
    assert second.key != first.key and second.directory != first.directory
