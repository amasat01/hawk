# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Build settings have one door, ``settings=``: a setting given as a keyword of its own is refused by name, naming
``settings=``, alone or beside the settings, at both build entries; the settings' values are checked in one place."""

from __future__ import annotations

import pytest

import hawk
import hawk.math as m
from hawk import Matrix, Mutable, Vector
from hawk.build_settings import BuildSettings
from hawk import HawkError

#: setting -> (value the keyword and the settings agree on, a different allowed value)
SETTINGS = {
    "emit_form": ("rolled", "static"),
    "linalg_form": ("team", "thread"),
    "wide_form": ("thread", "auto"),
}


@hawk.kernel
def solve3(A: Matrix[3, 3], b: Vector[3], x: Mutable[Vector[3]]):
    x, _ = m.solve(A, b)


def _build(tmp_path, tag, cache_dir, **kw):
    return hawk.build(
        [solve3], tmp_path / tag, targets=("host",), cache_dir=cache_dir, **kw
    )


@pytest.mark.parametrize("key", [*sorted(SETTINGS), "launch_bounds"])
@pytest.mark.parametrize("beside", [None, "settings"])
def test_a_setting_given_as_a_keyword_of_its_own_is_refused_by_name_naming_settings(
    tmp_path, cache_dir, key, beside
):
    value = SETTINGS[key][0] if key in SETTINGS else (128, 2)
    stated = {} if beside is None else {"settings": BuildSettings(**{key: value})}
    with pytest.raises(
        HawkError,
        match=rf"hawk\.build: {key}= is not taken; {key} is a build setting: pass "
        rf"settings=hawk\.build_settings\.BuildSettings\({key}=\.\.\.\)",
    ):
        _build(tmp_path, "flat", cache_dir, **stated, **{key: value})


def test_the_one_kernel_build_refuses_a_setting_keyword_naming_itself(
    tmp_path, cache_dir
):
    from hawk.artifact import build_one

    with pytest.raises(
        HawkError, match=r"hawk\.artifact\.build_one: wide_form= is not taken"
    ):
        build_one(
            solve3,
            tmp_path / "one",
            targets=("host",),
            cache_dir=cache_dir,
            wide_form="thread",
        )


def test_the_form_sets_are_validated_in_one_place():
    from hawk import build_settings

    for key in SETTINGS:
        with pytest.raises(HawkError, match=f"{key} must be one of"):
            BuildSettings(**{key: "bogus"})
        with pytest.raises(ValueError, match=f"{key} must be one of"):
            build_settings.refuse_choice(key, "bogus")


@pytest.mark.parametrize(
    "bad",
    [
        "128",
        64.0,
        128.9,
        True,
        (0, 0),
        (-1, 1),
        (1, 2, 3),
        (128,),
        ("128", 2),
        (128, True),
        (128.0, 2),
        128,
    ],
)
def test_launch_bounds_that_are_not_two_positive_whole_numbers_are_refused_by_name(bad):
    from dataclasses import replace

    from hawk.build_settings import check, default_settings

    with pytest.raises(HawkError, match=r"launch_bounds.*two positive whole numbers"):
        check(replace(default_settings(), launch_bounds=bad))


def test_launch_bounds_on_a_build_whose_targets_take_none_are_refused_by_the_library(
    tmp_path, cache_dir
):
    """Which targets take launch bounds is each library's card: hawk forwards the setting and the library refuses it."""
    with pytest.raises(
        HawkError,
        match='build settings key "launch_bounds" is declared by none of the targets',
    ):
        _build(
            tmp_path,
            "bounded",
            cache_dir,
            settings=BuildSettings(launch_bounds=(128, 2)),
        )


@pytest.mark.parametrize("good", [(128, 2), [64, 1]])
def test_launch_bounds_of_two_positive_whole_numbers_are_kept(good):
    from dataclasses import replace

    from hawk.build_settings import check, default_settings

    assert check(
        replace(default_settings(), launch_bounds=good)
    ).launch_bounds == tuple(good)
