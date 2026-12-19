# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Build settings have one door, ``settings=``: a legacy keyword still works alone (it is folded into the settings at the
entry), an equal one beside a settings is accepted, a disagreeing one is refused by name with both values, and the unit is the same
whichever way the setting arrived."""

from __future__ import annotations

import pytest

import hawk
import hawk.math as m
from hawk import Matrix, Mutable, Vector
from hawk.artifact import build_bundle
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
    return build_bundle(
        [solve3], tmp_path / tag, targets=("host",), cache_dir=cache_dir, **kw
    )


@pytest.mark.parametrize("key", sorted(SETTINGS))
def test_an_agreeing_keyword_beside_the_settings_is_accepted(tmp_path, cache_dir, key):
    value, _ = SETTINGS[key]
    _build(
        tmp_path,
        "agree",
        cache_dir,
        settings=BuildSettings(**{key: value}),
        **{key: value},
    )


@pytest.mark.parametrize("key", sorted(SETTINGS))
def test_a_disagreeing_keyword_is_refused_by_name_with_both_values(
    tmp_path, cache_dir, key
):
    value, other = SETTINGS[key]
    with pytest.raises(
        HawkError, match=rf"{key}={other!r} disagrees with settings\.{key}={value!r}"
    ):
        _build(
            tmp_path,
            "clash",
            cache_dir,
            settings=BuildSettings(**{key: value}),
            **{key: other},
        )


def test_a_disagreeing_launch_bounds_keyword_is_refused_by_name_with_both_values(
    tmp_path, cache_dir
):
    with pytest.raises(
        HawkError,
        match=r"launch_bounds=\(128, 2\) disagrees with settings\.launch_bounds=\(256, 1\)",
    ):
        _build(
            tmp_path,
            "lb",
            cache_dir,
            settings=BuildSettings(launch_bounds=(256, 1)),
            launch_bounds=(128, 2),
        )


@pytest.mark.parametrize("key", sorted(SETTINGS))
def test_a_keyword_alone_and_the_settings_alone_make_the_same_unit(
    tmp_path, cache_dir, key
):
    value, _ = SETTINGS[key]
    by_keyword = _build(tmp_path, "kw", cache_dir, **{key: value})
    by_settings = _build(
        tmp_path, "pol", cache_dir, settings=BuildSettings(**{key: value})
    )
    assert by_keyword.key == by_settings.key
    assert (by_keyword.directory / "solve3.cpp").read_text() == (
        by_settings.directory / "solve3.cpp"
    ).read_text()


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
        _build(tmp_path, "bounded", cache_dir, launch_bounds=(128, 2))


@pytest.mark.parametrize("good", [(128, 2), [64, 1]])
def test_launch_bounds_of_two_positive_whole_numbers_are_kept(good):
    from dataclasses import replace

    from hawk.build_settings import check, default_settings

    assert check(
        replace(default_settings(), launch_bounds=good)
    ).launch_bounds == tuple(good)
