# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The layout decision and the warnings a framework bridge raises for a caller's array.
NumPy only: no framework is imported."""

from __future__ import annotations

import inspect
import warnings

import pytest

from hawk.errors import HawkError
from hawk.frameworks._layout import (
    LayoutWarning,
    one_layout,
    sample_layout,
    warn_copied,
    warn_promoted,
)

# (declared width, shape, the array's transpose is contiguous, marker, call layout) -> outcome
DECISIONS = [
    (3, (3, 5), False, None, None, "native"),  # component-major
    (3, (5, 3), True, None, None, "view"),  # sample-major with a free transposed view
    (3, (5, 3), False, None, None, "copy"),  # sample-major, only a copy binds it
    (1, (5,), False, None, None, "native"),  # a scalar plane has one layout
    (3, (5,), False, None, None, "native"),  # one axis: nothing to transpose
    (3, (3,), False, None, None, "single"),  # one sample of a vector plane
    (3, (3, 3), True, "first", None, "view"),  # square, read by the plane's marker
    (3, (3, 3), True, "last", None, "native"),
    (
        3,
        (3, 3),
        True,
        None,
        "samples_first",
        "view",
    ),  # square, read by the call's layout
    (3, (3, 3), True, None, "samples_last", "native"),
    (3, (3, 3), True, "last", "samples_first", "native"),  # the marker beats the call
    (9, (9, 9), False, None, "samples_first", "copy"),
]


@pytest.mark.parametrize(
    ("width", "shape", "free", "axis", "layout", "outcome"), DECISIONS
)
def test_a_plane_shape_is_taken_as_hawks_rule_states(
    width, shape, free, axis, layout, outcome
):
    got = sample_layout("v", shape, width, free_view=free, axis=axis, layout=layout)
    assert got == outcome


def test_a_square_plane_nothing_reads_is_refused_naming_the_plane_and_both_readings():
    with pytest.raises(
        HawkError, match=r"argument 'v' has shape \(3, 3\), which reads both"
    ):
        sample_layout("v", (3, 3), 3, free_view=True)


def test_a_marker_the_shape_contradicts_is_refused_by_name():
    with pytest.raises(HawkError, match=r"argument 'v' is marked samples_last"):
        sample_layout("v", (5, 3), 3, free_view=True, axis="last")
    with pytest.raises(HawkError, match=r"argument 'v' is marked samples_first"):
        sample_layout("v", (3, 5), 3, free_view=True, axis="first")


def test_a_call_that_mixes_the_two_layouts_is_refused_naming_both_sets():
    with pytest.raises(HawkError, match=r"k: mixed layouts .*\['a'\].*\['b', 'c'\]"):
        one_layout("k", {"a": "native", "b": "view", "c": "copy"})


@pytest.mark.parametrize(
    "kinds",
    [{"a": "native", "b": "native"}, {"a": "view", "b": "copy"}, {"a": "single"}, {}],
)
def test_a_call_in_one_layout_is_accepted(kinds):
    one_layout("k", kinds)


def test_the_promotion_warning_names_the_plane_and_both_dtypes():
    with pytest.warns(
        LayoutWarning, match=r"plane 'x' is float32; promoted to float64"
    ):
        warn_promoted("x", "float32", "float64")


def test_the_copy_warning_names_the_plane_its_shape_and_the_layout_it_is_copied_to():
    with pytest.warns(LayoutWarning, match=r"plane 'v' has shape \(5, 3\).*\(3, N\)"):
        warn_copied("v", (5, 3), 3)


def test_a_warning_is_raised_once_for_a_call_site_and_again_from_another():
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("default")
        for _ in range(3):
            warn_promoted("x", "float32", "float64")  # one site, three calls
        warn_promoted("x", "float32", "float64")  # another site
    assert [w.category for w in seen] == [LayoutWarning, LayoutWarning]
    assert seen[0].lineno != seen[1].lineno


def test_a_warning_is_reported_at_the_line_of_the_frame_the_caller_asks_for():
    def bridge():
        warn_promoted("x", "float32", "float64", stacklevel=2)

    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        line = inspect.currentframe().f_lineno + 1
        bridge()
    assert seen[0].lineno == line


def test_a_filter_turns_the_warning_into_an_error():
    with warnings.catch_warnings():
        warnings.simplefilter("error", LayoutWarning)
        with pytest.raises(LayoutWarning):
            warn_copied("v", (5, 3), 3)


def test_the_warning_is_a_user_warning():
    assert issubclass(LayoutWarning, UserWarning)
