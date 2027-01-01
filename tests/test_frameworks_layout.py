# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The layout decision and the warnings a framework bridge raises for a caller's array.
NumPy only: no framework is imported."""

from __future__ import annotations

import inspect
import warnings

import pytest

import hawk
from hawk import Mutable, Param, Scalar, Vector
from hawk.errors import HawkError
from hawk.frameworks._kernel_planes import Signature, promote
from hawk.frameworks._layout import (
    CallLayout,
    LayoutWarning,
    sample_shape,
    warn_noncontiguous,
    warn_promoted,
)


@hawk.kernel
def pair(x: Scalar, v: Vector[3], u: Vector[2], c: Param, a: Mutable[Vector[3]]):
    a = c * x * v + u[0] + u[1]


SIG = Signature(promote(pair))


def _read(inputs, outs=(), stated="auto", reader=None):
    reader = reader or CallLayout("bridge", stated)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LayoutWarning)
        return reader.read("pair", SIG, inputs, dict(outs))


# (input shapes of v and u, out= shape of a, layout the call is read in)
READINGS = [
    ({"v": (3, 7), "u": (2, 7)}, {}, "samples_last"),
    ({"v": (7, 3), "u": (7, 2)}, {}, "samples_first"),
    ({"v": (3, 3), "u": (3, 2)}, {}, "samples_first"),  # u settles the square v
    ({"v": (3, 2), "u": (2, 2)}, {}, "samples_last"),  # v settles the square u
    ({"x": (7,), "v": (3, 7)}, {}, "samples_last"),
    ({"x": (3,)}, {}, "samples_last"),  # no vector plane: nothing to settle
    ({"x": (7,)}, {"a": (7, 3)}, "samples_first"),  # no vector input: out= settles it
    ({"v": (7, 3)}, {"a": (7, 3)}, "samples_first"),
    ({"v": (3, 3)}, {"a": (3, 7)}, "samples_last"),  # the out= settles square inputs
]


@pytest.mark.parametrize(("inputs", "outs", "layout"), READINGS)
def test_a_call_is_read_in_one_layout_off_its_shapes(inputs, outs, layout):
    assert _read(inputs, outs) == layout


@pytest.mark.parametrize(
    ("inputs", "match"),
    [
        ({"v": (3, 3)}, r"'v' has shape \(3, 3\), which reads both.*layout="),
        ({"v": (3, 3), "u": (2, 2)}, r"reads both"),
        (
            {"v": (7, 3), "u": (2, 7)},
            r"share one layout, but 'u' \(2, 7\) is component-major, "
            r"'v' \(7, 3\) is sample-major",
        ),
    ],
    ids=["square", "all square", "disagreeing"],
)
def test_a_call_whose_layout_cannot_be_read_is_refused_by_name(inputs, match):
    with pytest.raises(HawkError, match=match) as refusal:
        _read(inputs)
    assert isinstance(refusal.value, ValueError)


@pytest.mark.parametrize(
    ("inputs", "match"),
    [
        ({"x": (4,), "v": (3, 3)}, None),
        ({"x": (3,), "v": (3, 3)}, r"reads both"),
    ],
    ids=["another count", "its width"],
)
def test_a_plane_of_one_value_per_sample_states_the_count(inputs, match):
    """A square plane of the width fits both layouts only for that many samples; with
    another count it fits neither, which the shape check refuses, not the layout."""
    if match is None:
        assert _read(inputs) == "samples_last"
        return
    with pytest.raises(HawkError, match=match):
        _read(inputs)


@pytest.mark.parametrize("stated", ["samples_last", "samples_first"])
def test_a_stated_layout_is_not_read_from_the_shapes(stated):
    assert _read({"v": (3, 3), "u": (2, 2)}, stated=stated) == stated
    assert _read({"v": (7, 3), "u": (2, 7)}, stated=stated) == stated


@pytest.mark.parametrize(
    ("inputs", "outs", "stated"),
    [
        ({"v": (3, 7)}, {"a": (7, 3)}, "auto"),
        ({"v": (7, 3)}, {"a": (3, 7)}, "auto"),
        ({"v": (3, 7)}, {"a": (7, 3)}, "samples_last"),
    ],
)
def test_an_out_in_the_other_layout_is_refused(inputs, outs, stated):
    with pytest.raises(HawkError, match=r"out\['a'\] has shape .*one layout"):
        _read(inputs, outs, stated=stated)


def test_an_unknown_layout_word_is_refused():
    with pytest.raises(HawkError, match="layout='rows' is not one of"):
        CallLayout("bridge", "rows")


def test_the_shape_of_a_slot_follows_the_layout():
    assert sample_shape(SIG, "v", 7, "samples_first") == (7, 3)
    assert sample_shape(SIG, "v", 7, "samples_last") == (3, 7)
    assert sample_shape(SIG, "x", 7, "samples_first") == (7,)
    assert sample_shape(SIG, "c", 7, "samples_first") == (1,)


def test_the_sample_major_warning_is_raised_once_for_a_function():
    first, second = CallLayout("bridge", "auto"), CallLayout("bridge", "auto")
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        for _ in range(3):
            first.read("pair", SIG, {"v": (7, 3)}, {})
        second.read("pair", SIG, {"u": (7, 2)}, {})
        CallLayout("bridge", "samples_first").read("pair", SIG, {"v": (7, 3)}, {})
        first.read("pair", SIG, {"v": (3, 7)}, {})
    assert [w.category for w in seen] == [LayoutWarning, LayoutWarning]
    assert "'v' has shape (7, 3), sample-major" in str(seen[0].message)
    assert 'layout="samples_last"' in str(seen[0].message)


def test_a_filter_on_the_sample_major_warning_refuses_every_call():
    reader = CallLayout("bridge", "auto")
    with warnings.catch_warnings():
        warnings.simplefilter("error", LayoutWarning)
        for _ in range(2):
            with pytest.raises(LayoutWarning):
                reader.read("pair", SIG, {"v": (7, 3)}, {})


def test_the_noncontiguous_warning_names_the_plane():
    with pytest.warns(LayoutWarning, match=r"array 'v' is not contiguous; copied"):
        warn_noncontiguous("v")


def test_the_promotion_warning_names_the_plane_and_both_dtypes():
    with pytest.warns(
        LayoutWarning, match=r"array 'x' is float32; promoted to float64"
    ):
        warn_promoted("x", "float32", "float64")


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
            warn_noncontiguous("v")


def test_the_warning_is_a_user_warning():
    assert issubclass(LayoutWarning, UserWarning)


@pytest.mark.parametrize(
    ("stated", "shape"), [("samples_last", (3, 7)), ("samples_first", (7, 3))]
)
def test_the_words_of_the_runtime_state_the_layout(stated, shape):
    assert _read({"v": (3, 3), "u": (2, 2)}, stated=stated) == stated
    assert sample_shape(SIG, "v", 7, stated) == shape


@pytest.mark.parametrize(
    ("old", "new"), [("component", "samples_last"), ("sample", "samples_first")]
)
def test_a_retired_layout_word_is_refused_naming_the_word_to_use(old, new):
    with pytest.raises(
        HawkError,
        match=rf"hawk\.frameworks\.torch\.function\(layout='{old}'\).*layout='{new}'",
    ):
        CallLayout("hawk.frameworks.torch", old)
