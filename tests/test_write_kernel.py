# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``hawk.write_kernel`` writes a kernel as C++ that ``hawk.raise_kernel`` raises back into the same IR.

The oracle of every row is the IR digest of the original kernel: written, raised again, the digest must be unchanged.
"""

from __future__ import annotations

import pathlib

import pytest

import hawk
import hawk.math as m
from hawk import HawkError, Mutable, Param, Scalar, Vector, _ir

SOURCES = pathlib.Path(__file__).parent / "data" / "raised"
BUILD = {
    "entry": str(SOURCES / "entry.cpp"),
    "roots": [str(SOURCES)],
    "include": [str(SOURCES)],
}


@hawk.kernel
def magnitude_authored(x: Scalar, y: Scalar, out: Mutable[Scalar]):
    out = m.sqrt(x * x + y * y) + m.abs(x - y)


@hawk.kernel
def clamped_authored(v: Scalar, limit: Param, out: Mutable[Scalar]):
    r = v * 2.0
    if v > limit:
        r = limit + v * 0.5
    else:
        r = r - limit
    out = r


@hawk.kernel
def tile_authored(x: Scalar, y: Mutable[Scalar]):
    with hawk.group(lanes=8) as g:
        t = g.scratch("t", Scalar)
        t[g.rank] = m.sqrt(x)
        own = t[g.rank]
        y = own / g.sum(own, order="tree")


@hawk.kernel
def vectors_authored(x: Vector[3], y: Mutable[Vector[3]]):
    y = x * 2.0


@hawk.kernel
def negated_authored(x: Vector[3], y: Mutable[Vector[3]]):
    y = -x


def _raised_from_text(text: str, name: str, folder: pathlib.Path) -> hawk.Kernel:
    """Raise the kernel ``name`` from a header holding ``text``, through an entry file that includes it."""
    (folder / "written.h").write_text(text)
    (folder / "entry.cpp").write_text('#include "written.h"\n')
    build = {
        "entry": str(folder / "entry.cpp"),
        "roots": [str(folder)],
        "include": [str(folder)],
    }
    return hawk.raise_kernel(build, name)


def test_a_raised_kernel_written_and_raised_again_has_its_digest(tmp_path):
    original = hawk.raise_kernel(BUILD, "tests::magnitude")
    text = hawk.write_kernel(original)
    again = _raised_from_text(text, original.name, tmp_path)
    assert _ir.digest(again.walk) == _ir.digest(original.walk)


@pytest.mark.parametrize(
    "kernel",
    [
        magnitude_authored,
        clamped_authored,
        tile_authored,
        vectors_authored,
        negated_authored,
    ],
    ids=[
        "math calls",
        "a select",
        "a group of lanes",
        "a vector stored whole",
        "a negated vector",
    ],
)
def test_a_kernel_authored_in_hawk_is_written_as_cxx_and_raised_to_its_digest(
    kernel, tmp_path
):
    text = hawk.write_kernel(kernel)
    assert f"inline void {kernel.name}(" in text
    again = _raised_from_text(text, kernel.name, tmp_path)
    assert _ir.digest(again.walk) == _ir.digest(kernel.walk)


def test_a_sampled_table_read_is_written_as_the_sample_member_and_raised_to_its_digest(
    tmp_path,
):
    build = {**BUILD, "entry": str(SOURCES / "derivative_entry.cpp")}
    original = hawk.raise_kernel(build, "tests::tableSample")
    text = hawk.write_kernel(original)
    for filter_, edge in (
        ("linear", "wrap"),
        ("linear", "clamp"),
        ("linear", "zero"),
        ("nearest", "clamp"),
    ):
        assert (
            f"table.sample(position, aether::filter::{filter_}, aether::edge::{edge})"
            in text
        )
    again = _raised_from_text(text, original.name, tmp_path)
    assert _ir.digest(again.walk) == _ir.digest(original.walk)


def test_only_a_kernel_is_written():
    with pytest.raises(HawkError, match="a kernel is required, not str"):
        hawk.write_kernel("tests::magnitude")
