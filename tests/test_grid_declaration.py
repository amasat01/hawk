# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``Grid[...]`` declares the launch shape; ``sample.<label>``, ``sample[k]`` and
``sample.flat`` read it.

The reads are the SAME Index values ``split_index`` builds, so a ``Grid`` kernel's
emitted text equals the hand-split kernel's, byte for byte, on every wrapper. The
declaration refuses what it cannot honour (a bare label past the first, a reserved
or shadowing label, a ``group`` that names nothing) saying what to write instead.
``@hawk.kernel(compact_by=...)`` stores the compaction count, a sample count."""

from __future__ import annotations


import pytest

import hawk
from hawk import Grid, HawkError, Mutable, Scalar

ROWS = ("cuda", "host")


def _by_label():
    @hawk.kernel
    def k(grid: Grid["channel", "sample":8], x: Scalar) -> Scalar:
        return x * grid.channel + grid.sample

    return k


def test_a_grid_kernel_has_the_sample_space_and_group_it_declared():
    k = _by_label()
    assert (k.sample_space, k.compact_by) == ((("channel", None), ("sample", 8)), 1)

    @hawk.kernel
    def flat(x: Scalar) -> Scalar:
        return x + 1.0

    assert (flat.sample_space, flat.compact_by) == (((None, None),), 1)


def test_grid_is_not_a_slot_of_the_kernel():
    assert _by_label().arg_spec == (("mutable", "out"), ("plane_in", "x"))


def test_the_last_declared_axis_is_the_fastest():
    doc = Grid.__doc__
    assert "LAST axis is the fastest" in doc


# -- refusals ---------------------------------------------------------------
@pytest.mark.parametrize("spec,why", [
    (lambda: Grid["a", "b"], r"'b' at position 1 has no extent.*\"b\":<extent>"),
    (lambda: Grid["a":8, "b"], r"'b' at position 1 has no extent"),
    (lambda: Grid["a", "a":4], r"duplicate axis label"),
    (lambda: Grid["flat", "b":4], r"'flat'.*reserved"),
    (lambda: Grid["n", "b":4], r"'n'.*reserved"),
    (lambda: Grid["class", "b":4], r"'class'.*identifier"),
    (lambda: Grid["my axis", "b":4], r"'my axis'.*identifier"),
    (lambda: Grid["a", "b":0], r"positive compile-time int"),
    (lambda: Grid["a", "b":2.5], r"positive compile-time int"),
    (lambda: Grid["a", 4], r"an axis is"),
    (lambda: Grid[()], r"at least one axis"),
])
def test_a_bad_declaration_is_refused_with_the_fix(spec, why):
    with pytest.raises(HawkError, match=why):
        spec()


def test_a_label_equal_to_a_parameter_name_is_refused():
    with pytest.raises(HawkError, match=r"\['x'\].*parameter names.*rename the label"):
        @hawk.kernel
        def k(sample: Grid["x", "s":4], x: Scalar) -> Scalar:
            return x + 1.0


def test_one_grid_per_kernel():
    with pytest.raises(HawkError, match=r"ONE launch shape"):
        @hawk.kernel
        def k(a: Grid["i"], b: Grid["j"], x: Scalar) -> Scalar:
            return x + 1.0


def test_a_label_the_grid_does_not_declare_is_refused_by_name():
    with pytest.raises(HawkError, match=r"sample\.nope.*\('channel', 'sample'\).*sample\.flat"):
        @hawk.kernel
        def k(grid: Grid["channel", "sample":8], x: Scalar) -> Scalar:
            return x * grid.nope


@pytest.mark.parametrize("index,why", [("5", r"has 2 axes"), ("'channel'", r"takes an int position")])
def test_a_bad_positional_read_is_refused(index, why):
    src = (
        "import hawk\nfrom hawk import Grid, Scalar\n"
        "@hawk.kernel\n"
        "def k(grid: Grid['channel', 'sample':8], x: Scalar) -> Scalar:\n"
        f"    return x * grid[{index}]\n")
    with pytest.raises(HawkError, match=why):
        _exec(src)


def _exec(src: str):
    from hawk.trace import flow

    ns: dict = {}
    flow.exec_source(src, ns)
    return ns


# -- compact_by ------------------------------------------------------------------
def _compacted(compact_by):
    @hawk.kernel(compact_by=compact_by)
    def k(grid: Grid["channel", "sample":8, "mc":4], x: Scalar) -> Scalar:
        return x + 1.0

    return k


def test_compact_by_is_a_sample_count_or_an_axis_label():
    assert _compacted(32).compact_by == 32
    assert _compacted("mc").compact_by == 4
    assert _compacted("sample").compact_by == 32      # that axis and everything after it


@pytest.mark.parametrize("compact_by,why", [
    (0, r"sample count \(an int >= 1\)"),
    (-4, r"sample count \(an int >= 1\)"),
    (True, r"sample count"),
    (2.5, r"sample count"),
    ("nope", r"names no axis.*declares \['channel', 'sample', 'mc'\]"),
    ("channel", r"includes the runtime axis 'channel'"),
])
def test_a_bad_compact_by_is_refused(compact_by, why):
    with pytest.raises(HawkError, match=why):
        _compacted(compact_by)


def test_a_compact_by_label_on_a_kernel_without_a_grid_is_refused():
    with pytest.raises(HawkError, match=r"names no axis; the kernel declares no Grid"):
        @hawk.kernel(compact_by="sample")
        def k(x: Scalar) -> Scalar:
            return x + 1.0


def test_compact_by_survives_the_default_step_kernels():
    @hawk.kernel(compact_by=16)
    def step(x: Scalar, y: Mutable[Scalar]):
        y = x + 1.0

    assert step.compact_by == 16


# -- .at on a per-sample plane --------------------------------------------------
@pytest.mark.parametrize("read,why", [
    ("u.at(row=1)", r"must name every Grid axis exactly once \(declared \['row', 'col'\]\); missing \['col'\]"),
    ("u.at(row=1, col=2, depth=3)", r"unknown \['depth'\]"),
    ("u.at(1, 2)", r"takes ONE flat sample index, got 2; by axis: at\(row=…, col=…\)"),
    ("u.at(1, col=2)", r"flat sample index OR every Grid axis by name, never both"),
])
def test_a_bad_read_at_another_sample_is_refused(read, why):
    src = (
        "import hawk\nfrom hawk import Grid, Scalar\n"
        "@hawk.kernel\n"
        "def k(sample: Grid['row', 'col':4], u: Scalar) -> Scalar:\n"
        f"    return {read}\n")
    with pytest.raises(HawkError, match=why):
        _exec(src)


def test_an_axis_read_needs_a_grid():
    src = (
        "import hawk\nfrom hawk import Scalar\n"
        "@hawk.kernel\n"
        "def k(u: Scalar) -> Scalar:\n"
        "    return u.at(row=1)\n")
    with pytest.raises(HawkError, match=r"names Grid axes, but the kernel declares no Grid"):
        _exec(src)


def test_a_value_computed_in_the_launch_cannot_be_read_at_another_sample():
    src = (
        "import hawk\nfrom hawk import Grid, Scalar\n"
        "@hawk.kernel\n"
        "def k(sample: Grid['i'], x: Scalar) -> Scalar:\n"
        "    y = x * 2.0\n"
        "    return y.at(sample.i - 1)\n")
    with pytest.raises(HawkError, match=r"only an array that existed before the launch can be "
                                        r"read at another sample"):
        _exec(src)


def test_the_old_group_keyword_is_refused_and_compact_by_is_stored():
    with pytest.raises(TypeError, match="group"):
        hawk.kernel(group=32)
    assert _compacted(32).compact_by == 32
