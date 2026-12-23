# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``t[e, a]``: a named-axis ``Table``/``Staged``/``Wide`` read by position.

One index per declared axis, in declared order, beside ``t.at(e=..., a=...)``:
the same node, so the emitted text is identical. ``t[i]`` stays the flat read. A
wrong number of indices is refused naming the axes. The per-sample planes are read
at another sample with ``.at`` only."""

from __future__ import annotations


import pytest

import hawk
from hawk import Grid, HawkError, Scalar, Staged, Table, Wide


def _named():
    @hawk.kernel
    def k(sample: Grid["e", "a":4], t: Table["e":8, "a":4], s: Staged[hawk.Vector[3], 16],
          w: Wide[2]) -> Scalar:
        return (t.at(e=sample.e, a=sample.a) + s.at(array=1, sample=sample.e)
                + w.at(edge=sample.e, component=1))

    return k


def _positional():
    @hawk.kernel
    def k(sample: Grid["e", "a":4], t: Table["e":8, "a":4], s: Staged[hawk.Vector[3], 16],
          w: Wide[2]) -> Scalar:
        return t[sample.e, sample.a] + s[1, sample.e] + w[sample.e, 1]

    return k


@pytest.mark.parametrize("index,why", [
    ("sample.e", None),
    ("sample.e, sample.a, 0", r"'t': t\[\.\.\.\] takes one index per declared axis \['e', 'a'\], got 3"),
    ("(sample.e, sample.a, 0, 1)", r"got 4"),
])
def test_the_wrong_arity_is_refused_naming_the_axes(index, why):
    src = (
        "import hawk\nfrom hawk import Grid, Scalar, Table\n"
        "@hawk.kernel\n"
        "def k(sample: Grid['e', 'a':4], t: Table['e':8, 'a':4]) -> Scalar:\n"
        f"    return t[{index}]\n")
    if why is None:
        _exec(src)                                 # one index: the flat read, accepted
        return
    with pytest.raises(HawkError, match=why):
        _exec(src)


def test_a_flat_table_refuses_a_bracket_of_two():
    src = (
        "import hawk\nfrom hawk import Grid, Scalar, Table\n"
        "@hawk.kernel\n"
        "def k(sample: Grid['i'], t: Table[Scalar]) -> Scalar:\n"
        "    return t[sample.i, 1]\n")
    with pytest.raises(HawkError, match=r"one index per declared axis \(none: this array "
                                        r"has one axis, read t\[i\]\), got 2"):
        _exec(src)


def _exec(src: str):
    from hawk.trace import flow

    ns: dict = {}
    flow.exec_source(src, ns)
    return ns
