# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""One word for one of the independent inputs: a sample is the user's data, a lane is where it runs.

The order a group sums in and the order an update takes are orders of samples, and say ``sample``; the old word ``lane`` is
refused by name where a user could type it. Every reader of an order matches the whole set the library states, so a value it
does not name is refused, never read as another. The static rows read the tree's text: no quoted old order word is left
outside the sites that must spell it, and the files whose words are settled say no sample-only phrase with ``lane``.
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

import hawk
from hawk import HawkError, Index, Mutable, Scalar, _ir, raising
from hawk.artifact import request
from hawk.diff import transform
from hawk.ext import IndexSet, Kind

_TREE = Path(__file__).resolve().parents[1]

#: The quoted old order word in every string form, and the retired C++ tag.
_OLD_WORD = re.compile(r"""["']lane["']|\\"lane\\"|order::lane|order::Lane""")
#: ``{file: hits}`` the old-word search may find. The sites that must spell the old word: the refusal that names it, the
#: release note that says what replaced it, the machine-word list (slot words) and this file's own rows. Then the arrays and
#: cases named ``lane`` that hold sample indices, whose names change with the tests' own names.
_SPELLS_THE_OLD_WORD = {
    "hawk/trace/group.py": 1,  # the refusal of the old order word, naming the new one
    "CHANGELOG.md": 2,  # the release note: the old order word and the old C++ tag, beside what replaced them
    "tools/_hardware_facts.py": 1,  # the machine words: a lane there is an execution slot
    "tests/test_sample_words.py": 6,  # these rows: the search's own pattern and the refusals they ask for
}
_NAMED_LANE = {
    "tests/_deployable.py": 1,
    "tests/_written.py": 2,
    "tests/test_across_lanes.py": 8,
    "tests/test_emit_branch_chains.py": 1,
    "tests/test_emit_loop_guarded_read.py": 1,
    "tests/test_math_namespace.py": 2,
    "tests/test_plan_clear.py": 1,
    "tests/test_serial_oracle.py": 2,
    "tests/test_sidecar_mutables.py": 1,
    "tests/test_thread_box.py": 3,
}
#: The phrases that only ever mean a sample; ``plane axis`` is no ``lane axis``.
_SAMPLE_PHRASE = re.compile(
    r"(?<![a-z])(lane (axis|axes|space|set|order|index|indices|label|extent)|flat lane|winning lane|lowest lane|lane trips"
    r"|lane chunks|per-lane (input|output|read))"
)
#: The files whose words are settled: each says no sample-only phrase with ``lane``.
_SETTLED = (
    "hawk/_ir.py",
    "hawk/artifact/request.py",
    "hawk/diff/group.py",
    "hawk/diff/transform.py",
    "hawk/raising.py",
    "hawk/trace/group.py",
    "hawk/trace/value.py",
    "tests/test_sample_words.py",
)


def _text_files():
    """Every text file of the tree outside its pages, its build output and its caches."""
    for path in sorted(_TREE.rglob("*")):
        relative = path.relative_to(_TREE)
        if (
            not path.is_file()
            or relative.parts[0] in ("docs", ".git", "build", "dist")
            or any(
                part in ("__pycache__", "out", ".pytest_cache")
                or part.endswith(".egg-info")
                for part in relative.parts
            )
        ):
            continue
        try:
            yield relative.as_posix(), path.read_text()
        except UnicodeDecodeError:
            continue


def test_the_quoted_old_order_word_is_left_only_where_it_must_be_spelled():
    found = {name: len(_OLD_WORD.findall(text)) for name, text in _text_files()}
    found = {name: hits for name, hits in found.items() if hits}
    assert found == {**_SPELLS_THE_OLD_WORD, **_NAMED_LANE}


def test_the_settled_files_say_no_sample_only_phrase_with_lane():
    found = [
        f"{name}:{number}: {line.strip()}"
        for name in _SETTLED
        for number, line in enumerate((_TREE / name).read_text().splitlines(), 1)
        if _SAMPLE_PHRASE.search(line) and name != "tests/test_sample_words.py"
    ]
    assert found == []


def _summed(order):
    @hawk.kernel
    def summed(x: Scalar, y: Mutable[Scalar]):
        with hawk.group(lanes=8) as g:
            y = g.sum(x, order=order)

    return summed


def test_a_group_sum_in_the_old_order_word_is_refused_naming_the_new_one():
    with pytest.raises(
        HawkError, match=r"g\.sum\(order='lane'\): the order 'lane' is now 'sample'"
    ):
        _summed("lane").sinks


@pytest.mark.parametrize("order", _ir.GROUP_REDUCE_ORDERS)
def test_a_group_sum_takes_every_order_the_library_states_and_states_it(order):
    (group,) = _summed(order).sinks
    assert re.findall(r"\('order', '(\w+)'\)", _ir.dump_text([group])) == [order]


def test_the_sample_order_is_an_order_the_library_states_for_a_group_sum_and_an_update():
    assert "sample" in _ir.GROUP_REDUCE_ORDERS and "sample" in _ir.UPDATE_ORDERS


def test_an_ordered_minimum_and_an_ordered_add_by_key_state_the_sample_order():
    @hawk.kernel
    def ordered(x: Scalar, key: Index, lo: Mutable[Scalar], acc: Mutable[Scalar]):
        hawk.scatter(lo, contract="ordered")[key].min(x)
        hawk.scatter(acc, contract="ordered")[key] += x

    assert {s.field_text("name"): s.field_text("order") for s in ordered.sinks} == {
        "lo": "sample",
        "acc": "sample",
    }


def _update(order):
    """An update as a reader sees it: its name and the order it states."""
    return SimpleNamespace(field_text={"name": "acc", "order": order}.get)


@pytest.mark.parametrize("order", _ir.UPDATE_ORDERS)
def test_the_derivative_reads_every_update_order_the_library_states_by_its_own_arm(
    order,
):
    assert transform._takes_sample_order(_update(order)) is (order == "sample")


def test_an_update_order_the_derivative_has_no_arm_for_is_refused_naming_the_orders():
    with pytest.raises(
        HawkError,
        match=r"update 'acc': its order 'unheard' is not one of \('any', 'sample'\)",
    ):
        transform._takes_sample_order(_update("unheard"))


def test_a_written_group_sum_in_sample_order_spells_the_sample_tag():
    text = hawk.write_kernel(_summed("sample"), name="summed")
    assert "order::sample" in text and "order::lane" not in text


def test_a_raised_kernel_holds_its_launch_axes_as_sample_and_refuses_an_array_of_that_name():
    planes = raising._planes("axis row dyn\nplane_in x f64")
    assert list(planes) == ["sample", "x"]
    with pytest.raises(
        HawkError,
        match=r"raise_kernel: a kernel with launch axes cannot also have an array named 'sample'",
    ):
        raising._planes("axis row dyn\nplane_in sample f64")


def test_a_request_states_an_index_set_as_samples():
    kind = request._kind(Kind("prefix_set", samples=IndexSet(prefix=True)))
    assert kind["samples"] == {"bits": 32, "prefix": True} and "lanes" not in kind
    assert request._kind(Kind("plain"))["samples"] is None
