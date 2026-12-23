# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""One word for one of the independent inputs: a sample is the user's data, a lane is where it runs.

The order a group sums in and the order an update takes are orders of samples, and say ``sample``; the old word ``lane`` is
refused by name where a user could type it. Every reader of an order matches the whole set the library states, so a value it
does not name is refused, never read as another. The static rows read the tree's text: no quoted old order word is left
outside the sites that must spell it, and the files whose words are settled say no sample-only phrase with ``lane``.
"""

from __future__ import annotations

import io
import re
import tokenize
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
#: release note that says what replaced it, the machine-word list (slot words) and this file's own rows.
_SPELLS_THE_OLD_WORD = {
    "hawk/trace/group.py": 1,  # the refusal of the old order word, naming the new one
    "CHANGELOG.md": 2,  # the release note: the old order word and the old C++ tag, beside what replaced them
    "tools/_hardware_facts.py": 1,  # the machine words: a lane there is an execution slot
    "tests/test_sample_words.py": 6,  # these rows: the search's own pattern and the refusals they ask for
}
#: The phrases that only ever mean a sample; a plane axis is not one of these.
_AFTER = "axis|axes|space|set|order|index|indices|label|extent"
_BEFORE = "flat|winning|lowest"
_SAMPLE_PHRASE = re.compile(
    rf"(?<![a-z-])(lane ({_AFTER})|({_BEFORE}) lane|lane (trips|chunks)|per-lane (input|output|read))", re.IGNORECASE
)
#: Every identifier that holds the old word inside it (a plane is no lane) but is not the bare word.
_COMPOUND = re.compile(r"(?i)[a-z0-9_]*(?<!p)la" + "ne[a-z0-9_]*")
_BARE = {"la" + "ne", "la" + "nes"}
_CLASSES = {"slot", "group", "third"}
_CODE_SUFFIXES = (".h", ".c", ".cpp", ".cu", ".sh")
_LISTS = ("tests/slot_names.txt", "tests/slot_files.txt")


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
    assert found == _SPELLS_THE_OLD_WORD


def _rows(name):
    """The rows of a list file: ``{first column: (class, meaning)}``."""
    rows = {}
    for number, line in enumerate((_TREE / name).read_text().splitlines(), 1):
        key, kind, meaning = line.split("\t")
        assert kind in _CLASSES and meaning, f"{name}:{number}: a row says its class and what it means"
        assert key not in rows, f"{name}:{number}: {key} is listed twice"
        rows[key] = (kind, meaning)
    return rows


def _listed_text_files():
    """The text files whose words are checked: every file but the two lists themselves."""
    return [(name, text) for name, text in _text_files() if name not in _LISTS]


def _compound_words(files):
    """``{identifier: files}`` for each word with lane inside it that is not the bare word."""
    found = {}
    for name, text in files:
        for word in _COMPOUND.findall(text):
            if word.lower() not in _BARE:
                found.setdefault(word, set()).add(name)
    return found


def _bare_code_files(files):
    """The code files that use the bare word lane or lanes as an identifier (comments and strings do not count)."""
    found = set()
    for name, text in files:
        if name.endswith(".py"):
            tokens = tokenize.generate_tokens(io.StringIO(text).readline)
            used = any(t.type == tokenize.NAME and t.string.lower() in _BARE for t in tokens)
        elif name.endswith(_CODE_SUFFIXES):
            used = any(
                re.search(r"(?i)(?<![a-z0-9_])la" + "nes?(?![a-z0-9_])", re.sub(r"(//|#).*", "", line))
                for line in text.splitlines()
            )
        else:
            used = False
        if used:
            found.add(name)
    return found


def test_every_compound_name_with_the_old_word_is_listed_with_its_class():
    listed = _rows("tests/slot_names.txt")
    found = _compound_words(_listed_text_files())
    assert sorted(set(found) - set(listed)) == [], "a name with lane in it is a slot, a group or a third word: list it, or say sample"
    assert sorted(set(listed) - set(found)) == [], "a listed name that no file uses is removed from the list"


def test_every_code_file_using_the_bare_old_word_is_listed_with_its_class():
    listed = _rows("tests/slot_files.txt")
    found = _bare_code_files(_listed_text_files())
    assert sorted(found - set(listed)) == [], "a bare lane in code is a slot or a group: list the file, or say sample"
    assert sorted(set(listed) - found) == [], "a listed file that no longer uses the bare word is removed from the list"


def test_no_text_says_a_sample_only_phrase_with_the_old_word():
    found = [
        f"{name}:{number}: {line.strip()}"
        for name, text in _listed_text_files()
        for number, line in enumerate(text.splitlines(), 1)
        if _SAMPLE_PHRASE.search(line)
    ]
    assert found == []


def test_the_rows_see_a_stale_compound_name_and_a_stale_sentence():
    """The two rows above are shown red by a planted name and a planted sentence."""
    planted_name = "sample_" + "la" + "ne_flat"
    planted_phrase = "the la" + "ne axes of a kernel"
    files = [*_listed_text_files(), ("planted.py", f"{planted_name} = 1  # {planted_phrase}")]
    assert planted_name in _compound_words(files)
    assert _SAMPLE_PHRASE.search(planted_phrase)
    assert "planted.py" not in _bare_code_files(files)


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
