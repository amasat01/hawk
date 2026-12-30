# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The reference index ``hawk/reference.jsonl``: the committed file is what ``docs/generate/gen_reference_index.py`` writes,
whichever array frameworks are installed; it holds exactly the names the API reference page lists, each with a summary and
a text; and it stays under its size budget.

The documentation gate is not the only place this is checked: the ordinary suite fails here when the file is stale.
"""

from __future__ import annotations

import ast
import json
import pathlib
import subprocess
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
GENERATE = REPO / "docs" / "generate"
INDEX = REPO / "hawk" / "reference.jsonl"
KEYS = ["name", "kind", "sig", "summary", "text", "file", "line"]
KINDS = {"module", "class", "function", "data"}

sys.path.insert(0, str(GENERATE))
import gen_api_reference  # noqa: E402
import gen_reference_index  # noqa: E402

# Run in a fresh interpreter in which no framework a bridge names can be imported, then print the index the generator writes.
_WITHOUT_FRAMEWORKS = """
import importlib.abc, sys

refused = set(sys.argv[2:])


class Refuse(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in refused:
            raise ImportError(f"{name} cannot be imported in this run")
        return None


sys.meta_path.insert(0, Refuse())
sys.path.insert(0, sys.argv[1])
import gen_reference_index

sys.stdout.buffer.write(gen_reference_index.build().encode())
"""


def _committed() -> list[dict]:
    """The records of the committed file, in file order."""
    return [json.loads(line) for line in INDEX.read_text().splitlines()]


def test_the_committed_index_is_what_the_generator_writes():
    assert INDEX.read_bytes() == gen_reference_index.build().encode(), (
        "hawk/reference.jsonl is stale; regenerate it with: python docs/generate/gen_reference_index.py"
    )


def test_the_index_is_the_same_when_no_framework_can_be_imported():
    from hawk.frameworks import BRIDGES

    written = subprocess.run(
        [sys.executable, "-c", _WITHOUT_FRAMEWORKS, str(GENERATE), *BRIDGES],
        capture_output=True,
        check=True,
    ).stdout
    assert written == INDEX.read_bytes()


def test_every_record_has_the_keys_in_order_a_kind_a_summary_and_a_text():
    for record in _committed():
        assert list(record) == KEYS, record["name"]
        assert record["kind"] in KINDS, record["name"]
        assert record["summary"].strip(), f"{record['name']} has an empty summary"
        assert record["text"].strip(), f"{record['name']} has an empty text"
        assert (REPO / record["file"]).is_file(), record["name"]
        assert record["line"] >= 1, record["name"]


def test_the_index_holds_exactly_the_names_the_api_page_lists_sorted_by_name():
    listed = [name for _, _, names, _ in gen_api_reference.sections() for name in names]
    names = [record["name"] for record in _committed()]
    assert names == sorted(listed)
    assert len(names) == len(set(names))


def test_the_index_stays_under_its_size_budget():
    size = INDEX.stat().st_size
    assert size <= gen_reference_index.BUDGET_BYTES, (
        f"hawk/reference.jsonl takes {size} bytes, over {gen_reference_index.BUDGET_BYTES}"
    )


def _bridge_names() -> list[str]:
    """Every listed name of a bridge module."""
    bridges = gen_reference_index.bridge_modules()
    return [
        name
        for _, _, names, _ in gen_api_reference.sections()
        for name in names
        if name.rpartition(".")[0] in bridges
    ]


@pytest.mark.parametrize("name", _bridge_names())
def test_a_bridge_record_read_from_source_equals_the_one_the_imported_object_gives(
    name,
):
    framework = name.split(".")[2]
    pytest.importorskip(framework, reason=f"{framework} is not installed")
    assert gen_reference_index._source_record(
        name
    ) == gen_reference_index._imported_record(name)


def test_comment_text_reads_only_the_marked_lines_directly_above_the_assignment(
    tmp_path,
):
    source = tmp_path / "constants.py"
    source.write_text(
        "#: not this one\nFIRST = 1\n# a plain comment\n#: The second.\n#:\n#: Its next paragraph.\nSECOND = 2\nTHIRD = 3\n"
    )
    first, second, third = ast.parse(source.read_text()).body
    assert gen_reference_index.comment_text(source, first) == "not this one"
    assert (
        gen_reference_index.comment_text(source, second)
        == "The second.\n\nIts next paragraph."
    )
    assert gen_reference_index.comment_text(source, third) == ""


def test_a_name_with_no_text_stops_the_generator_naming_its_file_and_line():
    with pytest.raises(SystemExit, match=r"hawk/math\.py:7: hawk\.math\.x has no text"):
        gen_reference_index._record(
            "hawk.math.x", "data", "", "", REPO / "hawk" / "math.py", 7
        )
