# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The reference index ``hawk/reference.jsonl``: the committed file is what ``docs/generate/gen_reference_index.py`` writes,
whichever array frameworks are installed; it holds exactly the names the API reference page lists, each with a summary and
a text; and it stays under its size budget.

The documentation gate is not the only place this is checked: the ordinary suite fails here when the file is stale.
"""

from __future__ import annotations

import ast
import importlib
import json
import os
import pathlib
import re
import subprocess
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
GENERATE = REPO / "docs" / "generate"
INDEX = REPO / "hawk" / "reference.jsonl"
KEYS = ["name", "kind", "sig", "summary", "text", "file", "line"]
KINDS = {"module", "class", "function", "data"}

# A copy of the suite without the docs folder (a run from the installed package) has no generator to compare with.
if not (GENERATE / "gen_reference_index.py").is_file():
    pytest.skip("needs the repository's docs/generate scripts", allow_module_level=True)

# The generators are scripts of the docs folder, not modules of a package: they are loaded from their folder by name.
sys.path.insert(0, str(GENERATE))
gen_api_reference = importlib.import_module("gen_api_reference")
gen_reference_index = importlib.import_module("gen_reference_index")

# Run in a fresh interpreter in which no framework a bridge names can be imported, then print the index the generator writes.
_WITHOUT_FRAMEWORKS = """
import importlib, importlib.abc, sys

refused = set(sys.argv[2:])


class Refuse(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in refused:
            raise ImportError(f"{name} cannot be imported in this run")
        return None


sys.meta_path.insert(0, Refuse())
sys.path.insert(0, sys.argv[1])
sys.stdout.buffer.write(importlib.import_module("gen_reference_index").build().encode())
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


def test_the_index_is_the_same_when_the_backends_are_found_in_the_reverse_order():
    found = os.environ.get("HAWK_BACKEND_PATH", "").split(os.pathsep)
    if len([folder for folder in found if folder]) < 2:
        pytest.skip("HAWK_BACKEND_PATH names fewer than two backend folders")
    written = subprocess.run(
        [sys.executable, "-c", _WITHOUT_FRAMEWORKS, str(GENERATE)],
        capture_output=True,
        check=True,
        env={**os.environ, "HAWK_BACKEND_PATH": os.pathsep.join(reversed(found))},
    ).stdout
    assert written == INDEX.read_bytes()


def _definition_at(path: pathlib.Path, line: int) -> ast.FunctionDef | ast.ClassDef:
    """The function or class definition whose source, decorators included, starts at ``line`` of ``path``."""
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.FunctionDef | ast.ClassDef):
            if min([node.lineno, *(d.lineno for d in node.decorator_list)]) == line:
                return node
    raise AssertionError(f"no definition starts at {path}:{line}")


def test_no_signature_holds_a_value_of_the_running_machine():
    for record in _committed():
        assert "ForwardRef" not in record["sig"], record["name"]
        assert " object at 0x" not in record["sig"], record["name"]
        if record["kind"] != "function":
            continue
        arguments = _definition_at(REPO / record["file"], record["line"]).args
        for default in [*arguments.defaults, *arguments.kw_defaults]:
            if isinstance(default, ast.Name | ast.Attribute):
                written = ast.unparse(default)
                assert re.search(rf"= ?{re.escape(written)}[,)]", record["sig"]), (
                    f"{record['name']}: the default {written} is not printed as the source writes it"
                )


def test_a_named_tuple_prints_its_fields_as_the_source_writes_them(tmp_path):
    source = tmp_path / "pairs.py"
    source.write_text(
        "from __future__ import annotations\n\nfrom typing import NamedTuple\n\nLIMIT = 3\n\n\n"
        "class Pair(NamedTuple):\n    kernel: str\n    count: int = LIMIT\n"
    )
    pair = ast.parse(source.read_text()).body[-1]
    assert (
        gen_reference_index.signature_of(pair, source)
        == "(kernel: str, count: int = LIMIT)"
    )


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


def test_every_public_name_of_every_public_module_has_a_record():
    """A name in a public module's ``__all__`` has a record under that module or at the top level, where ``hawk`` takes it from it."""
    _source = importlib.import_module("_source")

    recorded = {record["name"] for record in _committed()}
    missing = [
        f"{module}.{name}"
        for module, path in _source.public_modules()
        for name in _source.module_all(_source.parse(path))
        if not name.startswith("_")
        and f"{module}.{name}" not in recorded
        and f"hawk.{name}" not in recorded
    ]
    assert missing == []


@pytest.mark.parametrize(
    "name",
    [
        "hawk.targets.runs_here",
        "hawk.backends.refused",
        "hawk.build_settings.BuildSettings",
        "hawk.math.where",
        "hawk.math.solve",
        "hawk.math.index",
    ],
)
def test_a_name_the_guide_sends_a_reader_to_has_a_record(name):
    assert name in {record["name"] for record in _committed()}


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
