# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The usage guide in the skill format, ``hawk/guide/SKILL.md``: it ships as package data, its front matter has the two keys of
the skill format, it stays under its size budget, and every code block in it runs and prints what the guide shows.

A python or bash block is followed by a text block, the output it prints. Each python block runs alone, in a fresh folder,
in a subprocess of this session's interpreter and environment; a bash block runs in the folder of the python block before
it, with ``python`` being this session's interpreter. A block that imports a framework this environment lacks is skipped,
and the skip names the framework.
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import re
import shlex
import subprocess
import sys
import tomllib

import pytest

import hawk

GUIDE = pathlib.Path(hawk.__file__).parent / "guide" / "SKILL.md"
PYPROJECT = pathlib.Path(__file__).resolve().parents[1] / "pyproject.toml"
#: the size a reading tool takes in whole, with room under its own limits
BUDGET_BYTES = 24 * 1024
FENCE = re.compile(r"^```(\w*)\n(.*?)^```$", re.S | re.M)
FRAMEWORKS = ("torch", "jax", "cupy", "warp")
RUNNABLE = ("python", "bash")


def _blocks() -> list[tuple[str, str]]:
    """Every fenced block of the guide as ``(language, body)``, in document order."""
    return [(m.group(1), m.group(2)) for m in FENCE.finditer(GUIDE.read_text())]


def _examples() -> list[tuple[int, str, str, str]]:
    """``(position, language, code, expected output)`` of every runnable block; a runnable block with no text block right
    after it is an error, so that no block runs unchecked."""
    blocks = _blocks()
    found = []
    for at, (language, body) in enumerate(blocks):
        if language not in RUNNABLE:
            continue
        following = blocks[at + 1] if at + 1 < len(blocks) else ("", "")
        assert following[0] == "text", (
            f"the {language} block {at} of the guide is not followed by its output as a text block"
        )
        found.append((at, language, body, following[1]))
    return found


def _needed_frameworks(code: str) -> list[str]:
    """The frameworks a block imports."""
    return [
        name
        for name in FRAMEWORKS
        if re.search(rf"^\s*(?:import|from) {name}\b", code, re.M)
    ]


def _run(language: str, code: str, folder: pathlib.Path) -> subprocess.CompletedProcess:
    """Run ``code`` in ``folder`` with this session's interpreter and environment."""
    if language == "python":
        command = [sys.executable, "-c", code]
    else:
        # a shell function, not a link: a link to a virtual environment's interpreter leaves that environment
        command = [
            "sh",
            "-ec",
            f'python() {{ {shlex.quote(sys.executable)} "$@"; }}\n{code}',
        ]
    return subprocess.run(
        command,
        cwd=folder,
        env=dict(os.environ),
        capture_output=True,
        text=True,
        timeout=600,
    )


def test_the_guide_is_a_package_file_under_its_size_budget():
    assert GUIDE.is_file(), f"{GUIDE} is missing"
    size = len(GUIDE.read_bytes())
    assert size < BUDGET_BYTES, (
        f"the guide is {size} bytes, over its budget of {BUDGET_BYTES}"
    )


def test_the_front_matter_holds_exactly_a_name_and_a_description():
    lines = GUIDE.read_text().splitlines()
    assert lines[0] == "---", "the guide does not open with front matter"
    end = lines.index("---", 1)
    keys = dict(line.split(": ", 1) for line in lines[1:end])
    assert sorted(keys) == ["description", "name"], f"front matter keys: {sorted(keys)}"
    assert re.fullmatch(r"[a-z0-9-]{1,64}", keys["name"]), (
        f"name {keys['name']!r} is not a skill name"
    )
    assert 0 < len(keys["description"]) <= 1024, (
        "the description is empty or over 1024 characters"
    )


@pytest.mark.repo_local
def test_the_package_data_names_the_guide_and_the_reference_index():
    table = tomllib.loads(PYPROJECT.read_text())["tool"]["setuptools"]["package-data"][
        "hawk"
    ]
    assert {"guide/SKILL.md", "reference.jsonl"} <= set(table), (
        f"package data of hawk: {table}"
    )


def test_every_code_block_is_followed_by_its_output():
    assert _examples(), "the guide holds no runnable block"


@pytest.mark.parametrize("position", [at for at, *_ in _examples()])
def test_the_code_block_runs_and_prints_what_the_guide_shows(position, tmp_path):
    examples = {
        at: (language, code, expected) for at, language, code, expected in _examples()
    }
    language, code, expected = examples[position]
    steps = [(language, code)]
    if language == "bash":
        earlier = [
            at for at, lang, *_ in _examples() if lang == "python" and at < position
        ]
        assert earlier, (
            f"the bash block {position} has no python block before it to prepare its folder"
        )
        steps.insert(0, examples[earlier[-1]][:2])
    for name in sorted(
        {name for _lang, text in steps for name in _needed_frameworks(text)}
    ):
        if importlib.util.find_spec(name) is None:
            pytest.skip(
                f"block {position} imports {name}, which this environment does not hold"
            )
    for lang, text in steps:
        done = _run(lang, text, tmp_path)
        assert done.returncode == 0, (
            f"block {position} ({lang}) exited {done.returncode}:\n{done.stderr}"
        )
    assert done.stdout == expected, (
        f"block {position} printed:\n{done.stdout}\nthe guide shows:\n{expected}"
    )
