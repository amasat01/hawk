# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The command-line words that hand out the usage guide: ``python -m hawk guide`` and ``python -m hawk add-guide``.

The words run in a subprocess whose import of the compiled backend library fails, which proves neither imports it.
``add-guide`` writes only after a terminal answer or ``--yes``, and ``--remove`` takes away exactly what it wrote, never
a file or section edited since.
"""

from __future__ import annotations

import io
import os
import pathlib
import subprocess
import sys

import pytest

import hawk
from hawk.__main__ import main

GUIDE = pathlib.Path(hawk.__file__).parent / "guide" / "SKILL.md"
SKILL = pathlib.Path(".agents", "skills", "hawk")


@pytest.fixture
def no_backend_library(tmp_path_factory) -> pathlib.Path:
    """A folder holding a stand-in for the compiled backend library whose import fails."""
    folder = tmp_path_factory.mktemp("no_backend_library")
    (folder / "_aerie.py").write_text(
        'raise ImportError("the compiled backend library was imported")\n'
    )
    return folder


def _hawk(no_backend_library, *args, cwd=None) -> subprocess.CompletedProcess:
    """Run ``python -m hawk`` with this checkout importable, no terminal on stdin and no backend library."""
    path = [
        str(no_backend_library),
        str(pathlib.Path(hawk.__file__).parents[1]),
        *sys.path,
    ]
    return subprocess.run(
        [sys.executable, "-m", "hawk", *args],
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        cwd=cwd,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(path)},
    )


def _snapshot(project: pathlib.Path) -> dict[str, object]:
    """Every entry under ``project``: a link's target, a file's bytes, or ``None`` for a folder."""
    entries: dict[str, object] = {}
    for path in sorted(project.rglob("*")):
        name = path.relative_to(project).as_posix()
        if path.is_symlink():
            entries[name] = ("link", os.readlink(path))
        elif path.is_file():
            entries[name] = path.read_bytes()
        else:
            entries[name] = None
    return entries


def test_the_help_epilog_names_both_guide_words(no_backend_library):
    shown = _hawk(no_backend_library, "--help")
    assert shown.returncode == 0, shown.stderr
    epilog = " ".join(shown.stdout.split("options:", 1)[1].split())
    assert "python -m hawk guide" in epilog and "python -m hawk add-guide" in epilog


def test_guide_prints_where_the_guide_and_index_are_then_the_guide_without_the_backend_library(
    no_backend_library,
):
    shown = _hawk(no_backend_library, "guide")
    assert shown.returncode == 0, shown.stderr
    first, rest = shown.stdout.split("\n", 1)
    index = GUIDE.parents[1] / "reference.jsonl"
    assert str(GUIDE) in first and str(index) in first
    assert ("is not in this install" in first) == (not index.is_file())
    assert rest == GUIDE.read_text(encoding="utf-8")


def test_add_guide_without_a_terminal_or_yes_writes_nothing_and_exits_2(
    no_backend_library, tmp_path
):
    asked = _hawk(no_backend_library, "add-guide", cwd=tmp_path)
    assert asked.returncode == 2, asked.stderr
    assert "--yes" in asked.stderr
    assert _snapshot(tmp_path) == {}


@pytest.mark.parametrize(
    "agents",
    [None, b"", b"# Notes\n", b"# Notes without a last newline"],
    ids=["no AGENTS.md", "empty", "ends with a newline", "no last newline"],
)
def test_add_guide_then_remove_leaves_the_project_byte_identical(
    no_backend_library, tmp_path, agents
):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "kernel.py").write_text("x = 1\n")
    if agents is not None:
        (tmp_path / "AGENTS.md").write_bytes(agents)
    before = _snapshot(tmp_path)
    added = _hawk(no_backend_library, "add-guide", "--yes", cwd=tmp_path)
    assert added.returncode == 0, added.stderr
    assert (tmp_path / SKILL / "SKILL.md").read_bytes() == GUIDE.read_bytes()
    assert (tmp_path / "AGENTS.md").read_text().count(
        "python -m hawk add-guide -->"
    ) == 1
    removed = _hawk(no_backend_library, "add-guide", "--remove", "--yes", cwd=tmp_path)
    assert removed.returncode == 0, removed.stderr
    assert _snapshot(tmp_path) == before


def test_add_guide_twice_changes_nothing_the_second_time(no_backend_library, tmp_path):
    assert _hawk(no_backend_library, "add-guide", "--yes", cwd=tmp_path).returncode == 0
    once = _snapshot(tmp_path)
    again = _hawk(no_backend_library, "add-guide", "--yes", cwd=tmp_path)
    assert again.returncode == 0, again.stderr
    assert "already" in again.stdout
    assert _snapshot(tmp_path) == once


def test_a_hawk_section_already_in_agents_md_is_replaced_not_repeated(
    no_backend_library, tmp_path
):
    assert _hawk(no_backend_library, "add-guide", "--yes", cwd=tmp_path).returncode == 0
    agents = tmp_path / "AGENTS.md"
    written = agents.read_text()
    agents.write_text(
        "# Notes\n\n"
        + written.replace("numerical kernels", "kernels")
        + "\nMore notes.\n"
    )
    replaced = _hawk(no_backend_library, "add-guide", "--yes", cwd=tmp_path)
    assert replaced.returncode == 0, replaced.stderr
    assert agents.read_text() == "# Notes\n\n" + written + "\nMore notes.\n"


def test_remove_refuses_an_edited_section_and_changes_nothing(
    no_backend_library, tmp_path
):
    assert _hawk(no_backend_library, "add-guide", "--yes", cwd=tmp_path).returncode == 0
    agents = tmp_path / "AGENTS.md"
    agents.write_text(
        agents.read_text().replace("uses hawk", "uses hawk for its solver")
    )
    edited = _snapshot(tmp_path)
    refused = _hawk(no_backend_library, "add-guide", "--remove", "--yes", cwd=tmp_path)
    assert refused.returncode == 1
    assert "edited" in refused.stderr and "Nothing was changed" in refused.stderr
    assert _snapshot(tmp_path) == edited


def test_add_guide_refuses_a_skill_folder_it_did_not_write(
    no_backend_library, tmp_path
):
    (tmp_path / SKILL).mkdir(parents=True)
    (tmp_path / SKILL / "SKILL.md").write_text("---\nname: hawk\n---\nmy own notes\n")
    mine = _snapshot(tmp_path)
    for args in (("add-guide", "--yes"), ("add-guide", "--remove", "--yes")):
        refused = _hawk(no_backend_library, *args, cwd=tmp_path)
        assert refused.returncode == 1
        assert "did not write" in refused.stderr or "was not written" in refused.stderr
        assert _snapshot(tmp_path) == mine


def test_where_a_link_is_refused_a_copy_is_written_and_remove_keeps_it_once_edited(
    tmp_path, monkeypatch, capsys
):
    def refuse(*args, **kwargs):
        raise OSError("links are refused here")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pathlib.Path, "symlink_to", refuse)
    assert main(["add-guide", "--yes"]) == 0
    copy = tmp_path / SKILL / "SKILL.md"
    assert not (tmp_path / SKILL).is_symlink()
    text = copy.read_text()
    assert text.startswith(GUIDE.read_text())
    assert f"copied from hawk {hawk.__version__}" in text.splitlines()[-1]

    copy.write_text(text.replace("# hawk\n", "# hawk, with my notes\n", 1))
    edited = _snapshot(tmp_path)
    assert main(["add-guide", "--remove", "--yes"]) == 1
    assert "edited" in capsys.readouterr().err
    assert _snapshot(tmp_path) == edited

    copy.write_text(text)
    assert main(["add-guide", "--remove", "--yes"]) == 0
    assert _snapshot(tmp_path) == {}


class _Terminal(io.StringIO):
    """A standard input that says it is a terminal."""

    def isatty(self) -> bool:
        return True


@pytest.mark.parametrize("answer, written", [("n", False), ("", False), ("y", True)])
def test_add_guide_at_a_terminal_writes_only_after_a_yes(
    tmp_path, monkeypatch, capsys, answer, written
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "stdin", _Terminal())
    monkeypatch.setattr("builtins.input", lambda prompt: answer)
    assert main(["add-guide"]) == 0
    assert "link .agents/skills/hawk" in capsys.readouterr().out
    assert (_snapshot(tmp_path) != {}) == written
