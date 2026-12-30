# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""What the reference generators share: reading the package's source and writing or checking a page.

The generators read the package with ``ast`` and never import it: ``import hawk`` costs nothing, but a name
resolved from it needs the compiled backend, which a documentation checkout may not have. A page therefore comes out
the same on every machine.
"""

from __future__ import annotations

import ast
import re
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PACKAGE = REPO / "hawk"
REFERENCE = REPO / "docs" / "content" / "reference"


def parse(path: Path) -> ast.Module:
    """The syntax tree of the file ``path``."""
    return ast.parse(path.read_text(), filename=str(path))


def module_name(path: Path) -> str:
    """The dotted name of the module in the file ``path`` (``hawk.diff`` for ``hawk/diff/__init__.py``)."""
    parts = list(path.relative_to(REPO).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def public_modules() -> Iterator[tuple[str, Path]]:
    """Every module of the package no part of whose name starts with an underscore, with its file, in name order."""
    found = {}
    for path in PACKAGE.rglob("*.py"):
        name = module_name(path)
        if not any(part.startswith("_") for part in name.split(".")):
            found[name] = path
    yield from sorted(found.items())


def names_of(node: ast.expr, tree: ast.Module) -> list[str]:
    """The strings a list, tuple, dict or module-level name stands for, as ``__all__`` reads them."""
    if isinstance(node, ast.Name):
        for statement in tree.body:
            if isinstance(statement, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == node.id for t in statement.targets
            ):
                return names_of(statement.value, tree)
        raise ValueError(f"{node.id} is not assigned at module level")
    if isinstance(node, ast.Dict):
        elements = node.keys
    elif isinstance(node, ast.List | ast.Tuple):
        elements = node.elts
    else:
        raise ValueError(f"cannot read the names of a {type(node).__name__}")
    names: list[str] = []
    for element in elements:
        if isinstance(element, ast.Starred):
            names += names_of(element.value, tree)
        elif isinstance(element, ast.Constant) and isinstance(element.value, str):
            names.append(element.value)
        else:
            raise ValueError("a name that is not a plain string")
    return names


def module_all(tree: ast.Module) -> list[str]:
    """The names a module's ``__all__`` ends with: its assignment, ``+=`` and ``.append`` of a plain string."""
    names: list[str] = []
    for statement in tree.body:
        if isinstance(statement, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in statement.targets
        ):
            names = names_of(statement.value, tree)
        elif (
            isinstance(statement, ast.AugAssign)
            and isinstance(statement.target, ast.Name)
            and statement.target.id == "__all__"
        ):
            names += names_of(statement.value, tree)
        elif (
            isinstance(statement, ast.Expr)
            and isinstance(call := statement.value, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id == "__all__"
            and call.func.attr == "append"
        ):
            names.append(ast.literal_eval(call.args[0]))
    return names


def _resolve(
    name_of_module: str, is_package: bool, level: int, module: str | None
) -> str:
    """The dotted name an ``ImportFrom`` of ``level`` dots and ``module`` inside ``name_of_module`` points at."""
    package = (
        name_of_module.split(".") if is_package else name_of_module.split(".")[:-1]
    )
    base = package[: len(package) - level + 1] if level else []
    return ".".join([*base, *(module.split(".") if module else [])])


def _file_of(name: str) -> Path | None:
    """The file of the module ``name`` of the package, or ``None`` when it is none of its modules."""
    stem = REPO.joinpath(*name.split("."))
    for candidate in (stem.with_suffix(".py"), stem / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def reexported(name_of_module: str, tree: ast.Module, is_package: bool) -> set[str]:
    """The names a module only takes from a public module of the package, directly or through private ones."""
    taken: set[str] = set()
    for statement in tree.body:
        if not isinstance(statement, ast.ImportFrom):
            continue
        source = _resolve(name_of_module, is_package, statement.level, statement.module)
        if source.split(".")[0] != "hawk" or source.startswith(name_of_module + "."):
            continue
        for alias in statement.names:
            if alias.asname in (None, alias.name) and _arrives_from_public(
                source, alias.name
            ):
                taken.add(alias.name)
    return taken


def _arrives_from_public(source: str, name: str) -> bool:
    """Whether ``name`` imported from the module ``source`` is, one way or another, listed by a public module (its ``__all__``)."""
    path = _file_of(source)
    if path is None:
        return False
    if not any(part.startswith("_") for part in source.split(".")):
        return name in module_all(parse(path))
    return name in reexported(source, parse(path), path.name == "__init__.py")


def assigned(tree: ast.Module, name: str) -> ast.expr:
    """The value assigned to the module-level ``name``."""
    for statement in tree.body:
        if isinstance(statement, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in statement.targets
        ):
            return statement.value
    raise KeyError(f"{name} is not assigned at module level")


def first_sentence(doc: str | None) -> str:
    """The first sentence of a docstring, on one line, without its trailing full stop; empty when there is none."""
    if not doc:
        return ""
    text = " ".join(doc.strip().split("\n\n")[0].split())
    cut = text.find(". ")
    text = text if cut < 0 else text[:cut]
    return text.removesuffix(".")


def first_paragraph(doc: str | None) -> str:
    """The first paragraph of a docstring, on one line; empty when there is none."""
    return " ".join(doc.strip().split("\n\n")[0].split()) if doc else ""


def as_markdown(text: str) -> str:
    """A docstring's reStructuredText spellings of code (double backticks, ``:class:`` roles) written as Markdown code."""
    text = re.sub(r":[a-z]+:`~?([^`]+)`", r"`\1`", text)
    return re.sub(r"``([^`]+)``", r"`\1`", text)


def require(path: Path, *texts: str) -> None:
    """Stop with a message when the file ``path`` no longer holds each of ``texts``.

    A generator states a few facts in its own words; this ties each to the source line that makes it true, so a change there
    fails the generator instead of leaving a page that is wrong.
    """
    held = path.read_text()
    for text in texts:
        if text not in held:
            raise SystemExit(
                f"{path.relative_to(REPO)} no longer holds {text!r}; the page text that rests on it must be read again"
            )


def escape_cell(text: str) -> str:
    """``text`` made safe for one cell of a Markdown table."""
    return text.replace("|", "\\|")


def run(name: str, page: str, build: Callable[[], str]) -> int:
    """Write ``docs/content/reference/<page>``, or with ``--check`` fail when the committed file is not what ``build`` makes.

    ``name`` is the generator's file name, which the page's first line names so that a reader of the source finds it.
    """
    mode = sys.argv[1:]
    if mode not in ([], ["--check"]):
        print(f"usage: python docs/generate/{name} [--check]", file=sys.stderr)
        return 2
    target = REFERENCE / page
    text = build()
    if mode:
        if target.is_file() and target.read_text() == text:
            return 0
        print(
            f"docs/content/reference/{page} is stale; regenerate it with: python docs/generate/{name}",
            file=sys.stderr,
        )
        return 1
    target.write_text(text)
    return 0
