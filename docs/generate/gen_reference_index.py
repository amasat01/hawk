# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Write the reference index ``hawk/reference.jsonl``: one record per name the API reference page lists, for tools that look a
name up without reading the pages.

Each line is one JSON object with the keys ``name``, ``kind``, ``sig``, ``summary``, ``text``, ``file`` and ``line``, in that
order; the lines are sorted by name, file and line. The names are exactly the ones ``gen_api_reference.sections`` gives the
page. ``kind`` is ``module``, ``class``, ``function`` or ``data``; ``file`` is relative to the repository root.

Where each part of a record comes from:

- a module, class or function is imported: its text is ``inspect.getdoc``, its signature ``inspect.signature``, its file and
  line those of its source;
- every other object (a string, a number, a tuple, a namespace, an instance) has no text of its own, whatever its type says: its
  text is the ``#:`` comment lines directly above the assignment that defines it, read from the source of the module that
  assignment is in, and its file and line are that assignment's. The defining assignment is found by following the listed
  module's imports (and the lazy table of the top level of ``hawk``) to the first module that assigns the name;
- the names of a bridge module, ``hawk.frameworks.<name>`` for each certified entry of ``hawk.frameworks.BRIDGES``, are never
  imported: such a module imports its framework, which an environment may lack. They are read from the module's source with
  ``ast``, a function's or class's text being its docstring and its signature the one ``inspect.signature`` would give, built
  from the definition as written. The file therefore comes out the same whichever frameworks are installed.

A record whose text is empty stops the run, naming the file and line where the text belongs. The file stays under
``BUDGET_BYTES``. Run ``python docs/generate/gen_reference_index.py`` to write the file and add ``--check`` to fail when the
committed file is not what this writes.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import json
import sys
from pathlib import Path
from typing import Any

from _source import PACKAGE, REPO, assigned, first_sentence, names_of, parse
from gen_api_reference import sections

INDEX = PACKAGE / "reference.jsonl"
#: the most bytes the index may take: the package's added text stays within a megabyte
BUDGET_BYTES = 1_000_000


class _Source:
    """A default value as the source writes it, so that a signature built from a definition prints it as written."""

    def __init__(self, text: str) -> None:
        self.text = text

    def __repr__(self) -> str:
        return self.text


def _relative(path: str | Path) -> str:
    """``path`` relative to the repository root; a file outside it stops the run."""
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(REPO):
        raise SystemExit(
            f"{path} is outside the repository; the index records files of this tree only"
        )
    return resolved.relative_to(REPO).as_posix()


def _module_file(module: str) -> Path:
    """The source file of the module ``module`` of the package."""
    stem = REPO.joinpath(*module.split("."))
    for candidate in (stem.with_suffix(".py"), stem / "__init__.py"):
        if candidate.is_file():
            return candidate
    raise SystemExit(f"{module} has no source file in this tree")


def _imported_from(module: str, path: Path, statement: ast.ImportFrom) -> str:
    """The dotted name of the module a ``from ... import`` inside ``module`` (in the file ``path``) reads."""
    package = module.split(".")
    if path.name != "__init__.py":
        package = package[:-1]
    if statement.level:
        package = package[: len(package) - statement.level + 1]
    else:
        package = []
    return ".".join(
        [*package, *(statement.module.split(".") if statement.module else [])]
    )


def _assignment_target(statement: ast.stmt, name: str) -> bool:
    """Whether ``statement`` is a module-level assignment to ``name``."""
    if isinstance(statement, ast.Assign):
        return any(isinstance(t, ast.Name) and t.id == name for t in statement.targets)
    return (
        isinstance(statement, ast.AnnAssign)
        and isinstance(statement.target, ast.Name)
        and statement.target.id == name
    )


def _top_level_home(tree: ast.Module, name: str) -> tuple[str, str] | None:
    """The ``(module, attribute)`` the lazy top level of ``hawk`` (its source ``tree``) resolves ``name`` from, if any."""
    doors = assigned(tree, "_TOP_LEVEL_DOORS")
    for key, value in zip(doors.keys, doors.values):
        if key.value == name:
            return f"hawk.{value.elts[0].value}", value.elts[1].value
    if name in names_of(assigned(tree, "_FROM_IR"), tree):
        return "hawk.errors", name
    if name in names_of(assigned(tree, "_AUTHORING"), tree):
        return "hawk.trace", name
    return None


def defining_assignment(module: str, name: str) -> tuple[Path, ast.stmt]:
    """The file and statement of the assignment that defines ``module.name``, reached through the module's imports."""
    path = _module_file(module)
    tree = parse(path)
    for statement in tree.body:
        if _assignment_target(statement, name):
            return path, statement
    for statement in tree.body:
        if isinstance(statement, ast.ImportFrom):
            for alias in statement.names:
                if (alias.asname or alias.name) == name:
                    return defining_assignment(
                        _imported_from(module, path, statement), alias.name
                    )
    if module == "hawk" and (home := _top_level_home(tree, name)):
        return defining_assignment(*home)
    raise SystemExit(
        f"{module}.{name}: no module-level assignment defines it; the index reads its text from the `#:` lines above one"
    )


def comment_text(path: Path, statement: ast.stmt) -> str:
    """The ``#:`` comment lines directly above ``statement`` in the file ``path``, without their markers."""
    lines = path.read_text().splitlines()
    found: list[str] = []
    at = statement.lineno - 2
    while at >= 0 and lines[at].lstrip().startswith("#:"):
        found.append(lines[at].lstrip()[2:].removeprefix(" ").rstrip())
        at -= 1
    return "\n".join(reversed(found)).strip()


def _record(name, kind, sig, text, path, line) -> dict[str, Any]:
    """One record, its keys in the index's order; an empty text stops the run."""
    file = _relative(path)
    if not text:
        raise SystemExit(
            f"{file}:{line}: {name} has no text; write its docstring, or `#:` lines above its assignment"
        )
    return {
        "name": name,
        "kind": kind,
        "sig": sig,
        "summary": first_sentence(text),
        "text": text,
        "file": file,
        "line": line,
    }


def _data_record(name: str) -> dict[str, Any]:
    """The record of a listed object that is no module, class or function: its text from ``#:`` lines."""
    module, _, attribute = name.rpartition(".")
    path, statement = defining_assignment(module, attribute)
    return _record(
        name, "data", "", comment_text(path, statement), path, statement.lineno
    )


def _imported_record(name: str) -> dict[str, Any]:
    """The record of a name of an importable module, from the imported object."""
    module, _, attribute = name.rpartition(".")
    parent = importlib.import_module(module)
    obj = getattr(parent, attribute)
    if inspect.ismodule(obj):
        return _record(name, "module", "", inspect.getdoc(obj), obj.__file__, 1)
    if inspect.isclass(obj) or inspect.isroutine(obj):
        kind = "class" if inspect.isclass(obj) else "function"
        source = inspect.unwrap(obj) if kind == "function" else obj
        _, line = inspect.getsourcelines(source)
        return _record(
            name,
            kind,
            _imported_signature(obj),
            inspect.getdoc(obj),
            inspect.getsourcefile(source),
            line,
        )
    return _data_record(name)


def _imported_signature(obj: Any) -> str:
    """``inspect.signature`` of a class or function, as text; empty for a class built in C that states none (an exception)."""
    try:
        return str(inspect.signature(obj))
    except ValueError:
        if inspect.isclass(obj):
            return ""
        raise


def _parameters(arguments: ast.arguments) -> list[inspect.Parameter]:
    """The parameters of a definition's argument list as ``inspect`` names them, annotations and defaults as written."""
    positional = [*arguments.posonlyargs, *arguments.args]
    defaults = [None] * (len(positional) - len(arguments.defaults)) + list(
        arguments.defaults
    )
    found = []
    for at, (argument, default) in enumerate(zip(positional, defaults)):
        kind = (
            inspect.Parameter.POSITIONAL_ONLY
            if at < len(arguments.posonlyargs)
            else inspect.Parameter.POSITIONAL_OR_KEYWORD
        )
        found.append(_parameter(argument, kind, default))
    if arguments.vararg:
        found.append(
            _parameter(arguments.vararg, inspect.Parameter.VAR_POSITIONAL, None)
        )
    for argument, default in zip(arguments.kwonlyargs, arguments.kw_defaults):
        found.append(_parameter(argument, inspect.Parameter.KEYWORD_ONLY, default))
    if arguments.kwarg:
        found.append(_parameter(arguments.kwarg, inspect.Parameter.VAR_KEYWORD, None))
    return found


def _parameter(argument: ast.arg, kind, default: ast.expr | None) -> inspect.Parameter:
    """One parameter; an annotation stays the string the source writes, as under postponed annotations."""
    return inspect.Parameter(
        argument.arg,
        kind,
        default=inspect.Parameter.empty
        if default is None
        else _Source(ast.unparse(default)),
        annotation=inspect.Parameter.empty
        if argument.annotation is None
        else ast.unparse(argument.annotation),
    )


def _signature(definition: ast.FunctionDef, drop_first: bool) -> str:
    """The signature ``inspect.signature`` gives the function ``definition``, without its first parameter when it is bound."""
    parameters = _parameters(definition.args)
    returns = (
        inspect.Signature.empty
        if definition.returns is None or drop_first
        else ast.unparse(definition.returns)
    )
    return str(
        inspect.Signature(
            parameters[1:] if drop_first else parameters, return_annotation=returns
        )
    )


def _first_line(definition: ast.FunctionDef | ast.ClassDef) -> int:
    """The line a definition's source starts at, its decorators included, as ``inspect.getsourcelines`` counts it."""
    return min([definition.lineno, *(d.lineno for d in definition.decorator_list)])


def _source_record(name: str) -> dict[str, Any]:
    """The record of a name of a bridge module, read from the module's source without importing it."""
    module, _, attribute = name.rpartition(".")
    path = _module_file(module)
    for statement in parse(path).body:
        if (
            isinstance(statement, ast.FunctionDef | ast.ClassDef)
            and statement.name == attribute
        ):
            break
    else:
        return _data_record(name)
    if isinstance(statement, ast.FunctionDef):
        sig = _signature(statement, drop_first=False)
        kind = "function"
    else:
        init = [
            s
            for s in statement.body
            if isinstance(s, ast.FunctionDef) and s.name == "__init__"
        ]
        if not init:
            raise SystemExit(
                f"{_relative(path)}:{statement.lineno}: {name} defines no __init__; its signature cannot be read from the source"
            )
        sig = _signature(init[0], drop_first=True)
        kind = "class"
    return _record(
        name, kind, sig, ast.get_docstring(statement), path, _first_line(statement)
    )


def bridge_modules() -> set[str]:
    """The modules of the certified bridges, each of which imports its framework."""
    from hawk.frameworks import BRIDGES

    return {
        f"hawk.frameworks.{name}"
        for name, bridge in BRIDGES.items()
        if bridge.state == "certified"
    }


def records() -> list[dict[str, Any]]:
    """Every record of the index, in the index's order."""
    bridges = bridge_modules()
    found = []
    for _, _, names, _ in sections():
        for name in names:
            if name.rpartition(".")[0] in bridges:
                found.append(_source_record(name))
            else:
                found.append(_imported_record(name))
    return sorted(found, key=lambda r: (r["name"], r["file"], r["line"]))


def build() -> str:
    """The text of the index; one over ``BUDGET_BYTES`` stops the run."""
    text = "".join(
        json.dumps(record, ensure_ascii=False) + "\n" for record in records()
    )
    size = len(text.encode())
    if size > BUDGET_BYTES:
        raise SystemExit(
            f"the index takes {size} bytes, over its budget of {BUDGET_BYTES}; shorten the longest texts"
        )
    return text


def main(arguments: list[str]) -> int:
    """Write the index, or with ``--check`` fail when the committed one is not what this writes."""
    if arguments not in ([], ["--check"]):
        print(
            "usage: python docs/generate/gen_reference_index.py [--check]",
            file=sys.stderr,
        )
        return 2
    text = build()
    if arguments:
        if INDEX.is_file() and INDEX.read_bytes() == text.encode():
            return 0
        print(
            "hawk/reference.jsonl is stale; regenerate it with: python docs/generate/gen_reference_index.py",
            file=sys.stderr,
        )
        return 1
    INDEX.write_bytes(text.encode())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
