# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Write the reference index ``hawk/reference.jsonl``: one record per name the API reference page lists, for tools that look a
name up without reading the pages.

Each line is one JSON object with the keys ``name``, ``kind``, ``sig``, ``summary``, ``text``, ``file`` and ``line``, in that
order; the lines are sorted by name, file and line. The names are exactly the ones ``gen_api_reference.sections`` gives the
page. ``kind`` is ``module``, ``class``, ``function`` or ``data``; ``file`` is relative to the repository root.

Where each part of a record comes from:

- a module, class or function is imported: its text is ``inspect.getdoc``, its file and line those of its source;
- every other object (a string, a number, a tuple, a namespace, an instance) has no text of its own, whatever its type says: its
  text is the ``#:`` comment lines directly above the assignment that defines it, read from the source of the module that
  assignment is in, and its file and line are that assignment's. The defining assignment is found by following the listed
  module's imports (and the lazy table of the top level of ``hawk``) to the first module that assigns the name;
- the names of a bridge module, ``hawk.frameworks.<name>`` for each certified entry of ``hawk.frameworks.BRIDGES``, are never
  imported: such a module imports its framework, which an environment may lack. They are read from the module's source with
  ``ast``, a function's or class's text being its docstring.

Every signature is read from the definition in the source, never from the live object, so that it holds no value, ordering
or annotation spelling of the machine that runs this: annotations and defaults print as the source writes them (a default
written as a name stays that name), in the layout ``inspect.signature`` uses. A class's signature is that of its own
``__init__`` or ``__new__``, else the fields of a dataclass or named tuple (a ``field`` default as its ``default``, or a call
of its ``default_factory``), else its first base's; a class of no base prints ``()`` and one whose constructor comes from a
base outside the package (an exception) prints empty. What the source alone cannot state stops the run by name: a dataclass
with a base or with keyword-only fields. The file therefore comes out the same on every Python and whichever frameworks and
backends are installed.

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

from _source import (
    PACKAGE,
    REPO,
    assigned,
    first_sentence,
    module_name,
    names_of,
    parse,
)
from gen_api_reference import sections

INDEX = PACKAGE / "reference.jsonl"
#: the most bytes the index may take: the package's added text stays within a megabyte
BUDGET_BYTES = 1_000_000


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
    """The record of a name of an importable module: text, file and line from the imported object, the signature from its
    definition in the source."""
    module, _, attribute = name.rpartition(".")
    parent = importlib.import_module(module)
    obj = getattr(parent, attribute)
    if inspect.ismodule(obj):
        return _record(name, "module", "", inspect.getdoc(obj), obj.__file__, 1)
    if inspect.isclass(obj) or inspect.isroutine(obj):
        kind = "class" if inspect.isclass(obj) else "function"
        source = inspect.unwrap(obj) if kind == "function" else obj
        path = Path(inspect.getsourcefile(source))
        _, line = inspect.getsourcelines(source)
        definition = _definition_at(path, source.__name__, line)
        return _record(
            name, kind, signature_of(definition, path), inspect.getdoc(obj), path, line
        )
    return _data_record(name)


def _definition_at(path: Path, name: str, line: int) -> ast.FunctionDef | ast.ClassDef:
    """The definition that starts at ``line`` of the file ``path``; ``name`` is the object's, which a function made by a
    factory (``sqrt = _unary("sqrt")``) takes from the call and not from its ``def``."""
    for node in ast.walk(parse(path)):
        if (
            isinstance(node, ast.FunctionDef | ast.ClassDef)
            and _first_line(node) == line
        ):
            return node
    raise SystemExit(
        f"{_relative(path)}:{line}: no definition of {name} starts here; its signature cannot be read from the source"
    )


def _parameter(argument: ast.arg, default: ast.expr | None, star: str = "") -> str:
    """One parameter as ``inspect`` spells it, its annotation and default as the source writes them."""
    text = star + argument.arg
    if argument.annotation is not None:
        text += f": {ast.unparse(argument.annotation)}"
    if default is not None:
        text += (" = " if argument.annotation is not None else "=") + ast.unparse(
            default
        )
    return text


def _arguments(arguments: ast.arguments, drop_first: bool) -> list[str]:
    """The parameters of an argument list, without the first (the bound instance or class) when ``drop_first``."""
    positional = [*arguments.posonlyargs, *arguments.args]
    defaults = [None] * (len(positional) - len(arguments.defaults)) + list(
        arguments.defaults
    )
    found = [_parameter(a, d) for a, d in zip(positional, defaults)]
    if arguments.posonlyargs:
        found.insert(len(arguments.posonlyargs), "/")
    if arguments.vararg:
        found.append(_parameter(arguments.vararg, None, "*"))
    elif arguments.kwonlyargs:
        found.append("*")
    found += [
        _parameter(a, d) for a, d in zip(arguments.kwonlyargs, arguments.kw_defaults)
    ]
    if arguments.kwarg:
        found.append(_parameter(arguments.kwarg, None, "**"))
    if drop_first:
        found.pop(0)
        if found and found[0] == "/":
            found.pop(0)
    return found


def _call_name(node: ast.expr) -> str:
    """The dotted name a decorator or call is spelled with, without its arguments."""
    return ast.unparse(node.func if isinstance(node, ast.Call) else node)


def _fields(definition: ast.ClassDef, path: Path) -> list[str]:
    """The constructor parameters of a dataclass or named tuple: its annotated fields in order, defaults as written."""
    found = []
    for statement in definition.body:
        if not (
            isinstance(statement, ast.AnnAssign)
            and isinstance(statement.target, ast.Name)
        ):
            continue
        annotation = ast.unparse(statement.annotation)
        if annotation.split("[")[0].rsplit(".", 1)[-1] == "ClassVar":
            continue
        default = statement.value
        if isinstance(default, ast.Call) and _call_name(default) in (
            "field",
            "dataclasses.field",
        ):
            options = {k.arg: k.value for k in default.keywords}
            if "kw_only" in options:
                raise SystemExit(
                    f"{_relative(path)}:{statement.lineno}: {definition.name}: a keyword-only field cannot be read from the source"
                )
            if (
                isinstance(options.get("init"), ast.Constant)
                and not options["init"].value
            ):
                continue
            if "default" in options:
                default = options["default"]
            elif "default_factory" in options:
                default = ast.Call(options["default_factory"], [], [])
            else:
                default = None
        found.append(
            _parameter(ast.arg(statement.target.id, statement.annotation), default)
        )
    return found


def _class_definition(path: Path, name: str) -> tuple[Path, ast.ClassDef] | None:
    """The definition of the class ``name`` as the file ``path`` sees it, through its imports; ``None`` when it is not a
    class of the package."""
    module = module_name(path)
    tree = parse(path)
    for statement in tree.body:
        if isinstance(statement, ast.ClassDef) and statement.name == name:
            return path, statement
    for statement in tree.body:
        if isinstance(statement, ast.ImportFrom):
            source = _imported_from(module, path, statement)
            for alias in statement.names:
                if (alias.asname or alias.name) == name and source.split(".")[
                    0
                ] == "hawk":
                    return _class_definition(_module_file(source), alias.name)
    return None


def _class_signature(definition: ast.ClassDef, path: Path) -> str:
    """The constructor signature of a class: its own ``__init__`` or ``__new__``, the fields of a dataclass or named tuple,
    else its first base's. A class of no base takes nothing; one whose constructor a base outside the package makes (an
    exception's) states no signature and prints empty."""
    for method in ("__init__", "__new__"):
        for statement in definition.body:
            if isinstance(statement, ast.FunctionDef) and statement.name == method:
                return f"({', '.join(_arguments(statement.args, drop_first=True))})"
    decorators = [_call_name(d) for d in definition.decorator_list]
    bases = [ast.unparse(b) for b in definition.bases]
    if {"dataclass", "dataclasses.dataclass"} & set(decorators):
        if bases or any(
            k.arg == "kw_only"
            for d in definition.decorator_list
            if isinstance(d, ast.Call)
            for k in d.keywords
        ):
            raise SystemExit(
                f"{_relative(path)}:{definition.lineno}: {definition.name}: the fields of a dataclass with a base or "
                "keyword-only fields cannot be read from its source alone"
            )
        return f"({', '.join(_fields(definition, path))})"
    if bases and bases[0].rsplit(".", 1)[-1] == "NamedTuple":
        return f"({', '.join(_fields(definition, path))})"
    if not bases:
        return "()"
    base = _class_definition(path, bases[0])
    return "" if base is None else _class_signature(base[1], base[0])


def signature_of(definition: ast.FunctionDef | ast.ClassDef, path: Path) -> str:
    """The signature of a function or class defined in the file ``path``, every annotation and default as the source writes
    it: a default written as a name stays that name, whatever value it has on this machine."""
    if isinstance(definition, ast.ClassDef):
        return _class_signature(definition, path)
    text = f"({', '.join(_arguments(definition.args, drop_first=False))})"
    if definition.returns is not None:
        text += f" -> {ast.unparse(definition.returns)}"
    return text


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
    kind = "class" if isinstance(statement, ast.ClassDef) else "function"
    return _record(
        name,
        kind,
        signature_of(statement, path),
        ast.get_docstring(statement),
        path,
        _first_line(statement),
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
