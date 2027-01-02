# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Write the page on errors and refusals: the classes hawk raises, how a refusal message is laid out, and the build settings
a refusal can name.

The classes and the allowed values come from the package's source. Each sentence that describes how a message reads is tied to
the source line that makes it true (``require``), so a change there stops this generator. Run
``python docs/generate/gen_errors.py`` to write the page and add ``--check`` to fail when the committed page is stale.
"""

from __future__ import annotations

import ast
import sys

from _source import (
    PACKAGE,
    as_markdown,
    escape_cell,
    first_paragraph,
    module_all,
    names_of,
    parse,
    public_modules,
    require,
    run,
)

PAGE = "errors-and-refusals.md"

#: The built-in classes a refusal class may share with Python's own errors and warnings.
_BUILTIN = {"Exception", "Warning", "UserWarning", "ValueError", "TypeError"}


def _refusal_classes() -> list[tuple[str, str, list[str], str]]:
    """Each public class that is an error or a warning: ``(module, name, bases, what it is)``."""
    classes: dict[str, tuple[str, ast.ClassDef]] = {}
    exported: set[tuple[str, str]] = set()
    for module, path in public_modules():
        tree = parse(path)
        exported |= {(module, name) for name in module_all(tree)}
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                classes[node.name] = (module, node)

    def is_refusal(name: str) -> bool:
        """Whether the class ``name`` has Exception or Warning among its bases."""
        if name in _BUILTIN:
            return name in ("Exception", "Warning", "UserWarning")
        if name not in classes:
            return False
        return any(is_refusal(ast.unparse(base)) for base in classes[name][1].bases)

    found = [
        (
            module,
            name,
            [ast.unparse(b) for b in node.bases],
            first_paragraph(ast.get_docstring(node)),
        )
        for name, (module, node) in classes.items()
        if (module, name) in exported and is_refusal(name)
    ]
    return sorted(found, key=lambda row: (row[0] != "hawk.errors", row[0], row[1]))


def _classes_table() -> str:
    """The table of the classes."""
    rows = ["| Class | Is also | What it is |", "| --- | --- | --- |"]
    for module, name, bases, doc in _refusal_classes():
        rest = ", ".join(f"`{b}`" for b in bases if b not in ("Exception",))
        rows.append(f"| `{module}.{name}` | {rest} | {escape_cell(as_markdown(doc))} |")
    return "\n".join(rows)


def _settings_table() -> str:
    """The table of the build settings that take a choice, with the choices."""
    tree = parse(PACKAGE / "build_settings.py")
    call = next(
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "CHOICES" for t in node.targets)
    )
    table = call.args[0]
    rows = ["| Setting | Allowed values |", "| --- | --- |"]
    for key, value in zip(table.keys, table.values, strict=True):
        allowed = ", ".join(f"`{v}`" for v in names_of(value, tree))
        rows.append(f"| `{key.value}` | {allowed} |")
    return "\n".join(rows)


def _contraction_sentence() -> str:
    """The sentence the refusal of the ``contraction`` setting reads."""
    tree = parse(PACKAGE / "build_settings.py")
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "CONTRACTION_REFUSAL"
            for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise SystemExit("hawk/build_settings.py no longer holds CONTRACTION_REFUSAL")


def build() -> str:
    """The text of the page."""
    require(
        PACKAGE / "backends.py",
        "backend refuses",
        '"tool_absent"',
        'self._call("machine"',
    )
    require(PACKAGE / "trace" / "kernel.py", 'f"kernel {name!r}: {refusal}"')
    require(PACKAGE / "errors.py", "is not taken; {moved[word]}", "    code = None")
    require(
        PACKAGE / "build_settings.py",
        "launch_bounds must be two positive whole numbers",
        "must be a bool",
    )
    return f"""\
% Written by docs/generate/gen_errors.py; do not edit by hand.

# Errors and refusals

When hawk cannot do what you asked, it stops with a refusal that names the thing and the way out. This page tells you which
classes to catch, how a message is laid out, and what each build setting accepts.

## The classes

Catch `hawk.HawkError` to catch every refusal, whether hawk raised it or a compiled backend library did. The others are
narrower; each one is also a `HawkError`, except `LayoutWarning`, which is a warning and not a refusal.

{_classes_table()}

A refusal has a `code`, a short word a caller may act on. It is `None` when hawk raised the refusal itself. A refusal a
backend library sends keeps the library's word, and the word `tool_absent` becomes a `ToolchainAbsentError`, whose
`toolchain` says which backend lacks its tools; that error's `code` is `None`.

`ShapeError` comes from the framework bridges. A direct call of a kernel whose arrays fit no reading, a three-dimensional
array for a per-sample value for instance, is a plain `HawkError`.

```python
try:
    plan = hawk.deploy(my_kernel)
except hawk.ToolchainAbsentError as absent:
    print("install the tools for", absent.toolchain)
except hawk.HawkError as refusal:
    print(refusal.code, refusal)
```

## Reading a message

A message starts with what refused. Four openings are worth knowing:

- `kernel 'name': ...` The refusal came while hawk was tracing or building that kernel. What follows says what in its
  body it could not spell.
- `the <backend> backend refuses <step>: ...` A compiled backend library said no, and what follows is its own sentence.
  The step is what was asked, for instance `machine`, the question of what the machine can build with.
- `<backend>: ...` The backend's tools are missing on this machine. This is a `ToolchainAbsentError`.
- `<name>: <word>= is not taken; ...` The call used a keyword that an earlier release took. What follows says what to
  write instead.

## Build settings

A `hawk.build_settings.BuildSettings` has its words checked as soon as it is made, and a value outside what they allow is a
`SettingError`, which is also a `ValueError`. The other settings are checked when a build takes them. These settings take one
of a few words:

{_settings_table()}

`launch_bounds` is two positive whole numbers, `(threads, blocks_per_sm)`; `hawk.build` refuses any other value. `fold_rows` is
a whole number of rows. `fast_entries` and `auto_segmented_set` are `True` or `False`. The `contraction` setting does not exist; asking for it is refused with this sentence:

> {_contraction_sentence()}

Every setting, with what it sets, and every key of a description are on [Build settings and description keys](build-settings.md).
"""


if __name__ == "__main__":
    sys.exit(run("gen_errors.py", PAGE, build))
