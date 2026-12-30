# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Write the page on the command line: ``python -m hawk``, its two commands, their options and exit codes, and the CMake
function that calls ``derive``.

The command line is read from the source of ``hawk/__main__.py`` and the function from the first comment of
``HawkDerive.cmake``; neither is run. Run ``python docs/generate/gen_command_line.py`` to write the page and add ``--check`` to
fail when the committed page is stale.
"""

from __future__ import annotations

import ast
import re
import sys
import textwrap

from _source import PACKAGE, escape_cell, parse, run

PAGE = "command-line.md"

#: The words for options whose definition carries no help text of its own; each flag is checked against the source.
UNDOCUMENTED = {
    "--direction": "which derivative to write",
    "-I": "a folder to search for headers, as for the compiler",
    "-D": "a macro to define, as for the compiler",
}


def _sentence(text: str) -> str:
    """``text`` with a capital letter first and a full stop last."""
    return text[:1].upper() + text[1:].rstrip(".") + "."


def _keywords(call: ast.Call) -> dict[str, object]:
    """The plain keyword arguments of ``call``, read without running it."""
    return {k.arg: ast.literal_eval(k.value) for k in call.keywords if k.arg}


def _parser_calls() -> tuple[dict[str, dict], dict[str, list[tuple[tuple, dict]]]]:
    """The commands ``_parser`` adds with their keywords, and each command's ``add_argument`` calls."""
    tree = parse(PACKAGE / "__main__.py")
    function = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_parser"
    )
    commands: dict[str, dict] = {}
    names: dict[str, str] = {}
    arguments: dict[str, list[tuple[tuple, dict]]] = {}
    for node in ast.walk(function):
        if isinstance(node, ast.Assign) and _is_call(node.value, "add_parser"):
            command = ast.literal_eval(node.value.args[0])
            commands[command] = _keywords(node.value)
            names[node.targets[0].id] = command
        elif isinstance(node, ast.Expr) and _is_call(node.value, "add_parser"):
            command = ast.literal_eval(node.value.args[0])
            commands[command] = _keywords(node.value)
    for node in ast.walk(function):
        if isinstance(node, ast.Call) and _is_call(node, "add_argument"):
            command = names[node.func.value.id]
            arguments.setdefault(command, []).append(
                (tuple(ast.literal_eval(a) for a in node.args), _keywords(node))
            )
    return commands, arguments


def _is_call(node: ast.AST, method: str) -> bool:
    """Whether ``node`` is a call of a method called ``method``."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == method
    )


def _exit_status() -> str:
    """The sentence on exit codes in the module's docstring, as ``The exit status is: ...``."""
    doc = ast.get_docstring(parse(PACKAGE / "__main__.py")) or ""
    found = re.search(r"Exit status: (.+?)\.\Z", " ".join(doc.split()))
    if found is None:
        raise SystemExit(
            "hawk/__main__.py no longer states its exit status as 'Exit status: ...'"
        )
    return f"The exit status is: {found.group(1)}."


def _option_row(flags: tuple, keywords: dict) -> str:
    """One row of an options table."""
    takes = "nothing" if keywords.get("action") == "store_true" else None
    if takes is None:
        if "choices" in keywords:
            takes = " or ".join(f"`{c}`" for c in keywords["choices"])
        elif "metavar" in keywords:
            takes = f"`{keywords['metavar']}`"
        else:
            takes = "a value"
    default = (
        f" Default: `{keywords['default']}`."
        if keywords.get("default") not in (None, [], False)
        else ""
    )
    repeated = (
        " Can be given more than once." if keywords.get("action") == "append" else ""
    )
    spelled = ", ".join(f"`{f}`" for f in flags)
    help_text = keywords.get("help") or UNDOCUMENTED[flags[0]]
    return f"| {spelled} | {takes} | {escape_cell(_sentence(help_text))}{repeated}{default} |"


def _command_section(
    name: str, options: dict, arguments: list[tuple[tuple, dict]]
) -> str:
    """The section of one command."""
    positional = [(a, k) for a, k in arguments if not a[0].startswith("-")]
    flagged = [(a, k) for a, k in arguments if a[0].startswith("-")]
    usage = f"python -m hawk {name}"
    for _, keywords in positional:
        usage += (
            f" {keywords['metavar']}..."
            if keywords.get("nargs") == "+"
            else f" {keywords['metavar']}"
        )
    if flagged:
        usage += " [options]"
    lines = [
        f"## `{name}`",
        "",
        _sentence(options["help"]),
        "",
        "```",
        usage,
        "```",
        "",
    ]
    for _, keywords in positional:
        lines += [f"`{keywords['metavar']}` is {keywords['help']}.", ""]
    if "fromfile_prefix_chars" in options:
        lines += [
            f"An argument that starts with `{options['fromfile_prefix_chars']}` names a file whose lines are read as one "
            "argument each, which is how a build passes a long list.",
            "",
        ]
    if flagged:
        lines += ["| Option | Takes | What it does |", "| --- | --- | --- |"]
        lines += [_option_row(a, k) for a, k in flagged]
        lines.append("")
    return "\n".join(lines)


def _cmake_section() -> str:
    """The CMake function, as its file's first comment describes it."""
    text = (PACKAGE / "cmake" / "HawkDerive.cmake").read_text()
    head = text.split("\nfunction(", 1)[0]
    comment = [
        line.removeprefix("#").removeprefix(" ") if line.startswith("#") else None
        for line in head.splitlines()
    ]
    comment = [
        line
        for line in comment
        if line is not None and not line.startswith("Copyright") and "SPDX" not in line
    ]
    paragraphs: list[list[str]] = [[]]
    for line in comment:
        if line.strip() == "":
            paragraphs.append([])
        else:
            paragraphs[-1].append(line)
    out: list[str] = []
    for paragraph in filter(None, paragraphs):
        if paragraph[0].startswith("  "):
            out.append("```cmake\n" + textwrap.dedent("\n".join(paragraph)) + "\n```")
        else:
            out.append(" ".join(paragraph).replace("<", "\\<").replace("$", "\\$"))
    return "\n\n".join(out)


def build() -> str:
    """The text of the page."""
    commands, arguments = _parser_calls()
    sections = "\n".join(
        _command_section(name, commands[name], arguments.get(name, []))
        for name in sorted(commands)
    )
    return f"""\
% Written by docs/generate/gen_command_line.py; do not edit by hand.

# Command line

hawk has a small command line, `python -m hawk`. For a project that writes C++, `derive` writes the
derivative of a C++ kernel and `cmake-dir` tells CMake where hawk's CMake function is. For any project, `guide` prints the
usage guide and `add-guide` adds it to the project.

{_exit_status()}

{sections}
## From CMake

`python -m hawk cmake-dir` prints the folder, so a project can ask hawk for it and include the file:

```cmake
execute_process(COMMAND python3 -m hawk cmake-dir OUTPUT_VARIABLE HAWK_CMAKE_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
include("${{HAWK_CMAKE_DIR}}/HawkDerive.cmake")
```

{_cmake_section()}
"""


if __name__ == "__main__":
    sys.exit(run("gen_command_line.py", PAGE, build))
