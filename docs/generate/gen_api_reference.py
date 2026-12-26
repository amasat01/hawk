# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Write the API reference page: every public name of hawk, listed once, by the module you import it from.

The names come from the package's own ``__all__`` lists, so a name added to the package shows up here and a name removed
does not. Each name opens a page written by Sphinx from its docstring. Run ``python docs/generate/gen_api_reference.py``
to write the page and add ``--check`` to fail when the committed page is stale.
"""

from __future__ import annotations

import sys

from _source import (
    PACKAGE,
    assigned,
    reexported,
    module_all,
    names_of,
    parse,
    public_modules,
    run,
)

PAGE = "api-reference.md"

INTRO = """\
# API reference

Every public name of hawk, listed once, by the place you import it from. Each name opens its own page, written from its
docstring. A name that starts with an underscore is not public and may change in any release.

`import hawk` is light: a name loads the first time you use it. Most names you need sit at the top level, `hawk.kernel`
and `hawk.sum` for instance. The rest sit in the modules below, `hawk.math` for the math functions among them.
"""

TOP_SECTIONS = (
    (
        "Authoring names",
        "The names a kernel is written with, and the refusal types `HawkError` and `ToolchainAbsentError`.",
        "_AUTHORING",
    ),
    (
        "Building, planning and running",
        "The calls from a kernel to a run, and the arrays they use.",
        "_TOP_LEVEL_DOORS",
    ),
    (
        "Submodules",
        "Modules `hawk` opens for you on first use.",
        "_SUBMODULE_DOORS",
    ),
)


def _autosummary(names: list[str]) -> str:
    """One ``autosummary`` block listing ``names``, each of which gets a page."""
    lines = "\n".join(f"   {name}" for name in names)
    return (
        f"```{{eval-rst}}\n.. autosummary::\n   :toctree: generated\n\n{lines}\n```\n"
    )


def _root_homes(tree) -> set[tuple[str, str]]:
    """The ``(module, name)`` of each name the top level of ``hawk`` takes from a module."""
    homes = {
        ("hawk.trace", name) for name in names_of(assigned(tree, "_AUTHORING"), tree)
    }
    homes |= {
        ("hawk.errors", name) for name in names_of(assigned(tree, "_FROM_IR"), tree)
    }
    doors = assigned(tree, "_TOP_LEVEL_DOORS")
    for value in doors.values:
        homes.add(("hawk." + value.elts[0].value, value.elts[1].value))
    return homes


def build() -> str:
    """The text of the page."""
    root = parse(PACKAGE / "__init__.py")
    homes = _root_homes(root)
    parts = [
        f"% Written by docs/generate/gen_api_reference.py; do not edit by hand.\n\n{INTRO}"
    ]
    for title, sentence, variable in TOP_SECTIONS:
        names = sorted(names_of(assigned(root, variable), root), key=str.lower)
        qualified = [f"hawk.{name}" for name in names]
        if variable == "_SUBMODULE_DOORS":
            # A module's names are listed in its own section below; a second
            # listing through the module page would document each twice.
            body = "\n".join(f"- `{name}`" for name in qualified) + "\n"
            sentence += " Each has its own section below."
        else:
            body = _autosummary(qualified)
        parts.append(f"\n## {title}\n\n{sentence}\n\n{body}")
    modules = {name: (path, parse(path)) for name, path in public_modules()}
    for module, (path, tree) in modules.items():
        if module == "hawk":
            continue
        taken = reexported(module, tree, path.name == "__init__.py")
        parents = [
            ".".join(module.split(".")[:n]) for n in range(2, module.count(".") + 1)
        ]
        listed_above = {
            name
            for parent in parents
            if parent in modules
            for name in module_all(modules[parent][1])
        }
        names = [
            name
            for name in module_all(tree)
            if (module, name) not in homes
            and name not in taken
            and name not in listed_above
            and not name.startswith("_")
        ]
        if names:
            parts.append(
                f"\n## `{module}`\n\n{_autosummary([f'{module}.{n}' for n in sorted(names, key=str.lower)])}"
            )
    return "".join(parts)


if __name__ == "__main__":
    sys.exit(run("gen_api_reference.py", PAGE, build))
