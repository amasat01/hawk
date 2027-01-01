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

# Modules that state no ``__all__`` (and the version string of the top level, which no section lists) and the few names of
# each a reader is sent to by the guide and the how-to pages.
LISTED_WITHOUT_ALL = {
    "hawk.backends": ("found", "forget", "refused", "serving", "target_id"),
    "hawk": ("__version__",),
    "hawk.build_settings": ("BuildSettings",),
    "hawk.targets": ("runs_here",),
}


def _autosummary(names: list[str]) -> str:
    """One ``autosummary`` block listing ``names``, each of which gets a page."""
    lines = "\n".join(f"   {name}" for name in names)
    return (
        f"```{{eval-rst}}\n.. autosummary::\n   :toctree: generated\n\n{lines}\n```\n"
    )


def _module_targets(names: list[str]) -> str:
    """One block declaring each of ``names`` a module, so that the inventory and the module index hold it.

    The declaration writes no text. The current module is reset after it, so that it does not carry into the sections below.
    """
    lines = "".join(f".. py:module:: {name}\n" for name in names)
    return f"```{{eval-rst}}\n{lines}.. py:currentmodule:: None\n```\n\n"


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


def sections() -> list[tuple[str, str, list[str], bool]]:
    """The page's sections in order, as ``(heading, sentence, qualified names, are_modules)``.

    This is the one list of what is public: the page shows these names and the reference index records them. A section
    whose names ``are_modules`` declares each as a module and gives it no page of its own, because each module's names have
    a section of their own.
    """
    root = parse(PACKAGE / "__init__.py")
    homes = _root_homes(root)
    found = []
    for title, sentence, variable in TOP_SECTIONS:
        names = sorted(names_of(assigned(root, variable), root), key=str.lower)
        qualified = [f"hawk.{name}" for name in names]
        if variable == "_SUBMODULE_DOORS":
            # A module's names are listed in its own section below; a second
            # listing through the module page would document each twice.
            found.append(
                (title, sentence + " Each has its own section below.", qualified, True)
            )
        else:
            found.append((title, sentence, qualified, False))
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
            qualified = [f"{module}.{n}" for n in sorted(names, key=str.lower)]
            found.append((f"`{module}`", "", qualified, False))
    for module, names in sorted(LISTED_WITHOUT_ALL.items()):
        found.append((f"`{module}`", "", [f"{module}.{n}" for n in names], False))
    return found


def build() -> str:
    """The text of the page."""
    parts = [
        f"% Written by docs/generate/gen_api_reference.py; do not edit by hand.\n\n{INTRO}"
    ]
    for title, sentence, names, are_modules in sections():
        if are_modules:
            body = _module_targets(names) + "".join(f"- `{name}`\n" for name in names)
        else:
            body = _autosummary(names)
        lead = f"{sentence}\n\n" if sentence else ""
        parts.append(f"\n## {title}\n\n{lead}{body}")
    return "".join(parts)


if __name__ == "__main__":
    sys.exit(run("gen_api_reference.py", PAGE, build))
