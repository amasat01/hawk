# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Write the page on environment variables: each variable the package reads, where, and what it does.

The variables are found by reading the package's source for ``os.environ`` and ``os.getenv``, so a variable added to the code
without a sentence here stops this generator, and a sentence for a variable the code no longer reads does too. Run
``python docs/generate/gen_environment.py`` to write the page and add ``--check`` to fail when the committed page is stale.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

from _source import PACKAGE, REPO, escape_cell, parse, require, run

PAGE = "environment-variables.md"

#: What each variable the package reads does, in a reader's words.
MEANING = {
    "HAWK_BACKEND_PATH": (
        "Folders to look for backends in, separated the way `PATH` is. They are searched after the "
        "backends that installed packages declare."
    ),
    "HAWK_CACHE_DIR": (
        "The folder built kernels are stored in. When it is not set, the folder is `hawk` inside `XDG_CACHE_HOME`."
    ),
    "HAWK_CHECK_SORTED": (
        "Set to any non-empty value to have every bind check that the inputs declared `Sorted` are sorted. Without it, "
        "the declaration is taken on trust."
    ),
    "HAWK_TEAM_THREADS": (
        "A whole number of threads to use in every team stage of a build. `0`, or not set, leaves each stage its own size."
    ),
    "XDG_CACHE_HOME": (
        "The standard folder for caches. hawk stores built kernels in `hawk` inside it, unless `HAWK_CACHE_DIR` is set; "
        "when it is not set either, the folder is `~/.cache/hawk`."
    ),
}

#: Variables the compiled backend libraries read, which hawk's refusal names and a test pins; each with its evidence.
BACKEND_MEANING = {
    "HAWK_CXX": "The C++ compiler for the host target, which must speak C++23. It is tried first.",
    "CXX": (
        "The C++ compiler for the host target when `HAWK_CXX` is not set. A `CXX` that names no compiler is skipped; "
        "after it comes `g++` on `PATH`. A `HAWK_CXX` that names none is refused."
    ),
    "HAWK_NVCC": "The CUDA compiler, `nvcc`, for the cuda target. When it is not set, `nvcc` on `PATH` is used.",
    "HAWK_NVCC_CCBIN": "The folder of the host compiler `nvcc` is told to use, ahead of `CUDAHOSTCXX`, `CXX` and `g++` on `PATH`.",
    "HAWK_OPT_LEVEL": "The optimisation level of a build, one of `O0`, `O1`, `O2` and `O3`. The default is `O3`.",
    "HAWK_COMPILE_JOBS": "How many compiler processes a build runs at once. The default is 2.",
    "HAWK_COMPILE_TIMEOUT": "The seconds a compiler process may run before the build is stopped. The default is 1800.",
}
BACKEND_EVIDENCE = (
    (
        "tests/test_first_run_messages.py",
        (
            "set HAWK_CXX to a C++23 compiler, or CXX, or put g++ on PATH",
            "$CXX (unset), g++ on PATH (absent)",
        ),
    ),
    ("tests/test_target_view.py", ("HAWK_NVCC",)),
    ("tests/test_describe.py", ("$HAWK_OPT_LEVEL",)),
)


def _constant_strings(tree: ast.Module) -> dict[str, str]:
    """The module-level names assigned one plain string, so that ``os.environ.get(SEARCH_ENV)`` can be read."""
    return {
        target.id: node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
        for target in node.targets
        if isinstance(target, ast.Name)
    }


def _variable(node: ast.AST, names: dict[str, str]) -> str | None:
    """The variable an ``os.environ.get(...)``, ``os.getenv(...)`` or ``os.environ[...]`` reads, or ``None`` if it is none."""

    def is_environ(expr: ast.expr) -> bool:
        """Whether ``expr`` is ``os.environ``."""
        return (
            isinstance(expr, ast.Attribute)
            and expr.attr == "environ"
            and isinstance(expr.value, ast.Name)
            and expr.value.id == "os"
        )

    key = None
    if isinstance(node, ast.Call) and node.args:
        func = node.func
        if isinstance(func, ast.Attribute) and (
            (func.attr == "get" and is_environ(func.value))
            or (
                func.attr == "getenv"
                and isinstance(func.value, ast.Name)
                and func.value.id == "os"
            )
        ):
            key = node.args[0]
    elif isinstance(node, ast.Subscript) and is_environ(node.value):
        key = node.slice
    if isinstance(key, ast.Constant) and isinstance(key.value, str):
        return key.value
    if isinstance(key, ast.Name):
        return names.get(key.id)
    return None


def _reads() -> set[str]:
    """Each variable the package reads."""
    found: set[str] = set()
    for path in sorted(PACKAGE.rglob("*.py")):
        tree = parse(path)
        names = _constant_strings(tree)
        for node in ast.walk(tree):
            variable = _variable(node, names)
            if variable:
                found.add(variable)
    return found


def _table(rows: dict[str, str]) -> str:
    """A Markdown table of variables and what each does."""
    lines = ["| Variable | What it does |", "| --- | --- |"]
    lines += [
        f"| `{variable}` | {escape_cell(meaning)} |"
        for variable, meaning in rows.items()
    ]
    return "\n".join(lines)


def build() -> str:
    """The text of the page."""
    reads = _reads()
    if reads != set(MEANING):
        raise SystemExit(
            "the package reads "
            f"{sorted(reads)} but gen_environment.py explains {sorted(MEANING)}; "
            "write the sentence for each new variable and delete it for each one no longer read"
        )
    for file, texts in BACKEND_EVIDENCE:
        require(REPO / Path(file), *texts)
    return f"""\
% Written by docs/generate/gen_environment.py; do not edit by hand.

# Environment variables

These are the environment variables hawk reads. None is needed: each has a default. Set one in your shell before you start
Python, or in `os.environ` before you first use hawk.

## Read by hawk

{_table(MEANING)}

## Read by the backend libraries

hawk does not read these. The compiled libraries do. When no host compiler is found, hawk's refusal lists the first two, then `g++` on `PATH`, in this order.

{_table(BACKEND_MEANING)}
"""


if __name__ == "__main__":
    sys.exit(run("gen_environment.py", PAGE, build))
