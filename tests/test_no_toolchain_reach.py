# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The ``hawk`` package starts no process, loads no library by its path and reads no setting of a toolchain.

Compilers, linkers, their flags and the libraries they produce belong to the backend that serves a target; ``hawk`` reaches
them only through the binding. A new module that imports a process or foreign-function module, a call that starts a
program or loads a module from a file, and a read of an environment variable that is not written into ``ENVIRONMENT`` with
what it is for all fail here.

The scan reads source text only (no import).
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

HAWK = Path(importlib.util.find_spec("hawk").origin).resolve().parent

#: Modules whose only use is to start a program, build an extension or call into a library that the binding did not load.
BANNED_MODULES = frozenset(
    {
        "subprocess",
        "ctypes",
        "cffi",
        "pty",
        "distutils",
        "setuptools",
        "multiprocessing",
        "_ctypes",
        "imp",
    }
)
#: Calls, as written, that start a program, look one up or load a module from a file.
BANNED_CALLS = frozenset(
    {
        "os.system",
        "os.popen",
        "os.startfile",
        "os.posix_spawn",
        "os.posix_spawnp",
        "os.fork",
        "shutil.which",
        "importlib.util.spec_from_file_location",
        "importlib.machinery.ExtensionFileLoader",
        "importlib.machinery.SourceFileLoader",
    }
)
#: Prefixes of the ``os`` calls that replace or start a process (``os.execv``, ``os.spawnlp`` and their family).
BANNED_CALL_PREFIXES = ("os.exec", "os.spawn")

#: Every environment variable the package reads: (file, the name as the source writes it) to what the variable is for.
ENVIRONMENT = {
    (
        "_bind_checks.py",
        "'HAWK_CHECK_SORTED'",
    ): "turns on the check that inputs declared sorted are sorted",
    (
        "backends.py",
        "SEARCH_ENV",
    ): "more folders to look for backends in; the folders are handed to the binding",
    (
        "build_settings.py",
        "'HAWK_TEAM_THREADS'",
    ): "the number of threads a host run uses",
    ("artifact/bundle.py", "'HAWK_CACHE_DIR'"): "where built units are kept",
    (
        "artifact/bundle.py",
        "'XDG_CACHE_HOME'",
    ): "the user's cache folder, when no folder for built units is given",
}


def sources():
    """Yield (path relative to the package, parsed tree) for every module of the package."""
    for file in sorted(HAWK.rglob("*.py")):
        yield file.relative_to(HAWK).as_posix(), ast.parse(file.read_text())


def imported_modules(tree):
    """Yield the top-level name of every module ``tree`` imports, at any depth of the file."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.module.split(".")[0]


def calls_written(tree):
    """Yield the dotted text of every call in ``tree`` whose callee is a plain dotted name."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(
            node.func, ast.Attribute | ast.Name
        ):
            yield ast.unparse(node.func)


def environment_reads(tree):
    """Yield the name, as written, of every environment variable ``tree`` reads; ``'*'`` for a use that names none."""
    named = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and ast.unparse(node.func) in (
            "os.environ.get",
            "os.getenv",
            "os.environ.pop",
        ):
            named.add(
                id(node.func.value) if isinstance(node.func, ast.Attribute) else None
            )
            yield ast.unparse(node.args[0]) if node.args else "*"
        elif (
            isinstance(node, ast.Subscript) and ast.unparse(node.value) == "os.environ"
        ):
            named.add(id(node.value))
            yield ast.unparse(node.slice)
    for node in ast.walk(tree):
        # the mapping itself, passed on or iterated: every variable is within reach of that code
        if (
            isinstance(node, ast.Attribute)
            and ast.unparse(node) == "os.environ"
            and id(node) not in named
        ):
            yield "*"


def test_no_module_of_the_package_imports_a_process_or_foreign_function_module():
    """Nothing in ``hawk`` can start a compiler or call a library directly: the modules that do so are not imported."""
    found = sorted(
        (file, name)
        for file, tree in sources()
        for name in set(imported_modules(tree)) & BANNED_MODULES
    )
    assert not found, (
        f"hawk reaches a program or a library outside the binding: {found}"
    )


def test_no_module_of_the_package_starts_a_program_or_loads_a_module_from_a_file():
    """No call in ``hawk`` starts a program, looks one up on the search path or loads a module by the path of its file."""
    found = sorted(
        (file, call)
        for file, tree in sources()
        for call in set(calls_written(tree))
        if call in BANNED_CALLS or call.startswith(BANNED_CALL_PREFIXES)
    )
    assert not found, f"hawk starts a program or loads a file as a module: {found}"


def test_every_environment_variable_the_package_reads_is_listed_with_what_it_is_for():
    """The variables ``hawk`` reads are exactly those of ``ENVIRONMENT``: none of a toolchain, none unlisted, none stale."""
    read = {
        (file, name) for file, tree in sources() for name in environment_reads(tree)
    }
    assert read == set(ENVIRONMENT), (
        f"unlisted: {sorted(read - set(ENVIRONMENT))}; listed and no longer read: {sorted(set(ENVIRONMENT) - read)}"
    )
