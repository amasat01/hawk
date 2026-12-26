# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``import hawk`` still imports no heavy tier: ``hawk/__init__.py`` binds
authoring names lazily (PEP 562 ``__getattr__``), so importing the package
alone does not import ``raptor.ir``, ``hawk.trace``, ``hawk.diff``,
``aether.wings.base`` or ``hawk.backends``. The pinned module set is an exact
equality, checked in a fresh subprocess, and allows only ``hawk``.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent

_BARE = ("import sys, json; import hawk; "
         "print(json.dumps(sorted(m for m in sys.modules if m.startswith('hawk'))))")
_TOUCHED = ("import sys, json; import hawk; k = hawk.kernel; "
            "print(json.dumps(sorted(m for m in sys.modules if m.startswith('hawk'))))")


def _modules(probe: str) -> list[str]:
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True,
                            text=True, check=True)
    return json.loads(result.stdout.strip().splitlines()[-1])


#: What ``import hawk`` may pull in, and nothing else.
_ALLOWED_BARE = ["hawk"]

#: The module a build writes: the version comes from it (see hawk/__init__.py).
_GENERATED = ("hawk._version",)


def _without_generated(mods: list[str]) -> list[str]:
    return [m for m in mods if m not in _GENERATED]


def test_importing_hawk_imports_no_heavy_module():
    assert _without_generated(_modules(_BARE)) == _ALLOWED_BARE, (
        "importing hawk must not import raptor.ir / hawk.trace / hawk.diff "
        "/ hawk.backends — the authoring names are bound lazily"
    )


def test_hawk_imports_with_a_version_when_the_generated_module_is_absent():
    """A checkout that was never built has no ``hawk/_version.py``: the version
    then comes from the installed metadata, else the ``0.0.0+unknown`` placeholder."""
    probe = ("import sys; sys.modules['hawk._version'] = None; import hawk, json; "
             "print(json.dumps(hawk.__version__))")
    version = _modules(probe)
    assert isinstance(version, str) and version, version


def test_touching_an_authoring_name_binds_the_tracer():
    modules = _modules(_TOUCHED)
    assert "hawk.trace" in modules, (
        f"touching hawk.kernel must resolve through hawk.trace; got {modules}"
    )


def _run(probe: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)


_ALL_PROBE = ("import hawk, json; "
              "print(json.dumps([n for n in hawk.__all__ if n != '__version__' and getattr(hawk, n, None) is None]))")


def test_every_authoring_name_resolves():
    r = _run(_ALL_PROBE)
    assert r.returncode == 0, r.stderr[-800:]
    assert json.loads(r.stdout.strip().splitlines()[-1]) == [], "every name in hawk.__all__ must resolve"


def test_star_import_never_needs_an_optional_backend():
    r = _run("from hawk import *")
    assert r.returncode == 0, r.stderr[-800:]


def test_the_embedded_door_opens_on_use():
    opened = _run("import hawk; hawk.embedded.export")
    assert opened.returncode == 0, opened.stderr[-800:]
