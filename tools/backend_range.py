#!/usr/bin/env python3
# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
"""Fail unless PyPI holds the backends a built hawk wheel requires, for the tag of every wheel.

usage: python3 backend_range.py DIST_DIR [--find-links FOLDER]

The requirement is read from the wheel itself: every unconditional ``Requires-Dist`` line of its METADATA whose
project name starts with ``raptor-backend`` (the binding and the CPU backend, whatever range the wheel states; no copy of
the range lives anywhere else). For each hawk wheel in DIST_DIR and each such requirement, pip is asked, as an installer
on that wheel's interpreter and platform tag, which wheel it would take from PyPI (``pip install --dry-run`` with the
tag's ``--python-version``, ``--abi`` and ``--platform``; pip alone decides what fits a tag, abi3 and manylinux
included). No version equality is asked: any release inside the range does. With ``--find-links`` the wheels of that folder
stand in for PyPI (a probe of the workflow before the first release): pip then reads that folder alone.

Exit 0: prints one ``name==version`` line for each distinct pair found (what an installer would resolve), sorted.
Exit 1: prints, on standard error, one sentence per finding: a project that PyPI does not know, or a requirement with no
wheel for a tag. A tag with a missing project is not asked again for the same project.
"""

import argparse
import json
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

#: Projects of the backends repository all start with this.
BACKEND_PREFIX = "raptor-backend"
#: A requirement line of the METADATA, name first: ``raptor-backend<0.9,>=0.8.0.dev0``.
REQUIREMENT = re.compile(r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)")
CPYTHON_TAG = re.compile(r"^cp(?P<major>\d)(?P<minor>\d+)t?$")


def backend_requirements(wheel):
    """The ``(name, requirement)`` pairs of ``wheel``'s unconditional backend requirements."""
    with zipfile.ZipFile(wheel) as archive:
        member = next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
        lines = archive.read(member).decode().splitlines()
    found = []
    for line in lines:
        if not line.startswith("Requires-Dist:"):
            continue
        text = line.split(":", 1)[1].strip()
        name = REQUIREMENT.match(text).group("name")
        if not name.lower().startswith(BACKEND_PREFIX) or "extra ==" in text:
            continue
        if ";" in text:
            raise SystemExit(f"{wheel.name}: the requirement '{text}' carries a marker; this check reads none")
        found.append((name, text.replace(" ", "").replace("(", "").replace(")", "")))
    if not found:
        raise SystemExit(f"{wheel.name} states no requirement on a {BACKEND_PREFIX} project")
    return found


def tag_arguments(wheel):
    """The pip options that make pip choose as an installer of ``wheel``'s interpreter and platform would."""
    python, abi, platform = wheel.stem.rsplit("-", 3)[1:]
    cpython = CPYTHON_TAG.match(python)
    if cpython is None:
        raise SystemExit(f"{wheel.name}: the interpreter tag '{python}' is not a CPython one")
    arguments = ["--python-version", f"{cpython['major']}.{cpython['minor']}", "--implementation", "cp", "--abi", abi]
    for each in platform.split("."):
        arguments += ["--platform", each]
    return arguments


def on_pypi(name):
    """Whether PyPI knows the project ``name`` at all."""
    try:
        with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/json", timeout=60):
            return True
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return False
        raise


def resolved(requirement, arguments, scratch, folder):
    """The ``(name, version)`` pip would install for ``requirement`` under ``arguments``, or None if it finds nothing."""
    report = Path(scratch) / "report.json"
    command = [
        sys.executable, "-m", "pip", "install", "--dry-run", "--quiet", "--ignore-installed", "--no-deps",
        "--only-binary=:all:", "--target", str(Path(scratch) / "target"), "--report", str(report), *arguments, requirement,
    ]
    if folder is not None:
        command += ["--no-index", "--find-links", str(folder)]
    if subprocess.run(command, capture_output=True, text=True).returncode != 0:
        return None
    metadata = json.loads(report.read_text())["install"][0]["metadata"]
    return metadata["name"], metadata["version"]


def main():
    """Check every hawk wheel of the folder; return the exit status."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("dist", type=Path, help="folder of the built hawk wheels")
    parser.add_argument("--find-links", type=Path, help="a folder of backend wheels to read instead of PyPI")
    arguments = parser.parse_args()
    wheels = sorted(arguments.dist.glob("*.whl"))
    if not wheels:
        raise SystemExit("no wheel in the folder")
    pins, findings, missing = set(), [], set()
    with tempfile.TemporaryDirectory() as scratch:
        for wheel in wheels:
            tag = wheel.stem.rsplit("-", 3)[1:]
            for name, requirement in backend_requirements(wheel):
                if name in missing:
                    continue
                found = resolved(requirement, tag_arguments(wheel), scratch, arguments.find_links)
                if found is not None:
                    pins.add(f"{found[0]}=={found[1]}")
                elif arguments.find_links is None and not on_pypi(name):
                    missing.add(name)
                    findings.append(f"{name} is not on PyPI, and raptor-hawk needs {requirement}")
                else:
                    where = "PyPI" if arguments.find_links is None else str(arguments.find_links)
                    findings.append(f"{where} has no wheel of {requirement} for {'-'.join(tag)}")
    for line in findings:
        print(line, file=sys.stderr)
    for pin in sorted(pins):
        print(pin)
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
