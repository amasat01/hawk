#!/usr/bin/env python3
# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
"""Fail unless PyPI holds the backends a built hawk wheel requires, for every tag hawk supports.

usage: python3 backend_range.py DIST_DIR [--find-links FOLDER]

The requirement is read from the wheel itself: every unconditional ``Requires-Dist`` line of its METADATA whose
project name starts with ``raptor-backend`` (the binding and the CPU backend, whatever range the wheel states; no copy of
the range lives anywhere else). The hawk wheel is pure Python and names no platform, so the tags are the ones hawk states it
supports (``ci/supported_tags.txt``, one ``interpreter-abi-platform`` per line). For each hawk wheel in DIST_DIR, each such
requirement and each supported tag, pip is asked, as an installer on that tag, which wheel it would take from PyPI (``pip install --dry-run`` with the
tag's ``--python-version``, ``--abi`` and ``--platform``; pip alone decides what fits a tag, abi3 and manylinux
included). No version equality is asked: any release inside the range does. With ``--find-links`` the wheels of that folder
stand in for PyPI (a probe of the workflow before the first release): pip then reads that folder alone.

The backend requirements of the wheel's extras (``Requires-Dist`` lines with an ``extra ==`` marker) are read the same way, so
the gate can install what the suite needs (the device and embedded-C backends). An extra's project need not ship a wheel for
every platform: it fails only when no tag at all finds one; a tag without one is a note.

Exit 0: prints, as JSON on standard output, ``{"required": [...], "extras": [...]}``: the distinct ``name==version`` pairs an
installer would resolve, sorted. Notes go to standard error.
Exit 1: prints, on standard error, one sentence per finding: a project that PyPI does not know, or a requirement with no
wheel for a tag (an extra: for any tag). A tag with a missing project is not asked again for the same project.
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
#: The tag of the one wheel raptor-hawk is.
PURE = ["py3", "none", "any"]
#: The tags raptor-hawk states it supports.
SUPPORTED = Path(__file__).resolve().parent.parent / "ci" / "supported_tags.txt"


def backend_requirements(wheel):
    """``(required, extras)``: the ``(name, requirement)`` pairs of ``wheel``'s backend requirements, unconditional and of its extras."""
    with zipfile.ZipFile(wheel) as archive:
        member = next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
        lines = archive.read(member).decode().splitlines()
    found, extras = [], []
    for line in lines:
        if not line.startswith("Requires-Dist:"):
            continue
        text = line.split(":", 1)[1].strip()
        name = REQUIREMENT.match(text).group("name")
        if not name.lower().startswith(BACKEND_PREFIX):
            continue
        requirement, _, marker = text.partition(";")
        pair = (name, requirement.replace(" ", "").replace("(", "").replace(")", ""))
        if "extra ==" in marker:
            extras.append(pair)
        elif marker:
            raise SystemExit(f"{wheel.name}: the requirement '{text}' carries a marker; this check reads none")
        else:
            found.append(pair)
    if not found:
        raise SystemExit(f"{wheel.name} states no requirement on a {BACKEND_PREFIX} project")
    return found, extras


def supported_tags():
    """The ``[interpreter, abi, platform]`` tags hawk states it supports, in the file's order."""
    tags = [line.split("-") for line in SUPPORTED.read_text().split("\n") if line and not line.startswith("#")]
    for tag in tags:
        if len(tag) != 3 or CPYTHON_TAG.match(tag[0]) is None:
            raise SystemExit(f"{SUPPORTED.name}: '{'-'.join(tag)}' is not a tag of the form cp312-cp312-<platform>")
    if not tags:
        raise SystemExit(f"{SUPPORTED.name} states no tag")
    return tags


def tag_arguments(tag):
    """The pip options that make pip choose as an installer on ``tag`` (interpreter, abi, platform) would."""
    python, abi, platform = tag
    cpython = CPYTHON_TAG.match(python)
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
    pins, extra_pins, findings, missing, reached = set(), set(), [], set(), set()
    with tempfile.TemporaryDirectory() as scratch:
        for wheel, tag in ((wheel, tag) for wheel in wheels for tag in supported_tags()):
            if wheel.stem.rsplit("-", 3)[1:] != PURE:
                raise SystemExit(f"{wheel.name}: raptor-hawk is one pure-Python wheel ({'-'.join(PURE)}); this one names another tag")
            required, extras = backend_requirements(wheel)
            for is_extra, pairs in ((False, required), (True, extras)):
                for name, requirement in pairs:
                    if name in missing:
                        continue
                    found = resolved(requirement, tag_arguments(tag), scratch, arguments.find_links)
                    if found is not None:
                        (extra_pins if is_extra else pins).add(f"{found[0]}=={found[1]}")
                        reached.add(name)
                    elif arguments.find_links is None and not on_pypi(name):
                        missing.add(name)
                        findings.append(f"{name} is not on PyPI, and raptor-hawk needs {requirement}")
                    else:
                        where = "PyPI" if arguments.find_links is None else str(arguments.find_links)
                        sentence = f"{where} has no wheel of {requirement} for {'-'.join(tag)}"
                        if is_extra:
                            print(f"note: {sentence}", file=sys.stderr)
                        else:
                            findings.append(sentence)
    # an extra's project must reach at least one tag
    for name, requirement in backend_requirements(wheels[0])[1]:
        if name not in reached and name not in missing:
            findings.append(f"no wheel of {requirement} for any tag of raptor-hawk")
    for line in findings:
        print(line, file=sys.stderr)
    print(json.dumps({"required": sorted(pins), "extras": sorted(extra_pins - pins)}))
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
