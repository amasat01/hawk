# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
"""The bridge legs of the gate (``make gate-bridges``, ``make gate-bridges-gpu``).

The framework rows run under an interpreter of the caller's that holds the frameworks.
hawk and AERIE come from the gate's venv by path: nothing is installed into that
interpreter. Without ``--site`` only the interpreter is checked, before anything is
built. The last line printed says which bridges ran and which were not asked.
"""

from __future__ import annotations

import argparse
import importlib
import os
import subprocess
import sys
from pathlib import Path

BRIDGES = ("jax", "warp", "torch")
#: the rows of the bridges' shared modules, which import no framework
SHARED = ("tower", "planes", "layout")
ROOT = Path(__file__).resolve().parents[1]
#: run by the caller's interpreter: hawk is this tree's and AERIE is the gate venv's
PROBE = """
import importlib.metadata as md, sys
import hawk
if not hawk.__file__.startswith(sys.argv[1]):
    sys.exit("hawk is imported from " + hawk.__file__ + ", not from " + sys.argv[1])
for name in ("raptor-backend", "raptor-backend-cpu", "raptor-backend-cuda"):
    found = str(md.distribution(name).locate_file(""))
    if not found.startswith(sys.argv[2]):
        sys.exit(name + " is found in " + found + ", not in the gate venv " + sys.argv[2])
"""


def _sees_a_card(name) -> bool:
    module = importlib.import_module(name)
    if name == "torch":
        return module.cuda.is_available()
    if name == "warp":
        module.init()
        return module.is_cuda_available()
    return any(device.platform == "gpu" for device in module.devices())


def missing(asked, gpu) -> list:
    """What this interpreter lacks for the ``asked`` bridges, one line each."""
    if not asked:
        return ["BRIDGES names no bridge"]
    unknown = [n for n in asked if n not in BRIDGES]
    if unknown:
        return [f"BRIDGES names {unknown}; the bridges are {list(BRIDGES)}"]
    # the rows get BRIDGE_PATH by environment(); this process is asked what they will find
    sys.path[1:1] = [p for p in os.environ.get("BRIDGE_PATH", "").split(os.pathsep) if p]
    lacks = []
    for name in ("pytest", "numpy", *asked):
        try:
            importlib.import_module(name)
        except ImportError as error:
            lacks.append(f"{name} does not import in {sys.executable}: {error}")
            continue
        if gpu and name in asked and not _sees_a_card(name):
            lacks.append(f"{name} sees no CUDA device")
    return lacks


def environment(site) -> dict:
    """The environment of the rows: the gate venv's ``site`` added after the
    interpreter's own packages, in every process the rows start."""
    hook = Path(os.environ["TMPDIR"]) / "bridges"
    hook.mkdir(parents=True, exist_ok=True)
    (hook / "sitecustomize.py").write_text(f"import site\nsite.addsitedir({site!r})\n")
    paths = [str(hook), os.environ.get("BRIDGE_PATH", "")]
    return dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(p for p in paths if p),
        PYTHONNOUSERSITE="1",
    )


def last_line(ran, asked) -> str:
    """Which bridges ran, which were asked and did not, and which were not asked."""
    parts = [f"{' '.join(ran) or 'none'} RAN"]
    stopped = [n for n in asked if n not in ran]
    if stopped:
        parts.append(f"{' '.join(stopped)} NOT RUN")
    rest = [n for n in BRIDGES if n not in asked]
    if rest:
        parts.append(f"{' '.join(rest)} NOT ASKED")
    return "bridges: " + "; ".join(parts)


def main() -> int:
    """Check the interpreter and, with ``--site``, run the rows."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("leg", choices=("host", "gpu"))
    parser.add_argument("bridges", nargs="*")
    parser.add_argument("--site", help="the site-packages of the gate venv")
    args = parser.parse_args()
    lacks = missing(args.bridges, args.leg == "gpu")
    env = None
    if not lacks and args.site:
        env = environment(args.site)
        probe = subprocess.run(
            [sys.executable, "-c", PROBE, str(ROOT), args.site],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        if probe.returncode:
            lacks.append(probe.stderr.strip().splitlines()[-1])
    if lacks:
        for line in lacks:
            print(f"gate-bridges: refused: {line}")
        print(last_line((), args.bridges), flush=True)
        return 2
    if env is None:
        return 0
    marks = "gpu" if args.leg == "gpu" else "not gpu"
    files = [f"tests/test_frameworks_{n}.py" for n in (*args.bridges, *SHARED)]
    if args.leg == "host":
        env["CUDA_VISIBLE_DEVICES"] = ""
    code = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider"]
        + ["-m", marks, *files],
        cwd=ROOT,
        env=env,
    ).returncode
    # 0 and 1 are pytest's "the rows ran"; any other code stopped the session
    print(last_line(args.bridges if code in (0, 1) else (), args.bridges), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
