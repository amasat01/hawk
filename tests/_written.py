# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Helpers of the derivative-writing tests: raise a written text again, and build and run it natively.

A written kernel is a function of one sample. :func:`run_samples` writes it to a header, generates a ``main`` that feeds it
fixed inputs sample by sample (a group kernel through ``aether::launchGroups``) and prints every output with 17 significant
digits, compiles it as a normal build of the library and returns what it printed.
"""

from __future__ import annotations

import os
import pathlib
import re
import shutil
import subprocess

import numpy as np
import pytest

import hawk

#: The folder holding the library's ``aether/`` headers, which the library is built from.
HEADERS = "AERIE_AETHER_SRC"
#: The IR repository, whose contract folder ``rs/core/include`` holds the integer header the library's headers include.
CONTRACT = "RAPTOR_IR"


def raised_from_text(text: str, name: str, folder: pathlib.Path) -> hawk.Kernel:
    """Raise the kernel ``name`` from a header holding ``text``, through an entry file that includes it."""
    (folder / "written.h").write_text(text)
    (folder / "entry.cpp").write_text('#include "written.h"\n')
    build = {
        "entry": str(folder / "entry.cpp"),
        "roots": [str(folder)],
        "include": [str(folder)],
    }
    return hawk.raise_kernel(build, name)


def toolchain() -> tuple[str, str]:
    """The compiler and the library's sources a native build takes, or skip the row with the reason."""
    compiler = os.environ.get("CXX") or shutil.which("c++")
    if compiler is None:
        pytest.skip("no C++ compiler: CXX is unset and c++ is not on PATH")
    headers = os.environ.get(HEADERS)
    if headers is None or not pathlib.Path(headers).is_dir():
        pytest.skip(f"{HEADERS} does not name the library's header folder")
    return compiler, headers


def contract_include() -> str:
    """The folder of the IR contract's integer header, or skip the row with the reason."""
    folder = pathlib.Path(os.environ.get(CONTRACT, "")) / "rs" / "core" / "include"
    if CONTRACT not in os.environ or not (folder / "raptor_integers.h").is_file():
        pytest.skip(
            f"{CONTRACT} does not name the IR repository holding rs/core/include/raptor_integers.h"
        )
    return str(folder)


def _split(parameters: str) -> list[str]:
    """``parameters`` cut at the commas that are not inside angle brackets."""
    pieces, depth, start = [], 0, 0
    for at, char in enumerate(parameters):
        depth += (char == "<") - (char == ">")
        if char == "," and depth == 0:
            pieces.append(parameters[start:at])
            start = at + 1
    return [*pieces, parameters[start:]]


def signature(text: str, name: str) -> list[tuple[str, str, str]]:
    """The parameters of the function ``name`` in ``text`` as ``(role, plane, type)``.

    The role is ``in``, ``uniform`` or ``out`` for a value of one sample, ``view`` for a view over a whole plane and
    ``sample`` for the index of the sample being run.
    """
    declared = re.search(rf"void {name}\((.*?)\)\s*\{{", text, re.S)
    assert declared, f"{name} is not declared in the text"
    roles = {"PerSample": "in", "Uniform": "uniform", "Mutable": "out"}
    parameters = []
    for parameter in _split(declared.group(1)):
        words = parameter.split()
        kind, plane = " ".join(words[:-1]).removeprefix("const "), words[-1]
        if kind.startswith("aether::View<"):
            parameters.append(("view", plane, kind))
        elif kind == "aether::SampleIndex":
            parameters.append(("sample", plane, kind))
        else:
            parameters.append(
                (roles[re.match(r"aether::(\w+)<", kind).group(1)], plane, kind)
            )
    return parameters


def _array(values: np.ndarray) -> str:
    """The C++ initializer of ``values`` with 17 significant digits."""
    return "{" + ", ".join(f"{v:.17g}" for v in np.ravel(values)) + "}"


def run_samples(
    text: str,
    name: str,
    inputs: dict,
    samples: int,
    folder: pathlib.Path,
    *,
    group_lanes: int | None = None,
) -> dict:
    """Build ``text`` natively and run kernel ``name`` on ``samples`` samples; the printed outputs by plane.

    ``inputs`` maps every ``in`` plane to an array of one value per sample, every ``uniform`` plane to a number and every
    ``view`` plane to an array of the plane (a vector plane has its components first); a view the kernel writes starts
    from the array given and is returned, flattened, with the outputs. With ``group_lanes`` the lanes
    are launched in groups of that many through ``aether::launchGroups``.
    """
    compiler, headers = toolchain()
    declarations, arguments, printing = [], [], []
    for role, plane, kind in signature(text, name):
        if role == "out":
            declarations.append(f"std::vector<double> {plane}({samples}, 0.0);")
            arguments.append(f"{plane}[lane]")
            printing.append(f'print("{plane}", {plane});')
        elif role == "in":
            assert len(inputs[plane]) == samples, f"{plane} has one value per lane"
            declarations.append(
                f"const std::vector<double> {plane} = {_array(inputs[plane])};"
            )
            arguments.append(f"{plane}[lane]")
        elif role == "uniform":
            arguments.append(f"{inputs[plane]:.17g}")
        elif role == "sample":
            arguments.append("aether::SampleIndex::make(lane)")
        else:
            values = np.asarray(inputs[plane])
            element = "std::int32_t" if values.dtype.kind == "i" else "double"
            declarations.append(
                f"std::vector<{element}> {plane}Data = {_array(values)};"
            )
            declarations.append(
                f"const {kind} {plane}(&{plane}Data[0], {kind}::mapping_type({kind}::extents_type({values.shape[-1]})), "
                "aether::Device{});"
            )
            arguments.append(plane)
            if "const" not in kind:
                printing.append(f'print("{plane}", {plane}Data);')
    call = f"{name}({', '.join(arguments)});"
    if group_lanes is None:
        launch = f"for (std::size_t lane = 0; lane < {samples}; ++lane) {{ {call} }}"
    else:
        launch = f"aether::launchGroups(aether::lanes({group_lanes}), {samples}, [&](std::size_t lane) {{ {call} }});"
    main = "\n".join(
        [
            "#include <cstdint>",
            "#include <cstdio>",
            "#include <vector>",
            *(['#include "aether/group/Launch.h"'] if group_lanes else []),
            '#include "written.h"',
            "static void print(const char* name, const std::vector<double>& values) {",
            '    std::printf("%s", name);',
            '    for (double v : values) std::printf(" %.17g", v);',
            '    std::printf("\\n");',
            "}",
            "int main() {",
            *declarations,
            launch,
            *printing,
            "}",
        ]
    )
    return _build_and_run(compiler, headers, text, main, folder)


def _build_and_run(
    compiler: str, headers: str, text: str, main: str, folder: pathlib.Path
) -> dict:
    """Compile ``main`` with the header ``text`` as a normal build of the library, run it, and read its lines."""
    (folder / "written.h").write_text(text)
    (folder / "main.cpp").write_text(main)
    program = folder / "native"
    built = subprocess.run(
        [
            compiler,
            "-std=c++23",
            "-O3",
            f"-I{headers}",
            f"-I{contract_include()}",
            f"-I{folder}",
            str(folder / "main.cpp"),
            "-o",
            str(program),
        ],
        capture_output=True,
        text=True,
    )
    assert built.returncode == 0, built.stderr.strip().splitlines()[:1]
    ran = subprocess.run([str(program)], capture_output=True, text=True, check=True)
    printed = {}
    for line in ran.stdout.splitlines():
        plane, *values = line.split()
        printed[plane] = np.array([float(v) for v in values])
    return printed


def rounding_bound(operations: int, magnitude: float) -> float:
    """The most two evaluations of one expression can differ: each of ``operations`` rounds by at most 2**-53 of a
    term of at most ``magnitude``, in each evaluation."""
    return 2 * operations * 2.0**-53 * magnitude
