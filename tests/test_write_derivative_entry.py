# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The entry points that write a kernel's derivative from source: ``hawk.write_derivative``, its record, the staleness
check, the command line and the CMake function.

A row for each way of giving the source (text, file, list of both), each direction, the record and its staleness, the
refusal of the library, the command line and a CMake project built, edited and rebuilt. The pilot's J2 gravity kernel
(``HAWK_AETHER_INCLUDE``) is written, compiled and run against the closed-form gravity gradient; without that checkout
those rows are skipped.
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import pytest
from _written import (
    contract_include,
    raised_from_text,
    rounding_bound,
    run_lanes,
    toolchain,
)

import hawk
from hawk import _ir
from hawk.diff import jvp, vjp
from hawk.errors import HawkError
from hawk.trace.kernel import Kernel

DATA = pathlib.Path(__file__).parent / "data"
KERNELS = DATA / "raised" / "write_entry_kernels.h"
KERNEL = "tests::gainedLength"
#: The same kernel as a header of declarations and a text of the kernel, two parts of one translation unit.
HEADER_PART = (
    "#pragma once\n"
    '#include "aether/raise/real.h"\n'
    "namespace tests {\n"
    "using aether::Mutable;\nusing aether::PerSample;\nusing aether::Real;\nusing aether::Uniform;\n"
    "}\n"
)
KERNEL_PART = (
    "namespace tests {\n"
    "inline void gainedLength(PerSample<Real> x, PerSample<Real> y, Uniform<Real> gain, Mutable<Real> out) {\n"
    "    out = gain * aether::math::sqrt(x * x + y * y) + aether::math::abs(x - y);\n"
    "}\n"
    "}\n"
)
FORWARD = {"forward": jvp, "reverse": vjp}
PILOT = (
    pathlib.Path(os.environ.get("HAWK_AETHER_INCLUDE", "/nonexistent"))
    / "tests"
    / "raise"
    / "pilot"
)
needs_pilot = pytest.mark.skipif(
    not (PILOT / "reference.py").is_file(),
    reason="HAWK_AETHER_INCLUDE names no source checkout of the numerics library with its pilot kernels",
)


def _sources(how: str, tmp_path: pathlib.Path):
    """The small kernel's source given as ``how``: its text, its file, or a list of a text and a file."""
    if how == "text":
        return KERNELS.read_text()
    if how == "path":
        return KERNELS
    (tmp_path / "part.h").write_text(KERNEL_PART)
    return [HEADER_PART, tmp_path / "part.h"]


def _digest_of_text(text: str, name: str, folder: pathlib.Path) -> str:
    return _ir.digest(raised_from_text(text, name, folder).walk)


@pytest.mark.parametrize("how", ["text", "path", "list"])
@pytest.mark.parametrize("direction", ["forward", "reverse"])
def test_the_text_written_from_source_is_the_derivative_of_the_raised_kernel(
    how, direction, tmp_path
):
    source = _sources(how, tmp_path)
    text = hawk.write_derivative(
        source, KERNEL, wrt=("x", "y"), direction=direction, name="written"
    )
    primal = hawk.raise_kernel(
        {
            "entry": str(_entry(tmp_path)),
            "roots": [str(KERNELS.parent)],
            "include": [str(KERNELS.parent)],
        },
        KERNEL,
    )
    derived = FORWARD[direction](primal, wrt=("x", "y"))
    record, body = text.split("\n", 1)
    assert body == hawk.write_kernel(derived, name="written")
    assert _digest_of_text(body, "written", tmp_path) == _ir.digest(
        Kernel("written", derived).walk
    )
    assert hawk.derivative_record(text) == hawk.DerivativeRecord(
        kernel=KERNEL,
        direction=direction,
        wrt=("x", "y"),
        primal=_ir.digest(primal.walk),
        name="written",
    )
    assert record.startswith("// derived by hawk: kernel=tests::gainedLength ")


def _entry(folder: pathlib.Path) -> pathlib.Path:
    """An entry file that includes the small kernel's header, the independent way to raise it."""
    entry = folder / "reference_entry.cpp"
    entry.write_text(f'#include "{KERNELS}"\n')
    return entry


def test_the_default_name_is_the_one_write_kernel_gives_and_the_text_is_byte_stable():
    first = hawk.write_derivative(KERNELS, KERNEL, wrt=("x",), direction="reverse")
    assert hawk.derivative_record(first).name == "tests_gainedLength_vjp"
    assert first == hawk.write_derivative(
        KERNELS, KERNEL, wrt=("x",), direction="reverse"
    )


def test_a_text_without_a_record_has_none_and_cannot_be_checked():
    assert hawk.derivative_record("inline void f() {}\n") is None
    with pytest.raises(HawkError, match="no record line"):
        hawk.derivative_is_current("inline void f() {}\n", KERNELS)


def test_a_derivative_is_stale_after_a_functional_edit_and_current_after_a_comment_or_layout_edit(
    tmp_path,
):
    source = tmp_path / "kernel.h"
    original = KERNELS.read_text()
    source.write_text(original)
    text = hawk.write_derivative(source, KERNEL, wrt=("x", "y"))
    assert hawk.derivative_is_current(text, source)
    source.write_text(
        "// a new comment\n\n"
        + original.replace(" * aether::math::sqrt", "  *   aether::math::sqrt")
    )
    assert hawk.derivative_is_current(text, source)
    source.write_text(
        original.replace("gain * aether::math::sqrt", "2.0 * gain * aether::math::sqrt")
    )
    assert not hawk.derivative_is_current(text, source)


def test_a_refusal_of_the_library_passes_through_with_its_sentence(tmp_path):
    outside = KERNELS.read_text().replace(
        "aether::math::sqrt(x * x + y * y)", "std::lgamma(x * y)"
    )
    with pytest.raises(HawkError) as refused:
        hawk.write_derivative(outside, KERNEL, wrt=("x",))
    (tmp_path / "outside.h").write_text(outside)
    entry = tmp_path / "entry.cpp"
    entry.write_text('#include "outside.h"\n')
    with pytest.raises(HawkError) as direct:
        hawk.raise_kernel(
            {"entry": str(entry), "roots": [str(tmp_path)], "include": [str(tmp_path)]},
            KERNEL,
        )
    # the sentence names the folder it read the file in, which differs; the rest is the library's
    sentence = lambda error: str(error.value).split("`out =", 1)[1]  # noqa: E731
    assert sentence(refused) == sentence(direct)


def _derive(*args, **kwargs) -> subprocess.CompletedProcess:
    """Run ``python -m hawk`` with this checkout importable."""
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            [str(pathlib.Path(hawk.__file__).parents[1]), *sys.path]
        ),
    }
    return subprocess.run(
        [sys.executable, "-m", "hawk", *args],
        capture_output=True,
        text=True,
        env=env,
        **kwargs,
    )


def test_the_command_line_writes_checks_and_reports_what_is_stale(tmp_path):
    written = _derive(
        "derive",
        str(KERNELS),
        KERNEL,
        "--wrt",
        "x,y",
        "--direction",
        "reverse",
        "--name",
        "w",
    )
    assert written.returncode == 0, written.stderr
    assert written.stdout == hawk.write_derivative(
        KERNELS, KERNEL, wrt=("x", "y"), direction="reverse", name="w"
    )

    out = tmp_path / "w.h"
    args = [
        "derive",
        str(KERNELS),
        KERNEL,
        "--wrt",
        "x,y",
        "--direction",
        "reverse",
        "--name",
        "w",
        "-o",
        str(out),
    ]
    assert _derive(*args).returncode == 0
    assert out.read_text() == written.stdout
    stamp = out.stat().st_mtime_ns
    assert _derive(*args).returncode == 0
    assert out.stat().st_mtime_ns == stamp, "an unchanged derivative is not rewritten"

    assert _derive("derive", "--check", str(out), str(KERNELS)).returncode == 0
    edited = tmp_path / "kernel.h"
    edited.write_text(KERNELS.read_text().replace("gain *", "2.0 * gain *"))
    stale = _derive("derive", "--check", str(out), str(edited))
    assert stale.returncode == 1
    assert (
        KERNEL in stale.stderr
        and "regenerate it with: python -m hawk derive" in stale.stderr
    )
    assert (
        "--wrt x,y --direction reverse --name w" in stale.stderr
        and f"-o {out}" in stale.stderr
    )
    assert "Traceback" not in stale.stderr


def test_the_command_line_prints_a_refusal_as_a_sentence_and_a_usage_error_as_usage(
    tmp_path,
):
    outside = tmp_path / "outside.h"
    outside.write_text(
        KERNELS.read_text().replace(
            "aether::math::sqrt(x * x + y * y)", "std::lgamma(x * y)"
        )
    )
    refused = _derive("derive", str(outside), KERNEL, "--wrt", "x")
    assert (
        refused.returncode == 1
        and "Traceback" not in refused.stderr
        and refused.stderr.strip()
    )
    assert _derive("derive", str(KERNELS), KERNEL).returncode == 2
    assert _derive("derive", "--check", str(KERNELS)).returncode == 2
    assert (
        _derive(
            "derive", "--check", str(tmp_path / "absent.h"), str(KERNELS)
        ).returncode
        == 2
    )


# --- the pilot's J2 kernel, written, compiled and run against the closed-form gravity gradient ---------------------------

N = 16
RNG = np.random.default_rng(20261209)
MU, RADIUS, J2 = 3.986004418e14, 6378137.0, 1.08262668e-3
GRADIENT = MU / (1.1 * RADIUS) ** 3


def _pilot_reference():
    spec = importlib.util.spec_from_file_location(
        "pilot_reference", PILOT / "reference.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _pilot_source(how: str, tmp_path: pathlib.Path):
    """The pilot's gravity header given as ``how``; the list form splits it in a text and the file itself."""
    header = PILOT / "gravity.h"
    if how == "path":
        return header
    if how == "text":
        return header.read_text()
    return ['#include "aether/raise/real.h"\n', header]


@needs_pilot
@pytest.mark.parametrize("how", ["text", "path", "list"])
@pytest.mark.parametrize("direction", ["forward", "reverse"])
def test_the_derivative_of_j2_gravity_written_from_source_compiles_and_runs_to_the_closed_form(
    how, direction, tmp_path
):
    ref = _pilot_reference()
    source = _pilot_source(how, tmp_path)
    text = hawk.write_derivative(
        source,
        "pilot::j2Gravity",
        wrt=("position",),
        direction=direction,
        name="written",
    )
    assert hawk.derivative_is_current(text, source)
    direction_name = "dot_acceleration" if direction == "forward" else "bar_position"
    positions = RNG.normal(size=(N, 3))
    positions = (
        positions
        / np.linalg.norm(positions, axis=1)[:, None]
        * RNG.uniform(1.1, 3, N)[:, None]
        * RADIUS
    )
    # a gravity gradient is symmetric, so the reverse sweep of a cotangent is the same product as the forward one
    gradient = ref.j2_gradient(positions, MU, RADIUS, J2)
    seed = RNG.uniform(-1.0, 1.0, (3, N))
    inputs = {
        "position": np.ascontiguousarray(positions.T),
        "centre": np.zeros((3, N)),
        "mu": MU,
        "radius": RADIUS,
        "j2": J2,
        "dot_position": seed,
        "bar_acceleration": seed,
        "bar_position": np.zeros((3, N)),
        "dot_acceleration": np.zeros((3, N)),
    }
    ran = run_lanes(text, "written", inputs, N, tmp_path)
    wanted = np.einsum("nij,jn->in", gradient, seed)
    # every term of the text is at most 100 gradient scales and the text has under 200 operations
    bound = rounding_bound(200, 100 * GRADIENT)
    worst = float(np.max(np.abs(ran[direction_name].reshape(3, N) - wanted)))
    assert worst <= bound, (
        f"{direction_name}: worst difference {worst:.3g} over the bound {bound:.3g}"
    )


# --- the CMake function -----------------------------------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("cmake") is None, reason="cmake is not on PATH")
def test_a_cmake_project_regenerates_its_derivative_on_an_edit_and_leaves_it_alone_on_a_comment(
    tmp_path,
):
    compiler, headers = toolchain()
    project = tmp_path / "project"
    shutil.copytree(DATA / "derive_project", project)
    build = tmp_path / "build"
    cmake_dir = _derive("cmake-dir").stdout.strip()
    configured = subprocess.run(
        ["cmake", "-S", str(project), "-B", str(build), f"-DHAWK_CMAKE_DIR={cmake_dir}",
         f"-DHAWK_PYTHON={sys.executable}", f"-DLIBRARY_HEADERS={headers}", f"-DCONTRACT_HEADERS={contract_include()}",
         f"-DCMAKE_CXX_COMPILER={compiler}"],
        capture_output=True, text=True,
    )  # fmt: skip
    assert configured.returncode == 0, configured.stderr

    def rebuild_and_run() -> float:
        done = subprocess.run(["cmake", "--build", str(build)], capture_output=True, text=True,
                              env={**os.environ, "PYTHONPATH": os.pathsep.join([str(pathlib.Path(hawk.__file__).parents[1]), *sys.path])})  # fmt: skip
        assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
        return float(
            subprocess.run(
                [str(build / "program")], capture_output=True, text=True, check=True
            ).stdout
        )

    def edit(file: pathlib.Path, text: str) -> None:
        """Rewrite ``file`` with a modification time clearly after the last build, whatever the clock granularity."""
        file.write_text(text)
        later = file.stat().st_mtime + 5
        os.utime(file, (later, later))

    kernel, gain = project / "kernel.h", project / "include" / "gain.h"
    derivative = build / "scaling_cubic_jvp.h"
    # d/dx of 3 x^3 is 9 x^2: 36 at x = 2 along the tangent 1
    assert rebuild_and_run() == 9.0 * 4.0
    first = derivative.read_text()

    # a functional edit of the header the kernel includes regenerates the derivative
    edit(gain, gain.read_text().replace("3.0", "5.0"))
    assert rebuild_and_run() == 15.0 * 4.0
    assert derivative.read_text() != first

    # an edit that changes no computation, in the header or in the kernel's file, leaves the derivative untouched
    settled, stamp = derivative.read_bytes(), derivative.stat().st_mtime_ns
    edit(gain, "// only a comment changes\n" + gain.read_text())
    edit(kernel, "// only a comment changes\n" + kernel.read_text())
    assert rebuild_and_run() == 15.0 * 4.0
    assert derivative.read_bytes() == settled and derivative.stat().st_mtime_ns == stamp


def test_the_dependency_file_names_the_source_and_its_headers_and_not_the_library(
    tmp_path,
):
    _, headers = toolchain()
    project = tmp_path / "project"
    shutil.copytree(DATA / "derive_project", project)
    out = tmp_path / "out.h"
    written = _derive(
        "derive", str(project / "kernel.h"), "scaling::cubic", "--wrt", "x", f"-I{headers}", f"-I{project / 'include'}",
        "-o", str(out), "--depfile", str(tmp_path / "out.d"),
    )  # fmt: skip
    assert written.returncode == 0, written.stderr
    resolved = project.resolve()
    assert (
        tmp_path / "out.d"
    ).read_text() == f"{out}: {resolved}/include/gain.h {resolved}/kernel.h\n"
    assert (
        _derive(
            "derive",
            str(project / "kernel.h"),
            "scaling::cubic",
            "--wrt",
            "x",
            "--depfile",
            "d",
        ).returncode
        == 2
    )


def test_two_source_files_of_one_name_are_refused_by_name(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    for folder in ("a", "b"):
        (tmp_path / folder / "same.h").write_text("#pragma once\n")
    with pytest.raises(HawkError, match=r"same\.h.*same\.h|both named same\.h"):
        hawk.write_derivative(
            [tmp_path / "a" / "same.h", tmp_path / "b" / "same.h"], KERNEL, wrt=("x",)
        )


def _surrounded(tmp_path: pathlib.Path) -> tuple[pathlib.Path, int, int]:
    """A file that is not C++ as a whole: the small kernel's lines (3-15 of its file) between two lines of prose."""
    lines = KERNELS.read_text().splitlines(keepends=True)[2:17]
    path = tmp_path / "notes.txt"
    path.write_text(
        "Notes before the kernel, which no compiler reads.\n"
        + "".join(lines)
        + "Notes after it.\n"
    )
    return path, 2, 1 + len(lines)


def test_a_portion_of_a_file_gives_the_derivative_the_whole_text_gives(tmp_path):
    path, first, last = _surrounded(tmp_path)
    whole = hawk.write_derivative(KERNELS, KERNEL, wrt=("x", "y"), name="w")
    portion = hawk.Portion(path, first, last)
    assert hawk.write_derivative(portion, KERNEL, wrt=("x", "y"), name="w") == whole
    assert hawk.write_derivative([portion], KERNEL, wrt=("x", "y"), name="w") == whole
    with pytest.raises(HawkError):
        hawk.write_derivative(path, KERNEL, wrt=("x", "y"))


def test_a_derivative_of_a_portion_is_stale_when_its_lines_change_and_current_when_the_rest_does(
    tmp_path,
):
    path, first, last = _surrounded(tmp_path)
    portion = hawk.Portion(path, first, last)
    text = hawk.write_derivative(portion, KERNEL, wrt=("x",))
    path.write_text(
        path.read_text().replace("Notes after it.", "Other notes after it.")
    )
    assert hawk.derivative_is_current(text, portion)
    path.write_text(path.read_text().replace("gain *", "2.0 * gain *"))
    assert not hawk.derivative_is_current(text, portion)


@pytest.mark.parametrize("first, last", [(0, 3), (5, 3), (2, 99)])
def test_a_portion_outside_its_file_or_backwards_is_refused_by_its_lines(
    tmp_path, first, last
):
    path, _, _ = _surrounded(tmp_path)
    with pytest.raises(
        HawkError,
        match=rf"the portion {first}-{last} of .*notes\.txt is not within its \d+ lines",
    ):
        hawk.write_derivative(hawk.Portion(path, first, last), KERNEL, wrt=("x",))


def test_the_command_line_takes_a_portion_as_file_first_last_and_checks_against_it(
    tmp_path,
):
    path, first, last = _surrounded(tmp_path)
    source = f"{path}:{first}-{last}"
    out = tmp_path / "w.h"
    assert (
        _derive("derive", source, KERNEL, "--wrt", "x", "-o", str(out)).returncode == 0
    )
    assert out.read_text() == hawk.write_derivative(
        hawk.Portion(path, first, last), KERNEL, wrt=("x",)
    )
    assert _derive("derive", "--check", str(out), source).returncode == 0
    path.write_text(path.read_text().replace("gain *", "2.0 * gain *"))
    assert _derive("derive", "--check", str(out), source).returncode == 1
    depfile = tmp_path / "w.d"
    assert (
        _derive(
            "derive",
            source,
            KERNEL,
            "--wrt",
            "x",
            "-o",
            str(out),
            "--depfile",
            str(depfile),
        ).returncode
        == 0
    )
    assert str(path.resolve()) in depfile.read_text()
