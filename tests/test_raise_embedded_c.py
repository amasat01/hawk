# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A kernel raised from C++ and its forward derivative are exported as plain C that builds strictly and runs as hawk does.

The kernels are the numerics library's pilot kernels (J2 gravity, spherical harmonics to degree four, and the harmonics
whose degree and order are read from a header and whose loops leave early), read from the numerics library's source
checkout (``HAWK_AETHER_INCLUDE``). Each row exports the kernel (or the derivative hawk makes of it) to the C target,
builds the text under ``-std=c11 -Wall -Wextra -Werror -pedantic`` and runs it lane by lane. The reference is hawk's own
run of the same kernel, which evaluates the same expression tree under its own build, so the two differ by the rounding
of the library math alone; the J2 primal also meets the closed form in NumPy.
"""

from __future__ import annotations

import os
import pathlib

import _embedded as E
import numpy as np
import pytest

import hawk
from hawk.diff import jvp
from hawk.embedded import export
from hawk.trace.kernel import Kernel

PILOT = (
    pathlib.Path(os.environ.get("HAWK_AETHER_INCLUDE", "/nonexistent"))
    / "tests"
    / "raise"
    / "pilot"
)
pytestmark = pytest.mark.skipif(
    not (PILOT / "reference.py").is_file(),
    reason="HAWK_AETHER_INCLUDE names no source checkout of the numerics library with its pilot kernels",
)

N = 16
RNG = np.random.default_rng(20261212)
MU, RADIUS, J2 = 3.986004418e14, 6378137.0, 1.08262668e-3
#: The nearest a sample lies to the centre, in metres; the farthest is three times this radius.
NEAREST = 1.1 * RADIUS
#: How far the plain-C text may sit from hawk's run, relative to the largest magnitude of that output. Both evaluate the same
#: expression tree of a few hundred operations, each rounding by at most 2**-53 of its result, in two evaluations: under
#: 5e-14 in all, so 1e-13 admits the rounding and no wrong term.
RELATIVE = 1e-13


def _reference():
    """The pilot's NumPy references, loaded from its folder."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "pilot_reference", PILOT / "reference.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _raised(name: str, define: list[str] | None = None) -> Kernel:
    build = {
        "entry": str(PILOT / "entry.cpp"),
        "roots": [str(PILOT)],
        "include": [str(PILOT)],
        "define": define or [],
    }
    return hawk.raise_kernel(build, f"pilot::{name}")


def _forward(kernel: Kernel) -> Kernel:
    """The forward derivative of ``kernel`` with respect to the position, as a kernel."""
    return Kernel("forward", jvp(kernel, wrt=("position",)))


def _planes(array: np.ndarray) -> np.ndarray:
    """``(N, k)`` as the ``(k, N)`` plane a kernel takes."""
    return np.ascontiguousarray(array.T)


def _inputs(header: tuple[int, int] | None = None) -> dict:
    """Inputs of the harmonic kernels: positions away from the poles, a unit attitude, a coefficient table, a tangent."""
    ref = _reference()
    direction = RNG.normal(size=(N, 3))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    direction[:, 2] *= 0.5
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    position = direction * RNG.uniform(NEAREST, 3 * RADIUS, N)[:, None]
    attitude = RNG.normal(size=(N, 4))
    attitude /= np.linalg.norm(attitude, axis=1)[:, None]
    degree = 8 if header else 4
    c, s = ref.coefficient_table(degree, RNG)
    inputs = {
        "position": _planes(position),
        "centre": np.zeros((3, N)),
        "attitude": _planes(attitude),
        "coefficients": ref.pack(c, s),
        "mu": MU,
        "radius": RADIUS,
        "dot_position": RNG.uniform(-1.0, 1.0, (3, N)),
    }
    if header:
        inputs["header"] = np.array(header, dtype=np.int32)
    return inputs


def _both(
    kernel: Kernel, inputs: dict, folder: pathlib.Path, cache_dir: str
) -> tuple[dict, dict]:
    """The outputs of ``kernel`` over ``inputs`` by the exported unit, built strictly, and by hawk's own run, by the kernel's names."""
    artifact = export(kernel, folder / "c", cache_dir=cache_dir)
    rows = artifact.report["interface"]
    named = {row["field"]: row["field"].split("_", 1)[1] for row in rows}
    given = {f: inputs[n] for f, n in named.items() if f.startswith(("vin_", "lut_"))}
    uniforms = {f: inputs[n] for f, n in named.items() if f.startswith("uni_")}
    status, held = E.run_c(artifact, folder, N, uniforms=uniforms, strict=True, **given)
    assert status == 0
    outputs = [n for f, n in named.items() if f.startswith("mut_")]
    ran = kernel(**{n: inputs[n] for f, n in named.items() if not f.startswith("mut_")})
    ran = ran if isinstance(ran, dict) else {outputs[0]: ran}
    return {
        n: held[f].reshape(-1, N) for f, n in named.items() if f.startswith("mut_")
    }, ran


def _agree(got: dict, want: dict, what: str) -> None:
    assert got.keys() == want.keys()
    for name, plane in want.items():
        plane = np.asarray(plane, dtype=np.float64).reshape(-1, N)
        worst = float(np.max(np.abs(got[name] - plane)))
        bound = RELATIVE * float(np.max(np.abs(plane)))
        assert worst <= bound, (
            f"{what}, {name}: worst difference {worst:.3g} over the bound {bound:.3g}"
        )


def test_the_j2_gravity_raised_from_cxx_builds_strictly_as_plain_c_and_meets_the_closed_form(
    tmp_path, cache_dir
):
    ref = _reference()
    kernel = _raised("j2Gravity")
    position = RNG.normal(size=(N, 3))
    position *= (
        RNG.uniform(NEAREST, 3 * RADIUS, N) / np.linalg.norm(position, axis=1)
    )[:, None]
    inputs = {
        "position": _planes(position),
        "centre": np.zeros((3, N)),
        "mu": MU,
        "radius": RADIUS,
        "j2": J2,
    }
    got, ran = _both(kernel, inputs, tmp_path, cache_dir)
    _agree(
        got,
        {"acceleration": _planes(ref.j2_acceleration(position, MU, RADIUS, J2))},
        "against the closed form",
    )
    _agree(got, ran, "against hawk")


def test_the_forward_derivative_of_the_j2_gravity_builds_strictly_as_plain_c_and_runs_as_hawk_does(
    tmp_path, cache_dir
):
    ref = _reference()
    kernel = _raised("j2Gravity")
    position = RNG.normal(size=(N, 3))
    position *= (
        RNG.uniform(NEAREST, 3 * RADIUS, N) / np.linalg.norm(position, axis=1)
    )[:, None]
    shift = RNG.uniform(-1.0, 1.0, (3, N))
    inputs = {
        "position": _planes(position),
        "centre": np.zeros((3, N)),
        "mu": MU,
        "radius": RADIUS,
        "j2": J2,
        "dot_position": shift,
    }
    got, ran = _both(_forward(kernel), inputs, tmp_path, cache_dir)
    # the closed-form gravity gradient of J2, applied to the shift
    closed = np.einsum("nij,jn->in", ref.j2_gradient(position, MU, RADIUS, J2), shift)
    _agree(got, {"dot_acceleration": closed}, "against the closed form")
    _agree(got, ran, "against hawk")


@pytest.mark.parametrize("derivative", [False, True], ids=["primal", "forward"])
def test_the_harmonic_gravity_raised_from_cxx_builds_strictly_as_plain_c_and_runs_as_hawk_does(
    tmp_path, cache_dir, derivative
):
    kernel = _raised("harmonicGravity")
    kernel = _forward(kernel) if derivative else kernel
    got, ran = _both(kernel, _inputs(), tmp_path, cache_dir)
    _agree(got, ran, "against hawk")


@pytest.mark.parametrize("derivative", [False, True], ids=["primal", "forward"])
@pytest.mark.parametrize(
    "header", [(8, 8), (5, 3), (0, 0)], ids=["full", "partial", "none"]
)
def test_the_harmonics_whose_loops_leave_early_build_strictly_as_plain_c_and_run_as_hawk_does(
    tmp_path, cache_dir, derivative, header
):
    """The degree and order are read from an integer header, so the loops carry integers and leave on the loaded values."""
    kernel = _raised("harmonicGravityBounded", ["PILOT_MAX_DEGREE=8"])
    kernel = _forward(kernel) if derivative else kernel
    got, ran = _both(kernel, _inputs(header), tmp_path, cache_dir)
    _agree(got, ran, "against hawk")
