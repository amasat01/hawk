# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The derivative of a gravity model raised from C++ is written back as C++ that raises again and runs.

The kernels are the numerics library's pilot kernels (J2 with the axis along z, J2 in body axes, spherical harmonics to
degree and order 4, and the same with the degree read from a table header), read from the numerics library's source checkout
(``HAWK_AETHER_INCLUDE``, the root hawk builds against).
Per kernel a row checks the forward derivative with respect to the position: its written text raises again to the
digest of the derivative it was written from; built natively it gives hawk's own run of that derivative within a
rounding bound; and it agrees within a truncation bound with an independent derivative, central differences of NumPy
references written from the mathematics (``reference.py`` of the pilot folder) or, where one exists, the closed-form
gravity gradient.
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import re

import numpy as np
import pytest
from _written import raised_from_text, rounding_bound, run_lanes

import hawk
from hawk import _ir
from hawk.diff import jvp, step_jvp, vjp
from hawk.trace.kernel import Kernel

PILOT = pathlib.Path(os.environ.get("HAWK_AETHER_INCLUDE", "/nonexistent")) / "tests" / "raise" / "pilot"
pytestmark = pytest.mark.skipif(
    not (PILOT / "reference.py").is_file(),
    reason="HAWK_AETHER_INCLUDE names no source checkout of the numerics library with its pilot kernels",
)

N = 16
RNG = np.random.default_rng(20261208)
MU, RADIUS, J2 = 3.986004418e14, 6378137.0, 1.08262668e-3
#: The nearest a sample lies to the centre, in metres; the farthest is three times this radius.
NEAREST = 1.1 * RADIUS
#: Step of the central differences, in metres.
H = 100.0
#: The scale of the gravity gradient, 1/s^2: every term of a derivative below is this times a number under 100.
GRADIENT = MU / NEAREST**3


def _reference():
    """The pilot's NumPy references, loaded from its folder."""
    spec = importlib.util.spec_from_file_location(
        "pilot_reference", PILOT / "reference.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _raised(
    name: str, define: list[str] | None = None, entry: str = "entry.cpp"
) -> Kernel:
    build = {
        "entry": str(PILOT / entry),
        "roots": [str(PILOT)],
        "include": [str(PILOT)],
        "define": define or [],
    }
    return hawk.raise_kernel(build, f"pilot::{name}")


def _positions(low: float = NEAREST, mid_latitudes: bool = False) -> np.ndarray:
    """``N`` positions ``(N, 3)`` between ``low`` and three radii of the centre; optionally away from the poles."""
    direction = RNG.normal(size=(N, 3))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    if mid_latitudes:
        direction[:, 2] *= 0.5
        direction /= np.linalg.norm(direction, axis=1)[:, None]
    return direction * RNG.uniform(low, 3 * RADIUS, N)[:, None]


def _planes(array: np.ndarray) -> np.ndarray:
    """``(N, k)`` as the ``(k, N)`` plane a kernel takes."""
    return np.ascontiguousarray(array.T)


def _operations(text: str) -> int:
    """The binary operators and calls in the body of the written function: each rounds once."""
    body = text[text.index("{") :]
    return len(re.findall(r" [-+*/] ", body)) + len(re.findall(r"math::\w+\(", body))


def _written(kernel: Kernel, folder: pathlib.Path, derive=jvp):
    """The forward derivative with respect to the position (made by ``derive``), its written text, and the check of the text raised again.

    The text raises to the digest of the derivative.
    """
    derived = derive(kernel, wrt=("position",))
    text = hawk.write_kernel(derived, name="forward")
    again = raised_from_text(text, "forward", folder)
    # a step derivative is a kernel already; the derivative of one launch is a set of sinks
    twin = derived if isinstance(derived, Kernel) else Kernel("forward", derived)
    assert _ir.digest(again.walk) == _ir.digest(twin.walk)
    return twin, text


def _agree(got, want, bound, what):
    worst = float(np.max(np.abs(np.asarray(got) - np.asarray(want))))
    assert worst <= bound, (
        f"{what}: worst difference {worst:.3g} over the bound {bound:.3g}"
    )


def _truncation(factor: float) -> float:
    """What a central difference of step ``H`` of the acceleration may differ from the derivative by.

    The acceleration along a line is mu / R^2 times a factor ``factor`` that covers the zonal and harmonic terms (1.01
    for J2; 2 for the harmonics to degree 4, whose terms are under 1e-3 of the point mass times (n + 1)(n + 2)(n + 3) =
    210). Its third derivative is at most 24 mu / R^5 per unit shift, a shift being under sqrt(3) per component, so the
    central difference errs by ``H^2 / 6`` times that, plus two roundings of the acceleration (under mu / R^2) over ``H``.
    """
    third = factor * 24 * MU / NEAREST**5 * 3 ** (1.5)
    return H**2 / 6 * third + 2 * 2.0**-53 * factor * MU / NEAREST**2 / H


def _check_row(
    kernel, inputs, shift, folder, truncation, central, closed=None, derive=jvp
):
    """The three checks of one row; ``central(shifted)`` is the independent primal, ``closed`` an independent derivative."""
    derived, text = _written(kernel, folder, derive)
    native = run_lanes(
        text, "forward", {**inputs, "dot_acceleration": np.zeros((3, N))}, N, folder
    )
    # a step derivative reads its tangent plane at the launch start: it starts at zero and is updated in place
    carried = {"dot_acceleration": np.zeros((3, N))} if derive is step_jvp else {}
    ran = derived(**inputs, **carried)
    ran = (
        ran["dot_acceleration"]
        if isinstance(ran, dict)
        else carried["dot_acceleration"]
        if carried
        else ran
    )
    # Every binary operator of the text rounds by at most 2**-53 of a term of at most 100 gradient scales.
    bound = rounding_bound(_operations(text), 100 * GRADIENT)
    _agree(native["dot_acceleration"].reshape(3, N), ran, bound, "native against hawk")
    plus = central({**inputs, "position": inputs["position"] + H * shift})
    minus = central({**inputs, "position": inputs["position"] - H * shift})
    _agree(
        ran, (plus - minus) / (2 * H), truncation, "hawk against central differences"
    )
    if closed is not None:
        _agree(
            ran,
            closed,
            rounding_bound(80, 100 * GRADIENT),
            "hawk against the closed-form gradient",
        )


def _j2_inputs():
    p = _positions()
    shift = RNG.uniform(-1.0, 1.0, (3, N))
    return (
        p,
        shift,
        {
            "position": _planes(p),
            "centre": np.zeros((3, N)),
            "mu": MU,
            "radius": RADIUS,
            "j2": J2,
            "dot_position": shift,
        },
    )


def test_the_forward_derivative_of_j2_gravity_is_written_and_runs(tmp_path):
    ref = _reference()
    kernel = _raised("j2Gravity")
    p, shift, inputs = _j2_inputs()

    def primal(given):
        return _planes(ref.j2_acceleration(given["position"].T, MU, RADIUS, J2))

    # Reference of the derivative: the closed-form gravity gradient of J2 times the shift, in NumPy.
    closed = np.einsum("nij,jn->in", ref.j2_gradient(p, MU, RADIUS, J2), shift)
    _check_row(kernel, inputs, shift, tmp_path, _truncation(1.01), primal, closed)


def test_the_forward_derivative_of_j2_gravity_added_to_a_plane_is_written_and_runs(
    tmp_path,
):
    ref = _reference()
    kernel = _raised("j2GravityAdded", entry="probes/j2GravityAdded.cpp")
    p, shift, inputs = _j2_inputs()
    # The plane other models wrote is carried state: it holds values before the kernel adds the J2 term.
    inputs["acceleration"] = RNG.normal(size=(3, N))

    def primal(given):
        return given["acceleration"] + _planes(
            ref.j2_acceleration(given["position"].T, MU, RADIUS, J2)
        )

    # Reference of the derivative: the closed-form gravity gradient of J2 times the shift; the plane's own
    # contents do not depend on the position. The kernel reads the plane before it writes it, so hawk
    # differentiates it as a step: the tangent plane is carried beside the plane and starts at zero.
    closed = np.einsum("nij,jn->in", ref.j2_gradient(p, MU, RADIUS, J2), shift)
    _check_row(
        kernel,
        inputs,
        shift,
        tmp_path,
        _truncation(1.01),
        primal,
        closed,
        derive=step_jvp,
    )


def test_the_forward_derivative_of_j2_gravity_in_body_axes_is_written_and_runs(
    tmp_path,
):
    ref = _reference()
    kernel = _raised("j2GravityRotated")
    p, shift, inputs = _j2_inputs()
    q = RNG.normal(size=(N, 4))
    q /= np.linalg.norm(q, axis=1)[:, None]
    inputs["attitude"] = _planes(q)

    def primal(given):
        return _planes(
            ref.j2_acceleration_rotated(given["position"].T, q, MU, RADIUS, J2)
        )

    # The gradient in the inertial frame is T G T^T, with G the body-frame gradient at the rotated position.
    turn = ref.rotation_matrices(q)
    body = np.einsum("nji,nj->ni", turn, p)
    gradient = np.einsum(
        "nia,nab,njb->nij", turn, ref.j2_gradient(body, MU, RADIUS, J2), turn
    )
    _check_row(
        kernel,
        inputs,
        shift,
        tmp_path,
        _truncation(1.01),
        primal,
        np.einsum("nij,jn->in", gradient, shift),
    )


def _harmonic_inputs(ref, degree: int, extra: dict):
    c, s = ref.coefficient_table(degree, RNG)
    p = _positions(mid_latitudes=True)
    q = RNG.normal(size=(N, 4))
    q /= np.linalg.norm(q, axis=1)[:, None]
    shift = RNG.uniform(-1.0, 1.0, (3, N))
    inputs = {
        "position": _planes(p),
        "centre": np.zeros((3, N)),
        "attitude": _planes(q),
        "coefficients": ref.pack(c, s),
        "mu": MU,
        "radius": RADIUS,
        "dot_position": shift,
        **extra,
    }
    return c, s, q, shift, inputs


def test_the_forward_derivative_of_harmonic_gravity_to_degree_four_is_written_and_runs(
    tmp_path,
):
    ref = _reference()
    kernel = _raised("harmonicGravity")
    c, s, q, shift, inputs = _harmonic_inputs(ref, 4, {})
    turn = ref.rotation_matrices(q)

    def primal(given):
        body = np.einsum("nji,nj->ni", turn, given["position"].T)
        return _planes(
            np.einsum(
                "nij,nj->ni", turn, ref.harmonic_acceleration(body, c, s, MU, RADIUS)
            )
        )

    # The spherical sum is a different formulation of the kernel, so its central differences are an independent oracle.
    _check_row(kernel, inputs, shift, tmp_path, _truncation(2.0), primal)


def test_the_degree_two_zonal_table_gives_the_gradient_of_j2(tmp_path):
    ref = _reference()
    kernel = _raised("harmonicGravity")
    c, s, q, shift, inputs = _harmonic_inputs(ref, 4, {})
    c, s = np.zeros((5, 5)), np.zeros((5, 5))
    c[0, 0], c[2, 0] = 1.0, -J2 / np.sqrt(5.0)
    inputs["coefficients"] = ref.pack(c, s)
    inputs["attitude"] = _planes(np.tile([1.0, 0.0, 0.0, 0.0], (N, 1)))
    ran = Kernel("forward", jvp(kernel, wrt=("position",)))(**inputs)
    ran = ran["dot_acceleration"] if isinstance(ran, dict) else ran
    gradient = ref.j2_gradient(inputs["position"].T, MU, RADIUS, J2)
    # Reference: the closed-form gradient of the J2 acceleration. The recursion sums a few more terms than the closed
    # form, 150 operations in all, each of at most 100 gradient scales.
    _agree(
        ran,
        np.einsum("nij,jn->in", gradient, inputs["dot_position"]),
        rounding_bound(150, 100 * GRADIENT),
        "zonal table",
    )


def test_the_forward_derivative_of_a_kernel_with_a_table_header_is_written_and_runs(
    tmp_path,
):
    """The header of integers is read by the derivative, so its text declares the integer table."""
    ref = _reference()
    kernel = _raised("harmonicGravityLoaded", ["PILOT_MAX_DEGREE=8"])
    c, s, q, shift, inputs = _harmonic_inputs(
        ref, 8, {"header": np.array([5, 3], dtype=np.int32)}
    )
    turn = ref.rotation_matrices(q)

    def primal(given):
        body = np.einsum("nji,nj->ni", turn, given["position"].T)
        return _planes(
            np.einsum(
                "nij,nj->ni",
                turn,
                ref.harmonic_acceleration(body, c, s, MU, RADIUS, 5, 3),
            )
        )

    # Reference: central differences of the spherical sum truncated to degree 5 and order 3, as the header asks.
    _check_row(kernel, inputs, shift, tmp_path, _truncation(2.0), primal)


@pytest.mark.parametrize("degree, order", [(8, 8), (5, 3), (0, 0)])
def test_the_forward_derivative_of_harmonic_gravity_with_both_loops_leaving_early_is_written_and_runs(
    tmp_path, degree, order
):
    """The order outside and the degree inside, both leaving on the loaded values, under a declared maximum of 8."""
    ref = _reference()
    kernel = _raised("harmonicGravityBounded", ["PILOT_MAX_DEGREE=8"])
    c, s, q, shift, inputs = _harmonic_inputs(
        ref, 8, {"header": np.array([degree, order], dtype=np.int32)}
    )
    turn = ref.rotation_matrices(q)

    def primal(given):
        body = np.einsum("nji,nj->ni", turn, given["position"].T)
        return _planes(
            np.einsum(
                "nij,nj->ni",
                turn,
                ref.harmonic_acceleration(body, c, s, MU, RADIUS, degree, order),
            )
        )

    # Reference: central differences of the spherical sum truncated to the loaded degree and order. The terms of
    # degree n are 1e-3 / n^2 of the point mass at most per standard deviation, so the sum over n = 2..8 of
    # (n + 1)(n + 2)(n + 3) / n^2 = 99 keeps the factor of the truncation bound under the 2 of the degree-4 row.
    _check_row(kernel, inputs, shift, tmp_path, _truncation(2.0), primal)


@pytest.mark.parametrize("degree, order", [(8, 8), (5, 3), (0, 0)])
def test_the_reverse_derivative_with_both_loops_leaving_early_is_the_transpose_of_the_forward_one(
    degree, order
):
    """``<bar, J t>`` of the forward derivative against ``<J^T bar, t>`` of the reverse one, both built natively.

    Each side sums the same ``3 N`` products; a derivative element carries under 2000 roundings of the largest term of its
    sum (the derivative is under 450 lines), so the two sides agree within 1e-12 of the sum of the absolute products.
    """
    ref = _reference()
    kernel = _raised("harmonicGravityBounded", ["PILOT_MAX_DEGREE=8"])
    _c, _s, _q, shift, inputs = _harmonic_inputs(
        ref, 8, {"header": np.array([degree, order], dtype=np.int32)}
    )
    bar = RNG.normal(size=(3, N))
    pushed = Kernel("forward", jvp(kernel, wrt=("position",)))(**inputs)
    pulled = Kernel("reverse", vjp(kernel, wrt=("position",)))(
        **{name: value for name, value in inputs.items() if name != "dot_position"},
        bar_acceleration=bar,
    )
    scale = float(np.sum(np.abs(bar * pushed)))
    assert abs(float(np.sum(bar * pushed)) - float(np.sum(pulled * shift))) <= 1e-12 * scale


def test_the_bounded_pilot_kernel_and_its_forward_derivative_run_where_the_arrays_live(place):
    """The raised kernel and its forward derivative, called on arrays of the host or the card, give the primal of the NumPy
    reference and the derivative of the same call on the host, each within the rounding of its written text."""
    degree, order = 5, 3
    ref = _reference()
    kernel = _raised("harmonicGravityBounded", ["PILOT_MAX_DEGREE=8"])
    c, s, q, _shift, inputs = _harmonic_inputs(ref, 8, {"header": np.array([degree, order], dtype=np.int32)})
    turn = ref.rotation_matrices(q)
    body = np.einsum("nji,nj->ni", turn, inputs["position"].T)
    want = _planes(
        np.einsum("nij,nj->ni", turn, ref.harmonic_acceleration(body, c, s, MU, RADIUS, degree, order))
    )

    def on(arrays):
        return {name: place.array(value) if isinstance(value, np.ndarray) else value for name, value in arrays.items()}

    primal_inputs = {name: value for name, value in inputs.items() if name != "dot_position"}
    got = place.host(kernel(**on(primal_inputs)))
    magnitude = 2 * MU / NEAREST**2
    _agree(got, want, rounding_bound(_operations(hawk.write_kernel(kernel, name="primal")), magnitude), "primal")
    derived = jvp(kernel, wrt=("position",))
    text = hawk.write_kernel(derived, name="forward")
    twin = derived if isinstance(derived, Kernel) else Kernel("forward", derived)
    derivative = place.host(twin(**on(inputs)))
    on_host = twin(**inputs)
    _agree(derivative, on_host, rounding_bound(_operations(text), 100 * GRADIENT), "derivative")
