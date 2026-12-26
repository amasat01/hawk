"""The pilot: a gravity model written in the numerics library's vocabulary, raised, run and compared.

Every leg prints ``LEG <name>: PASS`` or ``LEG <name>: RED <what differs>``. A construct the path does not express
prints ``NOT EXPRESSIBLE: <what>: <the refusal as the path states it>``; those lines do not fail the pilot. Value legs
name the independent NumPy reference (``reference.py``) and the bound they are held to.
"""

import hawk
import sys

import numpy as np

from hawk.errors import HawkError

import reference as ref
from pilot_common import MU, RADIUS, J2, RNG, positions, quaternions, raise_pilot

SAMPLES = 64
EPS = 2.0**-52
legs, gaps = [], []


def leg(name: str, error: float, bound: float, note: str = "") -> None:
    """One value leg: the worst relative difference ``error`` against its derived ``bound``."""
    state = "PASS" if error <= bound else "RED"
    print(
        f"LEG {name}: {state} (worst relative difference {error:.3g}, bound {bound:.3g}{note})"
    )
    legs.append(state)


def relative(got: np.ndarray, want: np.ndarray) -> float:
    """The worst over samples of ``|got - want| / |want|`` for vectors ``(samples, 3)``."""
    return float(
        np.max(np.linalg.norm(got - want, axis=1) / np.linalg.norm(want, axis=1))
    )


def gap(what: str, error: HawkError) -> None:
    """Print the gap line of a construct the path refused, with the refusal sentence as the path states it."""
    sentence = " ".join(str(error).split("tool_failed:")[-1].split())[:420]
    print(f"NOT EXPRESSIBLE: {what}: {sentence}")
    gaps.append(what)


def refused(what: str, name: str, entry: str, define: list[str] | None = None):
    """The raised kernel, or ``None`` after printing the gap line with the refusal sentence."""
    try:
        return raise_pilot(name, entry, define)
    except HawkError as error:
        gap(what, error)
        return None


def columns(array: np.ndarray) -> np.ndarray:
    """``(samples, k)`` as the ``(k, samples)`` plane a kernel takes."""
    return np.ascontiguousarray(array.T)


def mid_latitudes(count: int) -> np.ndarray:
    """Positions away from the poles, where the spherical reference is defined."""
    found = positions(4 * count)
    return found[np.abs(found[:, 2]) < 0.9 * np.linalg.norm(found, axis=1)][:count]


def step1_and_2() -> None:
    """J2 with the axis along z, and with the body axes given by a quaternion."""
    p, q = positions(SAMPLES), quaternions(SAMPLES)
    zeros = np.zeros((3, SAMPLES))
    # Fewer than 64 roundings of terms no larger than the result (the J2 term is 1e-3 of the point mass), in the
    # kernel and in the reference alike.
    bound = 2 * 64 * 2.0**-53
    plain = np.zeros((3, SAMPLES))
    hawk.deploy(raise_pilot("j2Gravity"), targets=("host",))(
        position=columns(p),
        centre=zeros,
        mu=MU,
        radius=RADIUS,
        j2=J2,
        acceleration=plain,
    )
    leg(
        "step 1 J2 with the axis along z against the closed form in NumPy",
        relative(plain.T, ref.j2_acceleration(p, MU, RADIUS, J2)),
        bound,
    )
    rotated = np.zeros((3, SAMPLES))
    hawk.deploy(raise_pilot("j2GravityRotated"), targets=("host",))(
        position=columns(p),
        centre=zeros,
        attitude=columns(q),
        mu=MU,
        radius=RADIUS,
        j2=J2,
        acceleration=rotated,
    )
    leg(
        "step 2 J2 in body axes against the rotated closed form in NumPy",
        relative(rotated.T, ref.j2_acceleration_rotated(p, q, MU, RADIUS, J2)),
        bound,
    )


def step3() -> None:
    """Spherical harmonics to degree and order 4 against the spherical-coordinate reference, and the zonal part."""
    count, p, q = SAMPLES // 2, mid_latitudes(SAMPLES // 2), quaternions(SAMPLES // 2)
    c, s = ref.coefficient_table(4, RNG)
    turn = ref.rotation_matrices(q)
    got = np.zeros((3, count))
    hawk.deploy(raise_pilot("harmonicGravity"), targets=("host",))(
        position=columns(p),
        centre=np.zeros((3, count)),
        attitude=columns(q),
        coefficients=ref.pack(c, s),
        mu=MU,
        radius=RADIUS,
        acceleration=got,
    )
    body = np.einsum("nji,nj->ni", turn, p)
    want = np.einsum(
        "nij,nj->ni", turn, ref.harmonic_acceleration(body, c, s, MU, RADIUS)
    )
    leg(
        "step 3 harmonics 4x4 against the spherical-coordinate sum in NumPy",
        relative(got.T, want),
        1e-12,
    )
    # The normalised zonal coefficient of degree 2 is -J2 / sqrt(5).
    c, s = np.zeros((5, 5)), np.zeros((5, 5))
    c[0, 0], c[2, 0] = 1.0, -J2 / np.sqrt(5.0)
    identity = np.tile([1.0, 0.0, 0.0, 0.0], (count, 1))
    hawk.deploy(raise_pilot("harmonicGravity"), targets=("host",))(
        position=columns(p),
        centre=np.zeros((3, count)),
        attitude=columns(identity),
        coefficients=ref.pack(c, s),
        mu=MU,
        radius=RADIUS,
        acceleration=got,
    )
    leg(
        "step 3 the degree-2 zonal table against the J2 closed form in NumPy",
        relative(got.T, ref.j2_acceleration(p, MU, RADIUS, J2)),
        1e-12,
    )


def step4() -> None:
    """The loaded degree and order read from the table header, by the masked loops and by the early-exit loops."""
    cases = ((8, 8), (5, 3), (2, 2), (0, 0))
    for top in (8, 70):
        count, p, q = (
            SAMPLES // 2,
            mid_latitudes(SAMPLES // 2),
            quaternions(SAMPLES // 2),
        )
        c, s = ref.coefficient_table(top, RNG)
        turn = ref.rotation_matrices(q)
        body = np.einsum("nji,nj->ni", turn, p)
        kernels = {
            form: refused(
                f"a degree known only at run time, {what}, declared maximum {top}",
                name,
                "entry.cpp",
                [f"PILOT_MAX_DEGREE={top}"],
            )
            for form, name, what in (
                (
                    "masked",
                    "harmonicGravityLoaded",
                    "masked loops to the declared maximum",
                ),
                ("bounded", "harmonicGravityBounded", "loops that leave early"),
            )
        }
        for degree, order in cases + (((top, top),) if top > 8 else ()):
            ran = {}
            for form, kernel in kernels.items():
                if kernel is None:
                    continue
                got = np.zeros((3, count))
                try:
                    hawk.deploy(kernel, targets=("host",))(
                        position=columns(p),
                        centre=np.zeros((3, count)),
                        attitude=columns(q),
                        header=np.array([degree, order], dtype=np.int32),
                        coefficients=ref.pack(c, s),
                        mu=MU,
                        radius=RADIUS,
                        acceleration=got,
                    )
                except HawkError as error:
                    # The native build of the kernel is refused when its compile outgrows the build's memory cap.
                    gap(
                        f"the {form} kernel built and run, declared maximum {top}",
                        error,
                    )
                    kernels[form] = None
                    continue
                ran[form] = got
                want = np.einsum(
                    "nij,nj->ni",
                    turn,
                    ref.harmonic_acceleration(body, c, s, MU, RADIUS, degree, order),
                )
                leg(
                    f"step 4 {form} loaded degree {degree} order {order} (declared {top}) against the spherical sum in NumPy",
                    relative(got.T, want),
                    1e-12,
                )
            if len(ran) == 2:
                # Each form is within 1e-12 of the reference, so the two are within the sum of the bounds.
                leg(
                    f"step 4 masked against bounded, loaded degree {degree} order {order} (declared {top})",
                    relative(ran["bounded"].T, ran["masked"].T),
                    2e-12,
                )


def zonal(name: str, what: str) -> None:
    """A zonal series whose degree is read from the header: its raised values against NumPy's Legendre sums."""
    kernel = refused(what, name, f"probes/{name}.cpp")
    if kernel is None:
        return
    p, c = mid_latitudes(SAMPLES // 2), RNG.normal(size=9) * 1e-2
    for degree in (0, 3, 8):
        got = np.zeros(len(p))
        hawk.deploy(kernel, targets=("host",))(
            position=columns(p),
            header=np.array([degree], dtype=np.int32),
            coefficients=c,
            radius=RADIUS,
            potential=got,
        )
        want = ref.zonal_potential(p, c, RADIUS, degree)
        leg(
            f"step 4 {name} degree {degree} against NumPy's Legendre sums",
            float(np.max(np.abs(got - want) / np.abs(want))),
            1e-12,
        )


def step5() -> None:
    """The accumulation into a shared acceleration plane and the early-out of a finished sample."""
    for name, what in (
        (
            "j2GravityAddedByComponent",
            "an acceleration plane read and written by component (`plane[i].at(k) = plane[i].eval<k>() + x`)",
        ),
        (
            "j2GravityReadsMask",
            "the launch's terminated mask read in the kernel (`if (!terminated)`)",
        ),
    ):
        refused(what, name, f"probes/{name}.cpp")
    added = raise_pilot("j2GravityAdded", "probes/j2GravityAdded.cpp")
    p = positions(SAMPLES)
    before = np.random.default_rng(7).normal(size=(3, SAMPLES))
    got = before.copy()
    hawk.deploy(added, targets=("host",))(
        position=columns(p),
        centre=np.zeros((3, SAMPLES)),
        mu=MU,
        radius=RADIUS,
        j2=J2,
        acceleration=got,
    )
    leg(
        "step 5 the J2 acceleration added on top of a plane other models wrote, against the plane plus the closed form in NumPy",
        relative(got.T, before.T + ref.j2_acceleration(p, MU, RADIUS, J2)),
        2 * 64 * 2.0**-53,
    )
    kernel = refused(
        "a finished sample skipping the model through a per-sample flag plane",
        "j2GravityUnlessFinished",
        "probes/j2GravityUnlessFinished.cpp",
    )
    if kernel is not None:
        p = positions(SAMPLES)
        finished = (np.arange(SAMPLES) % 3 == 0).astype(float)
        got = np.full((3, SAMPLES), -999.0)
        hawk.deploy(kernel, targets=("host",))(
            position=columns(p),
            centre=np.zeros((3, SAMPLES)),
            finished=finished,
            mu=MU,
            radius=RADIUS,
            j2=J2,
            acceleration=got,
        )
        want = ref.j2_acceleration(p, MU, RADIUS, J2)
        live = finished == 0
        leg(
            "step 5 a flagged sample leaves its acceleration untouched, the others get the model",
            max(
                relative(got.T[live], want[live]),
                float(np.max(np.abs(got.T[~live] + 999.0))),
            ),
            2 * 64 * 2.0**-53,
        )
    arithmetic = raise_pilot("integerArithmetic", "probes/integerArithmetic.cpp")
    got = np.zeros(SAMPLES)
    hawk.deploy(arithmetic, targets=("host",))(header=np.array([5, 3], dtype=np.int32), out=got)
    leg(
        "step 5 a traced integer times a plain integer, converted to a real, against the integer product in NumPy",
        float(np.max(np.abs(got - 2 * 5))),
        0.0,
    )


def step6() -> None:
    """A compensated sum inside a kernel: stated, not built."""
    print(
        "NOT EXPRESSIBLE: a compensated (double-double) running sum of one lane inside a kernel: no spelling in the "
        "vocabulary; `aether::contract::compensated` names the sum over samples and the scatter-add only "
        "(aether/accum/Contract.h, aether/raise/reduce.h:190, scatter.h), and the exact error of one addition "
        "`aether::accum::twoSumErr` (aether/accum/TwoSum.h) has no traced overload"
    )
    gaps.append("compensated scalar sum inside a kernel")


def main() -> int:
    """Run every step; the exit status is the number of red legs."""
    step1_and_2()
    step3()
    step4()
    zonal(
        "zonalByBreak",
        "a zonal series with its degree read at run time, a bounded `for` with a break on the traced degree",
    )
    zonal(
        "zonalByWhile",
        "a zonal series with its degree read at run time, a `while (aether::bounded(...))` on a traced integer",
    )
    zonal(
        "zonalByInclusiveFor",
        "a zonal series with its degree read at run time, a `for` written `<=` with a break on the traced degree",
    )
    refused(
        "a `for` whose trip count is the traced degree itself",
        "zonalByTracedFor",
        "probes/zonalByTracedFor.cpp",
    )
    step5()
    step6()
    red = legs.count("RED")
    print(
        f"PILOT: {legs.count('PASS')} legs pass, {red} red, {len(gaps)} gaps not expressible"
    )
    return red


if __name__ == "__main__":
    sys.exit(main())
