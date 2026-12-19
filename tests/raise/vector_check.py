"""The vector kernels (the library's vector value: dot, cross, norm, component-wise arithmetic, a
vector built from components, the outer product and the read of one component), raised by the
driver, against hawk. For each kernel: a hawk-authored twin and the digest of both, and the built
unit on random inputs against a NumPy reference stated here (the oracle: NumPy's vector functions)."""
import os
import pathlib

import numpy as np

import hawk
from hawk import Mutable, Param, Scalar, Vector, _ir
from hawk.trace import decl
from hawk.trace.kernel import Kernel
import hawk.math as m

import ulp
from plane_report import with_corrections

out = pathlib.Path(os.environ["AETHER_RAISE_TESTS"]) / "out" / "vectors_driver"
RNG = np.random.default_rng(20261207)
SIZE = 512


@hawk.kernel
def vectorProducts(a: Vector[3], b: Vector[3], dotted: Mutable[Scalar], distance: Mutable[Scalar],
                   crossed: Mutable[Vector[3]]):
    dotted = m.dot(a, b)
    distance = m.norm(a - b)
    w = m.cross(a, b)
    crossed[0] = w[0]
    crossed[1] = w[1]
    crossed[2] = w[2]


@hawk.kernel
def vectorAlgebra(a: Vector[3], b: Vector[3], gain: Param, blended: Mutable[Vector[3]], entry: Mutable[Scalar]):
    total = a + b
    scaled = gain * a
    product = a * b
    shrunk = b / gain
    built = m.vec(total[0], scaled[1], product[2] - shrunk[0])
    blended[0] = built[0]
    blended[1] = built[1]
    blended[2] = built[2]
    entry = m.outer(a, b)[1, 2]


@hawk.kernel
def vectorTotals(a: Vector[3], b: Vector[3], total: Mutable[Scalar], gapTotal: Mutable[Scalar]):
    total = m.sum(a)
    gapTotal = m.sum(a - b)


@hawk.kernel
def vectorStores(a: Vector[3], b: Vector[3], gap: Mutable[Vector[3]], built: Mutable[Vector[3]]):
    gap = a - b
    built = m.vec(a[2], b[0] * 2.0, a[1] + b[1])


@hawk.kernel
def vectorNegations(a: Vector[3], b: Vector[3], negated: Mutable[Vector[3]], flipped: Mutable[Vector[3]]):
    negated = -a
    flipped = -(a - b)


TWINS = {"vectorProducts": vectorProducts, "vectorAlgebra": vectorAlgebra, "vectorTotals": vectorTotals,
         "vectorStores": vectorStores, "vectorNegations": vectorNegations}


def declaration(role: str, shape: str):
    """The hawk declaration of one plane of a raised vector kernel, from its report line."""
    payload = Scalar if shape == "-" else Vector[int(shape)]
    if role == "uniform":
        return Param
    if role == "plane_in":
        return decl.Plane("in", payload)
    if role == "mutable":
        return Mutable[payload]
    raise SystemExit(f"no declaration for the role {role}")


def raised(name: str) -> Kernel:
    """The kernel hawk makes of a raised IR document and its plane report."""
    roots = _ir.new_context().load((out / f"physics_{name}.ir").read_text())
    planes = {}
    for line in (out / f"physics_{name}.planes").read_text().splitlines():
        role, plane, _, *rest = line.split()
        planes[plane] = declaration(role, rest[0] if rest else "-")
    return Kernel(f"{name}_raised", tuple(roots), with_corrections((out / f"physics_{name}.planes"), planes))


def bound(name: str) -> float:
    """The relative bound a result of the kernel is held to: the ulp count of its IR."""
    return ulp.bound((out / f"physics_{name}.ir").read_text()) * np.finfo(np.float64).eps


def verdict(label: str, got, want, magnitude, name: str) -> str:
    """One report line: the worst difference against the bound scaled by the magnitude of the terms."""
    limit = bound(name) * float(np.max(magnitude))
    worst = float(np.max(np.abs(np.asarray(got) - want)))
    return f"{label}: worst difference {worst:.3g}, bound {limit:.3g}: {'within' if worst <= limit else 'OUTSIDE'} the bound"


def values_checks() -> list[str]:
    """The built units on random inputs, against NumPy."""
    a, b = (np.ascontiguousarray(RNG.uniform(-2.0, 2.0, (3, SIZE))) for _ in range(2))
    ta, tb = a.T, b.T                                     # one row per sample, as NumPy's vector functions take them
    dotted, distance, crossed = np.zeros(SIZE), np.zeros(SIZE), np.zeros((3, SIZE))
    hawk.deploy(raised("vectorProducts"), targets=("host",))(a=a, b=b, dotted=dotted, distance=distance, crossed=crossed)
    lines = [
        verdict("vectorProducts dot", dotted, np.einsum("ij,ij->i", ta, tb), np.abs(ta * tb).sum(axis=1), "vectorProducts"),
        verdict("vectorProducts norm", distance, np.linalg.norm(ta - tb, axis=1), np.linalg.norm(ta - tb, axis=1) + 1.0,
                "vectorProducts"),
        verdict("vectorProducts cross", crossed.T, np.cross(ta, tb), np.abs(ta).max(axis=1) * np.abs(tb).max(axis=1) * 2,
                "vectorProducts"),
    ]
    gain = 1.3
    blended, entry = np.zeros((3, SIZE)), np.zeros(SIZE)
    hawk.deploy(raised("vectorAlgebra"), targets=("host",))(a=a, b=b, gain=gain, blended=blended, entry=entry)
    want = np.stack([ta[:, 0] + tb[:, 0], gain * ta[:, 1], ta[:, 2] * tb[:, 2] - tb[:, 0] / gain], axis=1)
    lines.append(verdict("vectorAlgebra built vector", blended.T, want, np.abs(want) + 1.0, "vectorAlgebra"))
    lines.append(verdict("vectorAlgebra outer entry", entry, np.einsum("ni,nj->nij", ta, tb)[:, 1, 2],
                         np.abs(ta[:, 1] * tb[:, 2]), "vectorAlgebra"))
    # The sum of three terms differs between two orders of adding by at most two roundings of the
    # running sum, so the bound is the ulp count of the IR times the sum of the magnitudes it adds.
    total, gap_total = np.zeros(SIZE), np.zeros(SIZE)
    hawk.deploy(raised("vectorTotals"), targets=("host",))(a=a, b=b, total=total, gapTotal=gap_total)
    magnitude = np.abs(ta).sum(axis=1) + np.abs(tb).sum(axis=1)
    lines.append(verdict("vectorTotals component sum", total, ta.sum(axis=1), magnitude, "vectorTotals"))
    lines.append(verdict("vectorTotals sum of a difference", gap_total, (ta - tb).sum(axis=1), magnitude, "vectorTotals"))
    # A difference and an assembled vector stored whole: each component is one rounding of a difference or a
    # product, so the ulp count of the IR times the magnitude of the terms bounds it.
    gap, built = np.zeros((3, SIZE)), np.zeros((3, SIZE))
    hawk.deploy(raised("vectorStores"), targets=("host",))(a=a, b=b, gap=gap, built=built)
    lines.append(verdict("vectorStores difference", gap.T, ta - tb, np.abs(ta) + np.abs(tb), "vectorStores"))
    want = np.stack([ta[:, 2], tb[:, 0] * 2.0, ta[:, 1] + tb[:, 1]], axis=1)
    lines.append(verdict("vectorStores built vector", built.T, want, np.abs(ta) + np.abs(tb) * 2.0, "vectorStores"))
    # A negation changes only the sign bit and the difference is one rounding, so the ulp count of the IR (one
    # operation) times the magnitude of the terms bounds both; the measured difference is zero.
    negated, flipped = np.zeros((3, SIZE)), np.zeros((3, SIZE))
    hawk.deploy(raised("vectorNegations"), targets=("host",))(a=a, b=b, negated=negated, flipped=flipped)
    lines.append(verdict("vectorNegations negated vector", negated.T, -ta, np.abs(ta), "vectorNegations"))
    lines.append(verdict("vectorNegations negated difference", flipped.T, -(ta - tb), np.abs(ta) + np.abs(tb),
                         "vectorNegations"))
    return lines


if __name__ == "__main__":
    for name, twin in TWINS.items():
        same = _ir.digest(twin.walk) == _ir.digest(raised(name).walk)
        print(f"digest {name} equal {same}")
    print("\n".join(values_checks()))
