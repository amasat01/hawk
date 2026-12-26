"""The matrix kernels (the library's matrix value: the product with a vector, the product of two
matrices, the transpose and the component-wise product), raised by the driver, against hawk. For
each kernel: a hawk-authored twin and the digest of both, and the built unit on random inputs
against a NumPy reference stated here (the oracle: NumPy's matmul and transpose)."""
import os
import pathlib

import numpy as np

import hawk
from hawk import Matrix, Mutable, Param, Scalar, Vector, _ir
from hawk.trace import decl
from hawk.trace.kernel import Kernel
import hawk.math as m

import ulp
from plane_report import with_corrections

out = pathlib.Path(os.environ["AETHER_RAISE_TESTS"]) / "out" / "matrices_driver"
RNG = np.random.default_rng(20261208)
SIZE = 512


@hawk.kernel
def matrixProducts(a: Matrix[2, 3], x: Vector[3], b: Matrix[3, 4], applied: Mutable[Vector[2]],
                   product: Mutable[Matrix[2, 4]]):
    applied = a @ x
    product = a @ b


@hawk.kernel
def matrixTransposes(a: Matrix[2, 3], y: Vector[2], flipped: Mutable[Matrix[3, 2]], pulled: Mutable[Vector[3]]):
    t = m.transpose(a)
    flipped = t
    pulled = t @ y


@hawk.kernel
def matrixSquares(a: Matrix[3, 3], b: Matrix[3, 3], product: Mutable[Matrix[3, 3]],
                  entrywise: Mutable[Matrix[3, 3]]):
    product = a @ b
    entrywise = a * b


@hawk.kernel
def vectorChoices(t: Scalar, level: Scalar, a: Vector[3], b: Vector[3], q: Matrix[3, 3], kept: Mutable[Vector[3]],
                  chosen: Mutable[Vector[3]], leveled: Mutable[Matrix[3, 3]], branched: Mutable[Vector[3]]):
    kept = m.where(t > 0.5, a, 0.0)
    chosen = m.where(t > 0.5, a, b)
    leveled = m.where(t > 0.5, q, level)
    w = a
    if t > 0.5:
        w = b
    branched = w


TWINS = {"matrixProducts": matrixProducts, "matrixTransposes": matrixTransposes, "matrixSquares": matrixSquares,
         "vectorChoices": vectorChoices}


def declaration(role: str, shape: str):
    """The hawk declaration of one plane of a raised matrix kernel, from its report line."""
    dims = () if shape == "-" else tuple(int(d) for d in shape.split("x"))
    payload = Scalar if not dims else Vector[dims[0]] if len(dims) == 1 else Matrix[dims]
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
    """The built units on random inputs, against NumPy. A product of inner length K sums K terms, and
    two orders of adding them differ by at most K roundings of the running sum, so the bound is the
    ulp count of the IR times K times the sum of the magnitudes of the terms. A plane holds one
    column per sample and the components of an element row by row."""
    def draw(*shape):
        return np.ascontiguousarray(RNG.uniform(-2.0, 2.0, (int(np.prod(shape)), SIZE)))

    def samples(plane, *shape):
        return plane.T.reshape((SIZE,) + shape)    # one leading index per sample, as NumPy's matmul takes them

    a, x, b = draw(2, 3), draw(3), draw(3, 4)
    ta, tx, tb = samples(a, 2, 3), samples(x, 3), samples(b, 3, 4)
    applied, product = np.zeros((2, SIZE)), np.zeros((8, SIZE))
    hawk.deploy(raised("matrixProducts"), targets=("host",))(a=a, x=x, b=b, applied=applied, product=product)
    lines = [
        verdict("matrixProducts matrix times vector", samples(applied, 2), np.einsum("nij,nj->ni", ta, tx),
                3 * np.einsum("nij,nj->ni", np.abs(ta), np.abs(tx)), "matrixProducts"),
        verdict("matrixProducts matrix times matrix", samples(product, 2, 4), ta @ tb, 3 * (np.abs(ta) @ np.abs(tb)),
                "matrixProducts"),
    ]
    y = draw(2)
    ty = samples(y, 2)
    flipped, pulled = np.zeros((6, SIZE)), np.zeros((3, SIZE))
    hawk.deploy(raised("matrixTransposes"), targets=("host",))(a=a, y=y, flipped=flipped, pulled=pulled)
    lines.append(verdict("matrixTransposes transpose", samples(flipped, 3, 2), ta.transpose(0, 2, 1),
                         np.abs(ta).transpose(0, 2, 1), "matrixTransposes"))
    lines.append(verdict("matrixTransposes transpose times vector", samples(pulled, 3), np.einsum("nji,nj->ni", ta, ty),
                         2 * np.einsum("nji,nj->ni", np.abs(ta), np.abs(ty)), "matrixTransposes"))
    p, q = draw(3, 3), draw(3, 3)
    tp, tq = samples(p, 3, 3), samples(q, 3, 3)
    product, entrywise = np.zeros((9, SIZE)), np.zeros((9, SIZE))
    hawk.deploy(raised("matrixSquares"), targets=("host",))(a=p, b=q, product=product, entrywise=entrywise)
    lines.append(verdict("matrixSquares matrix times matrix", samples(product, 3, 3), tp @ tq,
                         3 * (np.abs(tp) @ np.abs(tq)), "matrixSquares"))
    lines.append(verdict("matrixSquares component-wise product", samples(entrywise, 3, 3), tp * tq,
                         np.abs(tp * tq), "matrixSquares"))
    # A choice moves a value and rounds nothing, so each result equals the NumPy choice exactly (bound 0).
    t, level, a, b, q = draw(), draw(), draw(3), draw(3), draw(3, 3)
    kept, chosen, leveled, branched = np.zeros((3, SIZE)), np.zeros((3, SIZE)), np.zeros((9, SIZE)), np.zeros((3, SIZE))
    hawk.deploy(raised("vectorChoices"), targets=("host",))(t=t[0], level=level[0], a=a, b=b, q=q, kept=kept, chosen=chosen, leveled=leveled,
                            branched=branched)
    above = (t[0] > 0.5)[:, None]
    ta, tb, tq = samples(a, 3), samples(b, 3), samples(q, 3, 3)
    for label, got, want in (
        ("vector or zeros", samples(kept, 3), np.where(above, ta, 0.0)),
        ("vector or vector", samples(chosen, 3), np.where(above, ta, tb)),
        ("matrix or its fill", samples(leveled, 3, 3), np.where(above[:, :, None], tq, level[0][:, None, None])),
        ("vector or vector, written as a branch", samples(branched, 3), np.where(above, tb, ta)),
    ):
        worst = float(np.max(np.abs(got - want)))
        lines.append(f"vectorChoices {label}: worst difference {worst:.3g}, bound 0: "
                     f"{'within' if worst == 0.0 else 'OUTSIDE'} the bound")
    return lines


if __name__ == "__main__":
    for name, twin in TWINS.items():
        same = _ir.digest(twin.walk) == _ir.digest(raised(name).walk)
        print(f"digest {name} equal {same}")
    print("\n".join(values_checks()))
