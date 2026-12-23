"""The kernels written with a group, raised by the driver, against hawk. For each kernel: a hawk-authored
twin, the digest of the canonical form of both, and the built unit on random inputs against a NumPy
reference computed here (the oracle: sums, running sums, rolls and masks over the lanes of each group)."""
import os
import pathlib

import numpy as np

import hawk
from hawk import Grid, Index, Mutable, Scalar, Vector, _ir
from hawk.trace import decl
from hawk.trace.kernel import Kernel
import hawk.math as m

import ulp
from plane_report import with_corrections

here = pathlib.Path(os.environ["AETHER_RAISE_TESTS"])
out = here / "out" / "groups_driver"
SAMPLES = 16
RNG = np.random.default_rng(20261203)
EPS = np.finfo(np.float64).eps


@hawk.kernel
def groupTotal(x: Scalar, y: Mutable[Scalar]):
    with hawk.group(lanes=8) as g:
        y = g.sum(x)


@hawk.kernel
def groupRunning(x: Scalar, y: Mutable[Scalar]):
    with hawk.group(lanes=8) as g:
        y = g.scan(x)


@hawk.kernel
def groupBefore(x: Scalar, y: Mutable[Scalar]):
    with hawk.group(lanes=8) as g:
        y = g.scan(x, exclusive=True)


@hawk.kernel
def groupRing(x: Scalar, y: Mutable[Scalar]):
    with hawk.group(lanes=8) as g:
        t = g.scratch("t", Scalar)
        t[g.rank] = x
        g.barrier()
        y = t.at(g.rank + 1, edge="wrap")


@hawk.kernel
def groupRows(sample: Grid["row", "col":4], x: Scalar, y: Mutable[Scalar]):  # noqa: F821 axis labels
    with hawk.group(over=("col",)) as g:
        y = m.where(g.any(x > 0.5), g.max(x), 0.0)


@hawk.kernel
def groupKeyed(cell: Index, place: Mutable[Index], count: Mutable[Index]):
    with hawk.group(key=cell, keys=4, max_size=16) as g:
        place = g.rank
        count = g.size


@hawk.kernel
def groupVectorTotal(p: Vector[3], y: Mutable[Scalar]):
    with hawk.group(lanes=8) as g:
        t = g.scratch("t", Vector[3])
        t[g.rank] = p
        g.barrier()
        y = m.norm(g.sum(t.at(g.rank + 1, edge="wrap")))


TWINS = {
    k.name: k
    for k in (groupTotal, groupRunning, groupBefore, groupRing, groupRows, groupKeyed, groupVectorTotal)
}


def declaration(role: str, name: str, dtype: str):
    """The hawk declaration of one plane of a raised group kernel, from its report line."""
    if role == "plane_in":
        return decl.Plane("in", Index if dtype == "index" else Scalar)
    if role == "mutable":
        return Mutable[Index if dtype == "i32" else Scalar]
    raise SystemExit(f"{name}: no declaration for role {role}")


def grid(axes: list) -> object:
    """The launch shape the axis lines of a report state: `Grid["row", "col":4]`."""
    items = [label if extent == "dyn" else slice(label, int(extent)) for label, extent in axes]
    return Grid[tuple(items)]


def raised(name: str) -> Kernel:
    """The kernel hawk makes of a raised IR document and its plane report."""
    roots = _ir.new_context().load((out / f"physics_{name}.ir").read_text())
    planes, axes = {}, []
    for line in (out / f"physics_{name}.planes").read_text().splitlines():
        role, plane, *rest = line.split()
        if role == "axis":
            axes.append((plane, rest[0]))
        else:
            planes[plane] = declaration(role, plane, rest[0])
    if axes:
        planes = {"sample": grid(axes), **planes}
    return Kernel(f"{name}_raised", tuple(roots), with_corrections((out / f"physics_{name}.planes"), planes))


def summed(name: str, got, want, magnitude) -> str:
    """One report line for a sum: adding n values in any order differs from the reference by at most
    (n - 1) roundings of partial sums, each at most one epsilon of the sum of the magnitudes."""
    limit = 7 * EPS * np.max(magnitude)
    difference = float(np.max(np.abs(np.asarray(got) - want)))
    state = "within the bound" if difference <= limit else "OUTSIDE the bound"
    return f"{name}: worst difference {difference:.3g}, bound {limit:.3g}: {state}"


def blocks(x: np.ndarray, size: int) -> np.ndarray:
    """The lanes as one row per group of `size` consecutive lanes."""
    return x.reshape(-1, size)


def values_checks() -> list[str]:
    """The built units on random inputs, against NumPy."""
    lines = []
    x = RNG.normal(size=SAMPLES)
    rows = blocks(x, 8)

    got = np.asarray(hawk.deploy(raised("groupTotal"), targets=("host",))(x))
    want = np.repeat(rows.sum(axis=1), 8)
    lines.append(summed("groupTotal", got, want, np.abs(rows).sum(axis=1)))

    got = np.asarray(hawk.deploy(raised("groupRunning"), targets=("host",))(x))
    want = np.cumsum(rows, axis=1).ravel()
    lines.append(summed("groupRunning", got, want, np.abs(rows).sum(axis=1)))

    got = np.asarray(hawk.deploy(raised("groupBefore"), targets=("host",))(x))
    want = (np.cumsum(rows, axis=1) - rows).ravel()
    lines.append(summed("groupBefore", got, want, np.abs(rows).sum(axis=1)))

    got = np.asarray(hawk.deploy(raised("groupRing"), targets=("host",))(x))
    want = np.roll(rows, -1, axis=1).ravel()
    lines.append(ulp.verdict("groupRing", got, want, 1))

    vectors = RNG.normal(size=(SAMPLES, 3))
    got = np.asarray(hawk.deploy(raised("groupVectorTotal"), targets=("host",))(p=np.ascontiguousarray(vectors.T)))
    members = vectors.reshape(-1, 8, 3)
    want = np.repeat(np.linalg.norm(members.sum(axis=1), axis=1), 8)
    lines.append(summed("groupVectorTotal", got, want, np.abs(members).sum(axis=(1, 2))))

    grid_x = RNG.uniform(0.0, 1.0, size=(3, 4))
    y = np.zeros_like(grid_x)
    hawk.deploy(raised("groupRows"), targets=("host",))(x=grid_x, y=y)
    peak = grid_x.max(axis=1, keepdims=True)
    want = np.broadcast_to(np.where((grid_x > 0.5).any(axis=1, keepdims=True), peak, 0.0), grid_x.shape)
    lines.append(ulp.verdict("groupRows", y.ravel(), want.ravel(), 1))

    cell = RNG.permutation(np.arange(40) % 4).astype(np.int32)
    place, count = np.zeros(40, dtype=np.int32), np.zeros(40, dtype=np.int32)
    hawk.deploy(raised("groupKeyed"), targets=("host",))(cell=cell, place=place, count=count)
    want_place, want_count = np.zeros(40, dtype=np.int64), np.zeros(40, dtype=np.int64)
    for key in range(4):
        sample = np.flatnonzero(cell == key)
        want_place[sample], want_count[sample] = np.arange(sample.size), sample.size
    same = np.array_equal(place, want_place) and np.array_equal(count, want_count)
    lines.append(f"groupKeyed: rank and size {'equal' if same else 'DIFFER from'} the reference")
    return lines


if __name__ == "__main__":
    for name, twin in TWINS.items():
        same = _ir.digest(twin.walk) == _ir.digest(raised(name).walk)
        print(f"digest {name} equal {same}")
    print("\n".join(values_checks()))
