"""The kernels that read a sum or a mean over the samples along some axes back, raised by the driver, against hawk. For
each kernel: a hawk-authored twin and the digest of both, and the built unit on random inputs against a NumPy
reference stated here (the oracle: the sum and the mean along one axis of a grid of samples). The axes `over=` names
are the ones added over: a sum over `col` that keeps `row` gives every sample the sum of its row."""
import os
import pathlib

import numpy as np

import hawk
from hawk import Grid, Mutable, Scalar, _ir
from hawk.trace import decl
from hawk.trace.kernel import Kernel

here = pathlib.Path(os.environ["AETHER_RAISE_TESTS"])
out = here / "out" / "lane_sums_driver"
RNG = np.random.default_rng(20261204)
EPS = np.finfo(np.float64).eps
ROWS, COLUMNS = 5, 4


@hawk.kernel
def rowShares(sample: Grid["row", "col":4], x: Scalar, y: Mutable[Scalar]):  # noqa: F821 axis labels
    y = x / hawk.sum(x, over="col")


@hawk.kernel
def rowCentred(sample: Grid["row", "col":4], x: Scalar, y: Mutable[Scalar]):  # noqa: F821 axis labels
    y = x - hawk.mean(x, over="col")


@hawk.kernel
def rowCompensated(sample: Grid["row", "col":4], x: Scalar, y: Mutable[Scalar]):  # noqa: F821 axis labels
    y = x / hawk.sum(x, over="col", contract="compensated")


@hawk.kernel
def columnShares(sample: Grid["row", "col":4], x: Scalar, y: Mutable[Scalar]):  # noqa: F821 axis labels
    y = x / hawk.sum(x, over="row")


@hawk.kernel
def columnOrdered(sample: Grid["row", "col":4], x: Scalar, y: Mutable[Scalar]):  # noqa: F821 axis labels
    y = x / hawk.sum(x, over="row", contract="ordered")


TWINS = {k.name: k for k in (rowShares, rowCentred, rowCompensated, columnShares, columnOrdered)}


def raised(name: str) -> Kernel:
    """The kernel hawk makes of a raised IR document and its plane report."""
    roots = _ir.new_context().load((out / f"physics_{name}.ir").read_text())
    planes, axes = {}, []
    for line in (out / f"physics_{name}.planes").read_text().splitlines():
        role, plane, kind = line.split()
        if role == "axis":
            axes.append(slice(plane, int(kind)) if kind != "dyn" else plane)
        else:
            planes[plane] = decl.Plane("in", Scalar) if role == "plane_in" else Mutable[Scalar]
    return Kernel(f"{name}_raised", tuple(roots), {"sample": Grid[tuple(axes)], **planes})


def grids(kernel: Kernel) -> list:
    """The launch grid each reduction of the kernel states (the digest does not cover it)."""
    return [
        _ir.field_pairs(node, "grid")
        for node in _ir.walk_order(kernel.walk)
        if _ir.has_feather(node, "reduces_samples")
    ]


def values_checks() -> list[str]:
    """The built units on a grid of samples, against NumPy. Adding values in any order differs from the
    reference by at most four roundings of a partial sum (five samples along a column), and the division and the
    reference's own rounding add one each, so 10 epsilon times the magnitudes of the terms bounds the difference per element. The values are
    positive so that no sum cancels."""
    x = RNG.uniform(0.5, 1.5, size=(ROWS, COLUMNS))
    total = x.sum(axis=1, keepdims=True)
    mean = x.mean(axis=1, keepdims=True)
    column_total = x.sum(axis=0, keepdims=True)
    wants = {"columnShares": (x / column_total, np.abs(x / column_total)),
             "columnOrdered": (x / column_total, np.abs(x / column_total)), "rowShares": (x / total, np.abs(x / total)), "rowCompensated": (x / total, np.abs(x / total)),
             "rowCentred": (x - mean, np.abs(x) + np.abs(mean))}
    lines = []
    for name, (want, magnitude) in wants.items():
        y = np.zeros_like(x)
        hawk.deploy(raised(name), targets=("host",))(x=x, y=y)
        worst = float(np.max(np.abs(y - want) / (10.0 * EPS * magnitude)))
        lines.append(f"{name}: worst difference is {worst:.3g} of its bound: {'within' if worst <= 1.0 else 'OUTSIDE'} the bound")
    return lines


if __name__ == "__main__":
    for name, twin in TWINS.items():
        same = _ir.digest(twin.walk) == _ir.digest(raised(name).walk)
        print(f"digest {name} equal {same}")
        print(f"grid {name} equal {grids(twin) == grids(raised(name)) != []}")
    print("\n".join(values_checks()))
