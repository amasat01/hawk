"""What the legs of the raised operations share: the kernel hawk makes of a raised IR document and
its plane report, the digest comparison with a hawk-authored twin, and the bound a value is held to."""

import pathlib

import numpy as np

from hawk import Index, Int32, Mutable, Param, Scalar, Table, Vector, WideOut, _ir
from hawk.trace import decl
from hawk.trace.kernel import Kernel

import ulp
from plane_report import with_corrections

EPS = np.finfo(np.float64).eps
SCALARS = {"f64": Scalar, "i32": decl.Int32, "index": Index}


def declaration(role: str, name: str, dtype: str, shape: str = "-"):
    """The hawk declaration of one plane of a raised kernel, from its report line; `shape` is the
    element's extent in the report, `-` for a scalar."""
    if shape != "-":
        if dtype != "f64":
            raise SystemExit(f"{name}: no declaration for a vector of type {dtype}")
        payload = Vector[int(shape)]
        return Mutable[payload] if role == "mutable" else decl.Plane("in", payload)
    if role == "uniform":
        return Param
    if role == "plane_in":
        return decl.Plane("in", SCALARS[dtype])
    if role == "lookup":
        return Table[Scalar]
    if role == "mutable":
        return Mutable[SCALARS[dtype]]
    if role == "plane_out":
        return WideOut[Int32 if dtype == "index" else Scalar]
    raise SystemExit(f"{name}: no declaration for role {role}")


def raised(directory: pathlib.Path, name: str) -> Kernel:
    """The kernel hawk makes of the document and the report the driver wrote for `physics::name`."""
    roots = _ir.new_context().load((directory / f"physics_{name}.ir").read_text())
    planes = {}
    for line in (directory / f"physics_{name}.planes").read_text().splitlines():
        role, plane, dtype, *rest = line.split()
        planes[plane] = declaration(role, plane, dtype, rest[0] if rest else "-")
    return Kernel(f"{name}_raised", tuple(roots), with_corrections((directory / f"physics_{name}.planes"), planes))


def digest_line(directory: pathlib.Path, name: str, twin) -> str:
    """One report line: whether the raised kernel and its hawk-authored twin have one digest."""
    same = _ir.digest(twin.walk) == _ir.digest(raised(directory, name).walk)
    return f"digest {name} equal {same}"


def within(name: str, directory: pathlib.Path, got, want, magnitude) -> str:
    """One report line for a sum of weighted terms: each library call and each addition may move its
    term by one rounding (`ulp.bound` counts them), so the sum differs from the reference by at most
    that count of epsilons of the sum of the terms' magnitudes."""
    limit = (
        ulp.bound((directory / f"physics_{name}.ir").read_text())
        * EPS
        * np.max(magnitude)
    )
    difference = float(np.max(np.abs(np.asarray(got) - want)))
    state = "within the bound" if difference <= limit else "OUTSIDE the bound"
    return f"{name}: worst difference {difference:.3g}, bound {limit:.3g}: {state}"
