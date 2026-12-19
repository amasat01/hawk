"""A component-wise comparison and select on tensors, written and raised again.

The derivative of a power of two vectors with respect to the base is zero where the exponent is zero, so its IR holds
a comparison of a vector with a vector of zeros, a tensor of booleans, and a select by it. The text hawk writes spells
them `aether::cwiseEq` and `aether::select`; raised again it is the same IR (equal digest), and the unit built from it
gives the closed form `b * a ** (b - 1)`, zero where `b` is zero, against NumPy, for zeros in both operands.
"""
import pathlib
import sys
import tempfile

import numpy as np

import hawk
import hawk.math as m
from hawk import Mutable, Tensor, _ir
from hawk.diff import jvp, vjp

SHAPE = (3,)
LANES = 6


@hawk.kernel
def power_of_vectors(a: Tensor[SHAPE], b: Tensor[SHAPE], out: Mutable[Tensor[SHAPE]]):
    out = m.power(a, b)


def raised_again(text: str, name: str, folder: pathlib.Path) -> hawk.Kernel:
    """The kernel `name` raised from a header holding `text`."""
    (folder / "written.h").write_text(text)
    (folder / "entry.cpp").write_text('#include "written.h"\n')
    build = {"entry": str(folder / "entry.cpp"), "roots": [str(folder)], "include": [str(folder)]}
    return hawk.raise_kernel(build, name)


def main() -> int:
    rng = np.random.default_rng(20261209)
    a = rng.uniform(0.5, 2.0, (*SHAPE, LANES))
    b = rng.choice([0.0, 1.0, 2.0, 2.5], (*SHAPE, LANES))
    a[:, 0], a[:, 1] = 0.0, -0.0
    b[:, 0] = [0.0, 1.0, 2.0]
    b[:, 1] = 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        want = np.where(b == 0.0, 0.0, b * a ** (b - 1.0))
    status = 0
    with tempfile.TemporaryDirectory() as folder:
        for label, make, extra in (("forward", jvp, "dot_a"), ("reverse", vjp, "bar_out")):
            derived = make(power_of_vectors, wrt=("a",))
            name = f"power_{label}"
            text = hawk.write_kernel(derived, name=name)
            spelled = "aether::cwiseEq(" in text and "aether::select(" in text
            again = raised_again(text, name, pathlib.Path(folder))
            same = _ir.digest(again.walk) == _ir.digest(hawk.Kernel(name, derived).walk)
            (plan,) = hawk.deploy([again], cache_dir=folder, targets=("host",))
            got = np.asarray(plan.run(a=a, b=b, **{extra: np.ones_like(a)}))
            equal = bool(np.all(np.abs(got - want) <= 8 * 2.0**-53 * np.abs(want)))
            print(f"{label}: spelled {spelled}, digest equal {same}, values within the bound of NumPy {equal}")
            status |= not (spelled and same and equal)
    return status


if __name__ == "__main__":
    sys.exit(main())
