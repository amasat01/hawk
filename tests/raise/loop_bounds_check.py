"""The carried pair of `coupledPair` in loops written with each bound the reader knows, raised by the driver.
Counted up with `<=` and `!=`, the kernel has the digest of `coupledPair` (the `<` spelling of the same trip
count); counted down with `>` and `>=`, the digest of a hawk-authored `for` that counts down. Each built unit
is checked on random inputs against a NumPy loop (the oracle), within the bound `ulp.bound` derives from the
kernel's IR."""
import os
import pathlib

import numpy as np

import hawk
from hawk import Mutable, Scalar, _ir

import ops_common as common

out = pathlib.Path(os.environ["AETHER_RAISE_TESTS"]) / "out" / "loop_bounds_driver"
spelled_less = pathlib.Path(os.environ["AETHER_RAISE_TESTS"]) / "out" / "coupled_driver"
RNG = np.random.default_rng(20261211)
SIZE = 2048
STEPS = 6


@hawk.kernel
def coupledDown(x: Scalar, y: Mutable[Scalar]):
    first = x
    second = 1.0
    for step in range(6, 0, -1):
        first, second = second, first + second
    y = first


@hawk.kernel
def coupledDownEqual(x: Scalar, y: Mutable[Scalar]):
    first = x
    second = 1.0
    for step in range(5, -1, -1):
        first, second = second, first + second
    y = first


if __name__ == "__main__":
    less = common.raised(spelled_less, "coupledPair")
    for name in ("coupledLessEqual", "coupledNotEqual"):
        same = _ir.digest(less.walk) == _ir.digest(common.raised(out, name).walk)
        print(f"digest {name} equal {same}")
    for twin in (coupledDown, coupledDownEqual):
        print(common.digest_line(out, twin.name, twin))
    x = RNG.uniform(0.0, 1.0, SIZE)
    first, second = x.copy(), np.ones(SIZE)
    for _ in range(STEPS):
        first, second = second, first + second
    for name in ("coupledLessEqual", "coupledNotEqual", "coupledDown", "coupledDownEqual"):
        y = np.zeros(SIZE)
        hawk.deploy(common.raised(out, name), targets=("host",))(x, y)
        print(common.within(name, out, y, first, np.abs(second)))
