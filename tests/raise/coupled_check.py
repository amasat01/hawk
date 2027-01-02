"""The coupled-carry kernel (a bounded loop whose carried values read each other within one step),
raised by the driver, against hawk. The twin is a hawk-authored `for` that moves the pair at once.
The built unit is checked on random inputs against a NumPy loop (the oracle), within the bound
`ulp.bound` derives from the kernel's IR."""
import os
import pathlib

import numpy as np

import hawk
from hawk import Mutable, Scalar

import ops_common as common

out = pathlib.Path(os.environ["AETHER_RAISE_TESTS"]) / "out" / "coupled_driver"
RNG = np.random.default_rng(20261209)
SIZE = 2048
STEPS = 6


@hawk.kernel
def coupledPair(x: Scalar, y: Mutable[Scalar]):
    first = x
    second = 1.0
    for step in range(STEPS):
        first, second = second, first + second
    y = first


if __name__ == "__main__":
    print(common.digest_line(out, "coupledPair", coupledPair))
    x = RNG.uniform(0.0, 1.0, SIZE)
    y = np.zeros(SIZE)
    hawk.deploy(common.raised(out, "coupledPair"), targets=("host",))(x, y)               # the plane written is the array given
    first, second = x.copy(), np.ones(SIZE)
    for _ in range(STEPS):
        first, second = second, first + second
    print(common.within("coupledPair", out, y, first, np.abs(second)))
