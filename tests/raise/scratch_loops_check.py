"""Recurrences in counted loops: over a scratch array of traced values (the three-term Legendre recurrence,
the powers, a triangle filled and summed by nested loops) and over plain numbers (a product and a two-term
recurrence the loop moves each turn, which a trial run of the body must not move), raised by the driver; the built unit is checked against NumPy's Legendre and power functions (the
oracle) within the bound `ulp.bound` derives from the kernel's IR."""
import hawk
import os
import pathlib

import numpy as np
from numpy.polynomial import legendre

import ops_common as common

out = pathlib.Path(os.environ["AETHER_RAISE_TESTS"]) / "out" / "scratch_loops_driver"
RNG = np.random.default_rng(20261213)
SIZE = 512

if __name__ == "__main__":
    x = RNG.uniform(-1.0, 1.0, SIZE)
    got = np.zeros(SIZE)
    hawk.deploy(common.raised(out, "legendreFive"), targets=("host",))(x=x, y=got)
    want = legendre.legval(x, [0, 0, 0, 0, 0, 1])
    print(common.within("legendreFive", out, got, want, np.full(SIZE, 8.0)))
    got = np.zeros(SIZE)
    hawk.deploy(common.raised(out, "powerFive"), targets=("host",))(x=x, y=got)
    print(common.within("powerFive", out, got, x * x * x * x * x, np.full(SIZE, 8.0)))
    behind, ahead = 1.0, 0.3
    for n in range(1, 6):
        behind, ahead = ahead, ((2 * n + 1) * 0.3 * ahead - n * behind) / (n + 1)
    for name, factor in (("plainProduct", 120.0), ("plainRecurrence", ahead)):
        got = np.zeros(SIZE)
        hawk.deploy(common.raised(out, name), targets=("host",))(x=x, y=got)
        print(common.within(name, out, got, x * factor, np.full(SIZE, 200.0)))
    v = np.zeros((SIZE, 5, 5))
    for m in range(4):
        v[:, m, m] = x * (m + 1)
        for n in range(m + 1, 5):
            v[:, n, m] = v[:, n - 1, m] * x + 1.0
    got = np.zeros(SIZE)
    hawk.deploy(common.raised(out, "triangleFill"), targets=("host",))(x=x, y=got)
    print(common.within("triangleFill", out, got, v[:, 4, 3], np.full(SIZE, 8.0)))
    got = np.zeros(SIZE)
    hawk.deploy(common.raised(out, "triangleSum"), targets=("host",))(x=x, y=got)
    want = sum(v[:, n, m] for m in range(4) for n in range(m, 5))
    print(common.within("triangleSum", out, got, want, np.full(SIZE, 40.0)))
