"""The accumulating kernels (`+=` and `-=` on a written scalar, on a plane of scalars and on a plane of
3-vectors), raised by the driver, against hawk. The twins are hawk-authored `y += ...`. The built unit
runs on a plane that already holds values and is checked against NumPy (the oracle: the starting plane
plus the terms), within the bound `ulp.bound` derives from the kernel's IR."""

import os
import pathlib

import numpy as np

import hawk
from hawk import Mutable, Param, Scalar, Vector

import ops_common as common

out = pathlib.Path(os.environ["AETHER_RAISE_TESTS"]) / "out" / "accumulate_driver"
RNG = np.random.default_rng(20261210)
SIZE = 1024
GAIN = 1.7


@hawk.kernel
def accumulateScalar(x: Scalar, gain: Param, y: Mutable[Scalar]):
    y += gain * x


@hawk.kernel
def accumulateOnPlane(x: Scalar, gain: Param, y: Mutable[Scalar]):
    y += gain * x
    y -= 0.5 * x


@hawk.kernel
def accumulateVector(a: Vector[3], gain: Param, y: Mutable[Vector[3]]):
    y += gain * a


TWINS = {
    "accumulateScalar": accumulateScalar,
    "accumulateOnPlane": accumulateOnPlane,
    "accumulateVector": accumulateVector,
}

if __name__ == "__main__":
    for name, twin in TWINS.items():
        print(common.digest_line(out, name, twin))
    x = RNG.uniform(-2.0, 2.0, SIZE)
    start = RNG.uniform(-2.0, 2.0, SIZE)
    y = start.copy()
    hawk.deploy(common.raised(out, "accumulateScalar"), targets=("host",))(x=x, gain=GAIN, y=y)
    print(
        common.within(
            "accumulateScalar",
            out,
            y,
            start + GAIN * x,
            np.abs(start) + np.abs(GAIN * x),
        )
    )
    y = start.copy()
    hawk.deploy(common.raised(out, "accumulateOnPlane"), targets=("host",))(x=x, gain=GAIN, y=y)
    print(
        common.within(
            "accumulateOnPlane",
            out,
            y,
            start + GAIN * x - 0.5 * x,
            np.abs(start) + np.abs(GAIN * x) + np.abs(0.5 * x),
        )
    )
    a = RNG.uniform(-2.0, 2.0, (3, SIZE))
    start3 = RNG.uniform(-2.0, 2.0, (3, SIZE))
    y3 = start3.copy()
    hawk.deploy(common.raised(out, "accumulateVector"), targets=("host",))(a=a, gain=GAIN, y=y3)
    print(
        common.within(
            "accumulateVector",
            out,
            y3,
            start3 + GAIN * a,
            np.abs(start3) + np.abs(GAIN * a),
        )
    )
