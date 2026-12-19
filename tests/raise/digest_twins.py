"""The eleven raised kernels against hawk-authored twins: the digest of the canonical form of the
raised kernel equals the digest of the same kernel written in hawk, whatever order the nodes were recorded in."""
import os
import pathlib

import hawk
from hawk import Mutable, Param, Scalar, _ir
import hawk.math as m

import raised_kernels

out = pathlib.Path(os.environ["AETHER_RAISE_TESTS"]) / "out"


@hawk.kernel
def drag(v: Scalar, cd: Param, out: Mutable[Scalar]):
    out = -cd * v * m.abs(v)


@hawk.kernel
def clip(v: Scalar, lim: Param, y: Mutable[Scalar]):
    r = v * 2.0
    if v > lim:
        r = lim + m.sqrt(v - lim)
    y = r


@hawk.kernel
def band(v: Scalar, w: Param, y: Mutable[Scalar]):
    if v > w:
        y = v - w
    elif -v > w:
        y = v + w
    else:
        y = 0.0


@hawk.kernel
def sides(v: Scalar, y: Mutable[Scalar]):
    if v > 1.0:
        y = v * v
    else:
        y = m.sqrt(v)


@hawk.kernel
def horner(v: Scalar, y: Mutable[Scalar]):
    acc = 0.0
    acc = acc * v + 0.5
    acc = acc * v + -1.25
    acc = acc * v + 2.0
    acc = acc * v + 0.75
    y = acc


@hawk.kernel
def flagged(v: Scalar, y: Mutable[Scalar]):
    y = v * 2.0


@hawk.kernel
def newton(v: Scalar, x: Mutable[Scalar]):
    root = v
    for i in range(8):
        root = 0.5 * (root + v / root)
        if m.abs(root * root - v) < 1e-12:
            break
    x = root


@hawk.kernel
def wave(v: Scalar, k: Param, y: Mutable[Scalar]):
    r = m.hypot(v, k)
    y = m.sinh(v) * m.atan2(v, k) + m.fmod(r, 1.5) + m.cbrt(r * r)


TWINS = {"drag": drag, "clip": clip, "band": band, "sides": sides, "horner": horner, "flagged": flagged, "newton": newton, "wave": wave}

if __name__ == "__main__":
    for name, twin in TWINS.items():
        mine = _ir.digest(raised_kernels.raised(name).walk)
        print(f"digest {name} {mine} equal {mine == _ir.digest(twin.walk)}")
