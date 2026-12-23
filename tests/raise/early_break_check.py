"""Loops that end early by `if (condition) break;`, raised by the driver.
Each has the digest of the hawk-authored loop with one `break`, and each built unit is checked on random inputs
against a NumPy loop (the oracle), within the bound `ulp.bound` derives from the kernel's IR."""
import os
import pathlib

import numpy as np

import hawk
from hawk import Mutable, Scalar

import ops_common as common

out = pathlib.Path(os.environ["AETHER_RAISE_TESTS"]) / "out" / "early_break_driver"
RNG = np.random.default_rng(20261212)
SIZE = 2048
CAP = 5


@hawk.kernel
def breakAtTop(x: Scalar, count: Scalar, y: Mutable[Scalar]):
    total = 0.0
    term = 1.0
    for n in range(CAP):
        if n >= count:
            break
        term = term * x
        total = total + term * (n + 1.0)
    y = total


@hawk.kernel
def breakInTheMiddle(x: Scalar, limit: Scalar, y: Mutable[Scalar]):
    total = 0.0
    term = 1.0
    late = 0.0
    for n in range(CAP):
        term = term * x
        total = total + term
        if total > limit:
            break
        late = late + total * (n + 1.0)
    y = total + 0.5 * late


@hawk.kernel
def breakInAnInnerLoop(x: Scalar, count: Scalar, y: Mutable[Scalar]):
    total = 0.0
    for n in range(CAP):
        if n >= count:
            break
        row = 0.0
        for k in range(CAP):
            row = row + x * (k + 1.0)
            if k >= n:
                break
            row = row + 0.5
        total = total + row
    y = total


def at_top(x, count):
    """NumPy loop, one sample at a time: the turns whose index is below `count` run."""
    total, term, scale = np.zeros_like(x), np.ones_like(x), np.zeros_like(x)
    for n in range(CAP):
        run = n < count
        term = np.where(run, term * x, term)
        total = np.where(run, total + term * (n + 1.0), total)
        scale = np.where(run, scale + np.abs(term) * (n + 1.0), scale)
    return total, scale


def in_the_middle(x, limit):
    """NumPy loop: a sample that passes `limit` stops adding to `late` from that turn on."""
    total, term, late = np.zeros_like(x), np.ones_like(x), np.zeros_like(x)
    going, scale = np.ones(x.shape, bool), np.zeros_like(x)
    for n in range(CAP):
        term = np.where(going, term * x, term)
        total = np.where(going, total + term, total)
        going = going & ~(total > limit)
        late = np.where(going, late + total * (n + 1.0), late)
        scale = scale + np.abs(total) * (n + 1.0)
    return total + 0.5 * late, scale


def in_an_inner_loop(x, count):
    """Closed form: turn n of the outer loop adds x (n + 1)(n + 2) / 2 + n / 2."""
    total, scale = np.zeros_like(x), np.zeros_like(x)
    for n in range(CAP):
        run = n < count
        row = x * (n + 1) * (n + 2) / 2 + n / 2
        total = np.where(run, total + row, total)
        scale = np.where(run, scale + np.abs(row), scale)
    return total, scale


if __name__ == "__main__":
    rows = {
        "breakAtTop": (breakAtTop, at_top, RNG.uniform(0.2, 1.4, SIZE), RNG.uniform(-0.5, 7.0, SIZE)),
        "breakInTheMiddle": (breakInTheMiddle, in_the_middle, RNG.uniform(0.2, 1.4, SIZE), RNG.uniform(0.5, 9.0, SIZE)),
        "breakInAnInnerLoop": (breakInAnInnerLoop, in_an_inner_loop, RNG.uniform(0.2, 1.4, SIZE), RNG.uniform(-0.5, 7.0, SIZE)),
    }
    for name, (twin, reference, x, other) in rows.items():
        print(common.digest_line(out, name, twin))
        want, scale = reference(x, other)
        y = np.zeros(SIZE)
        hawk.deploy(common.raised(out, name), targets=("host",))(x, other, y)
        print(common.within(name, out, y, want, scale))
