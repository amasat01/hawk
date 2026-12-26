"""The kernel that reads its loop index beside a traced real (a product, a sum, a conversion to a real and the exponent of a
power), and the kernel that compares its index held in an `aether::Int`, raised by the driver, against hawk. The twin is the hawk-authored kernel with the same loop: the digest of both
must be equal, so the raised loop is one loop, as hawk records it. The built unit is checked against NumPy (the oracle:
the sum written out over n)."""
import os
import pathlib

import numpy as np

import hawk
import hawk.math as m
from hawk import Mutable, Scalar

import ops_common as common

out = pathlib.Path(os.environ["AETHER_RAISE_TESTS"]) / "out" / "index_driver"
RNG = np.random.default_rng(20261210)
SAMPLES = 24


@hawk.kernel
def indexBesideReal(x: Scalar, y: Mutable[Scalar]):
    total = 0.0
    for n in range(5):
        total = total + (n * x - m.floating(n) + (x + n) * 0.5) * m.pow(x, n)
    y = total


@hawk.kernel
def indexCompared(x: Scalar, y: Mutable[Scalar]):
    total = 0.0
    for n in range(5):
        weight = x * x
        if n >= 2:
            weight = weight + x
        total = total + weight
    y = total


def values_checks() -> list[str]:
    """The built unit on random inputs of both signs and zero, against NumPy."""
    x = np.concatenate([RNG.uniform(-2.0, 2.0, SAMPLES - 1), [0.0]])
    got = np.zeros(SAMPLES)
    hawk.deploy(common.raised(out, "indexBesideReal"), targets=("host",))(x, got)
    n = np.arange(5)[None]
    terms = (n * x[:, None] - n + (x[:, None] + n) / 2.0) * x[:, None] ** n
    want = terms.sum(axis=1)
    # Five terms of a few operations each, a power and four more: a relative bound on the sum of the magnitudes.
    bound = 40 * np.finfo(np.float64).eps * np.abs(terms).sum(axis=1)
    worst = float(np.max(np.abs(got - want) - bound))
    lines = [f"indexBesideReal: {'within the bound' if worst <= 0 else 'OUTSIDE the bound'} of the reference"]
    compared = np.zeros(SAMPLES)
    hawk.deploy(common.raised(out, "indexCompared"), targets=("host",))(x, compared)
    want = 5 * x * x + 3 * x
    same = bool(np.all(np.abs(compared - want) <= 8 * np.finfo(np.float64).eps * (5 * x * x + 3 * np.abs(x))))
    lines.append(f"indexCompared: {'within the bound' if same else 'OUTSIDE the bound'} of the reference")
    return lines


if __name__ == "__main__":
    print(common.digest_line(out, "indexBesideReal", indexBesideReal))
    print(common.digest_line(out, "indexCompared", indexCompared))
    print("\n".join(values_checks()))
