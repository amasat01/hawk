"""The kernels on traced integers and on a choice between plain literals, raised by the driver, with the built
unit run on random inputs against NumPy (the oracle: integer arithmetic and `np.where`). Both results are
exact, so they must be equal."""
import hawk
import os
import pathlib

import numpy as np

import ops_common as common

out = pathlib.Path(os.environ["AETHER_RAISE_TESTS"]) / "out" / "traced_values_driver"
RNG = np.random.default_rng(20261212)
SIZE = 512

if __name__ == "__main__":
    count = RNG.integers(-20, 20, SIZE).astype(np.int32)
    got = np.zeros(SIZE)
    hawk.deploy(common.raised(out, "integerCombination"), targets=("host",))(count=count, out=got)
    n = count.astype(np.int64)
    same = np.array_equal(got, (2 * n + n * 3 + (n - 1) + (10 - n) + (-n)).astype(float))
    print(f"integerCombination: {'equal to' if same else 'DIFFERENT from'} NumPy")
    x = RNG.uniform(-1.0, 1.0, SIZE)
    got = np.zeros(SIZE)
    hawk.deploy(common.raised(out, "literalChoice"), targets=("host",))(x=x, out=got)
    same = np.array_equal(got, np.where(x > 0.0, 1.0, 0.0))
    print(f"literalChoice: {'equal to' if same else 'DIFFERENT from'} NumPy")
