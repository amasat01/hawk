"""The loop-store kernel (a bounded loop whose body folds into planes by key, with the atomic minimum
and maximum), raised by the driver, against hawk. The twin is a hawk-authored `for` over a
compile-time range whose body scatters, which hawk runs once per trip. The built unit is checked on
random inputs against NumPy (the oracle: `np.minimum.at` and `np.maximum.at` over each trip's slots)."""
import os
import pathlib

import numpy as np

import hawk
from hawk import Index, Scalar, WideOut

import ops_common as common

out = pathlib.Path(os.environ["AETHER_RAISE_TESTS"]) / "out" / "loop_stores_driver"
RNG = np.random.default_rng(20261208)
SIZE = 512
SLOTS = 8
TRIPS = 3


@hawk.kernel
def loopStores(slot: Index, value: Scalar, lowest: WideOut[Scalar], highest: WideOut[Scalar]):
    for step in range(TRIPS):
        hawk.scatter(lowest, edge="unchecked")[slot + step].min(value)
        hawk.scatter(highest, edge="unchecked")[slot + step].max(value)


if __name__ == "__main__":
    print(common.digest_line(out, "loopStores", loopStores))
    slot = RNG.integers(0, SLOTS, SIZE, dtype=np.int32)
    value = RNG.normal(size=SIZE)
    lowest, highest = RNG.normal(size=SLOTS + TRIPS), RNG.normal(size=SLOTS + TRIPS)
    want_low, want_high = lowest.copy(), highest.copy()
    for step in range(TRIPS):
        np.minimum.at(want_low, slot + step, value)
        np.maximum.at(want_high, slot + step, value)
    hawk.deploy(common.raised(out, "loopStores"), targets=("host",))(slot, value, lowest, highest)       # the planes it writes are the arrays given
    same = np.array_equal(lowest, want_low) and np.array_equal(highest, want_high)
    print(f"loopStores: {'equal to' if same else 'DIFFERENT from'} the reference")
