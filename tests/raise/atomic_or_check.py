"""The atomic-or kernel (the library's `orAt` on the slot of a plane), raised by the driver, against
hawk: the digest of the raised kernel and of its hawk-authored twin, and the built unit on random
inputs against `np.bitwise_or.at` (the oracle; an or does not depend on the order samples arrive in)."""
import os
import pathlib

import numpy as np

import hawk
import hawk.math
from hawk import Index, Int32, WideOut

import ops_common as common

out = pathlib.Path(os.environ["AETHER_RAISE_TESTS"]) / "out" / "atomic_or_driver"
RNG = np.random.default_rng(20261206)
SIZE = 512
SLOTS = 8


@hawk.kernel
def atomicOr(slot: Index, bits: Index, flags: WideOut[Int32]):
    hawk.scatter(flags, edge="unchecked")[slot] |= hawk.math.int32(bits)


if __name__ == "__main__":
    print(common.digest_line(out, "atomicOr", atomicOr))
    slot = RNG.integers(0, SLOTS, SIZE, dtype=np.int32)
    bits = RNG.integers(0, 2**31 - 1, SIZE, dtype=np.int32)
    held = RNG.integers(0, 2**31 - 1, SLOTS, dtype=np.int32)
    want = held.copy()
    np.bitwise_or.at(want, slot, bits)
    hawk.deploy(common.raised(out, "atomicOr"), targets=("host",))(slot, bits, held)
    print(f"atomicOr: {'equal to' if np.array_equal(held, want) else 'DIFFERENT from'} the reference")
