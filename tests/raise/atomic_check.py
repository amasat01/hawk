"""The atomic-update kernels (the library's `minAt`, `maxAt`, `exchangeAt`, `compareExchangeAt` and
`fetchAddAt` on the slot of a plane), raised by the driver, against hawk. For each kernel: a hawk-authored
twin and the digest of both, and the built unit on random inputs against a NumPy reference stated here
(the oracle: `np.minimum.at` and `np.maximum.at` for the folds, which do not depend on the order samples
arrive in; for the updates that return the old value, one sample per slot, where the old value is the
value the slot started with and every result is determined)."""
import os
import pathlib

import numpy as np

import hawk
import hawk.math
from hawk import Index, Int32, Mutable, Scalar, WideOut

import ops_common as common

out = pathlib.Path(os.environ["AETHER_RAISE_TESTS"]) / "out" / "atomics_driver"
RNG = np.random.default_rng(20261205)
SIZE = 512
SLOTS = 8


@hawk.kernel
def atomicFolds(slot: Index, value: Scalar, lowest: WideOut[Scalar], highest: WideOut[Scalar]):
    hawk.scatter(lowest, edge="unchecked")[slot].min(value)
    hawk.scatter(highest, edge="unchecked")[slot].max(value)


@hawk.kernel
def atomicOld(slot: Index, value: Scalar, other: Scalar, swapped: WideOut[Scalar], claimed: WideOut[Scalar],
              ticket: WideOut[Scalar], seen: Mutable[Scalar]):
    first = hawk.scatter(swapped, edge="unchecked")[slot].exchange(value)
    second = hawk.scatter(claimed, edge="unchecked")[slot].compare_exchange(value, other)
    third = hawk.scatter(ticket, edge="unchecked")[slot].add(value, old=True)
    seen = first + second + third


@hawk.kernel
def atomicBits(slot: Index, bits: Index, kept: WideOut[Int32], flipped: WideOut[Int32]):
    hawk.scatter(kept, edge="unchecked")[slot].and_(hawk.math.int32(bits))
    hawk.scatter(flipped, edge="unchecked")[slot].xor(hawk.math.int32(bits))


TWINS = {k.name: k for k in (atomicFolds, atomicOld, atomicBits)}


def values_checks() -> list[str]:
    """The built units on random inputs, against NumPy."""
    lines = []
    slot = RNG.integers(0, SLOTS, SIZE, dtype=np.int32)
    value = RNG.normal(size=SIZE)
    lowest, highest = RNG.normal(size=SLOTS), RNG.normal(size=SLOTS)
    want_low, want_high = lowest.copy(), highest.copy()
    np.minimum.at(want_low, slot, value)
    np.maximum.at(want_high, slot, value)
    hawk.deploy(common.raised(out, "atomicFolds"), targets=("host",))(slot, value, lowest, highest)       # the planes it writes are the arrays given
    same = np.array_equal(lowest, want_low) and np.array_equal(highest, want_high)
    lines.append(f"atomicFolds: {'equal to' if same else 'DIFFERENT from'} the reference")

    slot = RNG.permutation(SIZE).astype(np.int32)
    value, other = RNG.normal(size=SIZE), RNG.normal(size=SIZE)
    swapped, claimed, ticket = (RNG.normal(size=SIZE) for _ in range(3))
    claimed[::2] = value[np.argsort(slot)][::2]          # half of the slots hold the value the sample expects
    start = (swapped.copy(), claimed.copy(), ticket.copy())
    seen = np.zeros(SIZE)
    hawk.deploy(common.raised(out, "atomicOld"), targets=("host",))(slot, value, other, swapped, claimed, ticket, seen)
    at = slot
    want_swapped = np.empty(SIZE)
    want_swapped[at] = value
    want_claimed = start[1].copy()
    won = start[1][at] == value
    want_claimed[at] = np.where(won, other, start[1][at])
    want_ticket = start[2].copy()
    want_ticket[at] = start[2][at] + value
    want_seen = start[0][at] + start[1][at] + start[2][at]
    same = (np.array_equal(swapped, want_swapped) and np.array_equal(claimed, want_claimed)
            and np.array_equal(ticket, want_ticket) and np.array_equal(seen, want_seen))
    lines.append(f"atomicOld: {'equal to' if same else 'DIFFERENT from'} the reference")

    slot = RNG.integers(0, SLOTS, SIZE, dtype=np.int32)
    bits = RNG.integers(0, 2**31 - 1, SIZE, dtype=np.int32)
    kept, flipped = RNG.integers(0, 2**31 - 1, SLOTS, dtype=np.int32), RNG.integers(0, 2**31 - 1, SLOTS, dtype=np.int32)
    want_kept, want_flipped = kept.copy(), flipped.copy()
    np.bitwise_and.at(want_kept, slot, bits)
    np.bitwise_xor.at(want_flipped, slot, bits)
    hawk.deploy(common.raised(out, "atomicBits"), targets=("host",))(slot, bits, kept, flipped)
    same = np.array_equal(kept, want_kept) and np.array_equal(flipped, want_flipped)
    lines.append(f"atomicBits: {'equal to' if same else 'DIFFERENT from'} the reference")
    return lines


if __name__ == "__main__":
    for name, twin in TWINS.items():
        print(common.digest_line(out, name, twin))
    print("\n".join(values_checks()))
