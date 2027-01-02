"""The zero-edge kernels (a lookup plane and a group's scratch plane read under `aether::edge::zero`),
raised by the driver, against hawk. The scratch twin is hawk's own `t.at(place, edge="zero")`; hawk
states a table read only as clamped or unchecked, so the table twin rebuilds the read with the IR
call hawk's own table reads use. The built units are checked on random inputs against NumPy (the
oracle: a masked fancy index, and a shift of each group of eight with a zero at its end)."""
import os
import pathlib

import numpy as np

import hawk
from hawk import Index, Mutable, Scalar, Table, _ir
from hawk.trace.value import Value, node_of

import ops_common as common

out = pathlib.Path(os.environ["AETHER_RAISE_TESTS"]) / "out" / "edge_zero_driver"
RNG = np.random.default_rng(20261207)
SIZE = 256
LENGTH = 16
SAMPLES = 8


@hawk.kernel
def tableZero(row: Index, table: Table[Scalar], y: Mutable[Scalar]):
    node = node_of(table.at(row))
    y = Value(_ir.make_node("At", _ir.type_of(node), list(node.operands), edge="zero"))


@hawk.kernel
def groupZero(x: Scalar, y: Mutable[Scalar]):
    with hawk.group(lanes=SAMPLES) as g:
        t = g.scratch("t", Scalar)
        t[g.rank] = x
        g.barrier()
        y = t.at(g.rank + 1, edge="zero")


TWINS = {"tableZero": tableZero, "groupZero": groupZero}


def values_checks() -> list[str]:
    """The built units on random inputs, against NumPy."""
    row = RNG.integers(-LENGTH, 2 * LENGTH, SIZE, dtype=np.int32)
    table = RNG.normal(size=LENGTH)
    y = np.zeros(SIZE)
    hawk.deploy(common.raised(out, "tableZero"), targets=("host",))(row, table, y)                   # the plane written is the array given
    inside = (row >= 0) & (row < LENGTH)
    want = np.where(inside, table[np.clip(row, 0, LENGTH - 1)], 0.0)
    lines = [f"tableZero: {'equal to' if np.array_equal(y, want) else 'DIFFERENT from'} the reference"]

    x = RNG.normal(size=SIZE)
    y = np.zeros(SIZE)
    hawk.deploy(common.raised(out, "groupZero"), targets=("host",))(x, y)
    groups = x.reshape(-1, SAMPLES)
    want = np.concatenate([groups[:, 1:], np.zeros((len(groups), 1))], axis=1).ravel()
    lines.append(f"groupZero: {'equal to' if np.array_equal(y, want) else 'DIFFERENT from'} the reference")
    return lines


if __name__ == "__main__":
    for name, twin in TWINS.items():
        print(common.digest_line(out, name, twin))
    print("\n".join(values_checks()))
