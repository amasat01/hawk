"""The edge-rule kernel (a lookup plane read under `aether::edge::clamp`, `wrap` and `unchecked`, and
asked for its extent), raised by the driver, against hawk. The twin is a hawk-authored kernel: hawk
states the clamped read itself (`table.at(i)`), and has no spelling for a wrapped read, an unchecked
read of a plane with a runtime extent or the extent as a value, so the twin makes those nodes with the
IR calls that hawk's own table reads use. The built unit is checked on random inputs against a NumPy
reference stated here (the oracle: fancy indexing with `np.clip` and the modulus)."""
import os
import pathlib

import numpy as np

import hawk
from hawk import Index, Mutable, Scalar, Table, _ir
from hawk.trace.value import Value, node_of

import ops_common as common

out = pathlib.Path(os.environ["AETHER_RAISE_TESTS"]) / "out" / "edges_driver"
RNG = np.random.default_rng(20261206)
SIZE = 256
LENGTH = 16


def under(read, edge: str) -> Value:
    """The table read `read` again, under the edge rule `edge`."""
    node = node_of(read)
    return Value(_ir.make_node("At", _ir.type_of(node), list(node.operands), edge=edge))


@hawk.kernel
def tableEdges(row: Index, inside: Index, table: Table[Scalar], clamped: Mutable[Scalar], wrapped: Mutable[Scalar],
               raw: Mutable[Scalar], size: Mutable[Index]):
    clamped = table.at(row)
    wrapped = under(table.at(row + 1), "wrap")
    raw = under(table.at(inside), "unchecked")
    size = Value(_ir.make_node("AxisExtent", _ir.TensorType((), "i32"), [table.leaf], axis=0))


TWINS = {"tableEdges": tableEdges}


def reference(row, inside, table):
    """What the kernel must write (the oracle: fancy indexing with `np.clip` and the modulus): the
    table read at `row` clamped, at `row + 1` wrapped and at `inside` as given, and the table's length."""
    length = len(table)
    return table[np.clip(row, 0, length - 1)], table[(row + 1) % length], table[inside], length


def values_checks() -> list[str]:
    """The built unit on random inputs, against NumPy."""
    row = RNG.integers(-LENGTH, 2 * LENGTH, SIZE, dtype=np.int32)
    inside = RNG.integers(0, LENGTH, SIZE, dtype=np.int32)
    table = RNG.normal(size=LENGTH)
    clamped, wrapped, raw = (np.zeros(SIZE) for _ in range(3))
    size = np.zeros(SIZE, dtype=np.int32)
    hawk.deploy(common.raised(out, "tableEdges"), targets=("host",))(row, inside, table, clamped, wrapped, raw, size)   # planes written are the arrays given
    want_clamped, want_wrapped, want_raw, length = reference(row, inside, table)
    same = (np.array_equal(clamped, want_clamped) and np.array_equal(wrapped, want_wrapped)
            and np.array_equal(raw, want_raw) and np.all(size == length))
    return [f"tableEdges: {'equal to' if same else 'DIFFERENT from'} the reference"]


if __name__ == "__main__":
    for name, twin in TWINS.items():
        print(common.digest_line(out, name, twin))
    print("\n".join(values_checks()))
