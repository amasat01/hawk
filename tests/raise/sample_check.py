"""The sampled-read kernel (a lookup plane read at a real coordinate: linearly under the clamp, wrap and zero
edge rules, and at the nearest element), raised by the driver, against hawk. The twin is the hawk-authored kernel
that states the same reads with `table.sample`. The built unit and the native run are checked against NumPy
(the oracle: `np.interp` clamped, with a period for the wrap and with zero neighbours for the zero rule; the
nearest element is `floor(x + 0.5)` clipped into the table). A second kernel reads the table at the whole index
of the position, `aether::Int(aether::math::floor(x))`, and at the next one; its twin states the whole index as
hawk's conversion of the floor to an `i32`, and its oracle is the difference of two NumPy gathers."""
import os
import pathlib
import sys

import numpy as np

import hawk
import hawk.math
from hawk import Mutable, Scalar, Table, _ir
from hawk.trace.value import Value, node_of

import ops_common as common

out = pathlib.Path(os.environ["AETHER_RAISE_TESTS"]) / "out" / "sample_driver"
RNG = np.random.default_rng(20261209)
LENGTH = 16


@hawk.kernel
def tableSample(position: Scalar, table: Table[Scalar], clamped: Mutable[Scalar], wrapped: Mutable[Scalar],
                zeroed: Mutable[Scalar], nearest: Mutable[Scalar]):
    clamped = table.sample(position, filter="linear", edge="clamp")
    wrapped = table.sample(position, filter="linear", edge="wrap")
    zeroed = table.sample(position, filter="linear", edge="zero")
    nearest = table.sample(position, filter="nearest", edge="clamp")


@hawk.kernel
def tableRise(position: Scalar, table: Table[Scalar], rise: Mutable[Scalar]):
    whole = Value(_ir.make("cast", (node_of(hawk.math.floor(position)),), "i32"))
    rise = table.at(whole + 1) - table.at(whole)


def rise_reference(position, table):
    """The rise over the cell of each position, from NumPy alone: two gathers clipped into the table."""
    cell = np.floor(position).astype(int)
    last = len(table) - 1
    return table[np.clip(cell + 1, 0, last)] - table[np.clip(cell, 0, last)]


def reference(position, table):
    """The four outputs of the kernel, from NumPy alone."""
    nodes = np.arange(len(table))
    padded = np.concatenate([[0.0], table, [0.0]])
    nearest = table[np.clip(np.floor(position + 0.5).astype(int), 0, len(table) - 1)]
    return (np.interp(position, nodes, table), np.interp(position, nodes, table, period=len(table)),
            np.interp(position, np.arange(-1, len(table) + 1), padded, left=0.0, right=0.0), nearest)


def positions() -> np.ndarray:
    """Random positions in and past the table, every node from two below it to two above, and the halves between."""
    nodes = np.arange(-2, LENGTH + 2)
    return np.concatenate([RNG.uniform(-4, LENGTH + 3, 200), nodes, nodes + 0.5])


def lines(got, position, table, directory) -> list[str]:
    """One line per output: the three interpolations within their bound, the nearest element equal."""
    names = ("clamped", "wrapped", "zeroed", "nearest")
    magnitude = np.max(np.abs(table))
    result = []
    for name, have, want in zip(names, got, reference(position, table)):
        if name == "nearest":
            result.append(f"tableSample {name}: {'equal to' if np.array_equal(have, want) else 'DIFFERENT from'} the reference")
        else:
            result.append(common.within("tableSample", directory, have, want, magnitude).replace(
                "tableSample:", f"tableSample {name}:"))
    return result


def rise_line(name, got, position, table) -> str:
    """The rise equals NumPy's: one subtraction of two table elements, the same on every target."""
    same = np.array_equal(got, rise_reference(position, table))
    return f"{name} rise: {'equal to' if same else 'DIFFERENT from'} the reference"


def values_checks() -> list[str]:
    """The built unit on the positions, against NumPy."""
    position, table = positions(), RNG.normal(size=LENGTH)
    outputs = [np.zeros_like(position) for _ in range(4)]
    hawk.deploy(common.raised(out, "tableSample"), targets=("host",))(position, table, *outputs)   # planes written are the arrays given
    rise = np.zeros_like(position)
    hawk.deploy(common.raised(out, "tableRise"), targets=("host",))(position, table, rise)
    return lines(outputs, position, table, out) + [rise_line("tableRise", rise, position, table)]


def native_checks(path: str) -> list[str]:
    """The native run, printed by sample_native.cpp, against NumPy."""
    arrays = {}
    for line in open(path).read().splitlines():
        name, count, *values = line.split()
        assert int(count) == len(values), f"{name}: {count} values announced, {len(values)} found"
        arrays[name] = np.array([float(v) for v in values])
    got = [arrays[name] for name in ("clamped", "wrapped", "zeroed", "nearest")]
    return [line.replace("tableSample", "tableSample native") for line in
            lines(got, arrays["position"], arrays["table"], out)] + [
        rise_line("tableRise native", arrays["rise"], arrays["position"], arrays["table"])]


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print("\n".join(native_checks(sys.argv[1])))
    else:
        print(common.digest_line(out, "tableSample", tableSample))
        print(common.digest_line(out, "tableRise", tableRise))
        print("\n".join(values_checks()))
