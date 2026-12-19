"""The edge-rule kernel run natively, against the reference of edge_check.py.

Reads what edges_native.cpp printed (each input and output array, one line each) and compares every
output with the reference computed from the inputs alone: the reads are of one table, so each must be
equal to it."""
import sys

import numpy as np

from edge_check import reference


def read(path: str) -> dict:
    """The arrays of the program's output, by name."""
    arrays = {}
    for line in open(path).read().splitlines():
        name, count, *values = line.split()
        assert int(count) == len(values), f"{name}: {count} values announced, {len(values)} found"
        arrays[name] = np.array([float(v) for v in values])
    return arrays


def main(path: str) -> None:
    """Print one line: whether the native outputs equal the reference."""
    out = read(path)
    want_clamped, want_wrapped, want_raw, length = reference(out["row"].astype(int), out["inside"].astype(int), out["table"])
    same = (np.array_equal(out["clamped"], want_clamped) and np.array_equal(out["wrapped"], want_wrapped)
            and np.array_equal(out["raw"], want_raw) and np.all(out["size"] == length))
    print(f"tableEdges native: {'equal to' if same else 'DIFFERENT from'} the reference")


if __name__ == "__main__":
    main(sys.argv[1])
