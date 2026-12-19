"""The kernels the author writer wrote, run natively, against NumPy (the oracle: `np.clip` and the
modulus on the table). Reads what round_trip_native.cpp printed: every output must equal the table
read the rule names, so a clamped read that the native build did not clamp shows as a difference."""
import sys

import numpy as np

from edge_native_check import read


def main(path: str) -> None:
    """Print one line per kernel: whether its native outputs equal the reference."""
    out = read(path)
    row, inside, table = out["row"].astype(int), out["inside"].astype(int), out["table"]
    last = len(table) - 1
    want_gathered = table[np.clip(row, 0, last)] + table[np.clip(row + 1, 0, last)]
    same = np.array_equal(out["gathered"], want_gathered)
    print(f"gather written natively: {'equal to' if same else 'DIFFERENT from'} the reference")
    same = (np.array_equal(out["clamped"], table[np.clip(row, 0, last)])
            and np.array_equal(out["wrapped"], table[(row + 1) % len(table)])
            and np.array_equal(out["raw"], table[inside]))
    print(f"tableEdges written natively: {'equal to' if same else 'DIFFERENT from'} the reference")


if __name__ == "__main__":
    main(sys.argv[1])
