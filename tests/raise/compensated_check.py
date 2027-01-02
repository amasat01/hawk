"""Compensated sums carried across the turns of a bounded loop, raised by the driver and built through hawk.

Two tables of terms are summed: `SMALL` (one, then thirty of 1e-16, each below half a unit in the last place of
the running sum) and `CANCEL` (one, ten of 1e-16, then 1e16, one and -1e16). The oracle is `math.fsum`, the
exactly rounded sum. A compensated kernel must be within the bound of its algorithm; the plain running sum must
be OUTSIDE the same bound, so a compensation folded away by the raise or the build would turn a line red:
  - the library's error-free sum and Neumaier's loop (both gather each rounding error exactly):
    u|S| + gamma_(n-1)^2 sum|x|, with u = 2^-53 and gamma_k = k u / (1 - k u) (Ogita, Rump and Oishi);
  - Kahan's loop: (2u + 4 n u^2) sum|x| (Higham), used on `SMALL` where no term exceeds the running sum."""
import hawk
import math
import os
import pathlib

import numpy as np

import ops_common as common

out = pathlib.Path(os.environ["AETHER_RAISE_TESTS"]) / "out" / "compensated_driver"
SIZE = 64
COUNT = 32
U = 2.0**-53
SMALL = np.array([1.0] + [1e-16] * 30 + [0.0] * (COUNT - 31))
CANCEL = np.array([1.0] + [1e-16] * 10 + [1e16, 1.0, -1e16] + [0.0] * (COUNT - 14))


def sum_two_bound(terms: np.ndarray, exact: float) -> float:
    """The bound of an error-free summation of `terms` whose exact sum is `exact`."""
    gamma = (COUNT - 1) * U / (1.0 - (COUNT - 1) * U)
    return U * abs(exact) + gamma**2 * float(np.sum(np.abs(terms)))


def kahan_bound(terms: np.ndarray) -> float:
    """The bound of Kahan's loop over `terms`."""
    return (2.0 * U + 4.0 * COUNT * U**2) * float(np.sum(np.abs(terms)))


def run(name: str, terms: np.ndarray) -> float:
    """The worst difference from `math.fsum` of the kernel `name` on `terms`, started from zero."""
    got = np.zeros(SIZE)
    hawk.deploy(common.raised(out, name), targets=("host",))(np.zeros(SIZE), terms, got)
    return float(np.max(np.abs(got - math.fsum(terms))))


def line(name: str, table: str, terms: np.ndarray, bound: float, compensated: bool) -> str:
    """One report line: the worst difference against the bound, and which side of it it must be on."""
    worst = run(name, terms)
    inside = worst <= bound
    verdict = "within the bound" if compensated else "worse than the bound"
    state = verdict if inside == compensated else "WRONG SIDE of the bound"
    return f"{name} on {table}: worst difference {worst:.3g}, bound {bound:.3g}: {state}"


if __name__ == "__main__":
    for table, terms in (("SMALL", SMALL), ("CANCEL", CANCEL)):
        print(line("plainSum", table, terms, sum_two_bound(terms, math.fsum(terms)), False))
    exact = math.fsum(CANCEL)
    print(line("libraryCompensated", "CANCEL", CANCEL, sum_two_bound(CANCEL, exact), True))
    print(line("neumaierSum", "CANCEL", CANCEL, sum_two_bound(CANCEL, exact), True))
    print(line("libraryCompensated", "SMALL", SMALL, sum_two_bound(SMALL, math.fsum(SMALL)), True))
    print(line("kahanSum", "SMALL", SMALL, kahan_bound(SMALL), True))
