# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A compensated sum written by hand in a kernel loop keeps its compensation on the host build, on the C target and under
``jvp`` and ``vjp``.

The oracle is ``math.fsum``, the exactly rounded sum. A compensated loop must be within the bound of its algorithm and the plain
running sum over the same terms must be outside it, so a compensation folded away by any step turns a row red.
"""

from __future__ import annotations

import math

import _embedded as E
import _oracle as O
import numpy as np

import hawk
from hawk import Mutable, Scalar, Table, Vector
from hawk.diff import jvp, vjp
from hawk.embedded import export
from hawk.trace.kernel import Kernel

N = 8
COUNT = 32
U = 2.0**-53
#: One, then thirty terms each under half a unit in the last place of the running sum.
SMALL = np.array([1.0] + [1e-16] * 30 + [0.0] * (COUNT - 31))
#: A cancelling pair of 1e16 around a one, which Kahan's loop does not recover and Neumaier's does.
CANCEL = np.array([1.0] + [1e-16] * 10 + [1e16, 1.0, -1e16] + [0.0] * (COUNT - 14))


@hawk.kernel
def plain_sum(table: Table[Scalar], y: Mutable[Scalar]):
    total = 0.0
    for k in range(COUNT):
        total = total + table.at(k)
    y = total


@hawk.kernel
def kahan_sum(table: Table[Scalar], y: Mutable[Scalar]):
    total = 0.0
    lost = 0.0
    for k in range(COUNT):
        corrected = table.at(k) - lost
        grown = total + corrected
        lost = (grown - total) - corrected
        total = grown
    y = total


@hawk.kernel
def neumaier_sum(table: Table[Scalar], y: Mutable[Scalar]):
    total = 0.0
    lost = 0.0
    for k in range(COUNT):
        term = table.at(k)
        grown = total + term
        if hawk.math.abs(total) >= hawk.math.abs(term):
            lost = lost + ((total - grown) + term)
        else:
            lost = lost + ((term - grown) + total)
        total = grown
    y = total + lost


def kahan_bound(terms):
    """Higham's bound of Kahan's loop: (2u + 4 n u^2) sum |x|."""
    return (2.0 * U + 4.0 * COUNT * U**2) * float(np.sum(np.abs(terms)))


def neumaier_bound(terms):
    """The bound of an error-free summation (Ogita, Rump and Oishi): u |S| + gamma_(n-1)^2 sum |x|."""
    gamma = (COUNT - 1) * U / (1.0 - (COUNT - 1) * U)
    return U * abs(math.fsum(terms)) + gamma**2 * float(np.sum(np.abs(terms)))


CASES = (
    (kahan_sum, SMALL, kahan_bound(SMALL)),
    (neumaier_sum, SMALL, neumaier_bound(SMALL)),
    (neumaier_sum, CANCEL, neumaier_bound(CANCEL)),
)


def _worst(y, terms):
    return float(np.max(np.abs(np.asarray(y) - math.fsum(terms))))


def test_a_hand_written_compensated_loop_on_the_host_build_is_within_its_bound_and_the_plain_sum_is_not(tmp_path, cache_dir):
    kernels = [plain_sum, kahan_sum, neumaier_sum]
    hawk.build(kernels, tmp_path, targets=("host",), options={"host.profile": "native"}, cache_dir=cache_dir)
    for kernel, terms, bound in CASES:
        assert _worst(O.run(tmp_path, kernel.name, N, table=terms), terms) <= bound
        assert _worst(O.run(tmp_path, "plain_sum", N, table=terms), terms) > bound


def test_a_hand_written_compensated_loop_called_on_arrays_keeps_its_compensation_where_they_live(place):
    """The call runs the build of the arrays' own place, the card's through the device compiler with its default contraction
    on: a compensation folded away there turns the row red, and the plain sum over the same terms stays outside the bound."""
    for kernel, terms, bound in CASES:
        got = place.host(kernel(table=place.array(terms), y=place.zeros(N)))
        plain = place.host(plain_sum(table=place.array(terms), y=place.zeros(N)))
        assert _worst(got, terms) <= bound
        assert _worst(plain, terms) > bound


def test_the_same_loop_on_the_c_target_keeps_its_compensation(tmp_path, cache_dir):
    for kernel, terms, bound in (*CASES, (plain_sum, SMALL, -1.0)):
        art = export(kernel, tmp_path / kernel.name, cache_dir=cache_dir)
        status, held = E.run_c(art, tmp_path, N, lut_table=terms)
        assert status == 0
        if kernel is plain_sum:
            assert _worst(held["mut_y"], terms) > kahan_bound(terms)
        else:
            assert _worst(held["mut_y"], terms) <= bound
    plain = export(plain_sum, tmp_path / "plain_cancel", cache_dir=cache_dir)
    _, held = E.run_c(plain, tmp_path, N, lut_table=CANCEL)
    assert _worst(held["mut_y"], CANCEL) > neumaier_bound(CANCEL)


WEIGHTS = np.linspace(0.5, 2.0, 8)


@hawk.kernel
def weighted_kahan(x: Vector[8], w: Table[Scalar], y: Mutable[Scalar]):
    total = 0.0
    lost = 0.0
    for k in range(8):
        corrected = w.at(k) * x[k] - lost
        grown = total + corrected
        lost = (grown - total) - corrected
        total = grown
    y = total


def test_the_derivatives_of_the_compensated_loop_are_the_weights_within_the_rounding_of_the_loop():
    rng = np.random.default_rng(20261208)
    samples = 12  # a vector plane is component-major (8, samples); 12 is not 8, so no shape reads two ways
    x = rng.uniform(-1.0, 1.0, (8, samples))
    tangent = {"dot_x": rng.uniform(-1.0, 1.0, (8, samples))}
    cotangent = rng.uniform(-1.0, 1.0, samples)
    forward = Kernel("fwd", jvp(weighted_kahan, wrt=("x",)))(x=x, w=WEIGHTS, **tangent)
    reverse = Kernel("rev", vjp(weighted_kahan, wrt=("x",)))(w=WEIGHTS, bar_y=cotangent)
    # d sum / d x_k = w_k: the jvp is sum_k w_k dot_x_k and the vjp is bar_y w_k, each within the rounding of 8 products
    # and 8 additions of terms no larger than 2 * 1: 16 u * 16 as a generous count of roundings.
    bound = 16 * 2 * U * 16
    assert np.max(np.abs(forward - WEIGHTS @ tangent["dot_x"])) <= bound
    assert np.max(np.abs(reverse - WEIGHTS[:, None] * cotangent)) <= bound
