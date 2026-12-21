"""The scalar-call kernels (the library's math calls and integer helpers, written by the names the
writers emit), raised by the driver, against hawk. For each kernel: a hawk-authored twin and the digest
of both, and the built unit on random inputs against a NumPy reference stated here (the oracle: NumPy
and the standard library's math functions; integers follow the library's rules for a zero divisor and
for overflow: a zero divisor gives 0 and arithmetic wraps)."""
import math
import os
import pathlib

import numpy as np

import hawk
from hawk import Mutable, Param, Scalar, _ir
from hawk.trace.kernel import Kernel
from hawk.trace.value import _elementwise
import hawk.math as m

import ops_common as common

out = pathlib.Path(os.environ["AETHER_RAISE_TESTS"]) / "out" / "scalars_driver"
RNG = np.random.default_rng(20261204)
SIZE = 4096
erf, erfc = np.vectorize(math.erf), np.vectorize(math.erfc)


@hawk.kernel
def mathUnary(x: Scalar, y: Mutable[Scalar]):
    y = (m.sinh(x) + 2.0 * m.cosh(x) + 3.0 * m.tanh(x) + 4.0 * m.tan(x) + 5.0 * m.sin(x)
         + 6.0 * m.cos(x) + 7.0 * m.exp(x) + 8.0 * m.exp2(x) + 9.0 * m.expm1(x) + 10.0 * m.log(x)
         + 11.0 * m.log2(x) + 12.0 * m.log10(x) + 13.0 * m.log1p(x) + 14.0 * m.sqrt(x)
         + 15.0 * m.rsqrt(x) + 16.0 * m.cbrt(x) + 17.0 * m.asin(x) + 18.0 * m.acos(x)
         + 19.0 * m.atan(x) + 20.0 * m.asinh(x) + 21.0 * m.acosh(x + 1.0) + 22.0 * m.atanh(x)
         + 23.0 * m.erf(x) + 24.0 * m.erfc(x))


@hawk.kernel
def mathRounding(x: Scalar, y: Mutable[Scalar]):
    # the written call rounds halves away from zero, as C's round; hawk.round is NumPy's, halves to even, and hawk
    # names no call of C's meaning, so the twin states that node by its kind, as the integer twin states its nodes
    y = (m.floor(x) + 2.0 * m.ceil(x) + 3.0 * m.trunc(x) + 4.0 * _elementwise("round", x) + 5.0 * m.rint(x)
         + 6.0 * m.abs(x))


@hawk.kernel
def mathBinary(x: Scalar, k: Param, y: Mutable[Scalar]):
    y = (m.pow(x, k) + 2.0 * m.atan2(x, k) + 3.0 * m.hypot(x, k) + 4.0 * m.copysign(k - x, x - 1.0)
         + 5.0 * m.fmod(x, k) + 6.0 * m.remainder(x, k) + 7.0 * m.fdim(x, k) + 8.0 * m.fmin(x, k)
         + 9.0 * m.fmax(x, k) + 10.0 * m.fma(x, k, 1.0) + 11.0 * m.clip(x, -0.5, 0.5))


@hawk.kernel
def mathFlags(x: Scalar, y: Mutable[Scalar]):
    y = m.where(m.isnan(x), 1.0, m.where(m.isinf(x), 2.0, m.where(m.isfinite(x), 3.0, 4.0)))


def integer_twin() -> Kernel:
    """The integer kernel built node by node: hawk's integer planes read as `int32` and the raised
    kernel reads the wide `i32`, so no hawk-authored twin has its digest; the nodes below are what
    hawk's own operators make (`//`, `%`, `&`, `|`, `^`, `<<`, `>>`, `~`, `minimum`, `maximum`),
    on `i32` leaves."""
    context = _ir.new_context()
    wide = ((), "i32", None)
    a, b = (_ir.leaf(context, "vocab_read", "plane_in", name, wide) for name in ("a", "b"))
    three, two, seven, below = (_ir.const(context, value, wide) for value in (3, 2, 7, -7))
    results = {
        "quotient": _ir.make("floordiv", [a, b]), "remainder": _ir.make("mod", [a, b]),
        "both": _ir.make("band", [a, b]), "either": _ir.make("bor", [a, b]), "differ": _ir.make("bxor", [a, b]),
        "left": _ir.make("shl", [a, three]), "right": _ir.make("shr", [a, two]), "flipped": _ir.make("invert", [a]),
        "smaller": _ir.make("min", [a, seven]), "larger": _ir.make("max", [b, below]),
    }
    roots = [_ir.make_node("Assign", wide, [value], kind="assign", role="mutable", name=name, axes=())
             for name, value in results.items()]
    return Kernel("integerHelpers_twin", tuple(roots), {})


TWINS = {k.name: k for k in (mathUnary, mathRounding, mathBinary, mathFlags)}


def run(name: str, *arguments):
    """The built unit of a raised kernel on the arguments."""
    return np.asarray(hawk.deploy(common.raised(out, name), targets=("host",))(*arguments))


def values_checks() -> list[str]:
    """The built units on random inputs, against NumPy."""
    lines = []
    x = np.ascontiguousarray(RNG.uniform(0.05, 0.95, SIZE))
    terms = np.array([
        np.sinh(x), 2.0 * np.cosh(x), 3.0 * np.tanh(x), 4.0 * np.tan(x), 5.0 * np.sin(x),
        6.0 * np.cos(x), 7.0 * np.exp(x), 8.0 * np.exp2(x), 9.0 * np.expm1(x), 10.0 * np.log(x),
        11.0 * np.log2(x), 12.0 * np.log10(x), 13.0 * np.log1p(x), 14.0 * np.sqrt(x),
        15.0 / np.sqrt(x), 16.0 * np.cbrt(x), 17.0 * np.arcsin(x), 18.0 * np.arccos(x),
        19.0 * np.arctan(x), 20.0 * np.arcsinh(x), 21.0 * np.arccosh(x + 1.0), 22.0 * np.arctanh(x),
        23.0 * erf(x), 24.0 * erfc(x)])
    lines.append(common.within("mathUnary", out, run("mathUnary", x), terms.sum(axis=0), np.abs(terms).sum(axis=0)))

    x = np.ascontiguousarray(RNG.uniform(-3.0, 3.0, SIZE))
    terms = np.array([np.floor(x), 2.0 * np.ceil(x), 3.0 * np.trunc(x), 4.0 * np.where(x < 0, -np.floor(-x + 0.5), np.floor(x + 0.5)),
                      5.0 * np.rint(x), 6.0 * np.abs(x)])
    lines.append(common.within("mathRounding", out, run("mathRounding", x), terms.sum(axis=0), np.abs(terms).sum(axis=0)))

    x, k = np.ascontiguousarray(RNG.uniform(0.2, 2.0, SIZE)), 0.7
    terms = np.array([
        np.power(x, k), 2.0 * np.arctan2(x, k), 3.0 * np.hypot(x, k), 4.0 * np.copysign(k - x, x - 1.0),
        5.0 * np.fmod(x, k), 6.0 * np.remainder(x, k), 7.0 * np.maximum(x - k, 0.0), 8.0 * np.fmin(x, k),
        9.0 * np.fmax(x, k), 10.0 * (x * k + 1.0), 11.0 * np.clip(x, -0.5, 0.5)])
    lines.append(common.within("mathBinary", out, run("mathBinary", x, k), terms.sum(axis=0), np.abs(terms).sum(axis=0)))

    x = np.array([np.nan, np.inf, -np.inf, 0.5, -2.0, 0.0] * 8)
    want = np.where(np.isnan(x), 1.0, np.where(np.isinf(x), 2.0, 3.0))
    lines.append(f"mathFlags: {'equal to' if np.array_equal(run('mathFlags', x), want) else 'DIFFERENT from'} the reference")

    a = RNG.integers(-2**31, 2**31 - 1, SIZE, dtype=np.int32, endpoint=True)
    b = RNG.integers(-40, 40, SIZE, dtype=np.int32)
    b[::7] = 0                                   # a zero divisor gives 0 in the library
    # the unit computes each `i32` in 32 bits, wrapping: the reference computes in 64 bits and wraps the result to 32
    wide, nonzero = a.astype(np.int64), np.where(b == 0, 1, b).astype(np.int64)
    exact = (np.where(b == 0, 0, wide // nonzero), np.where(b == 0, 0, wide % nonzero), wide & b, wide | b, wide ^ b,
             wide << 3, wide >> 2, ~wide, np.minimum(wide, 7), np.maximum(b.astype(np.int64), -7))
    want = [w.astype(np.int32) for w in exact]
    got = [np.zeros(SIZE, dtype=np.int32) for _ in want]
    hawk.deploy(common.raised(out, "integerHelpers"), targets=("host",))(a, b, *got)        # the planes it writes are the arrays given
    same = all(np.array_equal(g, w) for g, w in zip(got, want))
    lines.append(f"integerHelpers: {'equal to' if same else 'DIFFERENT from'} the reference")
    return lines


if __name__ == "__main__":
    for name, twin in TWINS.items():
        print(common.digest_line(out, name, twin))
    print(common.digest_line(out, "integerHelpers", integer_twin()))
    print("\n".join(values_checks()))
