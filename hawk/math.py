# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``hawk.math`` — the free-function namespace a kernel body writes math through.

A namespace, not a layer: every name here either is one of
:mod:`hawk.trace`'s free functions, re-exported unchanged, or a
two-line composition of them, so ``hawk.math`` and ``hawk._ir.OP_KINDS``
declare the same vocabulary by construction
(``tests/test_math_namespace.py`` traces and emits every name in
:data:`__all__`).

It exists because ``exp``, ``log``, ``tanh``, ``vec`` and ``max`` want
spelling without importing forty names one at a time, and because
three spellings have no free function elsewhere in hawk yet:

* :func:`sample_index` — the sample's own index as a value;
* :func:`split_index` — the ``(major, minor)`` decomposition of a
  flattened two-dimensional launch domain;
* :func:`pair_index` — the ``(i, j)``, ``i < j``, of a launch over the
  pairs of ``N`` items, one sample per pair;
* :func:`take` — the free-function spelling of an array's ``at()`` read.

The names match the previous code generator's ``vmath`` where it has
one, so a re-authored body moves across with its diffs readable;
semantics do not move (``hawk.math.max`` is hawk's ``maximum``).

Importing this module imports the tracer, so ``import hawk`` never
reaches it: it is asked for by name, ``from hawk import math as m``.

Element-wise math, on host and device alike, with numpy's names:

* exp / log: ``exp`` ``exp2`` ``expm1`` ``log`` ``log2`` ``log10``
  ``log1p`` ``pow`` (``**``) ``sqrt`` ``rsqrt`` ``cbrt`` ``hypot``
* trigonometric: ``sin`` ``cos`` ``tan`` ``asin`` ``acos`` ``atan`` ``atan2``
* hyperbolic: ``sinh`` ``cosh`` ``tanh`` ``asinh`` ``acosh`` ``atanh``
* rounding: ``floor`` ``ceil`` ``trunc`` ``round`` ``rint``
* misc: ``abs`` ``sign`` ``spacing`` ``copysign`` ``fmod`` ``remainder``
  ``fdim`` ``fma`` ``clip`` ``minimum`` (``min``) ``maximum`` (``max``) ``fmin`` ``fmax``
  ``isnan`` ``isinf`` ``isfinite``
* special: ``erf`` ``erfc``
* constants: ``nan`` ``inf``
* conversions: ``int32`` ``uint32`` (to a 32-bit integer array value) and
  ``floating`` (to the kernel's floating type) — the only way an integer and a
  float meet (see :data:`hawk.Int32`); ``index(x, n)`` (a float to an index
  into an extent of ``n``: truncated, then clamped to ``[0, n)``)

Per-sample linear algebra on small square matrices (the tuples carry the
status last; ``info`` is zero when the factorisation held, and a failed sample
returns zeros): ``solve`` ``lu_factor`` ``lu_solve`` ``inv`` ``det`` ``cholesky``
``chol_from`` ``cho_solve`` ``eigh`` ``lstsq`` ``lm_step`` ``mvn_sample``, and the builders
``eye`` ``diag`` ``diagonal`` ``trace`` ``tril`` ``mat``. They are defined in
:mod:`hawk.trace.linalg` and reference page ``linear_algebra``.

Semantics differing from numpy, by design: ``max`` and ``min`` take two values, as ``maximum`` and
``minimum`` do (``np.max`` reduces an array; a value's own maximum is ``v.max()``), and a kernel cannot raise, so a
failed factorisation is a status, not an exception.
``remainder`` is numpy's floor-mod (sign of the divisor), ``fmod`` C's
(sign of the dividend). The class tests return ``bool``.

Shapes: every element-wise function takes vector and matrix operands as
the arithmetic operators do — equal shapes, or one operand rank-0
broadcast — and refuses any other combination in the operators' words.
``exp`` ``log`` ``sqrt`` ``rsqrt``, the trigonometric functions but
``atan2``, ``tanh``, ``abs``, ``pow``, ``fmin`` and ``fmax`` lower to
one expression at any rank; the rest, with the comparisons and
``logical_and``/``logical_or``/``logical_not``, are mapped entry by entry at trace time and
re-assembled — they exist at rank 0 only — so a class test
or a comparison on a matrix is a bool matrix, the mask
:func:`where` takes per entry (a rank-0 branch broadcasts).

Derivatives: the rounding family, ``sign``, ``spacing`` and the class tests carry a
zero derivative. ``abs`` takes ``+1`` at zero (as JAX); ``copysign`` is
``|a|`` times ``b``'s sign, constant in ``b``; ``fmod``/``remainder``
differentiate as ``a - trunc(a/b)*b`` / ``a - floor(a/b)*b``; ``fdim`` is
zero at ``a == b``; ``hypot`` is zero at the origin; ``clip`` passes the
gradient to ``x`` on the closed interval ``[lo, hi]`` (torch's ``clamp``;
JAX halves it at a tie), to ``hi`` above it or whenever ``lo > hi``, and
to ``lo`` below it.

Not yet: ``lgamma``/``tgamma``/``digamma``, Bessel functions, and
integer-specific operations beyond the existing ones.
"""

from __future__ import annotations

import math as _stdmath
from types import SimpleNamespace
from typing import Any

from . import _integers, _ir
from .errors import HawkError
from .retired import RETIRED_MATH_NAMES, refuse_retired
from .trace.value import (
    Value,
    abs,
    acos,
    acosh,
    as_pure,
    as_vec3,
    asin,
    asinh,
    atan,
    atan2,
    atanh,
    cbrt,
    ceil,
    clip,
    copysign,
    cos,
    cosh,
    cross,
    dispatch,
    dot,
    erf,
    erfc,
    exp,
    exp2,
    expm1,
    fdim,
    floor,
    fma,
    fmod,
    hypot,
    index,
    index_node,
    int32,
    isfinite,
    isinf,
    isnan,
    log,
    log1p,
    log2,
    log10,
    fmax,
    fmin,
    maximum,
    minimum,
    floating,
    logical_and,
    logical_not,
    logical_or,
    where,
    n_samples,
    node_of,
    norm,
    outer,
    pow,
    quat_conj,
    quat_mul,
    quat_recip,
    quat_rotate,
    remainder,
    rint,
    rsqrt,
    sample_index,
    sign,
    spacing,
    sin,
    sinh,
    sqrt,
    tan,
    tanh,
    transpose,
    trunc,
    uint32,
)
from .trace.linalg import (
    chol_from,
    cho_solve,
    cholesky,
    det,
    diag,
    diagonal,
    eigh,
    eye,
    inv,
    lm_step,
    lstsq,
    lu_factor,
    lu_solve,
    mat,
    mvn_sample,
    solve,
    trace,
    tril,
)
from .trace.rays import ray_aabb, ray_sphere, ray_tri
from .trace.value import random_normal as _normal01
from .trace.value import random_uniform as _uniform01
from .trace.value import round as round  # noqa: A004 - numpy's spelling
from .trace.value import vec as _vec


def sum(x: Any, axis: Any = None) -> Value:  # noqa: A001 - numpy's spelling
    """``np.sum`` over a value's own axes (``"components"``, ``"rows"``,
    ``"columns"`` or a number); the sum across samples is ``hawk.sum``."""
    return Value(node_of(x)).sum(axis)


def mean(x: Any, axis: Any = None) -> Value:
    """``np.mean`` over a value's own axes, as :func:`sum`."""
    return Value(node_of(x)).mean(axis)


#: Familiar spellings for the two-argument, NaN-ignoring element-wise
#: min/max (``np.fmin``/``np.fmax``, never the array reductions) —
#: aliases of :func:`hawk.trace.minimum`/:func:`~hawk.trace.maximum`.
max = maximum  # noqa: A001 - a namespace module's names are its API (cf. numpy)
min = minimum  # noqa: A001

#: Knuth's product method, truncated: ``P[X >= 16] < 1e-13`` at ``lambda = 1``.
_POISSON1_DRAWS = 16
_POISSON1_L = _stdmath.exp(-1.0)


def random_poisson1(seed: Any, counter: Any) -> Value:
    """A Poisson(1)-distributed count per sample, as a real value: Knuth's
    product method, multiplying uniform draws until the running product
    falls below ``e**-1`` — the number of products still above it is the
    draw. Written straight-line over 16 draws with sub-counters
    ``counter*16 + k``, no loop node: the count is monotone in ``k``, so
    the sum of indicators is the stopping index."""
    base = counter * _POISSON1_DRAWS
    product = None
    count = None
    for k in range(_POISSON1_DRAWS):
        u = _uniform01(seed, base + k)
        product = u if product is None else product * u
        hit = where(product > _POISSON1_L, 1.0, 0.0)
        count = hit if count is None else count + hit
    return count


def _is_default(x: Any, value: float) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and float(x) == value


def random_uniform(seed: Any, counter: Any, lo: Any = 0.0, hi: Any = 1.0) -> Value:
    """A uniform draw on the open interval ``(lo, hi)`` — at the defaults exactly the
    primitive op, otherwise the composition ``lo + (hi - lo) * u``,
    the usual formula. ``lo``/``hi`` may be traced values, giving the
    reparameterisation gradient for free."""
    u = _uniform01(seed, counter)
    if _is_default(lo, 0.0) and _is_default(hi, 1.0):
        return u
    return u * (hi - lo) + lo


def random_normal(seed: Any, counter: Any, mean: Any = 0.0, sd: Any = 1.0) -> Value:
    """A normal draw ``N(mean, sd^2)`` — at the defaults exactly the primitive
    op (:func:`hawk.trace.random_normal`); otherwise ``mean + sd * z``."""
    z = _normal01(seed, counter)
    if _is_default(mean, 0.0) and _is_default(sd, 1.0):
        return z
    return z * sd + mean


def random_lognormal(seed: Any, counter: Any, mu: Any = 0.0, sigma: Any = 1.0) -> Value:
    """``exp(mu + sigma * z)`` — the log-normal draw."""
    return exp(_normal01(seed, counter) * sigma + mu)


def random_exponential(seed: Any, counter: Any, rate: Any = 1.0) -> Value:
    """An exponential draw with ``rate`` (mean ``1/rate``): ``-log(1 - u)
    / rate``, not ``-log(u) / rate``, since ``u`` in
    the open interval ``(0, 1)`` keeps the argument in ``(0, 1)`` so no sample draws ``+inf``."""
    u = _uniform01(seed, counter)
    return log(u * (-1.0) + 1.0) * (-1.0) / rate


def random_bernoulli(seed: Any, counter: Any, p: Any = 0.5) -> Value:
    """A Bernoulli draw as a real ``1.0`` / ``0.0``: ``u < p`` (the usual rule)."""
    return where(_uniform01(seed, counter) < p, 1.0, 0.0)


def random_uniform_int(seed: Any, counter: Any, lo: Any, hi: Any) -> Value:
    """An integer draw uniform over the closed range ``[lo, hi]``,
    carried as a real value: ``floor(lo + (hi - lo + 1) * u)`` — ``0 < u < 1``
    strictly, so ``hi`` is reached and never exceeded."""
    return floor(_uniform01(seed, counter) * (hi - lo + 1) + lo)


def random_multivariate_normal(
    seed: Any, counter: Any, mean: Any, cholesky: Any
) -> Value:
    """A correlated normal vector ``mean + L z`` with ``L`` the (lower)
    Cholesky factor of the covariance and ``z`` D independent standard
    draws on sub-counters ``counter*D + k``, through the ``mv`` op. Like
    :func:`random_poisson1`'s stride 16: two compositions sharing a seed
    and overlapping sub-counter windows would share uniforms."""
    n_dim = int(_ir.type_of(node_of(cholesky)).shape[0])
    base = counter * n_dim
    z = _vec(*[_normal01(seed, base + k) for k in range(n_dim)])
    return cholesky @ z + mean


#: The random draws, spelled as NumPy and JAX spell them: ``hawk.math.random.uniform``, ``.normal``, ... This namespace
#: is their one public path; the functions it holds are defined above.
random = SimpleNamespace(
    uniform=random_uniform,
    normal=random_normal,
    lognormal=random_lognormal,
    exponential=random_exponential,
    bernoulli=random_bernoulli,
    uniform_int=random_uniform_int,
    poisson1=random_poisson1,
    multivariate_normal=random_multivariate_normal,
)

#: The float constants a body may write: ``nan`` marks a sample with no value
#: (a miss), ``inf`` an unbounded start (``m.minimum(best, x)`` from ``inf``).
nan = float("nan")
#: Positive infinity: the start of a running minimum (``m.minimum(best, x)`` from ``inf``).
inf = float("inf")

__all__ = [
    "abs",
    "abs2",
    "acos",
    "acosh",
    "angle",
    "argmax",
    "as_pure",
    "as_vec3",
    "asin",
    "asinh",
    "atan",
    "atan2",
    "atanh",
    "cbrt",
    "ceil",
    "clip",
    "copysign",
    "cos",
    "cho_solve",
    "chol_from",
    "cholesky",
    "cmul",
    "conj",
    "cosh",
    "cross",
    "det",
    "diag",
    "diagonal",
    "dispatch",
    "dot",
    "eigh",
    "erf",
    "erfc",
    "eye",
    "inv",
    "lm_step",
    "lstsq",
    "logical_and",
    "logical_not",
    "logical_or",
    "lu_factor",
    "lu_solve",
    "mat",
    "mvn_sample",
    "solve",
    "trace",
    "tril",
    "exp",
    "exp2",
    "expm1",
    "fdim",
    "floating",
    "floor",
    "fma",
    "fmax",
    "fmin",
    "fmod",
    "hypot",
    "index",
    "inf",
    "int32",
    "isfinite",
    "isinf",
    "isnan",
    "log",
    "log10",
    "log1p",
    "log2",
    "max",
    "maximum",
    "mean",
    "min",
    "minimum",
    "n_samples",
    "nan",
    "norm",
    "outer",
    "pair_index",
    "pow",
    "quat_conj",
    "quat_mul",
    "quat_recip",
    "quat_rotate",
    "random",
    "ray_aabb",
    "ray_sphere",
    "ray_tri",
    "remainder",
    "rint",
    "round",
    "rsqrt",
    "sample_index",
    "sign",
    "sin",
    "sinh",
    "spacing",
    "split_index",
    "sqrt",
    "sum",
    "take",
    "tan",
    "tanh",
    "transpose",
    "trunc",
    "uint32",
    "vec",
    "where",
]


def vec(*components: Any) -> Value:
    """Build a rank-1 value from scalar components: both ``vec(a, b, c)``
    and ``vec([a, b, c])`` work, the second being what a static
    comprehension evaluates to. A single list argument is the
    components; anything else is taken positionally, so ``vec(x)`` is
    still the width-1 vector, not a mis-read singleton. A vector component
    contributes its entries, so ``vec(v, w)`` concatenates."""
    if len(components) == 1 and isinstance(components[0], (list, tuple)):
        components = tuple(components[0])
    flat = []
    for c in components:
        shape = _ir.type_of(node_of(c)).shape
        if len(shape) > 1:
            raise HawkError(
                f"vec: a component is a scalar or a vector, got shape {shape}"
            )
        if shape:
            flat.extend(Value(node_of(c))[i] for i in range(shape[0]))
        else:
            flat.append(c)
    return _vec(*flat)


def _pair(z: Any, name: str) -> tuple:
    """The (re, im) components of a ``Vector[2]``."""
    shape = _ir.type_of(node_of(z)).shape
    if shape != (2,):
        raise HawkError(
            f"{name}: a complex value is a Vector[2] (re, im), got shape {shape}"
        )
    value = Value(node_of(z))
    return value[0], value[1]


def cmul(a: Any, b: Any) -> Value:
    """The product of two complex values held as ``Vector[2]`` (re, im)."""
    (ar, ai), (br, bi) = _pair(a, "cmul"), _pair(b, "cmul")
    return vec(ar * br - ai * bi, ar * bi + ai * br)


def conj(z: Any) -> Value:
    """The complex conjugate of a ``Vector[2]`` (re, im)."""
    re, im = _pair(z, "conj")
    return vec(re, -im)


def abs2(z: Any) -> Value:
    """``re**2 + im**2`` of a ``Vector[2]`` (re, im): the squared modulus."""
    re, im = _pair(z, "abs2")
    return re * re + im * im


def angle(z: Any) -> Value:
    """The phase of a ``Vector[2]`` (re, im), ``atan2(im, re)`` (``np.angle``)."""
    re, im = _pair(z, "angle")
    return atan2(im, re)


def argmax(v: Any, /, *components: Any) -> Value:
    """The index (rank-0 ``i32``) of the first maximum: of a rank-1 value
    (``argmax(logits)``), of a Python list of rank-0 values, or of
    rank-0 components given positionally (``argmax(a, b, c)``).

    A where chain over the components — no new op kind. Ties go to the
    lower index, and the first NaN component wins, as ``np.argmax``. The index
    literals are minted through :func:`~hawk.trace.value.index_node`,
    the ``i32`` spelling, since a bare ``int`` in a body is the real
    number."""
    if components:
        comps = (v,) + tuple(components)
    elif isinstance(v, (list, tuple)):
        comps = tuple(v)
    else:
        node = node_of(v)
        node_type = _ir.type_of(node)
        if len(node_type.shape) != 1:
            raise HawkError(
                f"argmax takes a rank-1 value or rank-0 components, got {node_type!r}"
            )
        comps = tuple(Value(node)[j] for j in range(node_type.shape[0]))
    if not comps:
        raise HawkError("argmax of no components")
    best = Value(index_node(0))
    best_value = comps[0]
    for j in range(1, len(comps)):
        wins = logical_and(logical_not(isnan(best_value)), logical_or(comps[j] > best_value, isnan(comps[j])))
        best = where(wins, Value(index_node(j)), best)
        best_value = where(wins, comps[j], best_value)
    return best


def split_index(minor: int) -> tuple:
    """Split this sample's index into its ``(major, minor)`` components.

    A kernel whose natural domain is two-dimensional — rows of ``minor``
    entries each — is launched over the flattened product, one sample per
    pair. This returns the two coordinates that flattening folded
    together, so a body reads ``row, entry = split_index(64)`` instead
    of writing the division and remainder by hand. The minor component
    varies between neighbouring samples; declare it as the last axis of
    any array read through it, so consecutive lanes touch consecutive
    addresses.

    ``minor`` must be a compile-time positive ``int``: it is the divisor
    baked into the emitted arithmetic, so a traced value there would
    make the split unknowable at trace time. The remainder is spelled
    ``sample - major * minor`` rather than through a modulo op, since
    hawk's op set carries none and the identity is exact for a
    non-negative sample index."""
    if not isinstance(minor, int) or isinstance(minor, bool):
        raise HawkError(
            "split_index(minor): minor must be a compile-time positive int (got "
            f"{type(minor).__name__}); a traced value cannot size the split"
        )
    if minor <= 0:
        raise HawkError(f"split_index(minor): minor must be positive, got {minor}")
    sample = sample_index()
    divisor = Value(index_node(minor))
    major = sample / divisor
    return major, sample - major * divisor


def _tri(j: Value) -> Value:
    """``j * (j - 1) / 2``, the number of pairs in the rows below ``j``."""
    return (j * (j - 1)) >> 1


def pair_index() -> tuple:
    """This sample's pair ``(i, j)`` with ``i < j``, for a launch over the ``N *
    (N - 1) / 2`` pairs of ``N`` items: no sample for ``i >= j``.

    Sample ``k`` is pair ``(i, j)`` with ``k = j * (j - 1) / 2 + i``: ``j`` runs
    ``1 .. N - 1`` and ``i`` ``0 .. j - 1``, the last the fastest, so neighbouring
    samples read neighbouring ``i``. The map needs no ``N``: declare ``Grid["pair"]``
    and pass ``pair=N * (N - 1) // 2``. ``i`` and ``j`` are indices of the kernel's
    sample index dtype, read items with ``table.at(i)`` / ``table.at(j)``.

    ``j`` is the floor of ``(1 + sqrt(8k + 1)) / 2``, taken in floating point and
    then put right with one step each way, so it is exact for every ``k`` the
    ``Real`` represents (``float64``: every ``k < 2**53``; ``float32``: every
    ``k < 2**31``, where the estimate alone is off by one from ``k = 10619135``).

    :returns: ``(i, j)``, two rank-0 values of the sample index's dtype: ``i64`` in a kernel stating
        ``index_width=64``, else ``i32``.

    Example: ``i, j = hawk.math.pair_index(); d = x.at(i) - x.at(j)``"""
    k = sample_index()
    # the estimate is clamped to the 32-bit range, where it is exact wherever the map is (j < 2**27 for every k < 2**53),
    # and takes the sample index's dtype as every index of the kernel does, so j and the row starts never overflow
    one, zero = Value(index_node(1)), Value(index_node(0))
    j = index(sqrt(2.0 * floating(k) + 0.25) + 0.5, _integers.range_of("i32")[1] + 1)
    j = j - where(k < _tri(j), one, zero)
    j = j + where(k >= _tri(j + one), one, zero)
    return k - _tri(j), j


def take(buf: Any, /, *positional: Any, **named: Any) -> Value:
    """Read ``buf`` at an absolute index — the free-function spelling of
    ``at``. ``take(t, i)`` for a flat array and ``take(t, row=r, col=c)``
    for a named-axis one; both delegate to the array's own
    :meth:`hawk.trace.value.TableRef.at`.

    The array is positional-only on purpose: an axis may legitimately be
    labelled ``array`` (``Staged`` declares exactly that one), and a
    keyword parameter here would collide with it silently."""
    reader = getattr(buf, "at", None)
    if reader is None:
        raise HawkError(
            f"take(): {buf!r} is not a readable array — take() reads a "
            "Table[...] / Staged[...] / Wide[W] parameter, which is the only "
            "declaration the at(expr) form applies to"
        )
    return reader(*positional, **named)


def __getattr__(name: str):
    """Refuse, by name, an earlier spelling of a ``hawk.math`` name; any other missing name is an ``AttributeError``."""
    if name in RETIRED_MATH_NAMES:
        refuse_retired(f"math.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
