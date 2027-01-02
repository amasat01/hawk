# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A scratch numeric interpreter over HAWK IR — TEST SCAFFOLD, not a product
module.

The finite-difference row needs a known answer to check a derivative rule
against: this walks a sink set with
numpy and returns each sink's value, so a primal kernel and the IR its VJP/JVP
transform produced can both be evaluated at the same point and compared with a
central difference. It is deliberately in ``hawk/tests/`` and deliberately
naive — no caching, no fusion, no CSE — because a fast evaluator would start to
share machinery with the emitter it is supposed to be independent of.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import linalg as sla
from scipy.linalg import lapack

from hawk import _ir

def _divide(a, b):
    """``a / b`` as the generated code computes it: a zero divisor gives an infinity or a missing value, never an error."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.divide(a, b)


_BINARY = {
    "add": lambda a, b: a + b, "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b, "div": lambda a, b: _divide(a, b),
    "pow": lambda a, b: a ** b, "min": np.fmin, "max": np.fmax,
    "minimum": np.minimum, "maximum": np.maximum,
    "atan2": np.arctan2, "lt": np.less, "le": np.less_equal, "gt": np.greater,
    "ge": np.greater_equal, "eq": np.equal, "ne": np.not_equal,
    "land": np.logical_and, "lor": np.logical_or,
    "dot": lambda a, b: np.dot(a, b), "cross": np.cross,
    "mv": lambda a, b: a @ b, "mm": lambda a, b: a @ b, "outer": np.outer,
}
_UNARY = {
    "neg": np.negative, "abs": np.abs, "sqrt": np.sqrt,
    "rsqrt": lambda x: 1.0 / np.sqrt(x), "exp": np.exp, "log": np.log,
    "sin": np.sin, "cos": np.cos, "tan": np.tan, "tanh": np.tanh,
    "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan,
    "lnot": np.logical_not, "norm": lambda v: np.linalg.norm(v),
    "sum": np.sum, "transpose": lambda m: m.T, "floor": np.floor,
    "exp2": np.exp2, "expm1": np.expm1, "log2": np.log2, "log10": np.log10,
    "log1p": np.log1p, "cbrt": np.cbrt, "sinh": np.sinh, "cosh": np.cosh,
    "asinh": np.arcsinh, "acosh": np.arccosh, "atanh": np.arctanh,
    "ceil": np.ceil, "trunc": np.trunc, "rint": np.rint, "sign": np.sign,
    "spacing": np.spacing,
    "round": lambda x: c_round(x),
    "erf": np.vectorize(math.erf, otypes=[float]),
    "erfc": np.vectorize(math.erfc, otypes=[float]),
    "isnan": np.isnan, "isinf": np.isinf, "isfinite": np.isfinite,
}
_BINARY.update({
    "hypot": np.hypot, "copysign": np.copysign, "fmod": np.fmod,
    "remainder": np.remainder,
    "fdim": lambda a, b: np.where(a > b, a - b,
                                  np.where(np.isnan(a) | np.isnan(b), np.nan, 0.0)),
})
_TERNARY = {
    "fma": lambda a, b, c: a * b + c,
    "clip": lambda x, lo, hi: np.minimum(np.maximum(x, lo), hi),
}


def c_round(x):
    """C ``round``: halves away from zero (``np.round`` rounds them to even)."""
    x = np.asarray(x, dtype=float)
    r = np.trunc(x)
    with np.errstate(invalid="ignore"):
        bump = np.where(np.abs(x - r) >= 0.5, np.sign(x), 0.0)
    return np.where(np.isfinite(x) & (bump != 0), r + bump, r)


def _quat_rotate(q, v):
    """What the library computes (``QuatRotate`` in ``aether/expr/nodes/Quaternion.h``): ``v + w t + u x t`` with
    ``t = 2 u x v``, which is ``q v q*`` for a unit ``q`` and its own, scale-free, value for any other."""
    w, u = q[0], np.asarray(q[1:])
    t = 2.0 * np.cross(u, v)
    return np.asarray(v) + w * t + np.cross(u, t)


def _quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def _quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


_QUAT = {
    "quat_mul": _quat_mul,
    "quat_conj": _quat_conj,
    "quat_recip": lambda q: _quat_conj(q) / float(np.dot(q, q)),
    "quat_rotate": lambda q, v: _quat_rotate(q, v),
    "as_pure": lambda v: np.array([0.0, *v]),
    "as_vec3": lambda q: np.asarray(q)[1:],
}


def ray_tri(o, d, a, b, c, tmax, dtype=np.float64):
    """Moller-Trumbore over the last axis (any leading shape), ``[hit, t, u, v]`` as
    ``aether::geometry::rayTriangle``: safe denominator, two-sided."""
    o, d, a, b, c = (np.asarray(x, dtype=dtype) for x in (o, d, a, b, c))
    e1, e2 = b - a, c - a
    p = np.cross(d, e2)
    det = np.sum(e1 * p, axis=-1)
    ok = det != 0
    inv = np.where(ok, dtype(1) / np.where(ok, det, dtype(1)), dtype(0))
    s = o - a
    q = np.cross(s, e1)
    u = inv * np.sum(s * p, axis=-1)
    v = inv * np.sum(d * q, axis=-1)
    t = inv * np.sum(e2 * q, axis=-1)
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= tmax)
    return np.stack([hit.astype(dtype), t, u, v], axis=-1)


def ray_aabb(o, d, lo, hi, tmax, dtype=np.float64):
    """Slab method, ``[hit, t_enter, t_exit, 0]``; a zero direction component uses ``+-1e18``."""
    o, d, lo, hi = (np.asarray(x, dtype=dtype) for x in (o, d, lo, hi))
    ok = d != 0
    inv = np.where(ok, dtype(1) / np.where(ok, d, dtype(1)), np.copysign(dtype(1e18), d))
    a, b = (lo - o) * inv, (hi - o) * inv
    near, far = np.minimum(a, b), np.maximum(a, b)
    tin, tout = near.max(axis=-1), far.min(axis=-1)
    hit = (tin <= tout) & (tout >= 0) & (tin <= tmax)
    return np.stack([hit.astype(dtype), tin, tout, np.zeros_like(tin)], axis=-1)


def ray_sphere(o, d, c, r, tmax, dtype=np.float64):
    """Quadratic roots ascending, ``[hit, t0, t1, 0]``; zeros when there is no real root."""
    o, d, c = (np.asarray(x, dtype=dtype) for x in (o, d, c))
    oc = o - c
    qa, hb = np.sum(d * d, axis=-1), np.sum(oc * d, axis=-1)
    qc = np.sum(oc * oc, axis=-1) - dtype(r) * dtype(r)
    disc = hb * hb - qa * qc
    ok = (qa > 0) & (disc >= 0)
    sq = np.sqrt(np.where(ok, disc, dtype(1)))
    inv = dtype(1) / np.where(qa > 0, qa, dtype(1))
    t0 = np.where(ok, (-hb - sq) * inv, dtype(0))
    t1 = np.where(ok, (-hb + sq) * inv, dtype(0))
    hit = ok & (t1 >= 0) & (t0 <= tmax)
    return np.stack([hit.astype(dtype), t0, t1, np.zeros_like(t0)], axis=-1)


_RAYS = {"ray_tri": ray_tri, "ray_aabb": ray_aabb, "ray_sphere": ray_sphere}

#: `random_uniform`/`random_normal`: NOT aether's actual Philox
#: stream (the real thing is only reachable through a compiled artifact,
#: tested against aether's own golden oracle in `tests/test_random_op.py`'s
#: row) -- ANY deterministic function of `(seed, counter)` alone is a
#: legitimate stand-in HERE, because the one property the FD/VJP row needs is
#: that a draw stays FIXED while `x`/`y` perturb around it (`seed`/`counter`
#: never change during a finite difference), and `np.random.default_rng`
#: seeded from the two integers is exactly that: reproducible, and
#: independent of everything else in the primal.
_RANDOM = {
    "random_uniform": lambda seed, counter: float(
        np.random.default_rng((int(seed), int(counter))).uniform(0.0, 1.0)),
    "random_normal": lambda seed, counter: float(
        np.random.default_rng((int(seed), int(counter))).standard_normal()),
}


class _Factor:
    """What a factorisation node evaluates to: the factor and its status."""

    def __init__(self, **fields):
        self.__dict__.update(fields)


def _lu(a):
    lu, piv, info = lapack.dgetrf(np.asarray(a, dtype=float))
    return _Factor(lu=lu, piv=piv, info=info, n=len(lu))


def _qr(a):
    """The factor of a tall matrix: its status is the first column whose ``R`` diagonal is exactly
    zero (1-based), found by the same Householder sweep the library runs."""
    a = np.asarray(a, dtype=float)
    r = np.linalg.qr(a, mode="r")
    zero = np.flatnonzero(np.diag(r) == 0)
    return _Factor(a=a, info=int(zero[0]) + 1 if len(zero) else 0, n=a.shape[1])


def _chol(a):
    a = np.asarray(a, dtype=float)
    l, info = lapack.dpotrf((a + a.T) / 2, lower=1, clean=1)
    return _Factor(l=l, info=info, n=len(l))


def _chol_from(a):
    """The factor a built lower triangular matrix is: its lower triangle, zeros and an
    ``info`` at the first diagonal entry that is not positive and finite."""
    low = np.tril(np.asarray(a, dtype=float))
    bad = ~(np.diag(low) > 0) | ~np.isfinite(np.diag(low))
    info = int(np.argmax(bad)) + 1 if bad.any() else 0
    return _Factor(l=np.zeros_like(low) if info else low, info=info, n=len(low))


def _eigh(a):
    a = np.asarray(a, dtype=float)
    s = (a + a.T) / 2
    w, v = np.linalg.eigh(s)
    big = np.argmax(np.abs(v), axis=0)
    v = v * np.sign(v[big, np.arange(len(w))])
    close = len(w) > 1 and np.min(np.diff(w)) <= len(w) * np.finfo(float).eps * np.linalg.norm(s)
    return _Factor(w=w, v=v, info=2 if close else 0, n=len(w))


def _lu_solve(f, b, trans=0):
    b = np.asarray(b, dtype=float)
    return np.zeros_like(b) if f.info else sla.lu_solve((f.lu, f.piv), b, trans=trans)


def _tri(f, b, trans):
    b = np.asarray(b, dtype=float)
    if f.info:                      # a partial factor: the library divides by what it holds
        return np.full_like(b, np.nan)
    return sla.solve_triangular(f.l, b, lower=True, trans=trans)


def _lu_det(f):
    if f.info:
        return 0.0
    return float(np.prod(np.diag(f.lu)) * (-1.0) ** np.count_nonzero(f.piv != np.arange(f.n)))


#: The linear-algebra kinds the interpreter evaluates; a failed sample is
#: all zeros, as the library's.
_LINALG = {
    "lu": _lu, "chol": _chol, "eigh": _eigh, "chol_from": _chol_from,
    "lu_solve": _lu_solve, "lu_solve_t": lambda f, b: _lu_solve(f, b, 1),
    "cho_solve": lambda f, b: (np.zeros_like(np.asarray(b, dtype=float)) if f.info
                               else sla.cho_solve((f.l, True), np.asarray(b, dtype=float))),
    "tri_lower": lambda f, b: _tri(f, b, 0), "tri_upper_t": lambda f, b: _tri(f, b, 1),
    "qr": _qr, "qr_solve": lambda f, b: (np.zeros((f.n, *np.shape(b)[1:])) if f.info
                                         else np.linalg.lstsq(f.a, np.asarray(b, dtype=float), rcond=None)[0]),
    "qr_gram_solve": lambda f, b: (np.zeros_like(np.asarray(b, dtype=float)) if f.info
                                   else np.linalg.solve(f.a.T @ f.a, np.asarray(b, dtype=float))),
    "qr_info": lambda f: f.info,
    "lu_info": lambda f: f.info, "chol_info": lambda f: f.info, "eigh_info": lambda f: f.info,
    "lu_det": _lu_det,
    "chol_factor": lambda f: np.zeros_like(f.l) if f.info else f.l,
    "eigh_w": lambda f: f.w, "eigh_v": lambda f: f.v,
    "lstsq_info": lambda j: _qr(j).info,
    "lstsq": lambda j, b: (np.zeros((np.shape(j)[1], *np.shape(b)[1:])) if _qr(j).info
                           else np.linalg.lstsq(j, np.asarray(b, dtype=float), rcond=None)[0]),
    "lstsq_gram_solve": lambda j, b: (np.zeros_like(np.asarray(b, dtype=float)) if _qr(j).info
                                      else np.linalg.solve(np.asarray(j).T @ np.asarray(j), np.asarray(b, dtype=float))),
}


def _address(indices, extents, edge):
    """The position an indexed read or store reaches under the edge rule ``edge`` of the plane axes ``extents``.

    ``None`` is a position the ``zero`` rule leaves out. ``unchecked`` takes the indices as they are."""
    if edge == "clamp":
        return tuple(min(max(i, 0), e - 1) for i, e in zip(indices, extents))
    if edge == "wrap":
        return tuple(i % e for i, e in zip(indices, extents))
    if edge == "zero" and any(not 0 <= i < e for i, e in zip(indices, extents)):
        return None
    return tuple(indices)


def evaluate(sinks, env: dict, samples: int = 1, sample: int = 0, shapes: dict | None = None) -> dict:
    """Evaluate ``sinks`` at ``env`` (leaf name -> value); returns sink values.

    ``shapes`` gives the axis extents of a sink stored at several indices (name -> shape); a sink
    stored at one index and not listed has the extent ``samples``.

    ``sample`` is the sample this evaluation stands at, and it is what a
    ``sample_index`` node reads: the interpreter walks ONE
    sample, so the sample index is a parameter of the walk rather than a plane in
    ``env``."""
    memo: dict = {}
    env = {**env, "__sample__": sample}
    out: dict[str, object] = {}
    flat: list = []
    for sink in sinks:
        if _ir.is_a(sink, "loop"):
            # a lowered loop that COMMITS once per iteration: the
            # interpreter runs it and REPLAYS its body sinks, one commit per
            # iteration, which is exactly what the emitted scope does.
            for k, bindings in _iterations(sink, env, memo):
                for inner in sink.field_nodes("body_sinks"):
                    flat.append((inner, dict(bindings)))
                del k
            continue
        flat.append((sink, None))
    for sink, bindings in flat:
        # a loop body sink is evaluated in ITS iteration's memo alone, for the
        # reason :func:`_iterations` states.
        memo_here = memo if bindings is None else dict(bindings)
        name = sink.field_text("name")
        value_node = sink.operands[0]
        if bindings is not None and _ir.is_a(sink, "assign") and _links(value_node):
            # a loop's per-iteration runtime accumulate on the own column:
            # the links in chain order onto the plane, exactly the emitted
            # `bar[i].at(k) += e` statements (the base is a structural zero)
            target = np.asarray(out.get(name, np.zeros(_ir.type_of(sink).shape)), dtype=float)
            for k, e in _links(value_node):
                target[int(_value(k, env, memo_here))] += float(_value(e, env, memo_here))
            out[name] = target
            continue
        value = _value(value_node, env, memo_here)
        if _ir.is_a(sink, "update") and len(sink.operands) > 1:
            indices = [int(_value(i, env, memo_here)) for i in sink.operands[1:]]
            shape = (shapes or {}).get(name, (samples,))
            target = np.asarray(out.get(name, np.zeros(shape)), dtype=float)
            where = _address(indices, shape[len(shape) - len(indices):], sink.field_text("edge"))
            # the bound array is (*value shape, *axes): the axes are its last dimensions
            if where is not None and _ir.is_accumulate(sink):
                target[(..., *where)] += value
            elif where is not None:
                target[(..., *where)] = value
            out[name] = target
        else:
            out[name] = value
    return out


def _op_kind(node):
    """The operation text of an ``op`` node, ``None`` for any other node."""
    return node.field_text("kind") if _ir.is_a(node, "op") else None


def _literal(node):
    """The plain literal of a node: none, text, int, float, bool or a tuple of integers."""
    kind = node.field_kind("literal")
    if kind == 0:
        return None
    reader = {1: node.field_text, 2: node.field_int, 3: node.field_real, 4: node.field_flag}
    return reader.get(kind, node.field_ints)("literal")


def _links(node) -> list:
    """``[(k, e), ...]`` of a chain of ``add_at`` at one index each, in order (empty: not a chain)."""
    links = []
    while _op_kind(node) == "add_at" and len(node.operands) == 3:
        links.append((node.operands[1], node.operands[2]))
        node = node.operands[0]
    return links[::-1]


def _value(node, env: dict, memo: dict):
    hit = memo.get(node)
    if hit is not None:
        return hit
    memo[node] = value = _compute(node, env, memo)
    return value


def _iterations(loop, env: dict, memo: dict):
    """Run ``loop`` and yield ``(index value, per-iteration memo bindings)``.

    The bindings seed a FRESH memo per iteration with the loop's boundary values
    (computed once, outside — the emitter does the same), its index and its
    carried values, so a body node is recomputed each iteration exactly as the
    emitted scope recomputes it."""
    # a Loop OPERAND that is itself a loop is a forward loop this one tapes: it
    # is a statement, not a value, and it is reached through TapeRead instead.
    outside = {operand: _value(operand, env, memo)
               for operand in loop.operands if not _ir.is_a(operand, "loop")}
    # a Loop operand is a forward loop this one tapes (a statement before it, in the
    # scope that holds both): run it HERE, in the caller's memo, and hand its state
    # across the fresh per-iteration memos (a nested loop's tape source reads values
    # of the enclosing iteration, which only the caller's memo holds)
    for operand in loop.operands:
        if _ir.is_a(operand, "loop"):
            outside[("loop", operand)] = _loop_state(operand, env, memo)
    carry_count = loop.field_int("carry_count")
    carries = loop.field_nodes("carries")
    exit_part = _ir.exit_kwargs(loop)
    carry = [_value(init, env, memo) for init in loop.operands[:carry_count]]
    start, stop, step = (loop.field_int(name) for name in ("start", "stop", "step"))
    ks = list(range(start, stop, step))
    if exit_part["count"] is not None:
        # a derived loop of a loop with a `break`: the first (or, reversed, the
        # last) `count` iterations of the static range.
        n = int(outside[exit_part["count"]])
        ks = ks[len(ks) - n:] if exit_part["count_tail"] else ks[:n]
    form = _ir.exit_form(loop)
    count = 0
    for k in ks:
        bindings = dict(outside)
        bindings[loop.field_nodes("index")[0]] = k
        for slot, placeholder in enumerate(carries):
            bindings[placeholder] = carry[slot]
        yield k, bindings
        # a FRESH memo per iteration, seeded ONLY with what crosses the
        # boundary. It may NOT inherit the caller's: a derived loop reuses the
        # primal body's own nodes (that is what keeps the two structurally
        # shared), so a value memoised for the reverse loop's iteration k would
        # be returned again while the forward loop is being replayed to fill its
        # tape — one scope's answer read in another's, which is a wrong number.
        per_iter = dict(bindings)
        if form is not None and bool(_value(exit_part["exit_cond"], env, per_iter)):
            # Python's own `break`: the carried names keep their values AT it.
            carry = [_value(v, env, per_iter) for v in loop.field_node_list("exit_values")]
            count += form in ("tail", "middle")
            break
        # one value per slot: ``field_nodes`` holds a node read by two slots once, ``field_node_list`` per slot
        carry = [_value(nxt, env, per_iter) for nxt in loop.field_node_list("nexts")]
        count += 1
    memo[("loop_final", loop)] = carry
    memo[("loop_count", loop)] = count


def _loop_state(loop, env: dict, memo: dict):
    """``(final carried values, per-slot tape)`` for one lowered loop, memoised.

    The TAPE is the value each slot held at the START of every iteration — the
    same array the emitted forward loop writes when a reverse loop reads it
    through a ``tape_read``."""
    hit = memo.get(("loop", loop))
    if hit is not None:
        return hit
    carries = loop.field_nodes("carries")
    tape = [[] for _ in carries]
    for _k, bindings in _iterations(loop, env, memo):
        for slot, placeholder in enumerate(carries):
            tape[slot].append(bindings[placeholder])
    carry = memo[("loop_final", loop)]
    memo[("loop", loop)] = state = (carry, tape)
    return state


def _compute(node, env: dict, memo: dict):
    if _ir.is_a(node, "const"):
        return _literal(node)
    if _ir.is_a(node, "loop_value"):
        return _loop_state(node.operands[0], env, memo)[0][node.field_int("literal")]
    if _ir.is_a(node, "loop_count"):
        loop = node.operands[0]
        _loop_state(loop, env, memo)
        return memo[("loop_count", loop)]
    if _ir.is_a(node, "tape_read"):
        loop = node.operands[0]
        index = int(_value(node.operands[1], env, memo))
        ordinal = (index - loop.field_int("start")) // loop.field_int("step")
        return _loop_state(loop, env, memo)[1][node.field_int("slot")][ordinal]
    if _ir.is_a(node, "sample_index"):
        return env["__sample__"]
    if _ir.is_a(node, "call"):
        # a call is its function's body evaluated over the argument values, in a memo of its own: the body is a graph over the
        # function's parameters, which are not nodes of the caller's graph
        function = node.field_nodes("callee")[0]
        (body,) = function.field_nodes("body")
        bound = {
            p.field_text("name"): _value(arg, env, memo)
            for p, arg in zip(function.field_nodes("params"), node.operands)
        }
        return _value(body, {"__sample__": env["__sample__"], **bound}, {})
    if _ir.is_a(node, "param"):
        return env[node.field_text("name")]
    if _ir.is_a(node, "leaf"):
        name = node.field_text("name")
        if name not in env:
            raise KeyError(f"no value bound for leaf {name!r} ({node.field_text('role')})")
        return env[name]
    if _ir.is_a(node, "axis_extent"):
        plane = node.operands[0]
        axes = len(_ir.field_pairs(plane, "axes")) or 1
        # the bound array is (*value shape, *axes): the axes are its last dimensions
        return int(np.shape(env[plane.field_text("name")])[-axes + node.field_int("axis")])
    if _ir.is_a(node, "at"):
        plane = np.asarray(_value(node.operands[0], env, memo))
        indices = [int(_value(i, env, memo)) for i in node.operands[1:]]
        extents = plane.shape[plane.ndim - len(indices):]
        where = _address(indices, extents, node.field_text("edge"))
        if where is None:
            return np.zeros(plane.shape[:plane.ndim - len(indices)])
        return plane[(..., *where)]
    if _ir.is_a(node, "select"):
        cond = _value(node.operands[0], env, memo)
        if np.ndim(cond) == 0:
            # the emitted `cond ? a : b` runs ONE arm: a gather in the arm the
            # condition rules out (a row valid only where it holds) is never read
            return _value(node.operands[1 if cond else 2], env, memo)
        a, b = (_value(c, env, memo) for c in node.operands[1:])
        return np.where(cond, a, b)
    if _ir.is_a(node, "dispatch"):
        # The serial oracle: the SAME clamp every emitted strategy shares —
        # this interpreter does not model predicated/switch/segmented at all,
        # exactly as it models neither of `select`'s two aether spellings, so
        # a strategy that lowers the clamp differently is a defect the RENDERED
        # artifact must be compared against, not this scratch evaluator.
        k = int(_value(node.operands[0], env, memo))
        branches = node.operands[1:]
        k = min(max(k, 0), len(branches) - 1)
        return _value(branches[k], env, memo)
    args = [_value(c, env, memo) for c in node.operands]
    kind = node.field_text("kind")
    literal = _literal(node)
    if kind in _QUAT:
        return _QUAT[kind](*args)
    if kind in _LINALG:
        return _LINALG[kind](*args)
    if kind in _RAYS:
        return _RAYS[kind](*args)
    if kind == "component":
        return args[0][literal]
    if kind == "set_component_at":
        # `v` with ONE component replaced. A COPY, because the IR node
        # is a value: the vector it was given keeps the value it had.
        out = np.array(args[0], dtype=float)
        out[tuple(int(k) for k in args[1:-1])] = args[-1]
        return out
    if kind == "add_at":
        out = np.array(args[0], dtype=float)
        out[tuple(int(k) for k in args[1:-1])] += args[-1]
        return out
    if kind == "component_at":
        # the RUNTIME-indexed component: the same read `component`
        # does, at a row this evaluation computed rather than one the type
        # carried. `int()` because the index node is i32/i64 and numpy hands
        # back a 0-d array.
        return np.asarray(args[0])[tuple(int(k) for k in args[1:])]
    if kind == "vec":
        conv = bool if _ir.type_of(node).dtype == "bool" else float
        flat = np.array([conv(a) for a in args])
        return flat if literal is None else flat.reshape(literal)
    if kind == "splat":
        return np.full(literal, float(args[0]))
    if kind == "cast":
        # float -> integer truncates toward zero, saturates, maps NaN to 0
        if literal in ("i32", "int32", "i64", "uint32"):
            x = np.asarray(args[0], dtype=float)
            lo, hi = (0.0, 2.0**32 - 1) if literal == "uint32" else (-2.0**31, 2.0**31 - 1)
            return int(np.clip(np.nan_to_num(np.trunc(x), nan=0.0), lo, hi))
        return float(args[0])
    if kind in _UNARY:
        return _UNARY[kind](args[0])
    if kind in _RANDOM:
        return _RANDOM[kind](*args)
    if kind == "div" and _ir.type_of(node).dtype in ("i32", "i64"):
        # an integer quotient, because that is what the emitted `Int / Int` is;
        # numpy's `/` would give a float and the split-index identity
        # `sample - (sample / m) * m` would stop being the remainder.
        return int(args[0]) // int(args[1])
    if kind == "clamp_index":
        return min(max(int(args[0]), 0), int(args[1]) - 1)
    if kind in _BINARY:
        return _BINARY[kind](*args)
    if kind in _TERNARY:
        return _TERNARY[kind](*args)
    raise NotImplementedError(f"the scratch evaluator has no rule for {kind!r}")
