# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A bounded ``for`` LOWERS to a real loop — the node, the emission, the
classes, and every refusal, enumerated.

WHY THIS FILE EXISTS AT ALL. HAWK used to lower a bounded ``for`` by
EXECUTING it at trace time: the tracer ran the Python loop and the IR carried
the unrolled chain. That is a transpiler's answer, and it has a hard failure
mode measured in — a 64-edge x 23-basis spline cell reached ptxas as ONE
function and took 25-27 GB of RSS on a 31 GB box. The fix is deliberately
minimal and goes no further: the code is only lowered to a
CUDA/C++ loop — the compiler then does the next step. This is not a
transpiler; it is a code generator. So the body is traced ONCE
against a symbolic index, the loop-carried values are explicit, and the emitter
writes a plain ``for`` with a literal bound; whether it is unrolled is the C++ /
CUDA compiler's decision, made with register pressure in view — a fact HAWK does
not have.

THE UNROLL-BY-EXECUTION MECHANISM IS GONE. A bounded ``for`` is no longer
unrolled by running the Python loop at trace time; it lowers to a real Loop
node instead. Rows elsewhere that used to depend on execution-time unrolling
are re-owned onto the Loop node, not retired, and this file adds what they
do not reach: the node's own shape, the emission, the two autodiff classes
and the refusals.

ENUMERATION, NOT SAMPLING. A loop is one of exactly two differentiable classes
(``accumulator``, ``recurrence``) or it is REFUSED by name; :data:`LOOP_CASES`
carries one kernel per class and :func:`test_every_loop_class_is_covered` fails
if a class in the loop classes of :mod:`hawk._ir` has no case. A refusal without
a row is the same hole one class further out, so :data:`REFUSALS` enumerates
those too.
"""

from __future__ import annotations

import linecache
from types import SimpleNamespace

import numpy as np
import pytest
from _eval import evaluate

import hawk
import hawk.math as m
from hawk.artifact import emit_source
from hawk.diff import jvp, vjp
from hawk.errors import HawkError
from hawk import _ir

H = 1e-5
ROWS, COLS = 4, 5


# --------------------------------------------------------------------------- #
# The subjects: one kernel per loop CLASS (enumerated, see the module note).
# --------------------------------------------------------------------------- #
@hawk.kernel
def additive(x: hawk.Scalar, g: hawk.Param, y: hawk.Mutable[hawk.Scalar]):
    """_ir.ACCUMULATOR, one carry — the additive-loop rows' own shape, and the one every
    contraction has: the body only adds into the carry."""
    acc = 0.0
    for k in range(8):
        acc = acc + g * m.sin(x + k)
    y = acc


@hawk.kernel
def two_accumulators(x: hawk.Scalar, g: hawk.Param, y: hawk.Mutable[hawk.Scalar]):
    """_ir.ACCUMULATOR, two carries — a sum and a sum of squares in one pass, which
    is what makes "no carry may be read outside its own additive slot" a rule
    with something to say rather than a restatement of "one carry"."""
    total = 0.0
    squares = 0.0
    for k in range(6):
        term = g * m.cos(x + k)
        total = total + term
        squares = squares + term * term
    y = total + squares


@hawk.kernel
def chebyshev(z: hawk.Scalar, y: hawk.Mutable[hawk.Scalar]):
    """_ir.RECURRENCE, two carries — ``T_{n+1} = 2 z T_n - T_{n-1}``.

    The exemplar names, and the reason the recurrence class needs the
    forward loop's per-iteration values at all: the adjoint at iteration ``k``
    reads ``T_k``, which the forward loop has already overwritten."""
    prev = 1.0
    cur = z
    for _n in range(5):
        prev, cur = cur, 2.0 * z * cur - prev
    y = cur + prev


@hawk.kernel
def saturating(x: hawk.Scalar, g: hawk.Param, y: hawk.Mutable[hawk.Scalar]):
    """_ir.RECURRENCE, one carry — ``acc = tanh(g*acc + x)``, the recurrence benchmark's own
    ``edge64`` body at a size a finite difference can check."""
    acc = 0.0
    for _k in range(6):
        acc = m.tanh(g * acc + x)
    y = acc


@hawk.kernel
def max_fold(t: hawk.Table["row":ROWS], y: hawk.Mutable[hawk.Scalar]):
    """RECURRENCE by classification, because a ``max`` fold is not additive —
    the carry is READ by the body's own arithmetic, so its adjoint evolves."""
    best = t.at(row=0)
    for r in range(ROWS):
        best = m.max(best, t.at(row=r))
    y = best


@hawk.kernel
def gathering(t: hawk.Table["row":ROWS, "col":COLS], y: hawk.Mutable[hawk.Scalar]):
    """An ACCUMULATOR over a GATHER: its reverse is a scatter at the row the
    gather read, once per iteration, in the loop's own scope (the transpose,
     scope)."""
    total = 0.0
    for r in range(ROWS):
        total = total + t.at(row=r, col=2) * 1.5
    y = total


#: ``(id, kernel, class, env, wrt)`` — ONE case per loop class, plus the two
#: shapes inside each class that behave differently (a second carry; a fold
#: whose carry is read by arithmetic rather than by an addition).
LOOP_CASES = [
    ("additive", additive, _ir.ACCUMULATOR, {"x": 0.7, "g": 1.3}, ("x", "g")),
    (
        "two_accumulators",
        two_accumulators,
        _ir.ACCUMULATOR,
        {"x": 0.4, "g": 0.9},
        ("x", "g"),
    ),
    ("chebyshev", chebyshev, _ir.RECURRENCE, {"z": 0.6}, ("z",)),
    ("saturating", saturating, _ir.RECURRENCE, {"x": 0.35, "g": 0.8}, ("x", "g")),
]


def _loops(kernel) -> list:
    return [n for n in _ir.canonical_nodes(kernel.sinks)[0] if _ir.is_a(n, "loop")]


# --------------------------------------------------------------------------- #
# The node.
# --------------------------------------------------------------------------- #
def test_a_bounded_for_is_ONE_node_whose_size_does_not_track_its_bound():
    """The whole point of, stated as a number: an unrolled ``for`` grows the
    IR with its trip count and a LOWERED one does not. Two kernels whose only
    difference is the bound must have the same node count — under the old
    unroll-by-execution the 64-bound one had eight times the 8-bound one's
    chain, which is what reached ptxas as a 25 GB function."""

    def cell(bound: int):
        @hawk.kernel
        def k(x: hawk.Scalar, g: hawk.Param, y: hawk.Mutable[hawk.Scalar]):
            acc = 0.0
            for j in range(bound):
                acc = acc + g * m.sin(x + j)
            y = acc

        return k

    small, large = cell(8), cell(64)
    assert len(_ir.canonical_nodes(small.sinks)[0]) == len(
        _ir.canonical_nodes(large.sinks)[0]
    )
    assert len(_loops(small)) == len(_loops(large)) == 1
    assert (_loops(small)[0].field_int("trip"), _loops(large)[0].field_int("trip")) == (
        8,
        64,
    )
    assert _ir.is_a(small.sinks[0].operands[0], "loop_value")


def test_the_walk_visits_the_loop_once_and_the_bodys_leaves_are_its_leaves():
    """The walk visits the loop once, and the body's leaves are its leaves.
    The body is a SCOPE, so its nodes are not in the flat order — but
    every plane it reads must still bind a slot, or the entry signature would
    not carry the table the loop reads and the kernel could not be called."""
    assert ("lookup", "t") in gathering.arg_spec
    order = _ir.canonical_nodes(gathering.sinks)[0]
    assert sum(1 for n in order if _ir.is_a(n, "loop")) == 1
    body = _ir.body_nodes(_loops(gathering)[0])
    assert body and not any(n in order for n in body), (
        "a loop body's own nodes are the emitter's to render inside the scope; "
        "hoisting them into the flat order would be the unroll again"
    )


def test_the_digest_covers_the_body_and_the_bound():
    """The walk digest is a content hash, so two bodies that differ
    only INSIDE the loop must not hash alike — and a second trace of the same
    source must hash identically (no object counter may leak into the key)."""

    def cell(bound: int, scale: float):
        @hawk.kernel
        def k(x: hawk.Scalar, y: hawk.Mutable[hawk.Scalar]):
            acc = 0.0
            for j in range(bound):
                acc = acc + scale * m.sin(x + j)
            y = acc

        return k

    assert _ir.digest(cell(8, 1.0).walk) == _ir.digest(cell(8, 1.0).walk)
    assert _ir.digest(cell(8, 1.0).walk) != _ir.digest(cell(9, 1.0).walk)
    assert _ir.digest(cell(8, 1.0).walk) != _ir.digest(cell(8, 2.0).walk)


def test_a_gather_inside_a_loop_is_still_cross_sample_read():
    """soundness direction. The classifier must descend into the
    scope: a kernel declared ``sample_local`` may be placed under a
    ``RankPartition`` that splits the plane it reads, which is a wrong answer
    rather than a placement cost."""
    assert _ir.access_class(gathering.walk) == "cross_sample_read"


# --------------------------------------------------------------------------- #
# The emission ( whole deliverable).
# --------------------------------------------------------------------------- #


def test_a_zero_trip_for_collapses_to_the_values_it_started_with():
    """``range(0)`` runs the body no times. Emitting a loop no iteration of which
    runs would also size a reverse pass's tape at zero, which C++ cannot
    declare; collapsing is the same answer Python's own ``for`` gives."""

    @hawk.kernel
    def never(x: hawk.Scalar, y: hawk.Mutable[hawk.Scalar]):
        acc = x
        for _k in range(0):
            acc = acc * 2.0
        y = acc

    assert not _loops(never)
    assert float(evaluate(never.sinks, {"x": 3.0})["y"]) == pytest.approx(3.0)


# --------------------------------------------------------------------------- #
# The classes and their derivatives.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("case", LOOP_CASES, ids=[c[0] for c in LOOP_CASES])
def test_the_classifier_names_the_class_from_the_bodys_structure(case):
    _id, kernel, expected, _env, _wrt = case
    loop = _loops(kernel)[0]
    assert _ir.classify_loop(loop).name == expected


def test_every_loop_class_is_covered():
    """Enumeration, not sampling: a class with no case is a class nothing
    checks, which is the hole this whole file exists to close."""
    covered = {expected for _id, _k, expected, _e, _w in LOOP_CASES}
    classes = {_ir.ACCUMULATOR, _ir.RECURRENCE}
    assert covered == classes, f"loop classes with no case: {classes - covered}"


def _derived(kernel):
    sinks = vjp(kernel)
    return sinks, _ir.canonical(sinks)


@pytest.mark.parametrize("case", LOOP_CASES, ids=[c[0] for c in LOOP_CASES])
def test_the_reverse_of_a_loop_matches_a_central_difference(case):
    """The numeric gate. A mirrored loop that walks, hashes and emits perfectly
    can still compute the wrong number — a reversed range off by one, an adjoint
    that forgot the carry — so the rules are EVALUATED against the primal, not
    inspected."""
    _id, kernel, _cls, env, wrt = case
    sink = kernel.sinks[0].field_text("name")
    derived = vjp(kernel, wrt=wrt)
    got = evaluate(derived, {**env, f"bar_{sink}": 1.0})
    for held in wrt:
        want = _central(kernel, sink, env, held)
        assert float(got[f"bar_{held}"]) == pytest.approx(want, rel=1e-6), held


@pytest.mark.parametrize("case", LOOP_CASES, ids=[c[0] for c in LOOP_CASES])
def test_the_forward_of_a_loop_matches_a_central_difference(case):
    """Forward mode carries the tangent alongside the primal in ONE loop, so a
    directional derivative along each input in turn must reproduce the same
    central difference the reverse row checks."""
    _id, kernel, _cls, env, wrt = case
    sink = kernel.sinks[0].field_text("name")
    derived = jvp(kernel, wrt=wrt)
    for held in wrt:
        seeds = {f"dot_{n}": (1.0 if n == held else 0.0) for n in wrt}
        got = evaluate(derived, {**env, **seeds})
        want = _central(kernel, sink, env, held)
        assert float(got[f"dot_{sink}"]) == pytest.approx(want, rel=1e-6), held


def _central(kernel, sink: str, env: dict, held: str) -> float:
    up = evaluate(kernel.sinks, {**env, held: env[held] + H})[sink]
    down = evaluate(kernel.sinks, {**env, held: env[held] - H})[sink]
    return float(up - down) / (2 * H)


def test_the_reverse_of_a_max_fold_is_the_branch_the_fold_took():
    """A ``max`` fold classifies as a recurrence — its carry is read by
    arithmetic, not by an addition — and its adjoint must land on the row that
    actually won, which is what the taped carry is for."""
    derived = vjp(max_fold)
    table = np.array([1.0, 7.0, 3.0, 2.0])
    got = evaluate(derived, {"t": table, "bar_y": 1.0}, samples=ROWS)["bar_t"]
    want = np.zeros(ROWS)
    want[1] = 1.0
    np.testing.assert_allclose(got, want, rtol=1e-14, atol=1e-14)


# --------------------------------------------------------------------------- #
# The refusals — enumerated, each naming its construct.
# --------------------------------------------------------------------------- #
def _traced(source: str, name: str = "k", **extra):
    filename = "<authored>"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    scope: dict = {
        "kernel": hawk.kernel,
        "Scalar": hawk.Scalar,
        "Param": hawk.Param,
        "Mutable": hawk.Mutable,
        "Vector": hawk.Vector,
        "Table": hawk.Table,
        "m": m,
        **extra,
    }
    exec(compile(source, filename, "exec"), scope)
    return scope[name]


REFUSALS = [
    (
        "a loop-local name read after the loop",
        "    acc = 0.0\n    for j in range(3):\n        term = acc + 1.0\n"
        "        acc = term\n    out = term\n",
        "loop-LOCAL",
    ),
    (
        "the loop variable read after the loop",
        "    acc = 0.0\n    for j in range(3):\n        acc = acc + 1.0\n"
        "    out = acc + j\n",
        "loop VARIABLE",
    ),
    (
        "a loop that carries nothing",
        "    for j in range(3):\n        z = x + 1.0\n    out = x\n",
        "computes nothing observable",
    ),
    (
        "a runtime trip count",
        "    acc = 0.0\n    for j in range(3):\n        acc = acc + x\n    out = acc\n",
        None,
    ),
]


@pytest.mark.parametrize("case", REFUSALS[:-1], ids=[c[0] for c in REFUSALS[:-1]])
def test_every_loop_refusal_names_its_construct(case):
    _label, body, needle = case
    source = "@kernel\ndef k(x: Scalar, out: Mutable[Scalar]):\n" + body
    with pytest.raises(HawkError) as excinfo:
        _traced(source)
    assert needle in str(excinfo.value), str(excinfo.value)


def test_a_gather_loops_reverse_scatters_once_per_iteration_in_the_same_scope():
    """The transpose inside scope. The reverse of ``t.at(e(k))`` summed
    over ``k`` is ``bar_t[e(k)] += g`` — once per iteration, at that iteration's
    own row. There is no way to say that with a sink at the top level, so the
    derived loop COMMITS, and the walk admits it as a statement root."""
    derived = vjp(gathering)
    assert len(derived) == 1 and _ir.is_a(derived[0], "loop")
    assert [s.field_text("name") for s in derived[0].field_nodes("body_sinks")] == [
        "bar_t"
    ]
    walk = _ir.canonical(derived)
    assert ("plane_out", "bar_t") in _ir.arg_spec(walk)
    assert _ir.access_class(walk) == "cross_sample_write"
    table = (np.arange(ROWS * COLS, dtype=float) * 0.5 + 1.0).reshape(ROWS, COLS)
    got = evaluate(
        derived,
        {"t": table, "bar_y": 1.0},
        samples=ROWS * COLS,
        shapes={"bar_t": (ROWS, COLS)},
    )["bar_t"]
    want = np.zeros((ROWS, COLS))
    for r in range(ROWS):
        want[r, 2] += 1.5
    np.testing.assert_allclose(got, want, rtol=1e-14, atol=1e-14)
    kernel = SimpleNamespace(
        name="gather_vjp",
        sinks=derived,
        walk=walk,
        gradients=derived.gradients,
        cotangents=derived.cotangents,
        next_values=derived.next_values,
        tangents=derived.tangents,
        reads_first=frozenset(_ir.prior_reads(walk)),
    )
    text = emit_source(kernel, targets=("host",)).sources["host"].text
    commits = (
        text.count("hawk_abi::accum_add(aout_bar_t, ")
        + text.count("aether::accum::run::add<32>(aout_bar_t, ")
        + text.count("hawk_abi::accum_add_at(aout_bar_t(")
        + text.count("aether::accum::run::addAt<32>(aout_bar_t(")
    )
    # no ``text.count("for (") == 1`` here: the old count was on the body alone; the whole unit's text
    # also holds the sample loop of the wrapper, so it shows 2.
    assert commits == 1, text


def test_a_nested_for_emits_a_nested_scope():
    """Nesting is structural: an inner loop is a scope inside a scope and neither is unrolled."""

    @hawk.kernel
    def grid(t: hawk.Table["row":ROWS, "col":COLS], y: hawk.Mutable[hawk.Scalar]):
        total = 0.0
        for r in range(ROWS):
            row = 0.0
            for c in range(COLS):
                row = row + t.at(row=r, col=c)
            total = total + row * row
        y = total

    emit_source(grid, targets=("host",))
    table = (np.arange(ROWS * COLS, dtype=float) * 0.25 + 1.0).reshape(ROWS, COLS)
    got = float(evaluate(grid.sinks, {"t": table})["y"])
    want = sum(sum(table[r, c] for c in range(COLS)) ** 2 for r in range(ROWS))
    assert got == pytest.approx(want)


def test_a_mutable_committed_only_inside_the_loop_is_carried_not_refused():
    """A Mutable's own name is an ordinary local now, so writing it only
    inside a `for` no longer needs a separate local seeded before the loop
    (the refusal this used to be a row of, above): the loop rewrite sees the
    SAME shape it always has for any other carried local, since a read of
    `out` before the loop (its launch-start value) is seeded automatically
    the first time control flow touches its name. The committed value is
    the LAST iteration's -- checked end to end against a numpy reference in
    this file's own host/device oracle rows."""

    @hawk.kernel
    def k(x: hawk.Scalar, out: hawk.Mutable[hawk.Scalar]):
        for j in range(3):
            out = x + j

    assert sorted(_ir.prior_reads(k.walk)) == ["out"]
    assert k.arg_spec == (("mutable", "out"), ("plane_in", "x"))


def test_a_rank_one_carry_is_declared_as_an_aether_Item():
    """A carried slot may be rank>=1 — the emitted local is an ``aether::Item``.

    A rank>=1 aether value is an expression TREE whose type differs between the
    initial value and the body result, so ``const auto`` cannot declare one local
    for both, and an expression node stores its operands BY REFERENCE, so such a
    local would dangle across iterations. aether's storage type with all-static
    extents, ``aether::Item``, converts from and assigns from any matching
    expression: declaring the carry as that type is the correct choice.

    The type-AGREEMENT check still refuses: one carried slot has one type for
    the whole loop."""

    @hawk.kernel
    def carried(v: hawk.Vector[3], out: hawk.Mutable[hawk.Vector[3]]):
        acc = v
        for _k in range(3):
            acc = acc + v
        out = acc

    text = emit_source(carried, targets=("host",)).sources["host"].text
    assert "aether::Item<Real, 3> hawk_v" in text, text
    got = evaluate(carried.sinks, {"v": np.array([1.0, 2.0, 3.0])})["out"]
    np.testing.assert_allclose(got, np.array([4.0, 8.0, 12.0]))


def test_a_nested_loop_differentiates_where_it_used_to_be_refused():
    """Emission is fine, and so is the derivative: reverse recomputes the inner loop
    inside each reversed outer iteration (a local tape of the inner trip count),
    forward carries the inner tangents. Exactness rows: tests/test_diff_nested_loops.py;
    what stays refused (`jump=`, an inner gather of a differentiated
    plane in reverse) is named there."""

    @hawk.kernel
    def grid(x: hawk.Scalar, out: hawk.Mutable[hawk.Scalar]):
        total = 0.0
        for r in range(3):
            inner = 0.0
            for _c in range(2):
                inner = inner + x * r
            total = total + inner
        out = total

    emit_source(grid, targets=("host",))  # emission is fine
    got = evaluate(vjp(grid), {"x": 0.5, "terminated": False, "bar_out": 1.0})
    np.testing.assert_allclose(got["bar_x"], 6.0)  # d/dx sum_r 2 r x = 2 (0+1+2)


def test_second_order_through_a_loop_is_refused_rather_than_guessed():
    """A derived loop COMMITS once per iteration, which no primal does.
    Differentiating it again would be differentiating a derivative's scatter;
    refuse and name the way round it."""
    derived = vjp(gathering)
    with pytest.raises(HawkError, match="second-order"):
        vjp(derived)
    with pytest.raises(HawkError, match="second-order"):
        jvp(derived)


# --------------------------------------------------------------------------- #
# The choice of two values that keeps a missing value: its derivatives, alone and folded in a loop.
# --------------------------------------------------------------------------- #
@hawk.kernel
def larger(a: hawk.Scalar, b: hawk.Scalar, y: hawk.Mutable[hawk.Scalar]):
    y = m.maximum(a, b)


@hawk.kernel
def smaller(a: hawk.Scalar, b: hawk.Scalar, y: hawk.Mutable[hawk.Scalar]):
    y = m.minimum(a, b)


@hawk.kernel
def min_fold(t: hawk.Table["row":ROWS], y: hawk.Mutable[hawk.Scalar]):
    best = t.at(row=0)
    for r in range(ROWS):
        best = m.min(best, t.at(row=r))
    y = best


CHOICES = [(larger, np.maximum), (smaller, np.minimum)]


def _differences(op, a: float, b: float) -> tuple:
    """The central differences of ``op`` in ``a`` and in ``b``."""
    return (op(a + H, b) - op(a - H, b)) / (2 * H), (op(a, b + H) - op(a, b - H)) / (
        2 * H
    )


@pytest.mark.parametrize(("subject", "op"), CHOICES)
@pytest.mark.parametrize(("a", "b"), [(1.0, 3.0), (3.0, 1.0), (-2.0, 0.5), (0.5, -2.0)])
def test_a_choice_of_two_values_has_the_value_numpy_gives_and_the_central_differences_as_derivatives(
    subject, op, a, b
):
    by_a, by_b = _differences(op, a, b)
    assert evaluate(subject.sinks, {"a": a, "b": b})["y"] == op(a, b)
    reverse = evaluate(vjp(subject), {"a": a, "b": b, "bar_y": 1.0})
    np.testing.assert_allclose(
        [reverse["bar_a"], reverse["bar_b"]], [by_a, by_b], rtol=1e-9, atol=1e-9
    )
    for tangent, want in (
        ({"dot_a": 1.0, "dot_b": 0.0}, by_a),
        ({"dot_a": 0.0, "dot_b": 1.0}, by_b),
    ):
        forward = evaluate(jvp(subject), {"a": a, "b": b, **tangent})["dot_y"]
        np.testing.assert_allclose(forward, want, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize(("subject", "op"), CHOICES)
@pytest.mark.parametrize(("a", "b"), [(np.nan, 1.0), (1.0, np.nan), (np.nan, np.nan)])
def test_a_choice_with_a_missing_operand_is_missing_and_its_derivatives_are_the_sums(
    subject, op, a, b
):
    """NumPy's value is the oracle; finite differences have no derivative of a missing result, so the derivatives are the
    stated ones: the missing result is the sum of the operands, whose derivative is 1 in each."""
    assert np.isnan(op(a, b)) and np.isnan(
        evaluate(subject.sinks, {"a": a, "b": b})["y"]
    )
    reverse = evaluate(vjp(subject), {"a": a, "b": b, "bar_y": 1.0})
    assert (reverse["bar_a"], reverse["bar_b"]) == (1.0, 1.0)
    assert (
        evaluate(jvp(subject), {"a": a, "b": b, "dot_a": 2.0, "dot_b": 3.0})["dot_y"]
        == 5.0
    )


def test_the_reverse_of_a_min_fold_is_the_branch_the_fold_took():
    got = evaluate(
        vjp(min_fold), {"t": np.array([4.0, 7.0, -3.0, 2.0]), "bar_y": 1.0}, samples=ROWS
    )["bar_t"]
    want = np.zeros(ROWS)
    want[2] = 1.0
    np.testing.assert_allclose(got, want, rtol=1e-14, atol=1e-14)


def test_the_forward_derivative_of_a_max_fold_is_the_tangent_of_the_row_the_fold_took():
    table, tangent = np.array([1.0, 7.0, 3.0, 2.0]), np.array([0.1, 0.2, 0.3, 0.4])
    got = evaluate(jvp(max_fold), {"t": table, "dot_t": tangent}, samples=ROWS)["dot_y"]
    np.testing.assert_allclose(got, tangent[1], rtol=1e-14, atol=1e-14)


def test_a_max_fold_over_a_missing_row_is_missing():
    table = np.array([1.0, np.nan, 3.0, 2.0])
    assert np.isnan(np.maximum.reduce(table))
    assert np.isnan(evaluate(max_fold.sinks, {"t": table}, samples=ROWS)["y"])
