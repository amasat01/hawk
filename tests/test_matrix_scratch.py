# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Matrices past the fold threshold (16 elements) in derivative and stepping kernels, run on the host.

Every value such a kernel computes is read where it lies, written straight into its reader, or held in a per-sample
scratch plane (``hd<k>`` in the unit's ``team_planes``); none is a matrix-sized local. These rows check what that must
keep and what it must make possible:

- the primal of each linear-algebra family matches numpy as the linear-algebra rows check it, and the primal a
  derivative kernel computes is bit-equal to the primal kernel's own (the same compiled factorisation);
- each derivative is inside the operand bound ``|got - ref| <= 4 n u R(|x|)``: ``ref`` is the numpy interpreter
  of the derivative IR (``_eval``) on the same factor, ``u = 2**-53`` and ``R`` the rule of the family evaluated on
  the operands' magnitudes, so the bound scales with what the arithmetic touched, not with the result;
- ``eye``, ``diag`` and ``tril`` are a few nodes at every size, and give numpy's bits;
- the held planes show in the description, a stepping kernel launches as often as one with a small matrix, and a
  stepping kernel whose step reads a product or solve of a value that does not change with the step builds and runs.
"""

from __future__ import annotations

import pathlib
import time

import _eval
import numpy as np
import pytest
from _eval import evaluate
from conftest import sidecar_of

import hawk
import hawk.math as hm
from hawk import Matrix, Mutable, Param, Scalar, Terminated, Vector, _ir
from hawk._place import as_target
from hawk.diff import jvp, vjp
from hawk.trace.kernel import Kernel

# a failed or degenerate branch a mask discards is still evaluated by the interpreter
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")

CTX = _ir.new_context()
F64 = "f64"
SAMPLES = 3
SIZES = (33, 48)
UNIT_ROUNDOFF = 2.0**-53
EPS = np.finfo(np.float64).eps
FAMILIES = ("eigh_wv", "eigh_w", "chol_l", "chol_x", "chol_from_x", "lu_det")
DERIVATIVES = {"jvp": jvp, "vjp": vjp}


# --- kernels -----------------------------------------------------------------------


def _t(*shape):
    return _ir.TensorType(shape, F64)


def _assign(name, value, shape):
    return _ir.make_node("Assign", _t(*shape), (value,), name=name)


def _family_kernel(family, n):
    """The primal of one family: a factorisation of ``A`` and the one reader the family names."""
    a = _ir.leaf(CTX, "vocab_read", "plane_in", "A", _t(n, n))
    b = _ir.leaf(CTX, "vocab_read", "plane_in", "b", _t(n))
    if family in ("eigh_wv", "eigh_w"):
        f = _ir.make("eigh", (a,))
        sinks = [_assign("w", _ir.make("eigh_w", (f,)), (n,))]
        if family == "eigh_wv":
            sinks.append(_assign("V", _ir.make("eigh_v", (f,)), (n, n)))
    elif family == "chol_l":
        sinks = [_assign("L", _ir.as_matrix(_ir.make("chol", (a,))), (n, n))]
    elif family == "chol_x":
        sinks = [_assign("x", _ir.make("cho_solve", (_ir.make("chol", (a,)), b)), (n,))]
    elif family == "chol_from_x":
        sinks = [
            _assign("x", _ir.make("cho_solve", (_ir.make("chol_from", (a,)), b)), (n,))
        ]
    else:
        sinks = [_assign("det", _ir.make("lu_det", (_ir.make("lu", (a,)),)), ())]
    return Kernel(f"scratch_{family}_{n}", tuple(sinks))


def _matrices(family, n, rng):
    """Well-conditioned inputs of the family: symmetric with separated eigenvalues, SPD, a lower factor, general."""
    if family in ("eigh_wv", "eigh_w"):
        q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        s = (q * np.linspace(1.0, 2.0 * n, n)) @ q.T
        return (s + s.T) / 2
    if family in ("chol_l", "chol_x"):
        g = rng.standard_normal((n, n)) / np.sqrt(n)
        return g @ g.T + np.eye(n)
    if family == "chol_from_x":
        return np.tril(rng.standard_normal((n, n)), -1) / np.sqrt(n) + np.diag(
            1.0 + rng.random(n)
        )
    return rng.standard_normal((n, n)) / np.sqrt(n) + 2.0 * np.eye(n)


def _symmetric(rng, n):
    g = rng.standard_normal((n, n))
    return (g + g.T) / 2


# --- builds and runs ---------------------------------------------------------------


@pytest.fixture(scope="module")
def build(tmp_path_factory, cache_dir):
    root = tmp_path_factory.mktemp("matrix_scratch")
    homes = {}

    def make(kernel, primal=None, cache=None):
        kw = dict(
            targets=("host",),
            cache_dir=cache or cache_dir,
            options={"host.profile": "native"},
        )
        extra = {}
        if primal is not None:
            if primal.name not in homes:
                homes[primal.name] = hawk.build(
                    [primal], pathlib.Path(root) / primal.name, **kw
                )
            extra = {"derivative": {kernel.name: (primal.name, homes[primal.name].key)}}
        return hawk.build([kernel], pathlib.Path(root) / kernel.name, **kw, **extra)

    return make


def _plane(a):
    plane = np.ascontiguousarray(np.asarray(a).reshape(SAMPLES, -1).T)
    return plane[0] if plane.shape[0] == 1 else plane


def _widths(kernel):
    return {
        s.field_text("name"): int(np.prod(_ir.type_of(s).shape or (1,)))
        for s in kernel.sinks
    }


def _run(bundle, kernel, inputs):
    """The outputs ``{name: (SAMPLES, width)}`` of one run over ``inputs`` (``{name: (SAMPLES, ...)}``)."""
    compiled = hawk.load(bundle.directory, kernel.name, sidecar_of(bundle, kernel.name))
    declared = {name for _, name in kernel.arg_spec}
    widths = _widths(kernel)
    sink = {
        name: np.zeros(SAMPLES if w == 1 else (w, SAMPLES))
        for name, w in widths.items()
    }
    hawk.run(
        compiled, **{k: _plane(v) for k, v in inputs.items() if k in declared}, **sink
    )
    return {
        name: plane.reshape(widths[name], SAMPLES).T for name, plane in sink.items()
    }


def _seeds(family, mode, primal, inputs, rng):
    """Tangents of the inputs (``dot_A`` symmetric for the symmetric families) or cotangents of the outputs."""
    n = inputs["A"].shape[-1]
    if mode == "jvp":
        da = np.stack([_symmetric(rng, n) for _ in range(SAMPLES)])
        if family in ("chol_from_x", "lu_det"):
            da = rng.standard_normal(da.shape)
        return {"dot_A": da, "dot_b": rng.standard_normal(inputs["b"].shape)}
    return {
        f"bar_{name}": rng.standard_normal((SAMPLES, *_ir.type_of(s).shape))
        for s in primal.sinks
        for name in (s.field_text("name"),)
    }


def _case(build, family, mode, n):
    """The primal and derivative runs of one family at ``n``: inputs, seeds, both results and the kernels."""
    rng = np.random.default_rng(7919 * n + FAMILIES.index(family))
    primal = _family_kernel(family, n)
    derived = Kernel(f"{primal.name}_{mode}", DERIVATIVES[mode](primal))
    inputs = {
        "A": np.stack([_matrices(family, n, rng) for _ in range(SAMPLES)]),
        "b": rng.standard_normal((SAMPLES, n)),
    }
    seeds = _seeds(family, mode, primal, inputs, rng)
    primal_out = _run(build(primal), primal, inputs)
    if family == "eigh_w":
        # the eigenvectors the rule reads, from the same compiled factorisation
        vectors = _family_kernel("eigh_wv", n)
        primal_out["V"] = _run(build(vectors), vectors, inputs)["V"]
    bundle = build(derived, primal)
    return (
        primal,
        derived,
        bundle,
        inputs,
        seeds,
        primal_out,
        _run(bundle, derived, {**inputs, **seeds}),
    )


# --- the operand bound -------------------------------------------------------------


def _phi(x):
    """The lower triangle with half the diagonal: the projection of the Cholesky rules."""
    return np.tril(x, -1) + np.diag(np.diag(x)) / 2


def _eigh_gaps(w):
    """``F_ij = 1 / (w_j - w_i)`` off the diagonal, 0 on it."""
    gap = w[None, :] - w[:, None]
    np.fill_diagonal(gap, 1.0)
    f = 1.0 / gap
    np.fill_diagonal(f, 0.0)
    return f


def _symmetric_part(r):
    """The magnitude of ``(X + X^T) / 2`` from that of ``X``: the rules of a symmetric input return the adjoint of its
    symmetric part."""
    return (r + r.T) / 2


def operand_magnitude(family, mode, x):
    """``R(|x|)`` per derivative output: the family's rule evaluated on the operands' magnitudes, in float64.

    ``x`` holds the sample's input ``A``, ``b``, its seeds (``dot_*`` or ``bar_*``) and the factor the derivative
    reads (``w``, ``V`` of ``eigh``; the lower factor ``L``; the solution ``x`` and the inverse of ``A``). A product
    ``A B`` gives ``|A| |B|``; the families' rules compose it."""
    mag = {k: np.abs(v) for k, v in x.items()}
    ainv = mag["Ainv"]
    if family in ("eigh_wv", "eigh_w"):
        v, f = mag["V"], np.abs(_eigh_gaps(x["w"]))
        if mode == "jvp":
            s = v.T @ mag["dot_A"] @ v
            return (
                {"dot_w": np.diag(s), "dot_V": v @ (f * s)}
                if family == "eigh_wv"
                else {"dot_w": np.diag(s)}
            )
        inner = np.diag(mag["bar_w"]) + (
            f * (v.T @ mag["bar_V"]) if "bar_V" in mag else 0.0
        )
        return {"bar_A": _symmetric_part(v @ inner @ v.T)}
    if family == "chol_l":
        low, linv = mag["L"], np.abs(np.linalg.inv(x["L"]))
        if mode == "jvp":
            return {"dot_L": low @ _phi(linv @ mag["dot_A"] @ linv.T)}
        return {"bar_A": _symmetric_part(linv.T @ _phi(low.T @ mag["bar_L"]) @ linv)}
    if family == "lu_det":
        det = abs(np.linalg.det(x["A"]))
        if mode == "jvp":
            return {"dot_det": det * np.sum(ainv.T * mag["dot_A"])}
        # the inverse is solves against ``A``: a solve's operand rule adds ``|A^-1| |A|`` to its result's magnitude
        return {"bar_A": mag["bar_det"] * det * (ainv @ mag["A"] @ ainv).T}
    xs = mag["x"]
    if mode == "jvp":
        da = mag["dot_A"]
        if family == "chol_from_x":
            low, dl = mag["L"], np.tril(mag["dot_A"])
            da = dl @ low.T + low @ dl.T
        return {"dot_x": ainv @ (mag["dot_b"] + da @ xs)}
    bar_b = ainv @ mag["bar_x"]
    outer = np.outer(bar_b, xs)
    if family == "chol_from_x":
        return {"bar_A": np.tril((outer + outer.T) @ mag["L"]), "bar_b": bar_b}
    return {"bar_A": _symmetric_part(outer), "bar_b": bar_b}


def _factor_of(family, a, primal_sample):
    """The factor the derivative reads, for the bound and for the interpreter: the compiled ``w``, ``V`` of ``eigh``
    (so the reference differentiates the same eigenvectors), else numpy's."""
    out = {"A": a, "Ainv": np.linalg.inv(a)}
    if family in ("eigh_wv", "eigh_w"):
        n = len(a)
        w, v = np.linalg.eigh((a + a.T) / 2)
        out.update(
            w=primal_sample.get("w", w),
            V=primal_sample["V"].reshape(n, n) if "V" in primal_sample else v,
        )
    elif family == "chol_l":
        out["L"] = primal_sample["L"].reshape(len(a), len(a))
    elif family == "chol_x":
        out["L"] = np.linalg.cholesky(a)
    elif family == "chol_from_x":
        out["L"] = np.tril(a)
        out["Ainv"] = np.linalg.inv(out["L"] @ out["L"].T)
    return out


def _with_compiled_factor(monkeypatch, family, factor):
    """The interpreter's factorisation returns the compiled factor of the sample where the kernel shows it: the
    eigenpairs of ``eigh``, the lower factor of ``chol``."""
    if "w" in factor:

        def eigh(a):
            return _eval._Factor(
                w=factor["w"], v=factor["V"], info=0, n=len(factor["w"])
            )

        monkeypatch.setitem(_eval._LINALG, "eigh", eigh)
    elif family == "chol_l":

        def chol(a):
            return _eval._Factor(l=factor["L"], info=0, n=len(factor["L"]))

        monkeypatch.setitem(_eval._LINALG, "chol", chol)


# --- primal and derivative values ---------------------------------------------------


def _assert_primal_matches_numpy(family, a, b, got):
    n = len(a)
    if family in ("eigh_wv", "eigh_w"):
        tol = 100 * n * EPS * np.abs(a).max() * n
        np.testing.assert_allclose(got["w"], np.linalg.eigvalsh(a), rtol=0, atol=tol)
        if "V" in got:
            v = got["V"].reshape(n, n)
            np.testing.assert_allclose(a @ v, v * got["w"], rtol=0, atol=tol)
    elif family == "chol_l":
        low = got["L"].reshape(n, n)
        assert (
            np.abs(low - np.linalg.cholesky(a)).max() < 50 * n * EPS * np.abs(a).max()
        )
    elif family in ("chol_x", "chol_from_x"):
        full = a if family == "chol_x" else np.tril(a) @ np.tril(a).T
        x = got["x"]
        assert np.abs(full @ x - b).max() < 50 * n * EPS * (
            np.abs(full).max() * np.abs(x).max() + np.abs(b).max()
        )
    else:
        sign, logdet = np.linalg.slogdet(a)
        assert got["det"][0] == pytest.approx(sign * np.exp(logdet), rel=1e-9 * n)


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("mode", sorted(DERIVATIVES))
@pytest.mark.parametrize("family", FAMILIES)
def test_each_family_derivative_is_inside_the_operand_bound_and_keeps_the_primal_bits(
    build, monkeypatch, family, mode, n
):
    primal, derived, _, inputs, seeds, primal_out, got = _case(build, family, mode, n)
    for sample in range(SAMPLES):
        a, b = inputs["A"][sample], inputs["b"][sample]
        mine = {k: v[sample] for k, v in primal_out.items()}
        _assert_primal_matches_numpy(family, a, b, mine)
        for name, values in mine.items():
            if name in got:
                np.testing.assert_array_equal(
                    got[name][sample].view(np.uint64),
                    values.view(np.uint64),
                    err_msg=f"{name} of the derivative kernel, sample {sample}",
                )
        factor = _factor_of(family, a, mine)
        _with_compiled_factor(monkeypatch, family, factor)
        env = {"A": a, "b": b, **{k: v[sample] for k, v in seeds.items()}}
        ref = evaluate(derived.sinks, env)
        bound = operand_magnitude(
            family, mode, {**env, **factor, "x": mine.get("x", 0.0)}
        )
        for name, magnitude in bound.items():
            want = np.asarray(ref[name], dtype=float).reshape(-1)
            limit = (
                4 * n * UNIT_ROUNDOFF * np.asarray(magnitude, dtype=float).reshape(-1)
            )
            excess = np.abs(got[name][sample] - want) - limit
            assert excess.max() <= 0, (
                f"{name} sample {sample}: |got - ref| passes 4 n u R(|x|) by "
                f"{excess.max():.3g} at entry {int(np.argmax(excess))}"
            )


def test_the_second_derivative_of_the_eigenvalues_at_33_is_finite(build):
    """The rule's gaps divide by zero at no entry, so no branch of their derivative builds ``0 * inf``."""
    n, rng = 33, np.random.default_rng(33)
    primal = _family_kernel("eigh_w", n)
    first = Kernel(f"{primal.name}_vjp", vjp(primal))
    second = Kernel(f"{primal.name}_vjp_jvp", jvp(first))
    inputs = {
        "A": np.stack([_matrices("eigh_w", n, rng) for _ in range(SAMPLES)]),
        "b": rng.standard_normal((SAMPLES, n)),
        "bar_w": rng.standard_normal((SAMPLES, n)),
        "dot_A": np.stack([_symmetric(rng, n) for _ in range(SAMPLES)]),
        "dot_bar_w": rng.standard_normal((SAMPLES, n)),
    }
    got = _run(build(second, primal), second, inputs)
    for name, values in got.items():
        assert np.isfinite(values).all(), (
            f"{name} has {int(np.isnan(values).sum())} NaN"
        )


# --- the held planes ---------------------------------------------------------------


def _held_planes(description):
    """The names of the per-sample scratch planes (``hd<k>``) anywhere in a host view's ``team_planes``."""
    found = set()

    def walk(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "team_planes" and isinstance(value, dict):
                    found.update(p for p in value if p.startswith("hd"))
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(description)
    return found


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize(
    "family,mode,holds",
    [("eigh_wv", "jvp", True), ("chol_l", "vjp", True), ("lu_det", "vjp", False)],
)
def test_the_description_shows_the_held_planes_of_the_derivative_stages_that_hold_a_matrix(
    build, family, mode, holds, n
):
    primal = _family_kernel(family, n)
    derived = Kernel(f"{primal.name}_{mode}", DERIVATIVES[mode](primal))
    view = as_target(sidecar_of(build(derived, primal), derived.name), "host")
    planes = _held_planes(view)
    assert bool(planes) == holds, (
        f"held planes {sorted(planes)}; a held matrix is expected: {holds}"
    )


def test_the_lu_reverse_of_128_builds_in_under_30_seconds(build, tmp_path):
    """Each value of the reverse is a rolled loop, never a statement per element the compiler unrolls (minutes)."""
    primal = _family_kernel("lu_det", 128)
    derived = Kernel(f"{primal.name}_vjp", vjp(primal))
    build(primal)
    start = time.perf_counter()
    build(derived, primal, cache=str(tmp_path / "cold"))
    assert time.perf_counter() - start < 30


# --- eye, diag, tril ---------------------------------------------------------------


def _builders(n):
    @hawk.kernel
    def identity(y: Mutable[Matrix[n, n]]):
        y = hm.eye(n)

    @hawk.kernel
    def diagonal(v: Vector[n], y: Mutable[Matrix[n, n]]):
        y = hm.diag(v)

    @hawk.kernel
    def lower(a: Matrix[n, n], y: Mutable[Matrix[n, n]]):
        y = hm.tril(a)

    return {"eye": identity, "diag": diagonal, "tril": lower}


def _node_count(kernel):
    return len(_ir.dump_text(list(kernel.sinks)).splitlines())


def test_eye_diag_and_tril_are_as_many_nodes_at_48_as_at_33():
    small, large = _builders(33), _builders(48)
    counts = {
        name: (_node_count(small[name]), _node_count(large[name])) for name in small
    }
    assert all(a == b for a, b in counts.values()), counts


@pytest.mark.parametrize("n", (3, 33))
@pytest.mark.parametrize("name", ("eye", "diag", "tril"))
def test_eye_diag_and_tril_give_numpys_bits(name, n):
    """Reference: numpy's ``eye``, ``diag`` and ``tril``; each entry is a copy, a constant or a product by one."""
    rng = np.random.default_rng(n)
    v, a = rng.standard_normal((SAMPLES, n)), rng.standard_normal((SAMPLES, n, n))
    v[0, 0], a[0, 1, 0], a[1, 0, 1] = -0.0, -0.0, np.inf
    given = {"eye": {}, "diag": {"v": _plane(v)}, "tril": {"a": _plane(a)}}[name]
    y = np.zeros((n * n, SAMPLES))
    hawk.deploy(_builders(n)[name], targets=("host",))(
        **given, y=y, layout="samples_last"
    )
    want = {
        "eye": lambda s: np.eye(n),
        "diag": lambda s: np.diag(v[s]),
        "tril": lambda s: np.tril(a[s]),
    }[name]
    for sample in range(SAMPLES):
        np.testing.assert_array_equal(
            y[:, sample].reshape(n, n).view(np.uint64),
            want(sample).view(np.uint64),
            err_msg=f"sample {sample}",
        )


# --- stepping kernels --------------------------------------------------------------


def _stepping(n):
    """A step whose ``n x n`` product changes with the step and is read twice."""

    @hawk.kernel(steps="auto")
    def twice(
        a: Matrix[n, n],
        end: Param,
        terminated: Terminated,
        x: Mutable[Vector[n]],
        t: Mutable[Scalar],
    ):
        b = (a * (1.0 + 0.01 * t)) @ a
        x = b @ (0.5 * x) + b @ (0.25 * x)
        t = t + 1.0
        terminated = t >= end

    return twice


def _launches(n):
    rng = np.random.default_rng(n)
    a = rng.standard_normal((SAMPLES, n, n)) / n
    result = hawk.simulate(
        _stepping(n),
        max_steps=200,
        a=_plane(a),
        end=40.0,
        x=_plane(rng.standard_normal((SAMPLES, n))),
        t=np.zeros(SAMPLES),
    )
    assert result.status == "done", result.report
    return result.report.launches


def test_a_step_that_holds_a_33_by_33_product_launches_as_often_as_one_with_a_small_matrix():
    assert _launches(33) == _launches(4)


def _product_step(n):
    @hawk.kernel(steps="auto")
    def hold(
        a: Matrix[n, n],
        end: Param,
        terminated: Terminated,
        x: Mutable[Vector[n]],
        t: Mutable[Scalar],
    ):
        b = a @ a
        x = b @ (1.0 * x)
        t = t + 1.0
        terminated = t >= end

    return hold


def _solve_step(n):
    @hawk.kernel(steps="auto")
    def hold(
        a: Matrix[n, n],
        end: Param,
        terminated: Terminated,
        x: Mutable[Vector[n]],
        t: Mutable[Scalar],
    ):
        y, _ = hm.solve(a, 1.0 * x)
        x = y
        t = t + 1.0
        terminated = t >= end

    return hold


STEPS = 3


def _three_steps(kernel, n, a, x0):
    result = hawk.simulate(
        kernel,
        max_steps=10,
        a=_plane(a),
        end=float(STEPS),
        x=_plane(x0),
        t=np.zeros(SAMPLES),
    )
    # a launch of an automatic kernel runs a whole bin of steps; each sample stops counting at its own end
    assert result.status == "done" and np.all(np.asarray(result.t) == STEPS), (
        result.report
    )
    return np.asarray(result.x).reshape(n, SAMPLES).T


@pytest.mark.parametrize("n", (16, 33))
def test_a_step_reading_a_product_of_a_value_the_step_does_not_change_builds_and_runs(
    n,
):
    """Reference: numpy's ``(a @ a) @ x`` three times; bound ``4 n u`` times the steps' operand magnitudes."""
    rng = np.random.default_rng(n)
    a, x0 = (
        rng.standard_normal((SAMPLES, n, n)) / np.sqrt(n),
        rng.standard_normal((SAMPLES, n)),
    )
    got = _three_steps(_product_step(n), n, a, x0)
    for sample in range(SAMPLES):
        b, mag, x = (
            a[sample] @ a[sample],
            np.abs(a[sample]) @ np.abs(a[sample]),
            x0[sample],
        )
        bound = np.abs(x)
        for _ in range(STEPS):
            x, bound = b @ x, mag @ bound
        np.testing.assert_array_less(
            np.abs(got[sample] - x), 4 * n * STEPS * UNIT_ROUNDOFF * bound + 1e-300
        )


@pytest.mark.parametrize("n", (16,))
def test_a_step_reading_a_solve_of_a_value_the_step_does_not_change_builds_and_runs(n):
    """Reference: numpy's ``solve(a, x)`` three times, held to the backward error of the solve rows."""
    rng = np.random.default_rng(n + 1)
    a = rng.standard_normal((SAMPLES, n, n)) / np.sqrt(n) + 2.0 * np.eye(n)
    x0 = rng.standard_normal((SAMPLES, n))
    got = _three_steps(_solve_step(n), n, a, x0)
    for sample in range(SAMPLES):
        want = x0[sample]
        for _ in range(STEPS):
            want = np.linalg.solve(a[sample], want)
        cond = np.linalg.cond(a[sample])
        assert (
            np.abs(got[sample] - want).max()
            < 50 * STEPS * n * EPS * cond * np.abs(want).max()
        )
