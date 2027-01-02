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
from conftest import gamma, host_storage, normal_equations_bound, roundoff, sidecar_of

import hawk
import hawk.math as hm
from hawk import Matrix, Mutable, Param, Scalar, Terminated, Vector, _ir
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


@pytest.mark.parametrize(
    "family,mode,n,arrays,planes",
    [
        ("eigh_wv", "jvp", 33, True, False),
        ("eigh_wv", "jvp", 48, True, False),
        ("chol_l", "vjp", 33, True, False),
        ("chol_l", "vjp", 48, True, False),
        ("lu_det", "vjp", 33, False, False),
        ("eigh_wv", "jvp", 64, True, False),
        ("eigh_wv", "jvp", 72, True, True),
    ],
)
def test_the_host_description_shows_whether_a_derivative_keeps_its_matrices_in_local_arrays_or_planes(
    build, family, mode, n, arrays, planes
):
    """Each held matrix of a derivative stage is stated where the host backend keeps it: in the function's own arrays
    (``local_arrays``: a count, and its bytes, n x n doubles each) or in a held plane. The eigenvector tangent holds four
    values: at 64 the four of 32 KiB fill the per-stage budget (131072 bytes) exactly, and at 72 three fill it and the fourth
    is a plane."""
    primal = _family_kernel(family, n)
    derived = Kernel(f"{primal.name}_{mode}", DERIVATIVES[mode](primal))
    held, values, size = host_storage(build(derived, primal), derived.name)
    assert (values > 0, bool(held)) == (arrays, planes), (
        f"local arrays {values} ({size} bytes), held planes {sorted(held)}"
    )
    assert size == values * n * n * 8 <= 131072


def test_the_lu_reverse_of_128_builds_in_under_30_seconds(build, tmp_path):
    """Each value of the reverse is a rolled loop, never a statement per element the compiler unrolls (minutes)."""
    primal = _family_kernel("lu_det", 128)
    derived = Kernel(f"{primal.name}_vjp", vjp(primal))
    build(primal)
    start = time.perf_counter()
    build(derived, primal, cache=str(tmp_path / "cold"))
    assert time.perf_counter() - start < 30


# --- a held product read by a dispatch and by a loop -------------------------------


def _product_bound(magnitude, products, n):
    """Twice ``gamma(products n + 1)`` of the same expression evaluated on ``|A|``: the first-order bound of a chain of
    ``products`` matrix products of ``n`` terms each (and one addition), for this result and for NumPy's alike."""
    return 2 * gamma(products * n + 1, "float64") * magnitude


def _dispatched(n, strategy):
    @hawk.kernel
    def held_then_dispatched(
        A: Matrix[n, n], arm: hawk.Int32, y: Mutable[Matrix[n, n]]
    ):
        p = A @ A
        y = hm.dispatch(arm, [p @ A, p + A, p @ p], strategy=strategy)

    return held_then_dispatched


@pytest.mark.parametrize("strategy", ("switch", "predicated", "segmented"))
@pytest.mark.parametrize("n", (9, 33))
def test_a_dispatch_whose_arms_read_a_product_made_before_it_matches_numpy(
    build, n, strategy
):
    rng = np.random.default_rng(n)
    a = rng.uniform(-1, 1, (SAMPLES, n, n)) / np.sqrt(n)
    arm = np.arange(SAMPLES, dtype=np.int32) % 3
    kernel = _dispatched(n, strategy)
    bundle = build(kernel)
    # a segmented dispatch is published as one unit per arm; a launch of the first runs the whole group
    name = f"{kernel.name}__k0" if strategy == "segmented" else kernel.name
    compiled = hawk.load(bundle.directory, name, sidecar_of(bundle, name))
    y = np.zeros((n * n, SAMPLES))
    hawk.run(compiled, A=_plane(a), arm=arm, y=y)
    got = y.T.reshape(SAMPLES, n, n)
    for k in range(SAMPLES):
        x, size = a[k], np.abs(a[k])
        want, magnitude = (
            (x @ x @ x, size @ size @ size),
            (x @ x + x, size @ size + size),
            (x @ x @ x @ x, size @ size @ size @ size),
        )[arm[k]]
        assert (np.abs(got[k] - want) <= _product_bound(magnitude, 3, n)).all(), (
            f"sample {k}, arm {arm[k]}"
        )


def _carried(n, trips):
    @hawk.kernel
    def carried_through_a_product(
        A: Matrix[n, n], M0: Matrix[n, n], y: Mutable[Matrix[n, n]]
    ):
        carry = M0
        for _k in range(trips):
            p = carry @ A
            carry = p @ A
        y = carry

    return carried_through_a_product


@pytest.mark.parametrize("n", (9, 33))
def test_a_loop_whose_carried_value_is_read_through_a_product_made_in_the_body_matches_numpy(
    build, n
):
    trips = 3
    rng = np.random.default_rng(100 + n)
    a = rng.uniform(-1, 1, (SAMPLES, n, n)) / np.sqrt(n)
    m0 = rng.uniform(-1, 1, (SAMPLES, n, n))
    kernel = _carried(n, trips)
    bundle = build(kernel)
    compiled = hawk.load(bundle.directory, kernel.name, sidecar_of(bundle, kernel.name))
    y = np.zeros((n * n, SAMPLES))
    hawk.run(compiled, A=_plane(a), M0=_plane(m0), y=y)
    got = y.T.reshape(SAMPLES, n, n)
    for k in range(SAMPLES):
        step, size = (
            np.linalg.matrix_power(a[k], 2 * trips),
            np.linalg.matrix_power(np.abs(a[k]), 2 * trips),
        )
        bound = _product_bound(np.abs(m0[k]) @ size, 2 * trips, n)
        assert (np.abs(got[k] - m0[k] @ step) <= bound).all(), f"sample {k}"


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


# --- a factorisation a step reads ---------------------------------------------------
#
# A factorisation of a per-sample operand that a step reads is made once ahead of the step loop and read in each step:
# up to 8x8 its factor stays in the thread, from 9 to 32 it is held in per-sample planes and solved in place, above 32
# (and qr at every size) it is refused by name. Each sample stops at its own ``end``, so the samples take different step
# counts over different operands.

FACTOR_SIZES = (4, 5, 6, 7, 8, 9, 16, 32)
ENDS = np.array([2.0, 3.0, 5.0])
FACTOR_FAMILIES = ("lu", "chol", "chol_from", "eigh")


def _factor_step(family, n):
    """A stepping kernel whose step solves against a factor of ``a`` (computed from it ahead of the loop)."""
    if family == "lu":

        @hawk.kernel(steps="auto")
        def lu_step(
            a: Matrix[n, n],
            end: Scalar,
            terminated: Terminated,
            x: Mutable[Vector[n]],
            t: Mutable[Scalar],
        ):
            y, _ = hm.solve(a + 4.0 * hm.eye(n), 1.0 * x)
            x = y
            t = t + 1.0
            terminated = t >= end

        return lu_step
    if family == "chol":

        @hawk.kernel(steps="auto")
        def chol_step(
            a: Matrix[n, n],
            end: Scalar,
            terminated: Terminated,
            x: Mutable[Vector[n]],
            t: Mutable[Scalar],
        ):
            factor, _ = hm.cholesky(a @ hm.transpose(a) + 4.0 * hm.eye(n))
            x = hm.cho_solve(factor, 1.0 * x)
            t = t + 1.0
            terminated = t >= end

        return chol_step
    if family == "chol_from":

        @hawk.kernel(steps="auto")
        def chol_from_step(
            a: Matrix[n, n],
            end: Scalar,
            terminated: Terminated,
            x: Mutable[Vector[n]],
            t: Mutable[Scalar],
        ):
            factor, _ = hm.chol_from(hm.tril(a) + 4.0 * hm.eye(n))
            x = hm.cho_solve(factor, 1.0 * x)
            t = t + 1.0
            terminated = t >= end

        return chol_from_step

    @hawk.kernel(steps="auto")
    def eigh_step(
        a: Matrix[n, n],
        end: Scalar,
        terminated: Terminated,
        x: Mutable[Vector[n]],
        t: Mutable[Scalar],
        w: Mutable[Vector[n]],
        v: Mutable[Matrix[n, n]],
    ):
        values, vectors, _ = hm.eigh(a)
        x = vectors @ ((hm.transpose(vectors) @ (1.0 * x)) / values)
        w = values
        v = vectors
        t = t + 1.0
        terminated = t >= end

    return eigh_step


def _factor_operands(family, n):
    """Per-sample ``a`` and ``x0``; for eigh a symmetric ``a`` with eigenvalues 1, 3, 5, ... (gaps of 2)."""
    rng = np.random.default_rng(100 * n + FACTOR_FAMILIES.index(family))
    x0 = rng.standard_normal((SAMPLES, n))
    if family != "eigh":
        return rng.standard_normal((SAMPLES, n, n)) / np.sqrt(n), x0
    mats = []
    for _ in range(SAMPLES):
        q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        s = (q * (1.0 + 2.0 * np.arange(n))) @ q.T
        mats.append((s + s.T) / 2)
    return np.stack(mats), x0


def _factor_run(family, n, a, x0, xp=np):
    """Run the family's stepping kernel over the samples; the arrays are NumPy's or CuPy's (``xp``)."""
    planes = dict(
        a=xp.asarray(_plane(a)),
        end=xp.asarray(ENDS),
        x=xp.asarray(_plane(x0)),
        t=xp.zeros(SAMPLES),
    )
    if family == "eigh":
        planes.update(w=xp.zeros((n, SAMPLES)), v=xp.zeros((n * n, SAMPLES)))
    result = hawk.simulate(_factor_step(family, n), max_steps=20, **planes)
    outputs = ("x", "t", "w", "v") if family == "eigh" else ("x", "t")
    host = {
        name: np.asarray(
            getattr(result, name).get() if xp is not np else getattr(result, name)
        )
        for name in outputs
    }
    assert result.status == "done" and np.array_equal(host["t"], ENDS), result.report
    return host


def _solve_reference(family, a):
    """The matrix each step solves against, and the magnitude of what its factorisation touches."""
    n = len(a)
    if family == "lu":
        m = a + 4.0 * np.eye(n)
        return m, np.abs(m)
    if family == "chol":
        return a @ a.T + 4.0 * np.eye(n), np.abs(a) @ np.abs(a).T + 4.0 * np.eye(n)
    low = np.tril(a) + 4.0 * np.eye(n)
    return low @ low.T, np.abs(low) @ np.abs(low).T


def _assert_solve_steps(family, n, a, x0, got):
    """Oracle: NumPy's ``solve`` applied ``end`` times. Bound per step: a solve of ``M y = x`` is the exact solve of a
    problem moved by ``4 n u`` times its operands' magnitudes, ``|M^-1| (|M| |y| + |x|)``, and an earlier step's error
    passes through ``|M^-1|``."""
    for sample in range(SAMPLES):
        m, magnitude = _solve_reference(family, a[sample])
        inverse = np.abs(np.linalg.inv(m))
        x, error = x0[sample], np.zeros(n)
        for _ in range(int(ENDS[sample])):
            y = np.linalg.solve(m, x)
            error = (
                4 * n * UNIT_ROUNDOFF * inverse @ (magnitude @ np.abs(y) + np.abs(x))
                + inverse @ error
            )
            x = y
        excess = np.abs(got["x"].T[sample] - x) - error
        assert excess.max() <= 0, (
            f"sample {sample}: passes the bound by {excess.max():.3g}"
        )


def _assert_eigh_steps(n, a, x0, got):
    """Oracle: NumPy's eigenvalues of each sample (the residual bound of the eigh rows) and the step ``V ((V^T x) / w)``
    applied ``end`` times with the kernel's own ``w``, ``V``, each product held to ``4 n u`` times its operands'
    magnitudes."""
    for sample in range(SAMPLES):
        w, v = got["w"].T[sample], got["v"].T[sample].reshape(n, n)
        s = a[sample]
        tol = 100 * n * n * EPS * np.abs(s).max()
        np.testing.assert_allclose(w, np.linalg.eigvalsh(s), rtol=0, atol=tol)
        np.testing.assert_allclose(s @ v, v * w, rtol=0, atol=tol)
        x, error = x0[sample], np.zeros(n)
        for _ in range(int(ENDS[sample])):
            y = v @ ((v.T @ x) / w)
            magnitude = np.abs(v) @ ((np.abs(v.T) @ np.abs(x)) / np.abs(w))
            error = 4 * n * UNIT_ROUNDOFF * magnitude + np.abs(v) @ (
                (np.abs(v.T) @ error) / np.abs(w)
            )
            x = y
        excess = np.abs(got["x"].T[sample] - x) - error
        assert excess.max() <= 0, (
            f"sample {sample}: passes the bound by {excess.max():.3g}"
        )


def _assert_factor_steps(family, n, a, x0, got):
    if family == "eigh":
        _assert_eigh_steps(n, a, x0, got)
    else:
        _assert_solve_steps(family, n, a, x0, got)


@pytest.mark.parametrize("n", FACTOR_SIZES)
@pytest.mark.parametrize("family", FACTOR_FAMILIES)
def test_a_step_reading_a_factor_made_ahead_of_the_loop_matches_numpy_at_each_samples_own_step_count(
    family, n
):
    a, x0 = _factor_operands(family, n)
    _assert_factor_steps(family, n, a, x0, _factor_run(family, n, a, x0))


@pytest.mark.gpu
@pytest.mark.parametrize("n", FACTOR_SIZES)
@pytest.mark.parametrize("family", FACTOR_FAMILIES)
def test_on_the_device_a_step_reading_a_factor_made_ahead_of_the_loop_matches_numpy(
    family, n
):
    import cupy as cp

    a, x0 = _factor_operands(family, n)
    _assert_factor_steps(family, n, a, x0, _factor_run(family, n, a, x0, xp=cp))


def _invariant_operand(n):
    """A fixed well-conditioned matrix the kernel writes as literals: the same operand in every sample."""
    rng = np.random.default_rng(n)
    return rng.standard_normal((n, n)) / np.sqrt(n) + 4.0 * np.eye(n)


def _invariant_step(n):
    rows = _invariant_operand(n).tolist()

    @hawk.kernel(steps="auto")
    def invariant_step(
        end: Scalar, terminated: Terminated, x: Mutable[Vector[n]], t: Mutable[Scalar]
    ):
        y, _ = hm.solve(hm.mat(rows), 1.0 * x)
        x = y
        t = t + 1.0
        terminated = t >= end

    return invariant_step


@pytest.mark.parametrize("n", (8,))
def test_a_step_reading_a_factor_of_an_operand_every_sample_shares_matches_numpy(n):
    """Oracle and bound: the solve rows' (NumPy's ``solve`` applied ``end`` times)."""
    x0 = np.random.default_rng(n + 7).standard_normal((SAMPLES, n))
    result = hawk.simulate(
        _invariant_step(n), max_steps=20, end=ENDS, x=_plane(x0), t=np.zeros(SAMPLES)
    )
    assert result.status == "done" and np.array_equal(np.asarray(result.t), ENDS), (
        result.report
    )
    a = np.stack([_invariant_operand(n) - 4.0 * np.eye(n)] * SAMPLES)
    _assert_solve_steps("lu", n, a, x0, {"x": np.asarray(result.x)})


IN_A_LOOP = "cannot sit inside a loop of the body"


def test_an_lu_factor_of_33_read_by_a_step_is_refused_by_name():
    a, x0 = _factor_operands("lu", 33)
    with pytest.raises(
        hawk.HawkError, match=r'op "lu_solve" at n=33 is worked by a team of threads'
    ) as refused:
        _factor_run("lu", 33, a, x0)
    assert IN_A_LOOP in str(refused.value)


def _least_squares_step(rows, cols, varying):
    """A step ``x <- (x + lstsq(J_t, r)) / 2``, written as the solve of ``r + J_t x``; ``J_t`` is the sample's ``j``, or
    ``(1 + t / 10) j`` when it varies with the step."""

    @hawk.kernel(steps="auto")
    def least_squares_step(
        j: Matrix[rows, cols],
        r: Vector[rows],
        end: Scalar,
        terminated: Terminated,
        x: Mutable[Vector[cols]],
        t: Mutable[Scalar],
    ):
        jt = j * (1.0 + 0.1 * t) if varying else j
        d, _ = hm.lstsq(jt, r + jt @ x)
        x = 0.5 * d
        t = t + 1.0
        terminated = t >= end

    return least_squares_step


LSQ_STEP_SHAPES = [(3, 2), (6, 4), (8, 4), (10, 8)]


@pytest.mark.parametrize("varying", [False, True], ids=["fixed", "varying"])
@pytest.mark.parametrize(
    "rows,cols", LSQ_STEP_SHAPES, ids=[f"{r}x{c}" for r, c in LSQ_STEP_SHAPES]
)
def test_a_least_squares_solve_read_by_a_step_matches_numpy_at_each_samples_own_step_count(
    rows, cols, varying
):
    """Oracle: NumPy's ``lstsq`` of the same ``J_t`` and right-hand side at each step. Bound per step: the normal
    equations' componentwise error of the solve, with the right-hand side's own rounding (``gamma(cols + 1)``) carried
    through ``|G^-1| |J^T|``, an earlier step's error passed on whole (the solve of ``J e`` is ``e``), and halved."""
    rng = np.random.default_rng(rows * 10 + cols)
    head = np.vstack([2.0 * np.eye(cols), np.zeros((rows - cols, cols))])
    j = np.stack(
        [
            rng.standard_normal((rows, cols)) / np.sqrt(rows) + head
            for _ in range(SAMPLES)
        ]
    )
    r, x0 = rng.standard_normal((SAMPLES, rows)), rng.standard_normal((SAMPLES, cols))
    result = hawk.simulate(
        _least_squares_step(rows, cols, varying),
        max_steps=20,
        j=_plane(j),
        r=_plane(r),
        end=ENDS,
        x=_plane(x0),
        t=np.zeros(SAMPLES),
        layout="samples_last",
    )
    assert result.status == "done" and np.array_equal(np.asarray(result.t), ENDS)
    got = np.asarray(result.x).reshape(cols, SAMPLES).T
    for sample in range(SAMPLES):
        x, error = x0[sample], np.zeros(cols)
        for step in range(int(ENDS[sample])):
            jt = j[sample] * (1.0 + 0.1 * step) if varying else j[sample]
            rhs = r[sample] + jt @ x
            d = np.linalg.lstsq(jt, rhs, rcond=None)[0]
            carry = np.abs(np.linalg.inv(jt.T @ jt)) @ np.abs(jt.T)
            moved = gamma(cols + 1, "float64") * (
                np.abs(r[sample]) + np.abs(jt) @ np.abs(x)
            )
            solve = normal_equations_bound(jt, rhs, d, 0.0, "float64") + carry @ moved
            x = 0.5 * d
            error = 0.5 * (error + solve) + roundoff("float64") * np.abs(x)
        excess = np.abs(got[sample] - x) - error
        assert excess.max() <= 0, (
            f"sample {sample}: passes the bound by {excess.max():.3g}"
        )


#: Words of the library's own pipeline that a refusal a user reads must not carry.
PIPELINE_WORDS = ("team stage", "thread's body", "lower:", "not in this build")


def test_a_least_squares_solve_of_33_unknowns_read_by_a_step_is_refused_naming_the_operation_and_its_size():
    """The sentence names least squares and the matrix's size, in the words of what the user wrote."""
    rows, cols = 37, 33
    rng = np.random.default_rng(cols)
    with pytest.raises(hawk.HawkError) as refused:
        hawk.simulate(
            _least_squares_step(rows, cols, False),
            max_steps=20,
            j=_plane(rng.standard_normal((SAMPLES, rows, cols))),
            r=_plane(rng.standard_normal((SAMPLES, rows))),
            end=ENDS,
            x=_plane(rng.standard_normal((SAMPLES, cols))),
            t=np.zeros(SAMPLES),
        )
    sentence = str(refused.value)
    assert "least-squares" in sentence and f"{rows} x {cols}" in sentence, sentence
    assert not [w for w in PIPELINE_WORDS if w in sentence], sentence
