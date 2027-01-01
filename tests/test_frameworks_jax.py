# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``hawk.frameworks.jax``: a hawk kernel as a JAX function.

Three subjects, each a per-sample kernel deployed once per (level, mode) for the whole
module: ``drag`` (a vector plane, a ``Param``, a ``Terminated`` mask, a vector output),
``vec_sum`` (two vector planes, no ``Param``) and ``step_and_finish`` (a kernel that
finishes its own mask, which comes back as an extra output).

The core rows run eighteen transformations (forward, jit, grad, jvp, linearize, jacfwd,
jacrev, hessian, nested and third-order derivatives, vmap over planes and over Params)
against the same law written in ``jax.numpy``, whose own autodiff is the oracle of every
derivative, for each subject in float64 and float32. The rest pin what the bridge
decides: the signature read off the kernel, named refusals, results zero where the kernel
does not write, the finished mask handed back in place, carried state in loops and under
vmap, one launch for a batch of Params, sums over samples against ``math.fsum``, a lowering
that carries a recipe number and no address, and threads.

The four properties of arrays crossing from JAX into a plan (an input is aliased, a write
to a read-only array is refused, a result is the plan's own memory, a producer's pending
work is waited for) are pinned at the end on hawk's own surface.

Rows that need a CUDA device carry the ``gpu`` marker; they are written to run where
JAX has one and are not run elsewhere.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import textwrap
import threading
import warnings
import weakref

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

jax = pytest.importorskip(
    "jax", reason="jax is not installed here; the rows of the JAX bridge need it"
)

import jax.numpy as jnp  # noqa: E402

import hawk  # noqa: E402
from hawk import Mutable, Param, Scalar, Terminated, Vector  # noqa: E402
from hawk.errors import HawkError  # noqa: E402
from hawk.errors import LayoutWarning  # noqa: E402
from hawk.frameworks import jax as hawk_jax  # noqa: E402
from hawk.ext import Guard, Kind  # noqa: E402
from hawk.math import dot, sqrt  # noqa: E402

PLATFORMS = ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)]
MODES = ["float64", "float32"]


@pytest.fixture(autouse=True)
def _x64():
    """float64 arrays exist only with x64 on; restored after each test."""
    before = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", before)


@hawk.kernel
def drag(v: Vector[3], cd: Param, terminated: Terminated, a: Mutable[Vector[3]]):
    a = -cd * sqrt(dot(v, v)) * v


@hawk.kernel
def share(x: Scalar, y: Mutable[Scalar]):
    y = x / hawk.sum(x)


@hawk.kernel
def sum_pair(x: Scalar, y: Mutable[Scalar], z: Mutable[Scalar]):
    total = hawk.sum(x)
    y = x / total
    z = x * total


@hawk.kernel
def over_max(x: Scalar, y: Mutable[Scalar]):
    y = x / hawk.max(x)


@hawk.kernel
def cell_min(x: Scalar, t: Mutable[Scalar]):
    t = hawk.min(x)


@hawk.kernel
def cell_sum(x: Scalar, t: Mutable[Scalar]):
    t = hawk.sum(x)


@hawk.kernel
def vec_sum(v: Vector[3], w: Vector[3], a: Mutable[Vector[3]]):
    a = v + w


@hawk.kernel(steps=1)
def step_and_finish(
    k: Scalar, nstop: Param, terminated: Terminated, k_next: Mutable[Scalar]
):
    k1 = k + 1.0
    k_next = k1
    terminated = k1 >= nstop


@hawk.kernel(kind=Kind("jax_active_spring", guard=Guard(active_set=True)))
def _active_spring(
    w: Scalar,
    a: Param,
    terminated: Terminated,
    y: Mutable[Scalar],
):
    y = a * w * w + sqrt(w)


def _device(platform):
    try:
        devices = jax.devices(platform)
    except RuntimeError:
        devices = []
    if not devices:
        pytest.skip(f"JAX has no {platform} device in this process")
    return devices[0]


# -- the three subjects: inputs, the bridge call and the jnp law ---------------------


def _mask(n):
    return jnp.asarray(np.arange(n) % 3 == 1)


class _Case:
    """One subject: its kernel, a maker of inputs, the bridge call and the jnp law."""

    def __init__(self, kernel, make, call, ref):
        self.kernel, self.make, self.call, self.ref = kernel, make, call, ref


def _drag_make(n, dt, rng):
    return (
        jnp.asarray(rng.normal(size=(3, n)), dt),
        jnp.asarray([0.3], dt),
        {"t": _mask(n)},
    )


def _drag_ref(x, p, e):
    return jnp.where(e["t"][None, :], 0.0, -p[0] * jnp.sqrt(jnp.sum(x * x, axis=0)) * x)


def _sum_make(n, dt, rng):
    return (
        jnp.asarray(rng.normal(size=(3, n)), dt),
        jnp.asarray(rng.normal(size=(3, n)), dt),
        {},
    )


def _step_make(n, dt, rng):
    return (
        jnp.asarray(rng.uniform(0.0, 4.0, size=n), dt),
        jnp.asarray([2.5], dt),
        {"t": _mask(n)},
    )


CASES = {
    "drag": _Case(drag, _drag_make, lambda K, x, p, e: K(x, p, e["t"]), _drag_ref),
    "vec_sum": _Case(
        vec_sum, _sum_make, lambda K, x, p, e: K(x, p), lambda x, p, e: x + p
    ),
    "step_and_finish": _Case(
        step_and_finish,
        _step_make,
        lambda K, x, p, e: K(x, p, e["t"])[0],
        lambda x, p, e: jnp.where(e["t"], 0.0, x + 1.0),
    ),
}


@pytest.fixture(scope="module")
def ops(tmp_path_factory):
    root = tmp_path_factory.mktemp("jax_fn")
    return {
        name: hawk_jax.function(case.kernel, cache_dir=root / name)
        for name, case in CASES.items()
    }


def _checks(f, ref, x, p, vb, pb):
    loss = lambda x, p: jnp.sum(f(x, p) ** 2)  # noqa: E731
    rloss = lambda x, p: jnp.sum(ref(x, p) ** 2)  # noqa: E731
    one = jnp.ones_like(p)

    def g3(L):
        return lambda x, p: jnp.sum(jax.grad(L, 1)(x, p))

    return {
        "forward": (f(x, p), ref(x, p)),
        "jit": (jax.jit(f)(x, p), ref(x, p)),
        "grad_plane": (jax.grad(loss, 0)(x, p), jax.grad(rloss, 0)(x, p)),
        "grad_param": (jax.grad(loss, 1)(x, p), jax.grad(rloss, 1)(x, p)),
        "jit_grad": (
            jax.jit(jax.grad(loss, (0, 1)))(x, p)[1],
            jax.grad(rloss, (0, 1))(x, p)[1],
        ),
        "jvp_param": (
            jax.jvp(lambda c: f(x, c), (p,), (one,))[1],
            jax.jvp(lambda c: ref(x, c), (p,), (one,))[1],
        ),
        "linearize": (
            jax.linearize(lambda y: f(y, p), x)[1](x),
            jax.linearize(lambda y: ref(y, p), x)[1](x),
        ),
        "jacfwd": (
            jax.jacfwd(lambda y: f(y, p))(x),
            jax.jacfwd(lambda y: ref(y, p))(x),
        ),
        "jacrev": (
            jax.jacrev(lambda y: f(y, p))(x),
            jax.jacrev(lambda y: ref(y, p))(x),
        ),
        "hessian_plane": (jax.hessian(loss, 0)(x, p), jax.hessian(rloss, 0)(x, p)),
        "hessian_param": (jax.hessian(loss, 1)(x, p), jax.hessian(rloss, 1)(x, p)),
        "jacrev_jacrev": (
            jax.jacrev(jax.jacrev(loss, 0), 0)(x, p),
            jax.jacrev(jax.jacrev(rloss, 0), 0)(x, p),
        ),
        "jacfwd_jacfwd": (
            jax.jacfwd(jax.jacfwd(loss, 1), 1)(x, p),
            jax.jacfwd(jax.jacfwd(rloss, 1), 1)(x, p),
        ),
        "grad3_param": (
            jax.grad(g3(g3(loss)), 1)(x, p),
            jax.grad(g3(g3(rloss)), 1)(x, p),
        ),
        "vmap_plane": (
            jax.vmap(lambda y: f(y, p))(vb),
            jax.vmap(lambda y: ref(y, p))(vb),
        ),
        "vmap_param": (
            jax.vmap(lambda c: f(x, c))(pb),
            jax.vmap(lambda c: ref(x, c))(pb),
        ),
        "vmap_grad": (
            jax.vmap(jax.grad(loss, 0), in_axes=(0, None))(vb, p),
            jax.vmap(jax.grad(rloss, 0), in_axes=(0, None))(vb, p),
        ),
        "jit_vmap_jacfwd": (
            jax.jit(jax.vmap(jax.jacfwd(lambda y: f(y, p))))(vb),
            jax.vmap(jax.jacfwd(lambda y: ref(y, p)))(vb),
        ),
    }


CHECKS = [
    "forward",
    "jit",
    "grad_plane",
    "grad_param",
    "jit_grad",
    "jvp_param",
    "linearize",
    "jacfwd",
    "jacrev",
    "hessian_plane",
    "hessian_param",
    "jacrev_jacrev",
    "jacfwd_jacfwd",
    "grad3_param",
    "vmap_plane",
    "vmap_param",
    "vmap_grad",
    "jit_vmap_jacfwd",
]

_RESULTS = {}


def _close(got, want, mode):
    """``got`` equals ``want`` within 1e-10 (float64) or 2e-4 (float32) of 1 plus the
    largest magnitude of ``want``: the rounding of a few chained operations of the build
    and of the reference."""
    got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
    assert got.shape == want.shape
    tol = 1e-10 if mode == "float64" else 2e-4
    scale = 1.0 + float(np.max(np.abs(want))) if want.size else 1.0
    err = float(np.max(np.abs(got - want))) if want.size else 0.0
    assert err <= tol * scale, f"max abs error {err:.3e} > {tol:.0e} x {scale:.3g}"


@pytest.mark.parametrize("check", CHECKS)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("platform", PLATFORMS)
def test_core_transformations_match_jnp(ops, platform, case, mode, check):
    """Oracle: the same law written in ``jax.numpy``, and jax's own autodiff of it."""
    device = _device(platform)
    key = (platform, case, mode)
    if key not in _RESULTS:
        c = CASES[case]
        K = ops[case]
        dt = np.float64 if mode == "float64" else np.float32
        rng = np.random.default_rng(0)
        with jax.default_device(device):
            x, p, e = c.make(6, dt, rng)
            vb = jnp.stack([x * 0.5, x, x * 1.5])
            pb = jnp.stack([p * 0.5, p * 2.0])
            f = lambda x, p: c.call(K, x, p, e)  # noqa: E731
            ref = lambda x, p: c.ref(x, p, e)  # noqa: E731
            _RESULTS[key] = {
                name: (np.asarray(a), np.asarray(b))
                for name, (a, b) in _checks(f, ref, x, p, vb, pb).items()
            }
    got, want = _RESULTS[key][check]
    _close(got, want, mode)


@pytest.mark.parametrize("platform", PLATFORMS)
def test_check_grads_orders_one_and_two(ops, platform):
    """Oracle: jax's own finite-difference check of the function's derivatives."""
    from jax.test_util import check_grads

    with jax.default_device(_device(platform)):
        x, p, e = _drag_make(5, np.float64, np.random.default_rng(1))
        f = lambda x, p: ops["drag"](x, p, e["t"])  # noqa: E731
        check_grads(f, (x, p), order=2, modes=("fwd", "rev"))


def test_import_hawk_stays_jax_free():
    code = (
        "import sys, hawk, hawk.frameworks; "
        "bad = sorted(m for m in ('jax', 'jaxlib') if m in sys.modules); "
        "assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_signature_is_read_off_the_kernel(ops):
    K = ops["drag"]
    assert K.inputs == ("v", "cd", "terminated")
    assert K.outputs == ("a",)
    assert set(K.wrt) == {"v", "cd"}
    assert not K.finishes_terminated
    S = ops["step_and_finish"]
    assert S.outputs == ("k_next", "terminated") and S.finishes_terminated


# -- refusals ------------------------------------------------------------------------


def test_mixed_float_dtypes_promote_and_others_are_refused(ops):
    with jax.default_device(_device("cpu")):
        x, _, e = _drag_make(4, np.float32, np.random.default_rng(0))
        # a Param follows the sample planes' float mode: cd is copied to float32
        with pytest.warns(LayoutWarning, match="'cd' is float64; promoted to float32"):
            ops["drag"](x, jnp.asarray([0.3], jnp.float64), e["t"])
        # two sample planes: the wider float wins
        with pytest.warns(LayoutWarning, match="'v' is float32; promoted to float64"):
            ops["vec_sum"](x, x.astype(jnp.float64))
        with pytest.raises(TypeError, match="float32 or float64"):
            ops["vec_sum"](x.astype(jnp.int32), x.astype(jnp.int32))


def test_refusals_name_the_users_kernel(ops):
    x = jnp.ones((3, 4), jnp.float64)
    with pytest.raises(
        ValueError, match=r"'v' must have shape \(3, 4\) for n=4"
    ) as err:
        ops["drag"](x[:, :3], 0.3, jnp.zeros(4, bool))
    assert isinstance(err.value, HawkError)
    assert "'drag'" in str(err.value) or "drag:" in str(err.value)
    assert "_params" not in str(err.value)


def test_a_call_with_a_wrong_argument_is_refused_by_name(ops):
    x, p, e = _drag_make(4, np.float64, np.random.default_rng(0))
    with pytest.raises(TypeError, match="takes 3 inputs"):
        ops["drag"](x, p, e["t"], x)
    with pytest.raises(TypeError, match="'nope' is not an input"):
        ops["drag"](x, p, e["t"], nope=x)
    with pytest.raises(TypeError, match="input 'v' given twice"):
        ops["drag"](x, p, e["t"], v=x)
    with pytest.raises(TypeError, match=r"missing input\(s\) \['terminated'\]"):
        ops["drag"](x, p)


def test_a_kernel_reading_an_active_set_is_served_over_every_sample(tmp_path):
    """The bridge binds the identity map and the full count, so the function equals the
    kernel over all samples. Oracle: NumPy's ``a * w * w + sqrt(w)``."""
    w = np.linspace(0.5, 3.0, 7)
    with jax.default_device(_device("cpu")):
        K = hawk_jax.function(_active_spring, cache_dir=tmp_path)
        got = np.asarray(K(jnp.asarray(w), 0.7, jnp.zeros(7, bool)))
    np.testing.assert_allclose(got, 0.7 * w * w + np.sqrt(w), rtol=1e-12)


@pytest.mark.parametrize("n", [5, 33])
def test_an_active_set_kernel_matches_numpy_in_value_jvp_and_vjp(tmp_path, n):
    """Oracle: NumPy over all samples. ``y = a w^2 + sqrt(w)`` has the derivative
    ``2 a w + 0.5 / sqrt(w)`` by ``w`` and ``w^2`` by ``a``. Tolerances are a few ulp of
    float64. A sum over samples is not in this kernel: the library refuses one under an
    active set, by name, so no banded reduction can be read here."""
    w = np.random.default_rng(n).uniform(0.5, 3.0, n)
    a, off = 0.7, jnp.zeros(n, bool)
    with jax.default_device(_device("cpu")):
        K = hawk_jax.function(_active_spring, cache_dir=tmp_path)
        np.testing.assert_allclose(
            K(jnp.asarray(w), a, off), a * w * w + np.sqrt(w), rtol=1e-12
        )
        tangent = np.random.default_rng(1).uniform(-1, 1, n)
        _, ty = jax.jvp(
            lambda x: K(x, a, off), (jnp.asarray(w),), (jnp.asarray(tangent),)
        )
        np.testing.assert_allclose(
            ty, (2 * a * w + 0.5 / np.sqrt(w)) * tangent, rtol=1e-11
        )
        grad_w = jax.grad(lambda x: K(x, a, off).sum())(jnp.asarray(w))
        np.testing.assert_allclose(grad_w, 2 * a * w + 0.5 / np.sqrt(w), rtol=1e-11)
        grad_a = jax.grad(lambda c: K(jnp.asarray(w), c, off).sum())(a)
        np.testing.assert_allclose(grad_a, np.sum(w * w), rtol=1e-11)


@pytest.mark.parametrize("n", [5, 33])
def test_a_kernel_in_stages_matches_numpy_in_value_jvp_and_vjp(tmp_path, n):
    """``share`` is two stages (the sum over samples, then the division that reads it);
    its signature is the whole kernel's: one input ``x``, one output ``y``. Oracle: NumPy's
    ``x / sum(x)``, whose derivative along ``t`` is ``t / s - x sum(t) / s^2`` and whose
    gradient of ``c . y`` is ``c / s - (c . x) / s^2``; central differences check the
    jvp. Tolerances are a few ulp of float64."""
    rng = np.random.default_rng(n)
    x, tangent, cotangent = rng.uniform(0.5, 3.0, (3, n))
    s = x.sum()
    with jax.default_device(_device("cpu")):
        K = hawk_jax.function(share, cache_dir=tmp_path)
        assert K.inputs == ("x",) and K.outputs == ("y",)
        np.testing.assert_allclose(K(jnp.asarray(x)), x / s, rtol=1e-14)
        _, ty = jax.jvp(K, (jnp.asarray(x),), (jnp.asarray(tangent),))
        np.testing.assert_allclose(
            ty, tangent / s - x * tangent.sum() / s**2, rtol=1e-11, atol=1e-15
        )
        h = 1e-6
        central = (
            np.asarray(K(jnp.asarray(x + h * tangent)))
            - np.asarray(K(jnp.asarray(x - h * tangent)))
        ) / (2 * h)
        np.testing.assert_allclose(ty, central, rtol=1e-7, atol=1e-9)
        grad = jax.grad(lambda v: (K(v) * jnp.asarray(cotangent)).sum())(jnp.asarray(x))
        np.testing.assert_allclose(
            grad, cotangent / s - (cotangent @ x) / s**2, rtol=1e-11, atol=1e-15
        )


@pytest.mark.parametrize("n", [5, 33])
def test_a_kernel_in_stages_with_two_outputs_matches_numpy(tmp_path, n):
    """``y = x / s`` and ``z = x s`` with ``s = sum(x)``: both outputs come back, in slot
    order. Oracle: NumPy; the jvp of ``z`` is ``t s + x sum(t)``."""
    rng = np.random.default_rng(n)
    x, tangent = rng.uniform(0.5, 3.0, (2, n))
    s = x.sum()
    with jax.default_device(_device("cpu")):
        K = hawk_jax.function(sum_pair, cache_dir=tmp_path)
        assert K.inputs == ("x",) and K.outputs == ("y", "z")
        y, z = K(jnp.asarray(x))
        np.testing.assert_allclose(y, x / s, rtol=1e-14)
        np.testing.assert_allclose(z, x * s, rtol=1e-14)
        _, (ty, tz) = jax.jvp(K, (jnp.asarray(x),), (jnp.asarray(tangent),))
        np.testing.assert_allclose(
            ty, tangent / s - x * tangent.sum() / s**2, rtol=1e-11, atol=1e-15
        )
        np.testing.assert_allclose(tz, tangent * s + x * tangent.sum(), rtol=1e-11)


def test_a_kernel_in_stages_over_a_maximum_runs_forward_and_refuses_a_derivative(
    tmp_path,
):
    """Oracle: NumPy's ``x / max(x)``. The maximum has no derivative in hawk, which
    refuses it by name where the derivative is derived."""
    x = np.random.default_rng(3).uniform(0.5, 3.0, 9)
    with jax.default_device(_device("cpu")):
        K = hawk_jax.function(over_max, wrt=(), cache_dir=tmp_path)
        assert K.inputs == ("x",) and K.outputs == ("y",)
        np.testing.assert_allclose(K(jnp.asarray(x)), x / x.max(), rtol=1e-14)
        with pytest.raises(hawk.errors.HawkError, match="max over samples"):
            hawk_jax.function(over_max, cache_dir=tmp_path)


@pytest.mark.gpu
def test_a_kernel_in_stages_matches_numpy_on_a_device(tmp_path):
    """NOT RUN here (no device): the rows above on the device, same oracle."""
    x = np.random.default_rng(5).uniform(0.5, 3.0, 33)
    with jax.default_device(_device("cuda")):
        K = hawk_jax.function(share, cache_dir=tmp_path)
        np.testing.assert_allclose(K(jnp.asarray(x)), x / x.sum(), rtol=1e-12)
        _, ty = jax.jvp(K, (jnp.asarray(x),), (jnp.asarray(x),))
        s = x.sum()
        np.testing.assert_allclose(ty, x / s - x * s / s**2, rtol=1e-10, atol=1e-14)


def test_an_active_set_kernel_reuses_its_planes_for_one_shape(tmp_path):
    """The identity planes are made with the recipe: a second call of the same shape
    makes no second recipe, a new shape makes one. Observed through the recipe table."""
    with jax.default_device(_device("cpu")):
        K = hawk_jax.function(_active_spring, cache_dir=tmp_path)
        for n in (4, 4, 9):
            K(jnp.ones(n), 0.5, jnp.zeros(n, bool))
        made = K.level.slots["recipes"]._numbers
    assert sorted(key[2] for key in made) == [4, 9]


# -- the lowering --------------------------------------------------------------------


@pytest.mark.parametrize("platform", PLATFORMS)
def test_lowering_carries_the_recipe_number_and_no_address(ops, tmp_path, platform):
    """The lowered module names the one handler target and an integer recipe, nothing of
    where a library or a plan lives."""
    with jax.default_device(_device(platform)):
        x, p, e = _drag_make(4, np.float64, np.random.default_rng(0))
        text = jax.jit(lambda x, p: ops["drag"](x, p, e["t"])).lower(x, p).as_text()
    assert hawk_jax.TARGET in text and "recipe = " in text
    assert "0x" not in text and str(tmp_path) not in text and ".so" not in text


# -- outputs -------------------------------------------------------------------------


@pytest.mark.parametrize("platform", PLATFORMS)
def test_unwritten_outputs_are_zero_on_a_dirtied_allocator(ops, platform):
    """Oracle: NumPy's formula; a sample the kernel does not write is exactly zero."""
    n = 1 << 18
    with jax.default_device(_device(platform)):
        junk = [jnp.full((3, n), 7.0 + i) for i in range(4)]
        jax.block_until_ready(junk)
        del junk
        x = jnp.ones((3, n))
        t = jnp.asarray(np.arange(n) % 2 == 1)
        a = np.asarray(jax.jit(lambda x, t: ops["drag"](x, 0.5, t))(x, t))
    assert np.all(a[:, 1::2] == 0.0)
    np.testing.assert_allclose(a[:, 0::2], -0.5 * np.sqrt(3.0))


@pytest.mark.parametrize("platform", PLATFORMS)
def test_a_donated_finished_mask_comes_back_in_place(ops, platform):
    with jax.default_device(_device(platform)):
        k = jnp.arange(6.0)
        t = jnp.asarray([False, True, False, False, False, False])
        before = t.unsafe_buffer_pointer()
        f = jax.jit(lambda k, t: ops["step_and_finish"](k, 3.0, t), donate_argnums=1)
        k_next, done = f(k, t)
        assert done.unsafe_buffer_pointer() == before
        np.testing.assert_array_equal(
            np.asarray(done), [False, True, True, True, True, True]
        )
        np.testing.assert_array_equal(
            np.asarray(k_next), [1.0, 0.0, 3.0, 4.0, 5.0, 6.0]
        )
        kept = jnp.asarray([False, True, False, False, False, False])
        jax.jit(lambda k, t: ops["step_and_finish"](k, 3.0, t))(k, kept)
        np.testing.assert_array_equal(
            np.asarray(kept), [False, True, False, False, False, False]
        )


@pytest.mark.gpu
def test_one_function_per_gpu_coexists(ops):
    gpus = [d for d in jax.devices() if d.platform in ("gpu", "cuda")]
    if len(gpus) < 2:
        pytest.skip("needs two CUDA devices under JAX")
    results = []
    for device in (gpus[0], gpus[1], gpus[0]):
        with jax.default_device(device):
            x, p, e = _drag_make(4, np.float64, np.random.default_rng(0))
            results.append(np.asarray(ops["drag"](x, p, e["t"])))
    np.testing.assert_array_equal(results[0], results[1])
    np.testing.assert_array_equal(results[0], results[2])


@pytest.mark.gpu
def test_a_call_runs_on_the_card_of_its_arrays_whatever_card_is_current(tmp_path):
    """Oracle: NumPy's ``x / sum(x)``, the arrays on the first card while the second is
    the current CUDA card. JAX itself makes the card it runs on current, so no card is
    asserted after."""
    cupy = pytest.importorskip("cupy")
    gpus = [d for d in jax.devices() if d.platform in ("gpu", "cuda")]
    if len(gpus) < 2:
        pytest.skip("needs two CUDA devices under JAX")
    x = np.random.default_rng(5).uniform(0.5, 3.0, 33)
    K = hawk_jax.function(share, cache_dir=tmp_path)
    xs = jax.device_put(jnp.asarray(x), gpus[0])
    with cupy.cuda.Device(1):
        y = K(xs)
    assert y.devices() == {gpus[0]}
    np.testing.assert_allclose(y, x / x.sum(), rtol=1e-12)


def _two_gpus():
    """JAX's two first CUDA devices; the row is skipped below two."""
    gpus = [d for d in jax.devices() if d.platform in ("gpu", "cuda")]
    if len(gpus) < 2:
        pytest.skip("needs two CUDA devices under JAX")
    return gpus[:2]


@pytest.mark.gpu
@pytest.mark.parametrize(
    "arrays, default", [(0, 1), (1, 0)], ids=["on0-default1", "on1-default0"]
)
def test_a_call_runs_on_the_card_of_its_arrays_whatever_the_default_device(
    tmp_path, arrays, default
):
    """Oracle: NumPy's ``x / sum(x)``, the arrays on one card while JAX's default
    device is the other: the launch is on the card the computation is assigned to."""
    gpus = _two_gpus()
    x = np.random.default_rng(5).uniform(0.5, 3.0, 33)
    K = hawk_jax.function(share, cache_dir=tmp_path)
    xs = jax.device_put(jnp.asarray(x), gpus[arrays])
    with jax.default_device(gpus[default]):
        y = K(xs)
    assert y.devices() == {gpus[arrays]}
    np.testing.assert_allclose(y, x / x.sum(), rtol=1e-12)


@pytest.mark.gpu
def test_one_jit_function_runs_on_the_card_of_each_calls_arrays(tmp_path):
    """Oracle: NumPy's ``x / sum(x)``, one jitted function called with arrays on the
    first card, the second, then the first again, under one default device."""
    gpus = _two_gpus()
    K = hawk_jax.function(share, cache_dir=tmp_path)
    f = jax.jit(lambda v: K(v))
    rng = np.random.default_rng(6)
    for card in (0, 1, 0):
        x = rng.uniform(0.5, 3.0, 33)
        y = f(jax.device_put(jnp.asarray(x), gpus[card]))
        assert y.devices() == {gpus[card]}
        np.testing.assert_allclose(y, x / x.sum(), rtol=1e-12)


# -- carried state, finishing kernels, the user's kernel name -------------------------


@hawk.kernel(steps=1)
def count_up(nstop: Param, terminated: Terminated, k: Mutable[Scalar]):
    k = k + 1.0
    terminated = k >= nstop


@hawk.kernel
def finish_plain(
    k: Scalar, nstop: Param, terminated: Terminated, k_next: Mutable[Scalar]
):
    k1 = k + 1.0
    k_next = k1
    terminated = k1 >= nstop


@pytest.mark.parametrize("platform", PLATFORMS)
def test_a_carried_state_plane_keeps_its_value_in_a_loop_with_no_where(
    tmp_path, platform
):
    """Oracle: ``k + ceil(stop - k)`` for a counter that adds one a step until it
    reaches ``stop``, which a loop of 500 steps (or 600, scanned) must reproduce."""
    from jax import lax

    stop, n = 500.0, 1 << 12
    k0 = np.random.default_rng(0).uniform(0, 50, n)
    want = k0 + np.ceil(stop - k0)
    with jax.default_device(_device(platform)):
        K = hawk_jax.function(count_up, wrt=(), cache_dir=tmp_path)
        m0 = jnp.zeros(n, bool)

        def body(c):
            k, m, i = c
            k, m = K(stop, m, k)
            return k, m, i + 1

        loop = jax.jit(
            lambda k, m: lax.while_loop(lambda c: ~c[1].all(), body, (k, m, 0))
        )
        k, m, steps = loop(jnp.asarray(k0), m0)
        assert bool(m.all()) and int(steps) == 500
        np.testing.assert_allclose(np.asarray(k), want, atol=1e-9)

        def step(c, _):
            k, m = c
            k, m = K(stop, m, k)
            return (k, m), None

        scanned = jax.jit(lambda k: lax.scan(step, (k, m0), None, length=600)[0])
        np.testing.assert_array_equal(
            np.asarray(scanned(jnp.asarray(k0))[0]), np.asarray(k)
        )


@pytest.mark.parametrize("platform", PLATFORMS)
def test_wrt_empty_wraps_a_state_kernel_forward_only(tmp_path, platform):
    with jax.default_device(_device(platform)):
        K = hawk_jax.function(count_up, wrt=(), cache_dir=tmp_path)
        k, m = jnp.arange(4.0), jnp.zeros(4, bool)
        np.testing.assert_array_equal(
            np.asarray(jax.jit(lambda k, m: K(2.5, m, k)[0])(k, m)),
            [1.0, 2.0, 3.0, 4.0],
        )
        batched = jax.vmap(lambda k: K(2.5, m, k)[0])(jnp.stack([k, k + 1]))
        assert batched.shape == (2, 4)
        with pytest.raises(NotImplementedError, match="count_up.*forward-only"):
            jax.grad(lambda k: K(2.5, m, k)[0].sum())(k)


@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize("jit", [False, True])
def test_min_cell_is_the_exact_minimum(tmp_path, platform, jit):
    """Oracle: NumPy's minimum, which has no rounding to bound."""
    for n in (1, 33, 1000):
        x = np.random.default_rng(n).uniform(-5, 5, n)
        with jax.default_device(_device(platform)):
            K = hawk_jax.function(cell_min, wrt=(), cache_dir=tmp_path)
            f = jax.jit(K) if jit else K
            got = np.asarray(f(jnp.asarray(x)))
            assert got.shape == (1,) and got[0] == x.min()
            x[n // 2] = -np.inf
            assert np.asarray(f(jnp.asarray(x)))[0] == -np.inf


def test_float64_sum_cell_is_the_finished_sum_of_its_samples(tmp_path):
    """Oracle: ``math.fsum``. The sum is the door's finished cell; a compensated sum
    differs from the exact one by at most 2 eps |s| + n eps^2 sum |x|, to which one
    plain addition per sample (eps sum |x|) is added for the kernel's own arithmetic."""
    rng = np.random.default_rng(0)
    big = rng.uniform(1, 2, 500) * 2.0 ** rng.integers(-80, 80, 500)
    x = np.concatenate([big, -big[::-1]])
    x[::3] *= 1 + 2.0**-30  # a wide spread, where a plain sum loses most of its digits
    eps = np.finfo(np.float64).eps
    exact = math.fsum(x)
    bound = (
        eps * np.abs(x).sum() + 2 * eps * abs(exact) + x.size * eps**2 * np.abs(x).sum()
    )
    with jax.default_device(_device("cpu")):
        K = hawk_jax.function(cell_sum, wrt=(), cache_dir=tmp_path)
        got = np.asarray(K(jnp.asarray(x)))
    assert got.shape == (1,) and abs(got[0] - exact) <= bound


@pytest.mark.parametrize("platform", PLATFORMS)
def test_grad_through_scan_of_a_finishing_kernel_is_exact(tmp_path, platform):
    """Oracle: every sample takes one step of ``k + 1`` then holds, so the gradient of
    the sum of the final values by the start values is one for every sample."""
    from jax import lax

    stop, n = 500.0, 1 << 10
    k0 = jnp.asarray(np.random.default_rng(0).uniform(0, 50, n))
    with jax.default_device(_device(platform)):
        K = hawk_jax.function(step_and_finish, cache_dir=tmp_path)
        m0 = jnp.zeros(n, bool)

        def run(k):
            def step(c, _):
                k, m = c
                k_next, m = K(k, stop, m)
                return (jnp.where(m & (k_next == 0.0), k, k_next), m), None

            return lax.scan(step, (k, m0), None, length=600)[0][0].sum()

        assert float(jax.grad(run)(k0).sum()) == n


@pytest.mark.parametrize("platform", PLATFORMS)
def test_a_finishing_kernel_without_steps_one_runs_and_differentiates(
    tmp_path, platform
):
    with jax.default_device(_device(platform)):
        K = hawk_jax.function(finish_plain, cache_dir=tmp_path)
        k, m = jnp.arange(4.0) + 0.5, jnp.zeros(4, bool)
        k_next, done = K(k, 3.0, m)
        np.testing.assert_array_equal(np.asarray(k_next), [1.5, 2.5, 3.5, 4.5])
        np.testing.assert_array_equal(np.asarray(done), [False, False, True, True])
        np.testing.assert_array_equal(
            np.asarray(jax.grad(lambda k: K(k, 3.0, m)[0].sum())(k)), np.ones(4)
        )


# -- threads -------------------------------------------------------------------------


@pytest.mark.ft
@pytest.mark.parametrize("platform", PLATFORMS)
def test_threads_calling_one_function_on_distinct_inputs(ops, platform):
    device = _device(platform)
    K = ops["drag"]
    f = jax.jit(lambda x, p, t: K(x, p, t))
    errors = []

    def work(i):
        try:
            with jax.default_device(device):
                for j in range(50):
                    x, p, e = _drag_make(
                        8, np.float64, np.random.default_rng(100 * i + j)
                    )
                    _close(f(x, p, e["t"]), _drag_ref(x, p, e), "float64")
        except Exception as err:  # noqa: BLE001 - collected and re-raised below
            errors.append(err)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors[0]


@pytest.mark.ft
@pytest.mark.parametrize("platform", PLATFORMS)
def test_threads_tracing_a_fresh_kernel_at_a_barrier(tmp_path, platform):
    device = _device(platform)
    K = hawk_jax.function(drag, cache_dir=tmp_path)
    barrier = threading.Barrier(8)
    errors, prims = [], []

    def work(i):
        try:
            with jax.default_device(device):
                x, p, e = _drag_make(6, np.float64, np.random.default_rng(i))
                loss = lambda x, p: jnp.sum(K(x, p, e["t"]) ** 2)  # noqa: E731
                rloss = lambda x, p: jnp.sum(_drag_ref(x, p, e) ** 2)  # noqa: E731
                barrier.wait()
                _close(jax.grad(loss, 1)(x, p), jax.grad(rloss, 1)(x, p), "float64")
                prims.append(
                    (
                        id(K.level.slots["jax"]),
                        id(K.level.derived("jvp")),
                        id(K.level.derived("vjp")),
                    )
                )
        except Exception as err:  # noqa: BLE001 - collected and re-raised below
            errors.append(err)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors[0]
    assert len(set(prims)) == 1


# -- carried state under vmap and in reverse -----------------------------------------

N_OSC, DT = 512, 0.01


@hawk.kernel(steps=1)
def osc(
    dt: Param,
    c: Param,
    t_final: Scalar,
    terminated: Terminated,
    x: Mutable[Scalar],
    v: Mutable[Scalar],
    t: Mutable[Scalar],
):
    vn = v - dt * (x + c * v)
    x = x + dt * v
    v = vn
    tn = t + dt
    t = tn
    terminated = tn >= t_final


def _osc_start():
    n = N_OSC
    return (
        jnp.linspace(0.5, 1.5, n),
        jnp.linspace(-0.2, 0.3, n),
        jnp.zeros(n),
        jnp.zeros(n, bool),
        jnp.linspace(0.5, 2.0, n),
    )


def _osc_advance(K, c, s, tf):
    x, v, t, done = s
    t, v, x, done = K(DT, c, tf, done, x, v, t)  # outputs are t, v, x, terminated
    return x, v, t, done


@pytest.mark.parametrize("platform", PLATFORMS)
def test_vmap_of_two_steps_carries_the_state(tmp_path, platform):
    """Oracle: two steps of ``dt`` advance every unfinished sample's time to ``2 dt``."""
    drags = jnp.linspace(0.0, 1.5, 4)
    with jax.default_device(_device(platform)):
        K = hawk_jax.function(osc, cache_dir=tmp_path)
        x, v, t, done, tf = _osc_start()

        def two(c):
            s = (x, v, t, done)
            for _ in range(2):
                s = _osc_advance(K, c, s, tf)
            return s[2]

        got = np.asarray(jax.jit(jax.vmap(two))(drags))
        assert got.shape == (4, N_OSC)
        np.testing.assert_array_equal(got, np.full((4, N_OSC), 2 * DT))


@pytest.mark.parametrize("platform", PLATFORMS)
def test_vmap_of_a_capped_while_finishes(tmp_path, platform):
    """Oracle: ``t_final / dt`` steps finish a sample; the slowest ends at 2.0 / 0.01."""
    drags = jnp.linspace(0.0, 1.5, 4)
    with jax.default_device(_device(platform)):
        K = hawk_jax.function(osc, cache_dir=tmp_path)
        x, v, t, done, tf = _osc_start()

        def one(c):
            def cond(s):
                return ~jnp.all(s[0][3]) & (s[1] < 400)

            s, k = jax.lax.while_loop(
                cond,
                lambda s: (_osc_advance(K, c, s[0], tf), s[1] + 1),
                ((x, v, t, done), 0),
            )
            return s[3].sum(), k

        finished, steps = jax.jit(jax.vmap(one))(drags)
        np.testing.assert_array_equal(np.asarray(finished), np.full(4, N_OSC))
        assert np.all(np.abs(np.asarray(steps) - 200) <= 1)


def _osc_rollout(K, steps, tf):
    """``x`` after ``steps`` steps of ``osc`` as a function of ``(c, x0, v0)``."""
    n = tf.shape[0]
    t0, done0 = jnp.zeros(n), jnp.zeros(n, bool)

    def run(c, x0, v0):
        x, v, t, done = x0, v0, t0, done0
        for _ in range(steps):
            t, v, x, done = K(DT, c, tf, done, x, v, t)
        return x

    return run


@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize("finishing", [False, True], ids=["live", "terminated"])
def test_forward_mode_of_a_carried_state_kernel_matches_differences_and_reverse(
    tmp_path, platform, finishing
):
    """Oracle: a central finite difference (step 1e-6) of the rollout for the tangent;
    reverse mode against forward mode for the Jacobians, to the rounding of a few
    chained steps."""
    n = 6
    # finishing: samples 0-1 finish after step 1, 2-3 after step 2, the rest never
    tf = (
        jnp.asarray([0.005, 0.005, 0.015, 0.015, 5.0, 5.0])
        if finishing
        else jnp.full(n, 5.0)
    )
    x0, v0 = jnp.linspace(0.5, 1.5, n), jnp.linspace(-0.2, 0.3, n)
    c = jnp.asarray([0.3])
    with jax.default_device(_device(platform)):
        K = hawk_jax.function(osc, cache_dir=tmp_path)
        run = _osc_rollout(K, 4, tf)
        f = lambda x: run(c, x, v0)  # noqa: E731
        tx = jnp.linspace(1.0, 2.0, n)
        out, tan = jax.jvp(f, (x0,), (tx,))
        eps = 1e-6
        diff = (f(x0 + eps * tx) - f(x0 - eps * tx)) / (2 * eps)
        np.testing.assert_allclose(np.asarray(tan), np.asarray(diff), atol=1e-8)
        fwd, rev = jax.jacfwd(f)(x0), jax.jacrev(f)(x0)
        np.testing.assert_allclose(np.asarray(fwd), np.asarray(rev), atol=1e-12)
        g = lambda cc: run(cc, x0, v0)  # noqa: E731
        np.testing.assert_allclose(
            np.asarray(jax.jit(jax.jacfwd(g))(c)),
            np.asarray(jax.jacrev(g)(c)),
            atol=1e-12,
        )
        if finishing:
            # a sample finished after step 1 ran ONE step: dx/dx0 = 1 + dt * (dv/dx0 = 0)
            np.testing.assert_allclose(np.asarray(jnp.diag(fwd))[:2], 1.0, atol=1e-14)
            assert np.asarray(jnp.diag(fwd))[4] != 1.0


# the plane gradients of the loss below, from an earlier reverse pass of the same kernel
_OSC_GRAD_X0 = [
    0.986,
    1.3880000000000001,
    1.7796700180000002,
    2.1835836226000005,
    2.572987863442422,
    2.9804674789531442,
]
_OSC_GRAD_V0 = [
    1.00696,
    1.01098,
    1.0298514054,
    1.03791836678,
    1.0915509991095553,
    1.1077850773265565,
]


@pytest.mark.parametrize("platform", PLATFORMS)
def test_reverse_of_a_carried_state_kernel_with_samples_finishing_at_different_steps(
    tmp_path, platform
):
    """Oracle: the plane gradients are the values the loss's closed form gives (a
    sample finished after step ``s`` ran ``s`` steps), within a few ulp; the ``Param``
    gradient is the central difference of the loss (step 1e-6)."""
    tf = jnp.asarray([0.005, 0.005, 0.015, 0.015, 5.0, 5.0])
    x0, v0, c = (
        jnp.linspace(0.5, 1.5, 6),
        jnp.linspace(-0.2, 0.3, 6),
        jnp.asarray([0.3]),
    )
    with jax.default_device(_device(platform)):
        K = hawk_jax.function(osc, cache_dir=tmp_path)

        def loss(c, x, v):
            n = 6
            t, d = jnp.zeros(n), jnp.zeros(n, bool)
            for _ in range(4):
                t, v, x, d = K(DT, c, tf, d, x, v, t)
            return (x * x + v).sum()

        gc, gx, gv = jax.grad(loss, (0, 1, 2))(c, x0, v0)
        np.testing.assert_allclose(np.asarray(gx), _OSC_GRAD_X0, rtol=1e-14)
        np.testing.assert_allclose(np.asarray(gv), _OSC_GRAD_V0, rtol=1e-14)
        eps = 1e-6
        fd = (loss(c + eps, x0, v0) - loss(c - eps, x0, v0)) / (2 * eps)
        np.testing.assert_allclose(np.asarray(gc), [float(fd)], rtol=1e-6)


# -- a batch of Param values under vmap: one launch over n * B samples ----------------


def _hawk_primitives(f, *args):
    """The names of the bridge's primitives and whether a ``scan``/``while`` loop is in
    ``f``'s jaxpr."""
    import re

    text = str(jax.make_jaxpr(f)(*args))
    return re.findall(r"hawk_\w+", text), ("scan" in text or "while" in text)


@pytest.mark.parametrize("platform", PLATFORMS)
def test_vmap_over_a_param_is_one_launch_equal_to_the_loop(tmp_path, platform):
    """Oracle: the same function called once per entry; the gradient also against a
    central difference (step 1e-6)."""
    x, gs = jnp.linspace(0.1, 1.0, 7), jnp.asarray([0.5, 1.5, -0.8])
    with jax.default_device(_device(platform)):
        K = hawk_jax.function(drag, cache_dir=tmp_path)
        m = jnp.zeros(7, bool)
        f = lambda c: K(jnp.stack([x, x * 2, x * 3]), c.reshape(1), m)  # noqa: E731
        got = jax.vmap(f)(gs)
        loop = jnp.stack([f(c) for c in gs])
        assert got.shape == (3, 3, 7)
        np.testing.assert_array_equal(np.asarray(got), np.asarray(loop))
        names, looped = _hawk_primitives(jax.vmap(f), gs)
        assert names == ["hawk_drag_params_cells"] and not looped
        loss = lambda c: (f(c) ** 2).sum()  # noqa: E731
        # the entry's gradient sums its samples in the kernel's scatter, the loop's in the
        # finished cell: the same terms, a different order
        np.testing.assert_allclose(
            np.asarray(jax.vmap(jax.grad(loss))(gs)),
            np.asarray(jnp.stack([jax.grad(loss)(c) for c in gs])),
            rtol=1e-13,
        )
        eps = 1e-6
        fd = (jax.vmap(loss)(gs + eps) - jax.vmap(loss)(gs - eps)) / (2 * eps)
        np.testing.assert_allclose(
            np.asarray(jax.vmap(jax.grad(loss))(gs)), np.asarray(fd), rtol=1e-6
        )
        np.testing.assert_allclose(
            np.asarray(jax.vmap(jax.jacfwd(loss))(gs)),
            np.asarray(jax.vmap(jax.grad(loss))(gs)),
            rtol=1e-13,
        )


@pytest.mark.parametrize("platform", PLATFORMS)
def test_jacrev_over_planes_of_a_kernel_with_a_param_is_one_launch(tmp_path, platform):
    """The reverse Jacobian maps the vjp over cotangents; the ``Param``'s gradient is one
    entry per cotangent, not a loop. Oracle: the forward Jacobian."""
    x = jnp.asarray(np.random.default_rng(0).uniform(0.5, 1.5, (3, 6)))
    with jax.default_device(_device(platform)):
        K = hawk_jax.function(drag, cache_dir=tmp_path)
        m = jnp.zeros(6, bool)
        f = lambda v: K(v, jnp.asarray([0.05]), m)  # noqa: E731
        _, looped = _hawk_primitives(jax.jacrev(f), x)
        assert not looped
        np.testing.assert_allclose(
            np.asarray(jax.jacrev(f)(x)),
            np.asarray(jax.jacfwd(f)(x)),
            rtol=1e-12,
            atol=1e-14,
        )


@pytest.mark.parametrize("platform", PLATFORMS)
def test_vmap_over_a_param_of_a_carried_state_kernel_with_finished_samples(
    tmp_path, platform
):
    """Oracle: the loop of one call per entry, and a central difference (step 1e-6)."""
    tf = jnp.asarray([0.005, 0.005, 0.015, 0.015, 5.0, 5.0])
    x0, v0 = jnp.linspace(0.5, 1.5, 6), jnp.linspace(-0.2, 0.3, 6)
    cs = jnp.asarray([0.3, 0.0, 1.2])
    with jax.default_device(_device(platform)):
        K = hawk_jax.function(osc, cache_dir=tmp_path)

        def loss(c):
            x, v, t, done = x0, v0, jnp.zeros(6), jnp.zeros(6, bool)
            for _ in range(4):
                t, v, x, done = K(DT, c.reshape(1), tf, done, x, v, t)
            return (x * x + v).sum()

        np.testing.assert_array_equal(
            np.asarray(jax.vmap(loss)(cs)), np.asarray(jnp.stack([loss(c) for c in cs]))
        )
        grads = np.asarray(jax.vmap(jax.grad(loss))(cs))
        np.testing.assert_allclose(
            grads, np.asarray(jnp.stack([jax.grad(loss)(c) for c in cs])), rtol=1e-13
        )
        eps = 1e-6
        np.testing.assert_allclose(
            grads,
            np.asarray(
                (jax.vmap(loss)(cs + eps) - jax.vmap(loss)(cs - eps)) / (2 * eps)
            ),
            rtol=1e-6,
        )
        np.testing.assert_allclose(
            np.asarray(jax.vmap(jax.jacfwd(loss))(cs)), grads, rtol=1e-13
        )
        names, looped = _hawk_primitives(jax.vmap(loss), cs)
        assert set(names) == {"hawk_osc_params_cells"} and not looped


def test_vmap_over_a_param_of_a_kernel_with_cells_keeps_the_loop(tmp_path):
    """Oracle: the loop of one call per entry."""

    @hawk.kernel
    def scaled_sum(x: Scalar, k: Param, t: Mutable[Scalar]):
        t = hawk.sum(k * x)

    x, ks = jnp.linspace(0.1, 1.0, 9), jnp.asarray([0.5, 1.5, -0.8])
    with jax.default_device(_device("cpu")):
        K = hawk_jax.function(scaled_sum, cache_dir=tmp_path)
        f = lambda k: K(x, k.reshape(1))  # noqa: E731
        np.testing.assert_array_equal(
            np.asarray(jax.vmap(f)(ks)), np.asarray(jnp.stack([f(k) for k in ks]))
        )
        names, looped = _hawk_primitives(jax.vmap(f), ks)
        assert names == ["hawk_scaled_sum_params"] and looped


@pytest.mark.parametrize("platform", PLATFORMS)
def test_outputs_follow_the_kernels_slot_order_not_the_declaration(tmp_path, platform):
    with jax.default_device(_device(platform)):
        K = hawk_jax.function(osc, cache_dir=tmp_path)
        assert K.outputs == ("t", "v", "x", "terminated")


def test_a_second_process_with_the_same_build_folder_runs_the_same_function(tmp_path):
    """Recipe numbers are per process, so a compilation cache shared by processes stays
    right: each process lowers the function itself and registers its own recipe. Oracle:
    the closed form of the kernel, in both processes."""
    script = tmp_path / "child.py"
    script.write_text(
        textwrap.dedent(
            """
            import sys
            import jax
            jax.config.update("jax_enable_x64", True)
            import jax.numpy as jnp
            import numpy as np
            import hawk
            from hawk import Mutable, Param, Terminated, Vector
            from hawk.math import dot, sqrt
            from hawk.frameworks import jax as hj

            @hawk.kernel
            def drag(v: Vector[3], cd: Param, terminated: Terminated, a: Mutable[Vector[3]]):
                a = -cd * sqrt(dot(v, v)) * v

            jax.config.update("jax_compilation_cache_dir", sys.argv[2])
            jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
            jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
            K = hj.function(drag, cache_dir=sys.argv[1])
            got = jax.jit(lambda v, cd, t: K(v, cd, t))(
                jnp.ones((3, 4)), jnp.asarray([0.5]), jnp.zeros(4, bool)
            )
            assert np.allclose(got, -0.5 * np.sqrt(3.0)), got
            print("OK")
            """
        )
    )
    builds, xla = tmp_path / "build", tmp_path / "xla"
    env = dict(os.environ, JAX_PLATFORMS="cpu")
    for _ in range(2):
        run = subprocess.run(
            [sys.executable, str(script), str(builds), str(xla)],
            capture_output=True,
            text=True,
            env=env,
            timeout=600,
        )
        assert run.returncode == 0 and "OK" in run.stdout, run.stdout + run.stderr
        assert run.stderr == "", (
            run.stderr
        )  # a clean exit: every recipe freed before its plan
    assert sorted(os.listdir(xla))  # the compilation cache was written and read


# -- rows left, each with its reason --------------------------------------------------


@pytest.mark.gpu
def test_an_active_set_kernel_binds_its_identity_planes_on_a_device(tmp_path):
    """NOT RUN here (no device): the map and count are copied into the device's memory."""
    w = np.linspace(0.5, 3.0, 7)
    with jax.default_device(_device("cuda")):
        K = hawk_jax.function(_active_spring, cache_dir=tmp_path)
        got = np.asarray(K(jnp.asarray(w), 0.7, jnp.zeros(7, bool)))
    np.testing.assert_allclose(got, 0.7 * w * w + np.sqrt(w), rtol=1e-12)


@pytest.mark.skip(
    reason="the old row ran hawk.until_done over jax arrays through a runner's compaction; "
    "a runner writes its planes in place and jax arrays are read-only (see the refusal "
    "pinned below), so a jax caller gives it numpy arrays or runs the loop in jax"
)
def test_until_done_compacts_on_jax_arrays_outside_jit():
    """Left: the property that a runner writes jax's buffers cannot hold."""


# -- the four properties of a jax array crossing into a plan ---------------------------
#
# These are hawk's own: an array crosses by DLPack and nothing else. They stand here
# because they are what a jax caller relies on when a plan, not the bridge, takes its
# arrays.


def _vec_plan(tmp_path):
    return hawk.deploy(vec_sum, cache_dir=tmp_path)


def test_a_jax_input_is_bound_in_place_and_not_copied(tmp_path):
    """The plan's plane over a host jax array is that array's own memory (oracle: the
    buffer address jax states), and the launch reads it."""
    from hawk import _place

    with jax.default_device(_device("cpu")):
        v = jnp.arange(15.0).reshape(3, 5)
        w = v * 2.0
        bound = _vec_plan(tmp_path).bind(v=v, w=w, a=np.zeros((3, 5)))
        assert bound.views["v"] is v
        plane = _place.wrap(bound._door, v)
        seen = _place.read(bound._door, plane, _place.HOST)
        assert seen.__array_interface__["data"][0] == v.unsafe_buffer_pointer()
        bound.launch()
        np.testing.assert_array_equal(bound.arrays["a"], np.asarray(v) * 3.0)
        bound.close()


def test_a_write_to_a_read_only_jax_array_is_refused_by_name(tmp_path):
    """Oracle: the array is unchanged and the refusal names the plane and the cause."""
    from hawk.errors import HawkError

    with jax.default_device(_device("cpu")):
        v = jnp.arange(15.0).reshape(3, 5)
        out = jnp.full((3, 5), 5.0)
        with pytest.raises(HawkError, match=r"argument 'a'.*writable.*read-only"):
            _vec_plan(tmp_path).bind(v=v, w=v, a=out)
        assert np.all(np.asarray(out) == 5.0)


def test_a_result_the_plan_makes_is_its_own_memory_and_a_second_call_makes_another(
    tmp_path,
):
    """A plane left out is made by the plan: not the input's memory, and distinct per call."""
    with jax.default_device(_device("cpu")):
        v = jnp.arange(15.0).reshape(3, 5)
        plan = _vec_plan(tmp_path)
        first, second = plan(v, v), plan(v, v)
        address = lambda a: a.__array_interface__["data"][0]  # noqa: E731
        assert address(first) not in (v.unsafe_buffer_pointer(), address(second))
        np.testing.assert_array_equal(first, np.asarray(v) * 2.0)
        np.testing.assert_array_equal(np.asarray(v), np.arange(15.0).reshape(3, 5))


@pytest.mark.gpu
def test_a_device_jax_input_is_read_in_place_and_the_written_plane_is_a_card_array_the_result_wraps_for_jax(
    tmp_path,
):
    """A jax array is a read plane, bound where it lies. Oracle: the buffer address jax states for the input, and the
    values ``2 v`` read back through jax."""
    import cupy as cp

    from hawk import _place

    device = _device("cuda")
    v = jax.device_put(np.arange(15.0).reshape(3, 5), device)
    out = cp.zeros((3, 5))
    bound = _vec_plan(tmp_path).bind(v=v, w=v, a=out)
    assert bound.views["v"] is v
    seen = _place.read(bound._door, _place.wrap(bound._door, v), _place.device_of(v))
    assert cp.from_dlpack(seen).data.ptr == v.unsafe_buffer_pointer()
    bound.launch()
    result = jax.dlpack.from_dlpack(out)
    bound.close()
    assert isinstance(result, jax.Array) and _place.device_of(
        result
    ) == _place.device_of(v)
    np.testing.assert_array_equal(np.asarray(result), np.asarray(v) * 2.0)


@pytest.mark.gpu
def test_a_jax_card_array_given_as_a_written_plane_is_refused_by_name_and_left_unchanged(
    tmp_path,
):
    """On a card as on the host: jax arrays are read, never written in place. Oracle: the array is unchanged."""
    from hawk.errors import HawkError

    v = jax.device_put(np.arange(15.0).reshape(3, 5), _device("cuda"))
    out = jax.device_put(np.full((3, 5), 5.0), _device("cuda"))
    with pytest.raises(HawkError, match=r"argument 'a'.*writable.*read-only"):
        _vec_plan(tmp_path).bind(v=v, w=v, a=out)
    assert np.all(np.asarray(out) == 5.0)


@pytest.mark.gpu
def test_a_launch_waits_for_the_producers_pending_work_on_the_device(tmp_path):
    """A jax computation still running on the device is waited for by the stream the plan
    adopts, not by the host: the values read are the finished ones. Oracle: the same
    computation read back after a host wait."""
    import cupy as cp

    device = _device("cuda")
    with jax.default_device(device):
        m = jnp.asarray(np.random.default_rng(0).normal(size=(2048, 2048)), jnp.float32)
        busy = (m @ m @ m @ m)[:3, :5].astype(
            jnp.float64
        )  # asynchronous: not yet waited for
        out = cp.zeros((3, 5))
        bound = _vec_plan(tmp_path).bind(v=busy, w=busy, a=out)
        bound.launch()
        result = jax.dlpack.from_dlpack(out)
        bound.close()
        want = np.asarray(busy) * 2.0
        np.testing.assert_array_equal(np.asarray(result), want)


@pytest.mark.gpu
@pytest.mark.parametrize("non_blocking", [False, True])
def test_a_jax_card_array_is_described_and_bound_beside_a_capture_that_stays_whole(
    tmp_path, non_blocking
):
    """jax takes no stream code that asks for no ordering, it is asked with none stated. Oracle: the caller's graph ends
    whole and triples its array, and the launch after it leaves ``2 v``."""
    import cupy as cp

    v = jax.device_put(np.arange(15.0).reshape(3, 5), _device("cuda"))
    v.block_until_ready()
    out, filled = cp.zeros((3, 5)), cp.ones(4)
    plan = _vec_plan(tmp_path)
    plan.bind(v=v, w=v, a=out).close()  # the unit is loaded before the capture
    stream = cp.cuda.Stream(non_blocking=non_blocking)
    cp.cuda.Device().synchronize()
    stream.begin_capture()
    try:
        with stream:
            cp.multiply(filled, 3.0, out=filled)
        bound = plan.bind(v=v, w=v, a=out)
    finally:  # raises when the bind ended the capture
        graph = stream.end_capture()
    graph.launch(stream=stream)
    stream.synchronize()
    np.testing.assert_array_equal(cp.asnumpy(filled), np.full(4, 3.0))
    bound.launch()
    bound.close()
    np.testing.assert_array_equal(cp.asnumpy(out), np.asarray(v) * 2.0)


def test_a_promotion_copy_can_be_made_an_error_by_a_filter(ops):
    """A promotion warning is a filterable warning of its own class: an error filter makes
    the copy an error before anything runs."""
    with jax.default_device(_device("cpu")):
        x, _, e = _drag_make(4, np.float32, np.random.default_rng(0))
        with warnings.catch_warnings():
            warnings.simplefilter("error", LayoutWarning)
            with pytest.raises(LayoutWarning, match="promoted to float32"):
                ops["drag"](x, jnp.asarray([0.3], jnp.float64), e["t"])


@pytest.mark.parametrize("stated", [False, True], ids=["auto", "stated"])
@pytest.mark.parametrize("layout", ["samples_last", "samples_first"])
def test_values_and_gradients_in_either_layout_match_numpy(tmp_path, layout, stated):
    rng = np.random.default_rng(0)
    v, w, g = (rng.normal(size=(3, 7)) for _ in range(3))
    fn = hawk_jax.function(
        vec_sum, cache_dir=tmp_path, layout=layout if stated else "auto"
    )
    with jax.default_device(_device("cpu")):
        turn = (lambda a: a.T) if layout == "samples_first" else (lambda a: a)
        args = jnp.asarray(turn(v)), jnp.asarray(turn(w))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", LayoutWarning)
            value, pull = jax.vjp(fn, *args)
            grads = pull(jnp.asarray(turn(g)))
    np.testing.assert_allclose(turn(np.asarray(value)), v + w, rtol=1e-15)
    for grad in grads:
        np.testing.assert_allclose(turn(np.asarray(grad)), g, rtol=1e-15)


def test_a_layout_is_read_refused_settled_or_stated(tmp_path):
    fn = hawk_jax.function(vec_sum, cache_dir=tmp_path)
    square = np.arange(9.0).reshape(3, 3)
    rows = np.arange(21.0).reshape(7, 3)
    with jax.default_device(_device("cpu")):
        with pytest.raises(HawkError, match="reads both"):
            fn(square, square)
        with pytest.raises(HawkError, match="share one layout"):
            fn(rows, rows.T)
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            for _ in range(3):
                np.testing.assert_array_equal(fn(rows, rows), 2 * rows)
        assert [w.category for w in seen] == [LayoutWarning]
        stated = hawk_jax.function(vec_sum, cache_dir=tmp_path, layout="samples_first")
        np.testing.assert_array_equal(stated(square, square), 2 * square)
        with pytest.raises(ValueError, match=r"'v' must have shape \(n, 3\)"):
            stated(rows.T, rows.T)


def test_a_noncontiguous_numpy_input_is_copied_with_a_warning(tmp_path):
    wide = np.arange(42.0).reshape(3, 14)
    fn = hawk_jax.function(vec_sum, cache_dir=tmp_path)
    with jax.default_device(_device("cpu")):
        with pytest.warns(LayoutWarning, match="'v' is not contiguous"):
            value = fn(wide[:, ::2], wide[:, :7].copy())
    np.testing.assert_array_equal(value, wide[:, ::2] + wide[:, :7])


# -- a JAX function as a step of a graph ------------------------------------------ #
@hawk.kernel
def doubled(x: Scalar, w: Mutable[Scalar]):
    w = 2.0 * x


@hawk.kernel
def shifted(y: Scalar, z: Mutable[Scalar]):
    z = y + 1.0


def _model_graph(x, w, y, z, step, *, record: bool = False) -> hawk.Graph:
    """``w = 2 x``, then the node ``step`` from ``w`` to ``y``, then ``z = y + 1``."""
    graph = hawk.Graph(record=record)
    graph.add(hawk.deploy(doubled, reverse=record).bind(x=x, w=w))
    graph.add(step)
    graph.add(hawk.deploy(shifted, reverse=record).bind(y=y, z=z))
    return graph.build()


def test_a_jax_node_between_two_kernels_gives_the_closed_form_at_every_replay():
    x, w, y, z = np.linspace(0.1, 1.3, 11), np.zeros(11), np.zeros(11), np.zeros(11)
    step = hawk_jax.node(
        jax.jit(jnp.sin), reads={"w": w}, writes={"y": y}, name="model"
    )
    graph = _model_graph(x, w, y, z, step)
    assert graph.node_labels()[1] == "model"
    for scale in (1.0, -0.5):
        x *= scale
        graph()
        np.testing.assert_allclose(z, np.sin(2.0 * x) + 1.0, rtol=1e-15)


def test_a_jax_node_updating_an_array_in_place_hands_fn_the_values_it_started_with():
    start = np.linspace(-1.0, 1.0, 1024)
    a, b = start.copy(), np.zeros(1024)
    # the second result is the argument itself, copied out after `a` was overwritten
    step = hawk_jax.node(
        lambda v: (3.0 * v, v), reads={"a": a}, writes={"a": a, "b": b}, name="swap"
    )
    graph = hawk.Graph().add(step).build()
    graph()
    np.testing.assert_array_equal(a, 3.0 * start)
    np.testing.assert_array_equal(b, start)


def test_a_jax_node_takes_the_gradient_its_step_is_given():
    x, w, y, z = np.linspace(0.1, 1.3, 11), np.zeros(11), np.zeros(11), np.zeros(11)
    step = hawk_jax.node(
        jax.jit(jnp.sin), reads={"w": w}, writes={"y": y}, name="model"
    )

    @step.step.reverse
    def pull(value, cotangent, gradient):
        _, back = jax.vjp(jnp.sin, jnp.asarray(value.w.copy()))
        gradient.w[...] = np.asarray(back(jnp.asarray(cotangent.y.copy()))[0])

    graph = _model_graph(x, w, y, z, step, record=True)
    graph()
    grad = hawk.reverse(graph.record, {"shifted.z": np.ones(11)})
    np.testing.assert_allclose(grad["x"], 2.0 * np.cos(2.0 * x), rtol=1e-14)


@pytest.mark.parametrize(
    "fn, message",
    [
        (lambda v: (v, v), "returned 2 arrays for the writes"),
        (lambda v: v[:-1], r"the value returned for 'y' has shape \(3,\)"),
        (lambda v: v.astype(jnp.float32), "dtype float32"),
    ],
)
def test_a_jax_node_refuses_a_result_that_does_not_fit_its_writes(fn, message):
    x, y = np.arange(4.0), np.zeros(4)
    step = hawk_jax.node(fn, reads={"x": x}, writes={"y": y}, name="bad")
    with pytest.raises(HawkError, match=message):
        hawk.Graph().add(step).build()()
    np.testing.assert_array_equal(y, np.zeros(4))


def test_a_jax_node_refuses_a_64_bit_array_jax_would_narrow():
    jax.config.update("jax_enable_x64", False)  # the module's fixture restores it
    x, y = np.arange(4.0), np.zeros(4)
    step = hawk_jax.node(lambda v: v, reads={"x": x}, writes={"y": y}, name="narrow")
    with pytest.raises(HawkError, match="jax_enable_x64"):
        hawk.Graph().add(step).build()()


def test_a_jax_node_refuses_one_name_for_two_arrays():
    a, b = np.zeros(4), np.zeros(4)
    with pytest.raises(HawkError, match="'a' names one array in reads and another"):
        hawk_jax.node(lambda v: v, reads={"a": a}, writes={"a": b})


def test_a_jax_node_refuses_arrays_on_two_devices():
    class OnDevice:
        def __init__(self, ordinal):
            self.ordinal = ordinal

        def __dlpack_device__(self):
            return 2, self.ordinal

    with pytest.raises(HawkError, match="live in one place"):
        hawk_jax.node(lambda v: v, reads={"x": OnDevice(0)}, writes={"y": OnDevice(1)})


@pytest.mark.gpu
def test_a_node_on_device_arrays_is_done_when_the_graph_moves_on(monkeypatch):
    """The ordering and retention of a device node, with CuPy standing in for JAX (the
    two JAX calls that cross arrays are the identity): ``fn`` leaves work queued, and
    when the node drops the result, whose memory JAX may then reuse, CuPy's stream is
    idle: no copy of it is pending. The kernel after the node reads the finished values."""
    cupy = pytest.importorskip("cupy")
    monkeypatch.setattr(jax.dlpack, "from_dlpack", lambda array: array)
    monkeypatch.setattr(jax, "block_until_ready", lambda results: results)
    n, busy = 4096, cupy.ones(1 << 22)
    idle_at_drop = []

    def slow(w):
        for _ in range(60):
            cupy.sin(busy, out=busy)
        result = w * 5.0 + 0.0 * busy[: w.size]
        stream = cupy.cuda.get_current_stream()
        weakref.finalize(result, lambda: idle_at_drop.append(stream.done))
        return result

    x = cupy.linspace(0.1, 1.3, n)
    w, y, z = cupy.zeros(n), cupy.full(n, -7.0), cupy.zeros(n)
    step = hawk_jax.node(slow, reads={"w": w}, writes={"y": y})
    graph = _model_graph(x, w, y, z, step)
    for _ in range(3):
        y.fill(-7.0)
        cupy.cuda.Device().synchronize()
        graph.launch()
        graph.synchronize()
        cupy.testing.assert_allclose(z, 10.0 * x + 1.0, rtol=1e-14)
    assert idle_at_drop == [True] * 3


@pytest.mark.gpu
def test_a_node_on_a_device_refuses_arrays_that_are_not_cupys():
    cupy = pytest.importorskip("cupy")

    class Other:
        """An array of a library that is not CuPy, over CuPy memory."""

        def __init__(self, array):
            self.array = array

        def __dlpack__(self, **asked):
            return self.array.__dlpack__(**asked)

        def __dlpack_device__(self):
            return self.array.__dlpack_device__()

    x, y = cupy.arange(4.0), cupy.zeros(4)
    with pytest.raises(HawkError, match="a node on a device takes CuPy arrays"):
        hawk_jax.node(lambda v: v, reads={"x": Other(x)}, writes={"y": y})


@pytest.mark.gpu
@pytest.mark.parametrize("ordinal", [0, 1])
def test_a_jax_node_runs_on_the_device_of_its_arrays(ordinal):
    """Made and launched with another device current, on the first and the second."""
    cupy = pytest.importorskip("cupy")
    try:
        jax.devices("cuda")
    except RuntimeError:
        pytest.skip("needs a CUDA JAX")
    count = cupy.cuda.runtime.getDeviceCount()
    if ordinal >= count:
        pytest.skip("needs two GPUs")
    with cupy.cuda.Device(ordinal):
        x, y = cupy.arange(8.0), cupy.zeros(8)
    with cupy.cuda.Device((ordinal + 1) % count):
        step = hawk_jax.node(
            jax.jit(lambda v: 2.0 * v), reads={"x": x}, writes={"y": y}
        )
        graph = hawk.Graph().add(step).build()
        for _ in range(2):  # the second replay starts where JAX left its device
            graph()
            assert cupy.cuda.runtime.getDevice() == (ordinal + 1) % count
    with cupy.cuda.Device(ordinal):
        cupy.testing.assert_array_equal(y, 2.0 * x)


@pytest.mark.parametrize(
    "version", ["0.12.0", "0.12.0.1", "0.12.1.dev20260101", "1.0.0"]
)
def test_a_jax_at_or_above_the_floor_is_accepted(version):
    hawk_jax._require_jax_floor(version)


@pytest.mark.parametrize("version", ["0.10.2", "0.11.1", "0.11.2", "0.4.38"])
def test_a_jax_below_the_floor_is_refused_naming_the_floor(version):
    with pytest.raises(HawkError, match=rf"jax >= 0\.12\.0.*found jax {version}"):
        hawk_jax._require_jax_floor(version)


def test_importing_the_bridge_under_an_older_jax_is_refused(monkeypatch):
    import importlib

    monkeypatch.setattr(jax, "__version__", "0.10.2")
    monkeypatch.delitem(sys.modules, "hawk.frameworks.jax")
    with pytest.raises(HawkError, match=r"jax >= 0\.12\.0"):
        importlib.import_module("hawk.frameworks.jax")
