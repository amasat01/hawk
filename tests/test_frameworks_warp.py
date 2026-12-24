# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``hawk.frameworks.warp``: a hawk kernel inside a Warp program.

Warp CPU arrays run on the host and Warp CUDA arrays on Warp's current stream, in
float32 and float64. Every value row is held against NumPy computed by hand,
``math.fsum``, a hand-written reverse sweep or central finite differences. The other
rows pin what the bridge decides: carried state and the finished mask, gradients on a
``wp.Tape``, what a CUDA graph capture records and refuses, which bound plans are
kept, and stream order. CUDA rows carry the ``gpu`` marker.
"""

from __future__ import annotations

import gc
import math
import threading
import time
import traceback
import warnings
import weakref
from typing import Any

import numpy as np
import pytest

wp = pytest.importorskip(
    "warp", reason="warp is not installed here; the rows of the Warp bridge need it"
)

import hawk  # noqa: E402
from hawk import Mutable, Param, Scalar, Terminated, Vector  # noqa: E402
from hawk.errors import HawkError  # noqa: E402
from hawk.ext import Guard, Kind  # noqa: E402
from hawk.errors import LayoutWarning  # noqa: E402
from hawk.frameworks import warp as hawk_warp  # noqa: E402
from hawk.math import dot, sqrt  # noqa: E402

wp.config.log_level = wp.LOG_WARNING
wp.init()

CUDA = "cuda:0"
DEVICES = ["cpu", pytest.param(CUDA, marks=pytest.mark.gpu)]
MODES = {"float32": (wp.float32, np.float32), "float64": (wp.float64, np.float64)}


def _device(name):
    if name != "cpu" and not wp.is_cuda_available():
        pytest.skip("Warp sees no CUDA device")
    return name


def _eps(mode):
    return float(np.finfo(MODES[mode][1]).eps)


@hawk.kernel
def drag(v: Vector[3], cd: Param, terminated: Terminated, a: Mutable[Vector[3]]):
    a = -cd * sqrt(dot(v, v)) * v


@hawk.kernel
def totals(
    x: Scalar,
    c: Param,
    terminated: Terminated,
    y: Mutable[Scalar],
    s: Mutable[Scalar],
):
    y = c * x
    s = hawk.sum(c * x)


@hawk.kernel
def twice(x: Scalar, y: Mutable[Scalar]):
    y = x + x


@hawk.kernel(kind=Kind("warp_active_square", guard=Guard(active_set=True)))
def active_square(x: Scalar, terminated: Terminated, y: Mutable[Scalar]):
    y = x * x


@hawk.kernel(steps=1)
def step_and_finish(
    k: Scalar, nstop: Param, terminated: Terminated, k_next: Mutable[Scalar]
):
    k1 = k + 1.0
    k_next = k1
    terminated = k1 >= nstop


@hawk.kernel
def finish_plain(
    k: Scalar, nstop: Param, terminated: Terminated, k_next: Mutable[Scalar]
):
    k1 = k + 1.0
    k_next = k1
    terminated = k1 >= nstop


@hawk.kernel(steps=1)
def grow(
    rate: Param,
    nstop: Param,
    terminated: Terminated,
    k: Mutable[Scalar],
    n: Mutable[Scalar],
):
    k = k + rate * k * k
    n = n + 1.0
    terminated = n >= nstop


@wp.kernel
def weighted_2d(
    a: wp.array2d(dtype=Any), w: wp.array2d(dtype=Any), loss: wp.array(dtype=Any)
):
    i, j = wp.tid()
    wp.atomic_add(loss, 0, a[i, j] * w[i, j])


@wp.kernel
def weighted_1d(
    a: wp.array(dtype=Any), w: wp.array(dtype=Any), loss: wp.array(dtype=Any)
):
    i = wp.tid()
    wp.atomic_add(loss, 0, a[i] * w[i])


@wp.kernel
def weighted_cell(
    s: wp.array(dtype=Any), w: wp.array(dtype=Any), loss: wp.array(dtype=Any)
):
    wp.atomic_add(loss, 0, s[0] * w[0])


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return tmp_path_factory.mktemp("warp_fn")


@pytest.fixture(scope="module")
def drag_fn(cache):
    return hawk_warp.function(drag, cache_dir=cache)


@pytest.fixture(scope="module")
def totals_fn(cache):
    return hawk_warp.function(totals, cache_dir=cache)


@pytest.fixture(scope="module")
def grow_fn(cache):
    return hawk_warp.function(grow, cache_dir=cache)


# -- the drag subject and its NumPy oracle ------------------------------------------


def _case(dev, mode, n=7, seed=0, grad=True):
    wdt, ndt = MODES[mode]
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(3, n)).astype(ndt)
    w = rng.normal(size=(3, n)).astype(ndt)
    term = np.zeros(n, dtype=bool)
    term[2] = True
    cd = ndt(0.3)
    return dict(
        v_np=v.astype(np.float64),
        w_np=w.astype(np.float64),
        term_np=term,
        cd_np=float(cd),
        v=wp.array(v, dtype=wdt, device=dev, requires_grad=grad),
        cd=wp.array([cd], dtype=wdt, device=dev, requires_grad=grad),
        t=wp.array(term, dtype=wp.bool, device=dev),
        w=wp.array(w, dtype=wdt, device=dev),
    )


def _law(v, cd, term):
    a = -cd * np.linalg.norm(v, axis=0) * v
    a[:, term] = 0.0
    return a


def _hand_grads(c, v=None):
    """``(d/dv, d/dcd)`` of ``sum(w * law)`` and the size of each one's terms."""
    v = c["v_np"] if v is None else v
    w, cd, live = c["w_np"], c["cd_np"], ~c["term_np"]
    norm = np.linalg.norm(v, axis=0)
    vw = (v * w).sum(axis=0)
    gv = np.where(live, -cd * (norm * w + vw * v / norm), 0.0)
    gc = -math.fsum((norm * vw)[live])
    wnorm = np.linalg.norm(w, axis=0)
    return gv, gc, 2 * cd * norm * wnorm, math.fsum(norm * norm * wnorm)


def _check_grads(c, mode, v=None):
    """The gradients on the arrays against the hand-written ones, to the rounding of a
    short chain of operations over the terms of each (16 units in the last place)."""
    gv, gc, size_v, size_c = _hand_grads(c, v)
    tol = 16 * _eps(mode)
    assert np.all(np.abs(c["v"].grad.numpy() - gv) <= tol * size_v)
    assert abs(float(c["cd"].grad.numpy()[0]) - gc) <= tol * size_c
    assert not c["v"].grad.numpy()[:, c["term_np"]].any()


def _tape_drag(fn, c, dev, mode):
    loss = wp.zeros(1, dtype=MODES[mode][0], device=dev, requires_grad=True)
    with wp.Tape() as tape:
        a = fn(c["v"], c["cd"], c["t"])
        wp.launch(
            weighted_2d, dim=a.shape, inputs=[a, c["w"]], outputs=[loss], device=dev
        )
    tape.backward(loss=loss)
    return a, loss, tape


# -- values -------------------------------------------------------------------------


def test_the_signature_is_read_off_the_kernel(drag_fn, grow_fn):
    assert drag_fn.inputs == ("v", "cd", "terminated")
    assert drag_fn.outputs == ("a",)
    assert set(drag_fn.wrt) == {"v", "cd"}
    assert not drag_fn.finishes_terminated
    assert grow_fn.inputs == ("rate", "nstop", "terminated", "k", "n")
    assert grow_fn.outputs == ("k", "n", "terminated")
    assert grow_fn.finishes_terminated


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dev", DEVICES)
def test_a_call_matches_the_law_in_numpy(drag_fn, dev, mode):
    c = _case(_device(dev), mode, grad=False)
    a = drag_fn(c["v"], c["cd"], terminated=c["t"])
    want = _law(c["v_np"], c["cd_np"], c["term_np"])
    np.testing.assert_allclose(a.numpy(), want, rtol=8 * _eps(mode), atol=0)
    assert a.dtype == MODES[mode][0]
    assert str(a.device) == dev


@pytest.mark.gpu
def test_a_call_runs_on_the_card_of_its_arrays_and_leaves_the_callers_current(drag_fn):
    c = _case(_device(CUDA), "float64", grad=False)
    if wp.get_cuda_device_count() < 2:
        pytest.skip("needs two CUDA devices")
    with wp.ScopedDevice("cuda:1"):
        a = drag_fn(c["v"], c["cd"], terminated=c["t"])
        assert str(wp.get_device()) == "cuda:1"
    want = _law(c["v_np"], c["cd_np"], c["term_np"])
    np.testing.assert_allclose(a.numpy(), want, rtol=8 * _eps("float64"), atol=0)
    assert str(a.device) == CUDA


@pytest.mark.parametrize("dev", DEVICES)
def test_an_output_given_with_out_is_written_in_place(drag_fn, dev):
    c = _case(_device(dev), "float64", grad=False)
    mine = wp.full((3, 7), 5.0, dtype=wp.float64, device=dev)
    where = mine.ptr
    got = drag_fn(c["v"], c["cd"], c["t"], out=(mine,))
    assert got is mine and mine.ptr == where
    want = _law(c["v_np"], c["cd_np"], c["term_np"])
    np.testing.assert_allclose(mine.numpy(), want, rtol=1e-15, atol=0)
    named = drag_fn(c["v"], c["cd"], c["t"], out={"a": mine})
    assert named is mine


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dev", DEVICES)
def test_a_sum_over_samples_is_the_fsum_of_its_terms(totals_fn, dev, mode):
    wdt, ndt = MODES[mode]
    n = 5000
    x = np.random.default_rng(4).uniform(-1, 1, n).astype(ndt)
    term = np.arange(n) % 7 == 3
    c = ndt(1.7)
    y, s = totals_fn(
        wp.array(x, dtype=wdt, device=_device(dev)),
        wp.array([c], dtype=wdt, device=dev),
        wp.array(term, dtype=wp.bool, device=dev),
    )
    terms = np.where(term, ndt(0), c * x).astype(ndt)
    np.testing.assert_array_equal(y.numpy(), terms)
    assert s.shape == (1,)
    # a compensated sum is within two units of the exact one, plus a second-order term
    exact = math.fsum(terms.astype(np.float64))
    bound = 2 * _eps(mode) * abs(exact) + n * _eps(mode) ** 2 * np.abs(terms).sum()
    assert abs(float(s.numpy()[0]) - exact) <= bound


@pytest.mark.parametrize("dev", DEVICES)
def test_a_kernel_that_reads_an_active_set_runs_every_sample(cache, dev):
    fn = hawk_warp.function(active_square, cache_dir=cache)
    x = np.arange(70.0)
    term = x % 9 == 4
    y = fn(
        wp.array(x, dtype=wp.float64, device=_device(dev)),
        wp.array(term, dtype=wp.bool, device=dev),
    )
    np.testing.assert_array_equal(y.numpy(), np.where(term, 0.0, x * x))


@pytest.mark.parametrize("kernel", [step_and_finish, finish_plain], ids=str)
@pytest.mark.parametrize("dev", DEVICES)
def test_a_finishing_kernel_returns_its_mask_and_leaves_the_callers(cache, dev, kernel):
    fn = hawk_warp.function(kernel, cache_dir=cache)
    k = wp.array(np.arange(4.0), dtype=wp.float64, device=_device(dev))
    nstop = wp.array([3.0], dtype=wp.float64, device=dev)
    mask = wp.zeros(4, dtype=wp.bool, device=dev)
    k_next, done = fn(k, nstop, mask)
    np.testing.assert_array_equal(k_next.numpy(), [1.0, 2.0, 3.0, 4.0])
    np.testing.assert_array_equal(done.numpy(), [False, False, True, True])
    assert not mask.numpy().any()


# -- carried state ------------------------------------------------------------------

_N, _STEPS, _RATE, _NSTOP = 6, 6, 0.1, 4.0
_K0 = np.linspace(0.2, 0.7, _N)
_N0 = np.arange(_N, dtype=np.float64)
#: sample 1 is finished from the start; the others finish at different steps
_M0 = np.array([False, True, False, False, False, False])


def _grow_np(k0, rate):
    """The loop in NumPy: final ``k``, ``n``, mask, and each step's ``(k, live)``."""
    k, n, m = k0.copy(), _N0.copy(), _M0.copy()
    trace = []
    for _ in range(_STEPS):
        trace.append((k.copy(), ~m))
        k = np.where(m, k, k + rate * k * k)
        n = np.where(m, n, n + 1.0)
        m = m | (n >= _NSTOP)
    return k, n, m, trace


def _grow_reverse(w):
    """``d(sum w * k_final)/d(k0, rate)`` by a hand-written reverse sweep."""
    *_, trace = _grow_np(_K0, _RATE)
    bar, g_rate = w.copy(), 0.0
    for k, live in reversed(trace):
        g_rate += (bar * k * k)[live].sum()
        bar = np.where(live, bar * (1 + 2 * _RATE * k), bar)
    return bar, g_rate


def _grow_arrays(dev, mode, grad=True):
    wdt, _ = MODES[mode]
    return dict(
        k=wp.array(_K0, dtype=wdt, device=dev, requires_grad=grad),
        n=wp.array(_N0, dtype=wdt, device=dev),
        rate=wp.array([_RATE], dtype=wdt, device=dev, requires_grad=grad),
        nstop=wp.array([_NSTOP], dtype=wdt, device=dev),
        m=wp.array(_M0, dtype=wp.bool, device=dev),
    )


def _loop(fn, c, outs=None):
    k, n, m = c["k"], c["n"], c["m"]
    for step in range(_STEPS):
        out = None if outs is None else outs[step]
        k, n, m = fn(c["rate"], c["nstop"], m, k, n, out=out)
    return k, n, m


def test_the_hand_written_reverse_agrees_with_finite_differences():
    w = np.random.default_rng(1).normal(size=_N)
    gk, gr = _grow_reverse(w)
    h = 1e-6

    def loss(k0, rate):
        return (w * _grow_np(k0, rate)[0]).sum()

    steps = h * np.eye(_N)
    fd_k = [(loss(_K0 + e, _RATE) - loss(_K0 - e, _RATE)) / (2 * h) for e in steps]
    fd_r = (loss(_K0, _RATE + h) - loss(_K0, _RATE - h)) / (2 * h)
    # the central difference loses about eps / h = 2e-10 of the loss
    np.testing.assert_allclose(gk, fd_k, rtol=0, atol=1e-8)
    assert gr == pytest.approx(fd_r, abs=1e-8)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dev", DEVICES)
def test_a_state_kernel_keeps_unstepped_samples_over_a_loop(grow_fn, dev, mode):
    c = _grow_arrays(_device(dev), mode, grad=False)
    k, n, m = _loop(grow_fn, c)
    want_k, want_n, want_m, _ = _grow_np(_K0, _RATE)
    np.testing.assert_allclose(k.numpy(), want_k, rtol=64 * _eps(mode), atol=0)
    np.testing.assert_array_equal(n.numpy(), want_n)
    np.testing.assert_array_equal(m.numpy(), want_m)
    # the inputs hold the values before the steps
    np.testing.assert_array_equal(c["n"].numpy(), _N0)
    np.testing.assert_array_equal(c["m"].numpy(), _M0)


@pytest.mark.parametrize("dev", DEVICES)
def test_a_state_plane_steps_in_place_forward_and_is_refused_under_a_tape(grow_fn, dev):
    c = _grow_arrays(_device(dev), "float64", grad=False)
    k, n, m = c["k"], c["n"], c["m"]
    grow_fn(c["rate"], c["nstop"], m, k, n, out=(k, n, m))
    want = np.where(_M0, _K0, _K0 + _RATE * _K0**2)
    np.testing.assert_allclose(k.numpy(), want, rtol=1e-15, atol=0)
    c = _grow_arrays(dev, "float64")
    for out in ({"k": c["k"]}, {"terminated": c["m"]}):
        with pytest.raises(ValueError, match="is the input array.*gradient needs"):
            grow_fn(
                c["rate"], c["nstop"], c["m"], c["k"], c["n"], out=out, tape=wp.Tape()
            )


# -- wp.Tape ------------------------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dev", DEVICES)
def test_tape_gradients_match_the_hand_written_ones(drag_fn, dev, mode):
    c = _case(_device(dev), mode)
    _tape_drag(drag_fn, c, dev, mode)
    _check_grads(c, mode)


@pytest.mark.parametrize("dev", DEVICES)
def test_tape_gradients_match_central_finite_differences(drag_fn, dev):
    c = _case(_device(dev), "float64")
    _tape_drag(drag_fn, c, dev, "float64")
    h = 1e-6

    def loss(v, cd):
        return (_law(v, cd, c["term_np"]) * c["w_np"]).sum()

    v, cd = c["v_np"], c["cd_np"]
    fd = np.zeros_like(v)
    for index in np.ndindex(v.shape):
        e = np.zeros_like(v)
        e[index] = h
        fd[index] = (loss(v + e, cd) - loss(v - e, cd)) / (2 * h)
    np.testing.assert_allclose(c["v"].grad.numpy(), fd, rtol=0, atol=1e-8)
    fd_c = (loss(v, cd + h) - loss(v, cd - h)) / (2 * h)
    assert float(c["cd"].grad.numpy()[0]) == pytest.approx(fd_c, abs=1e-8)


@pytest.mark.parametrize("dev", DEVICES)
def test_tape_zero_resets_and_a_second_backward_repeats(drag_fn, dev):
    c = _case(_device(dev), "float64")
    _, loss, tape = _tape_drag(drag_fn, c, dev, "float64")
    once = c["v"].grad.numpy().copy(), c["cd"].grad.numpy().copy()
    tape.zero()
    assert not c["v"].grad.numpy().any() and not c["cd"].grad.numpy().any()
    tape.backward(loss=loss)
    np.testing.assert_array_equal(c["v"].grad.numpy(), once[0])
    np.testing.assert_array_equal(c["cd"].grad.numpy(), once[1])


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dev", DEVICES)
def test_tape_gradients_of_a_sum_and_its_param(totals_fn, dev, mode):
    """A loss on both outputs: the cell's cotangent seeds the reverse, the ``Param``
    gradient is the library's sum, and a finished sample contributes to neither."""
    wdt, ndt = MODES[mode]
    n = 300
    rng = np.random.default_rng(8)
    x = rng.uniform(-1, 1, n).astype(ndt)
    w = rng.uniform(-1, 1, n).astype(ndt)
    term = np.arange(n) % 5 == 2
    c, ws = ndt(1.3), ndt(0.7)
    xa = wp.array(x, dtype=wdt, device=_device(dev), requires_grad=True)
    ca = wp.array([c], dtype=wdt, device=dev, requires_grad=True)
    loss = wp.zeros(1, dtype=wdt, device=dev, requires_grad=True)
    with wp.Tape() as tape:
        y, s = totals_fn(xa, ca, wp.array(term, dtype=wp.bool, device=dev))
        wp.launch(
            weighted_1d,
            dim=n,
            inputs=[y, wp.array(w, dtype=wdt, device=dev)],
            outputs=[loss],
            device=dev,
        )
        wp.launch(
            weighted_cell,
            dim=1,
            inputs=[s, wp.array([ws], dtype=wdt, device=dev)],
            outputs=[loss],
            device=dev,
        )
    tape.backward(loss=loss)
    seed = np.where(term, 0.0, w.astype(np.float64) + float(ws))
    want_x = float(c) * seed
    tol = 4 * _eps(mode) * float(c) * 2
    np.testing.assert_allclose(xa.grad.numpy(), want_x, rtol=0, atol=tol)
    terms = x.astype(np.float64) * seed
    assert abs(float(ca.grad.numpy()[0]) - math.fsum(terms)) <= (
        4 * _eps(mode) * np.abs(terms).sum()
    )


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dev", DEVICES)
def test_tape_gradients_through_a_state_loop(grow_fn, dev, mode):
    """Six steps with samples finishing at different steps and no ``where``: a finished
    sample's gradient passes its skipped steps unchanged and adds nothing to the
    ``Param``."""
    wdt, ndt = MODES[mode]
    w = np.random.default_rng(1).normal(size=_N).astype(ndt)
    c = _grow_arrays(_device(dev), mode)
    loss = wp.zeros(1, dtype=wdt, device=dev, requires_grad=True)
    with wp.Tape() as tape:
        k, _, _ = _loop(grow_fn, c)
        wp.launch(
            weighted_1d,
            dim=_N,
            inputs=[k, wp.array(w, dtype=wdt, device=dev)],
            outputs=[loss],
            device=dev,
        )
    tape.backward(loss=loss)
    gk, gr = _grow_reverse(w.astype(np.float64))
    tol = 64 * _eps(mode) * np.abs(gk).max()
    np.testing.assert_allclose(c["k"].grad.numpy(), gk, rtol=0, atol=tol)
    assert abs(float(c["rate"].grad.numpy()[0]) - gr) <= 64 * _eps(mode) * abs(gr)
    assert float(c["k"].grad.numpy()[1]) == float(w[1])


@pytest.mark.parametrize("dev", DEVICES)
def test_only_the_names_in_wrt_get_a_gradient(cache, dev):
    fn = hawk_warp.function(drag, wrt=("cd",), cache_dir=cache)
    assert fn.wrt == ("cd",)
    c = _case(_device(dev), "float64")
    _tape_drag(fn, c, dev, "float64")
    assert not c["v"].grad.numpy().any()
    gc, size = _hand_grads(c)[1], _hand_grads(c)[3]
    assert abs(float(c["cd"].grad.numpy()[0]) - gc) <= 16 * _eps("float64") * size


@pytest.mark.parametrize("dev", DEVICES)
def test_a_forward_only_function_runs_and_refuses_a_tape(cache, dev):
    fn = hawk_warp.function(drag, wrt=(), cache_dir=cache)
    assert fn.wrt == ()
    c = _case(_device(dev), "float64", grad=False)
    with wp.Tape():
        a = fn(c["v"], c["cd"], c["t"])
    want = _law(c["v_np"], c["cd_np"], c["term_np"])
    np.testing.assert_allclose(a.numpy(), want, rtol=1e-15, atol=0)
    asking = _case(dev, "float64")
    with pytest.raises(HawkError, match=r"wrt=\(\) \(forward-only\)"):
        with wp.Tape():
            fn(asking["v"], asking["cd"], asking["t"])


@pytest.mark.parametrize("dev", DEVICES)
def test_a_narrower_plane_is_cast_up_with_a_warning_and_keeps_its_gradient(
    drag_fn, dev
):
    c = _case(_device(dev), "float64")
    v32 = wp.array(c["v_np"], dtype=wp.float32, device=dev, requires_grad=True)
    loss = wp.zeros(1, dtype=wp.float64, device=dev, requires_grad=True)
    with wp.Tape() as tape:
        with pytest.warns(LayoutWarning, match="'v' is float32; promoted to float64"):
            a = drag_fn(v32, c["cd"], c["t"])
        wp.launch(
            weighted_2d, dim=a.shape, inputs=[a, c["w"]], outputs=[loss], device=dev
        )
    tape.backward(loss=loss)
    v = c["v_np"].astype(np.float32).astype(np.float64)
    gv, _, size, _ = _hand_grads(c, v)
    assert np.all(np.abs(v32.grad.numpy() - gv) <= 4 * _eps("float32") * size)


def test_a_warp_without_the_tape_attribute_is_refused_by_name(drag_fn, monkeypatch):
    c = _case("cpu", "float64")
    monkeypatch.delattr(wp._src.context.runtime, "tape")
    with pytest.raises(HawkError, match=r"runtime\.tape.*warp 1\.17.*tape="):
        drag_fn(c["v"], c["cd"], c["t"])
    drag_fn(c["v"], c["cd"], c["t"], tape=wp.Tape())


# -- layouts ------------------------------------------------------------------------


@hawk.kernel
def pair(v: Vector[3], u: Vector[2], a: Mutable[Vector[3]]):
    a = v * u[0] + u[1]


@hawk.kernel(steps=1)
def push(terminated: Terminated, p: Mutable[Vector[2]]):
    p = p * 2.0


def _pair_case(n, seed=0):
    """``v``, ``u`` and weights ``w``, component-major, with the law's value and the
    gradients of ``sum(w * a)`` worked by hand."""
    rng = np.random.default_rng(seed)
    v, u, w = (rng.normal(size=(width, n)) for width in (3, 2, 3))
    value = v * u[0] + u[1]
    g_u = np.stack([(w * v).sum(axis=0), w.sum(axis=0)])
    return v, u, w, value, (w * u[0], g_u)


def _as(layout, array, dev, grad=False):
    """The component-major NumPy ``array`` as a contiguous Warp array of ``layout``."""
    rows = np.ascontiguousarray(array.T if layout == "sample" else array)
    return wp.array(rows, dtype=wp.float64, device=dev, requires_grad=grad)


def _from(layout, array):
    """An array of ``layout`` as a component-major NumPy array."""
    rows = array.numpy()
    return rows.T if layout == "sample" else rows


def _pair_fn(cache, **kwargs):
    return hawk_warp.function(pair, cache_dir=cache, **kwargs)


@pytest.mark.parametrize("stated", [False, True], ids=["auto", "stated"])
@pytest.mark.parametrize("layout", ["component", "sample"])
@pytest.mark.parametrize("dev", DEVICES)
def test_values_and_tape_gradients_in_either_layout_match_numpy(
    cache, dev, layout, stated
):
    dev = _device(dev)
    fn = _pair_fn(cache, layout=layout if stated else "auto")
    v, u, w, value, (g_v, g_u) = _pair_case(7)
    wv, wu = _as(layout, v, dev, grad=True), _as(layout, u, dev, grad=True)
    loss = wp.zeros(1, dtype=wp.float64, device=dev, requires_grad=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LayoutWarning)
        with wp.Tape() as tape:
            a = fn(wv, wu)
            wp.launch(
                weighted_2d,
                dim=a.shape,
                inputs=[a, _as(layout, w, dev)],
                outputs=[loss],
                device=dev,
            )
    tape.backward(loss)
    assert a.shape == ((7, 3) if layout == "sample" else (3, 7))
    assert a.is_contiguous
    np.testing.assert_allclose(_from(layout, a), value, rtol=1e-15, atol=1e-15)
    np.testing.assert_allclose(_from(layout, wv.grad), g_v, rtol=1e-15, atol=1e-15)
    np.testing.assert_allclose(_from(layout, wu.grad), g_u, rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize("dev", DEVICES)
def test_a_tape_given_by_name_records_the_copies_of_a_sample_major_call(cache, dev):
    dev = _device(dev)
    v, u, w, _, (g_v, _) = _pair_case(7)
    wv, wu = _as("sample", v, dev, grad=True), _as("sample", u, dev, grad=True)
    tape = wp.Tape()
    a = _pair_fn(cache, layout="sample")(wv, wu, tape=tape)
    tape.backward(grads={a: _as("sample", w, dev)})
    np.testing.assert_allclose(wv.grad.numpy().T, g_v, rtol=1e-15, atol=1e-15)


@pytest.mark.parametrize("dev", DEVICES)
def test_a_square_plane_is_refused_alone_settled_by_another_or_by_a_statement(
    cache, dev
):
    dev = _device(dev)
    v, u, _, value, _ = _pair_case(3)
    cd = wp.array([0.3], dtype=wp.float64, device=dev)
    mask = wp.zeros(3, dtype=wp.bool, device=dev)
    with pytest.raises(HawkError, match=r"'v' has shape \(3, 3\), which reads both"):
        hawk_warp.function(drag, cache_dir=cache)(_as("component", v, dev), cd, mask)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LayoutWarning)
        a = _pair_fn(cache)(_as("sample", v, dev), _as("sample", u, dev))
    np.testing.assert_allclose(a.numpy().T, value, rtol=1e-15, atol=1e-15)
    for stated, rows in (("component", v), ("sample", v.T)):
        fn = hawk_warp.function(drag, cache_dir=cache, layout=stated)
        a = fn(_as("component", rows, dev), cd, mask)
        want = -0.3 * np.linalg.norm(v, axis=0) * v
        np.testing.assert_allclose(_from(stated, a), want, rtol=1e-14, atol=0)


def test_arrays_that_disagree_on_the_layout_are_refused(cache):
    v, u, *_ = _pair_case(7)
    with pytest.raises(HawkError, match="share one layout"):
        _pair_fn(cache)(_as("sample", v, "cpu"), _as("component", u, "cpu"))


def test_a_sample_major_call_warns_once_for_a_function(cache):
    v, u, *_ = _pair_case(7)
    fn = _pair_fn(cache)
    args = _as("sample", v, "cpu"), _as("sample", u, "cpu")
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        for _ in range(3):
            fn(*args)
    assert [w.category for w in seen] == [LayoutWarning]
    assert seen[0].filename == __file__
    assert "'u' has shape (7, 2), sample-major" in str(seen[0].message)


@pytest.mark.parametrize("dev", DEVICES)
def test_a_noncontiguous_input_is_copied_with_a_warning(cache, dev):
    dev = _device(dev)
    v, u, w, value, (g_v, _) = _pair_case(7)
    base = _as("component", np.repeat(v, 2, axis=1), dev, grad=True)
    loss = wp.zeros(1, dtype=wp.float64, device=dev, requires_grad=True)
    with wp.Tape() as tape:
        with pytest.warns(LayoutWarning, match="'v' is not contiguous") as seen:
            a = _pair_fn(cache)(base[:, ::2], _as("component", u, dev))
        wp.launch(
            weighted_2d,
            dim=a.shape,
            inputs=[a, _as("component", w, dev)],
            outputs=[loss],
            device=dev,
        )
    tape.backward(loss)
    assert seen[0].filename == __file__
    np.testing.assert_allclose(a.numpy(), value, rtol=1e-15, atol=1e-15)
    grad = base.grad.numpy()
    np.testing.assert_allclose(grad[:, ::2], g_v, rtol=1e-15, atol=1e-15)
    assert not grad[:, 1::2].any()


@pytest.mark.parametrize("dev", DEVICES)
def test_out_is_written_in_the_layout_of_the_call(cache, dev):
    dev = _device(dev)
    v, u, _, value, _ = _pair_case(7)
    args = _as("sample", v, dev), _as("sample", u, dev)
    out = wp.zeros((7, 3), dtype=wp.float64, device=dev)
    assert _pair_fn(cache, layout="sample")(*args, out=(out,)) is out
    np.testing.assert_allclose(out.numpy().T, value, rtol=1e-15, atol=1e-15)
    for bad, match in (
        (wp.zeros((3, 7), dtype=wp.float64, device=dev), "component-major"),
        (wp.zeros((14, 3), dtype=wp.float64, device=dev)[::2], "not contiguous"),
    ):
        with pytest.raises((HawkError, ValueError), match=match):
            _pair_fn(cache)(*args, out=(bad,))


@pytest.mark.parametrize("dev", DEVICES)
def test_a_sample_major_state_plane_steps_in_place(cache, dev):
    dev = _device(dev)
    fn = hawk_warp.function(push, cache_dir=cache, layout="sample")
    start = np.arange(10.0).reshape(5, 2)
    p = wp.array(start, dtype=wp.float64, device=dev)
    mask = wp.array(np.arange(5) == 2, dtype=wp.bool, device=dev)
    assert fn(mask, p, out=(p,)) is p
    want = start * 2
    want[2] /= 2
    np.testing.assert_array_equal(p.numpy(), want)


def test_prepare_refuses_a_sample_major_call(cache):
    v, u, *_ = _pair_case(7)
    fn = _pair_fn(cache, layout="sample")
    with pytest.raises(HawkError, match="'a' is returned sample-major"):
        fn.prepare(_as("sample", v, "cpu"), _as("sample", u, "cpu"))


# -- refusals -----------------------------------------------------------------------


@pytest.mark.parametrize("dev", DEVICES)
def test_wrong_arguments_are_refused_by_name(drag_fn, dev):
    c = _case(_device(dev), "float64", grad=False)
    v, cd, t = c["v"], c["cd"], c["t"]
    with pytest.raises(TypeError, match="'v' must be a wp.array, got ndarray"):
        drag_fn(c["v_np"], cd, t)
    with pytest.raises(ValueError, match=r"'v' has shape \(2, 7\), expected \(3, 7\)"):
        drag_fn(wp.zeros((2, 7), dtype=wp.float64, device=dev), cd, t)
    four = r"'v' has shape \(3, 3\), expected \(3, 4\) for n=4, the length of 'terminated'"
    with pytest.raises(ValueError, match=four):
        square = wp.zeros((3, 3), dtype=wp.float64, device=dev)
        drag_fn(square, cd, wp.zeros(4, dtype=wp.bool, device=dev))
    with pytest.raises(TypeError, match="component-major"):
        drag_fn(wp.zeros(7, dtype=wp.vec3d, device=dev), cd, t)
    with pytest.raises(TypeError, match="'terminated' is int32, expected bool"):
        drag_fn(v, cd, wp.zeros(7, dtype=wp.int32, device=dev))
    with pytest.raises(TypeError, match="'w' is not an input"):
        drag_fn(v, cd, t, w=v)
    with pytest.raises(TypeError, match=r"missing input\(s\) \['terminated'\]"):
        drag_fn(v, cd)
    with pytest.raises(ValueError, match="out= names"):
        drag_fn(v, cd, t, out={"b": v})
    with pytest.raises(ValueError, match=r"out\['a'\] must be \(3, 7\) float64"):
        drag_fn(v, cd, t, out=(wp.zeros((3, 7), dtype=wp.float32, device=dev),))


@pytest.mark.gpu
def test_arrays_of_one_call_on_two_devices_are_refused(drag_fn):
    c = _case(_device(CUDA), "float64", grad=False)
    away = wp.array(c["term_np"], dtype=wp.bool, device="cpu")
    with pytest.raises(ValueError, match="live on one device"):
        drag_fn(c["v"], c["cd"], away)


def test_a_cpu_graph_capture_is_refused(drag_fn):
    c = _case("cpu", "float64", grad=False)
    with pytest.raises(HawkError, match="CPU graph capture"):
        with wp.ScopedCapture(device="cpu"):
            drag_fn(c["v"], c["cd"], c["t"])


# -- which bound plans are kept -----------------------------------------------------


def test_a_new_array_never_runs_a_plan_bound_to_an_old_one(cache):
    fn = hawk_warp.function(twice, cache_dir=cache)
    y = wp.zeros(100, dtype=wp.float64, device="cpu")
    seen = []
    for i in range(40):
        values = np.random.default_rng(i).uniform(size=100)
        x = wp.array(values, dtype=wp.float64, device="cpu")
        fn(x, out=(y,))
        np.testing.assert_array_equal(y.numpy(), 2 * values)
        seen.append(weakref.ref(x))
        del x
    gc.collect()
    alive = [ref() is not None for ref in seen]
    # the sixteen newest sets hold their arrays, so no address of theirs can be reused;
    # an older set is dropped with its arrays
    assert alive == [False] * 24 + [True] * 16


def test_a_prepared_set_is_kept_whatever_is_called_after_it(cache):
    fn = hawk_warp.function(twice, cache_dir=cache)
    x = wp.array(np.arange(5.0), dtype=wp.float64, device="cpu")
    y = fn.prepare(x)
    kept = weakref.ref(x)
    for _ in range(20):
        fn(wp.zeros(5, dtype=wp.float64, device="cpu"))
    del x
    gc.collect()
    assert kept() is not None
    fn(kept(), out=(y,))
    np.testing.assert_array_equal(y.numpy(), 2 * np.arange(5.0))


# -- CUDA graph capture -------------------------------------------------------------


def _replay_values(i, n):
    return np.random.default_rng(100 + i).uniform(-1, 1, n)


def _assign(array, values):
    array.assign(wp.array(values, dtype=array.dtype, device="cpu"))


@pytest.mark.gpu
@pytest.mark.parametrize("how", ["prepare", "run once"])
def test_a_capture_records_a_launch_and_replays_it_on_new_values(cache, how):
    fn = hawk_warp.function(twice, cache_dir=cache)
    x = wp.array(_replay_values(0, 500), dtype=wp.float64, device=_device(CUDA))
    if how == "prepare":
        y = fn.prepare(x)
    else:
        y = fn(x)
    with wp.ScopedCapture(device=CUDA) as capture:
        fn(x, out=(y,))
    for i in (1, 2):
        _assign(x, _replay_values(i, 500))
        wp.capture_launch(capture.graph)
        wp.synchronize()
        np.testing.assert_array_equal(y.numpy(), 2 * _replay_values(i, 500))


@pytest.mark.gpu
@pytest.mark.parametrize("wrt", [None, ["x"]], ids=["every input", "by name"])
def test_a_reverse_of_a_graph_over_warp_card_arrays_gives_warp_gradients(cache, wrt):
    """The dtype of an array of another library is read from its DLPack, not from the library's own dtype object. The
    reference is the derivative of the kernel, 2 times the cotangent."""
    dev, seed = _device(CUDA), np.arange(5.0)
    x, y, back = (wp.array(v, dtype=wp.float64, device=dev) for v in (seed, 0 * seed, seed))
    plan = hawk.deploy(twice, targets=("cuda",), cache_dir=cache, reverse=True)
    graph = hawk.Graph(record=True).add(plan.bind(x=x, y=y), name="twice").build()
    graph.launch()
    grads = hawk.reverse(graph.record, {"y": back}, wrt=wrt)
    assert isinstance(grads["x"], wp.array) and grads["x"].dtype is wp.float64
    np.testing.assert_array_equal(grads["x"].numpy(), 2 * seed)


@pytest.mark.gpu
def test_a_capture_records_a_sum_over_samples_on_its_own_stream(totals_fn):
    n = 5000
    stream = wp.Stream(_device(CUDA))
    x = wp.array(_replay_values(0, n), dtype=wp.float64, device=CUDA)
    c = wp.array([2.0], dtype=wp.float64, device=CUDA)
    term = wp.zeros(n, dtype=wp.bool, device=CUDA)
    with wp.ScopedStream(stream):
        y, s = totals_fn.prepare(x, c, term)
        with wp.ScopedCapture(stream=stream) as capture:
            totals_fn(x, c, term, out=(y, s))
    # a capture on a stream that is not the current one finds no plan bound for it
    with pytest.raises(HawkError, match="no plan bound to these arrays on this stream"):
        with wp.ScopedCapture(stream=stream):
            totals_fn(x, c, term, out=(y, s))
    for i in (1, 2):
        values = _replay_values(i, n)
        _assign(x, values)
        wp.synchronize()
        wp.capture_launch(capture.graph, stream=stream)
        wp.synchronize()
        np.testing.assert_array_equal(y.numpy(), 2 * values)
        exact = math.fsum(2 * values)
        eps = _eps("float64")
        assert abs(float(s.numpy()[0]) - exact) <= (
            2 * eps * abs(exact) + n * eps**2 * np.abs(2 * values).sum()
        )


@pytest.mark.gpu
@pytest.mark.parametrize("mode", MODES)
def test_a_capture_replays_a_forward_and_its_backward(drag_fn, mode):
    dev = _device(CUDA)
    wdt = MODES[mode][0]
    c = _case(dev, mode)
    a = drag_fn.prepare(c["v"], c["cd"], c["t"], backward=True)
    loss = wp.zeros(1, dtype=wdt, device=dev, requires_grad=True)
    with wp.ScopedCapture(device=dev) as capture:
        with wp.Tape() as tape:
            drag_fn(c["v"], c["cd"], c["t"], out=(a,))
            wp.launch(
                weighted_2d, dim=a.shape, inputs=[a, c["w"]], outputs=[loss], device=dev
            )
        tape.zero()
        loss.grad.fill_(1.0)
        tape.backward()
    for scale in (1.0, 2.5):
        values = (c["v_np"] * scale).astype(MODES[mode][1])
        _assign(c["v"], values)
        wp.capture_launch(capture.graph)
        wp.synchronize()
        v = values.astype(np.float64)
        want = _law(v, c["cd_np"], c["term_np"])
        np.testing.assert_allclose(a.numpy(), want, rtol=8 * _eps(mode), atol=0)
        _check_grads(c, mode, v)


@pytest.mark.gpu
@pytest.mark.parametrize("mode", MODES)
def test_a_capture_replays_a_state_loop_and_its_backward(grow_fn, mode):
    dev = _device(CUDA)
    wdt, ndt = MODES[mode]
    c = _grow_arrays(dev, mode)
    w = np.random.default_rng(2).normal(size=_N).astype(ndt)
    warr = wp.array(w, dtype=wdt, device=dev)
    loss = wp.zeros(1, dtype=wdt, device=dev, requires_grad=True)
    outs, k, n, m = [], c["k"], c["n"], c["m"]
    for _ in range(_STEPS):
        k, n, m = grow_fn.prepare(c["rate"], c["nstop"], m, k, n, backward=True)
        outs.append((k, n, m))
    with wp.ScopedCapture(device=dev) as capture:
        with wp.Tape() as tape:
            k, _, _ = _loop(grow_fn, c, outs)
            wp.launch(weighted_1d, dim=_N, inputs=[k, warr], outputs=[loss], device=dev)
        tape.zero()
        loss.grad.fill_(1.0)
        tape.backward()
    gk, gr = _grow_reverse(w.astype(np.float64))
    tol = 64 * _eps(mode)
    for _ in range(2):
        wp.capture_launch(capture.graph)
        wp.synchronize()
        want = _grow_np(_K0, _RATE)[0]
        np.testing.assert_allclose(outs[-1][0].numpy(), want, rtol=tol, atol=0)
        np.testing.assert_allclose(
            c["k"].grad.numpy(), gk, rtol=0, atol=tol * np.abs(gk).max()
        )
        assert abs(float(c["rate"].grad.numpy()[0]) - gr) <= tol * abs(gr)


@pytest.mark.gpu
def test_what_a_capture_cannot_bind_is_refused_by_name(cache):
    dev = _device(CUDA)
    fn = hawk_warp.function(drag, cache_dir=cache)
    c = _case(dev, "float64", grad=False)
    spare = wp.zeros((3, 7), dtype=wp.float64, device=dev)
    narrow = wp.zeros((3, 7), dtype=wp.float32, device=dev)
    with pytest.raises(HawkError, match="no plan bound.*prepare.*capture_begin"):
        with wp.ScopedCapture(device=dev):
            fn(c["v"], c["cd"], c["t"], out=(spare,))
    with pytest.raises(HawkError, match="pass out="):
        with wp.ScopedCapture(device=dev):
            fn(c["v"], c["cd"], c["t"])
    with pytest.raises(HawkError, match="cannot be done while a graph capture"):
        with wp.ScopedCapture(device=dev):
            fn.prepare(c["v"], c["cd"], c["t"])
    with pytest.raises(HawkError, match="a cast makes a new array"):
        with wp.ScopedCapture(device=dev):
            fn(narrow, c["cd"], c["t"], out=(spare,))
    asking = _case(dev, "float64")
    a = fn.prepare(asking["v"], asking["cd"], asking["t"])
    a.requires_grad = True
    with pytest.raises(HawkError, match="drag.*vjp.*no plan bound.*backward=True"):
        with wp.ScopedCapture(device=dev):
            with wp.Tape() as tape:
                fn(asking["v"], asking["cd"], asking["t"], out=(a,))
            tape.backward(grads={a: asking["w"]})


# -- stream order -------------------------------------------------------------------


@wp.func_native("""
long long t0 = clock64();
while (clock64() - t0 < cycles) {}
""")
def _spin(cycles: wp.int64):
    pass


@wp.kernel(module="unique")
def spin_write(x: wp.array(dtype=wp.float64), cycles: wp.int64, value: wp.float64):
    i = wp.tid()
    _spin(cycles)
    x[i] = value


@pytest.mark.gpu
@pytest.mark.parametrize("which", ["a new stream", "the null stream"])
def test_a_call_rides_warps_stream_and_never_waits_on_the_host(cache, which):
    dev = _device(CUDA)
    fn = hawk_warp.function(twice, cache_dir=cache)
    device = wp.get_device(dev)
    own = wp.Stream(dev)  # making a stream also makes the device's null stream
    stream = own if which == "a new stream" else device.null_stream
    x = wp.zeros(8, dtype=wp.float64, device=dev)
    y = wp.zeros(8, dtype=wp.float64, device=dev)
    with wp.ScopedStream(stream):
        wp.launch(spin_write, dim=8, inputs=[x, 0, 0.0], device=dev)
        fn(x, out=(y,))
        wp.synchronize()
        t0 = time.perf_counter()
        wp.launch(spin_write, dim=8, inputs=[x, 500_000_000, 1.0], device=dev)
        fn(x, out=(y,))
        queued = time.perf_counter() - t0
        wp.synchronize()
        wall = time.perf_counter() - t0
    # the spin ran, the call returned before it ended, and it read what the spin wrote
    assert wall > 0.1
    assert queued < 0.25 * wall
    np.testing.assert_array_equal(y.numpy(), np.full(8, 2.0))
    if stream.cuda_stream is None:
        return  # CUDA orders every other stream behind its legacy default stream
    # the instrument sees a call that is not ordered: on another stream it reads the
    # input before the spin has written it
    other = wp.Stream(dev)
    with wp.ScopedStream(other):
        fn.prepare(x, out=(y,))
    x.zero_()
    wp.synchronize()
    with wp.ScopedStream(stream):
        wp.launch(spin_write, dim=8, inputs=[x, 500_000_000, 1.0], device=dev)
    with wp.ScopedStream(other):
        fn(x, out=(y,))
    wp.synchronize_stream(other)
    np.testing.assert_array_equal(y.numpy(), np.zeros(8))
    wp.synchronize()


@pytest.mark.gpu
def test_a_function_is_released_before_the_streams_its_plans_run_on(cache):
    """The function holds the only reference to a stream of the caller's; releasing
    both frees the plan's own memory on a stream that still exists."""
    dev = _device(CUDA)
    for _ in range(3):
        fn = hawk_warp.function(totals, cache_dir=cache)
        stream = wp.Stream(dev)
        x = wp.array(np.ones(100), dtype=wp.float64, device=dev)
        c = wp.array([2.0], dtype=wp.float64, device=dev)
        with wp.ScopedStream(stream):
            _, s = fn(x, c, wp.zeros(100, dtype=wp.bool, device=dev))
        wp.synchronize()
        del stream, fn
        gc.collect()
        assert float(s.numpy()[0]) == 200.0


# -- threads ------------------------------------------------------------------------


def _in_threads(count, work, dev):
    # Warp makes a device's context lazily and not thread-safely: touch it first
    wp.zeros(1, device=dev)
    # Warp's current stream is the device's, not the thread's: no call may move it
    stream = wp.get_device(dev).stream if dev != "cpu" else None
    barrier = threading.Barrier(count)
    errors, results = [], [None] * count

    def run(i):
        try:
            barrier.wait()
            results[i] = work(i)
        except BaseException:  # surfaced below
            errors.append(traceback.format_exc())

    threads = [threading.Thread(target=run, args=(i,)) for i in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors, "\n".join(errors)
    assert stream is None or wp.get_device(dev).stream is stream
    return results


@pytest.mark.ft
@pytest.mark.parametrize("dev", DEVICES)
def test_first_calls_and_backwards_from_eight_threads(tmp_path, dev):
    fresh = hawk_warp.function(drag, cache_dir=tmp_path)
    cases = [_case(_device(dev), "float64", seed=i) for i in range(8)]

    def work(i):
        c = cases[i]
        tape = wp.Tape()
        a = fresh(c["v"], c["cd"], c["t"], tape=tape)
        tape.backward(grads={a: c["w"]})
        return a

    for c, a in zip(cases, _in_threads(8, work, dev)):
        want = _law(c["v_np"], c["cd_np"], c["term_np"])
        np.testing.assert_allclose(a.numpy(), want, rtol=1e-15, atol=0)
        _check_grads(c, "float64")


@pytest.mark.ft
@pytest.mark.parametrize("dev", DEVICES)
def test_twenty_calls_each_from_eight_threads(drag_fn, dev):
    _device(dev)

    def work(i):
        runs = []
        for j in range(20):
            c = _case(dev, "float64", seed=1000 * i + j, grad=False)
            runs.append((c, drag_fn(c["v"], c["cd"], c["t"])))
        return runs

    for runs in _in_threads(8, work, dev):
        for c, a in runs:
            want = _law(c["v_np"], c["cd_np"], c["term_np"])
            np.testing.assert_allclose(a.numpy(), want, rtol=1e-15, atol=0)


# -- a kernel built in stages -------------------------------------------------------


@hawk.kernel
def over_total(x: Scalar, z: Mutable[Scalar]):
    z = x / hawk.sum(x)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("n", (33, 1000))
def test_a_kernel_whose_later_part_reads_a_sum_over_samples_runs(cache, device, n):
    dev = _device(device)
    x = np.random.default_rng(31).uniform(0.5, 1.5, n)
    fn = hawk_warp.function(over_total, cache_dir=cache)
    got = fn(wp.array(x, dtype=wp.float64, device=dev)).numpy()
    # n positive terms: the sum and the quotient are within n ulp of the exact ones on either side
    np.testing.assert_allclose(
        got, x / math.fsum(x), rtol=2 * n * np.finfo(np.float64).eps
    )
