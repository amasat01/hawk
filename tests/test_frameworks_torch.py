# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``hawk.frameworks.torch``: a hawk kernel inside a torch program.

CPU tensors run on the host and CUDA tensors on torch's current stream. Every value row
is held against NumPy computed by hand, ``math.fsum``, the same law written in torch ops
and differentiated by torch's own autograd, or ``torch.autograd.gradcheck`` (finite
differences). The other rows pin what the bridge decides: carried state and the finished
mask, in-place outputs, which bound plans are kept, that nothing is launched while a CUDA
graph capture is open and that the captured graph joins a hawk graph, stream order and
refusals. CUDA rows carry the ``gpu`` marker.
"""

from __future__ import annotations

import gc
import math
import os
import subprocess
import sys
import threading
import traceback
import warnings
import weakref

import numpy as np
import pytest

torch = pytest.importorskip(
    "torch", reason="torch is not installed here; the rows of the torch bridge need it"
)

import hawk  # noqa: E402
from _captured_nodes import node_count  # noqa: E402
from hawk import Int32, Mutable, Param, Scalar, Terminated, Vector  # noqa: E402
from hawk.errors import HawkError  # noqa: E402
from hawk.ext import Guard, Kind  # noqa: E402
from hawk.errors import LayoutWarning  # noqa: E402
from hawk.frameworks import torch as hawk_torch  # noqa: E402
from hawk.math import dot, floating, sqrt  # noqa: E402
from test_plan_verbs import _counting_compiler  # noqa: E402
from torch.autograd import forward_ad  # noqa: E402

CUDA = "cuda:0"
DEVICES = ["cpu", pytest.param(CUDA, marks=pytest.mark.gpu)]
MODES = {"float32": torch.float32, "float64": torch.float64}


def _device(name):
    if name != "cpu" and not torch.cuda.is_available():
        pytest.skip("torch sees no CUDA device")
    return name


def _eps(mode):
    return torch.finfo(MODES[mode]).eps


def _tensor(values, dev, mode="float64", **kwargs):
    values = np.asarray(values, order="C")
    return torch.tensor(values, dtype=MODES[mode], device=dev, **kwargs)


def _numpy(tensor):
    return tensor.detach().cpu().numpy()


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
def square(x: Scalar, y: Mutable[Scalar]):
    y = x * x


@hawk.kernel
def shift(x: Scalar, s: Param[Int32], y: Mutable[Scalar]):
    y = x + floating(s)


@hawk.kernel(kind=Kind("torch_active_square", guard=Guard(active_set=True)))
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


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return tmp_path_factory.mktemp("torch_fn")


def _wrap(kernel, cache, **kwargs):
    return hawk_torch.function(kernel, cache_dir=cache, **kwargs)


@pytest.fixture(scope="module")
def drag_fn(cache):
    return _wrap(drag, cache)


@pytest.fixture(scope="module")
def totals_fn(cache):
    return _wrap(totals, cache)


@pytest.fixture(scope="module")
def grow_fn(cache):
    return _wrap(grow, cache)


@pytest.fixture(scope="module")
def square_fn(cache):
    return _wrap(square, cache)


# -- the drag subject and its oracle in torch ops -------------------------------------


def _case(dev, mode="float64", n=7, seed=0, grad=True):
    rng = np.random.default_rng(seed)
    term = torch.zeros(n, dtype=torch.bool, device=dev)
    term[2] = True
    return dict(
        v=_tensor(rng.normal(size=(3, n)), dev, mode, requires_grad=grad),
        cd=_tensor([0.3], dev, mode, requires_grad=grad),
        t=term,
        w=_tensor(rng.normal(size=(3, n)), dev, mode),
    )


def _law(v, cd, term):
    """The drag law in torch ops: torch's own autograd differentiates it."""
    a = -cd * torch.linalg.vector_norm(v, dim=0) * v
    return torch.where(term, 0.0, a)


def _law_grads(c):
    v, cd = (c[k].detach().double().requires_grad_() for k in ("v", "cd"))
    return torch.autograd.grad((_law(v, cd, c["t"]) * c["w"].double()).sum(), (v, cd))


def _check_grads(c, grads, mode):
    """``grads`` against those of the law, to the rounding of a short chain of
    operations over the largest term of each."""
    for got, want in zip(grads, _law_grads(c)):
        scale = float(want.abs().max())
        np.testing.assert_allclose(
            _numpy(got), _numpy(want), rtol=0, atol=64 * _eps(mode) * scale
        )


# -- values -----------------------------------------------------------------------------


def test_the_signature_is_read_off_the_kernel(drag_fn, grow_fn):
    assert drag_fn.inputs == ("v", "cd", "terminated")
    assert drag_fn.outputs == ("a",) and sorted(drag_fn.wrt) == ["cd", "v"]
    assert grow_fn.outputs == ("k", "n", "terminated")
    assert grow_fn.finishes_terminated and not drag_fn.finishes_terminated
    assert isinstance(drag_fn, hawk_torch.TorchFunction)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dev", DEVICES)
def test_a_call_matches_the_law_in_numpy(drag_fn, dev, mode):
    c = _case(_device(dev), mode, grad=False)
    a = drag_fn(c["v"], c["cd"], terminated=c["t"])
    v, cd = _numpy(c["v"]).astype(np.float64), float(c["cd"][0])
    want = np.where(_numpy(c["t"]), 0.0, -cd * np.linalg.norm(v, axis=0) * v)
    np.testing.assert_allclose(_numpy(a), want, rtol=8 * _eps(mode), atol=0)
    assert a.dtype == MODES[mode] and str(a.device) == dev
    assert not a.requires_grad


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dev", DEVICES)
def test_a_sum_over_samples_is_the_fsum_of_its_terms(totals_fn, dev, mode):
    n = 5000
    x = _tensor(np.random.default_rng(4).uniform(-1, 1, n), _device(dev), mode)
    term = torch.arange(n, device=dev) % 7 == 3
    y, s = totals_fn(x, _tensor([1.7], dev, mode), term)
    terms = np.where(_numpy(term), 0, _numpy(x) * _numpy(x).dtype.type(1.7))
    np.testing.assert_array_equal(_numpy(y), terms)
    assert s.shape == (1,)
    # a compensated sum is within two units of the exact one, plus a second-order term
    exact = math.fsum(terms.astype(np.float64))
    bound = 2 * _eps(mode) * abs(exact) + n * _eps(mode) ** 2 * np.abs(terms).sum()
    assert abs(float(s[0]) - exact) <= bound


@pytest.mark.parametrize("dev", DEVICES)
def test_a_kernel_that_reads_an_active_set_runs_every_sample(cache, dev):
    fn = _wrap(active_square, cache)
    x = _tensor(np.arange(70.0), _device(dev))
    term = torch.arange(70, device=dev) % 9 == 4
    np.testing.assert_array_equal(
        _numpy(fn(x, term)), np.where(_numpy(term), 0.0, np.arange(70.0) ** 2)
    )


@pytest.mark.parametrize("kernel", [step_and_finish, finish_plain], ids=str)
@pytest.mark.parametrize("dev", DEVICES)
def test_a_finishing_kernel_returns_its_mask_and_leaves_the_callers(cache, dev, kernel):
    fn = _wrap(kernel, cache)
    k = _tensor(np.arange(4.0), _device(dev))
    mask = torch.zeros(4, dtype=torch.bool, device=dev)
    k_next, done = fn(k, _tensor([3.0], dev), mask)
    np.testing.assert_array_equal(_numpy(k_next), [1.0, 2.0, 3.0, 4.0])
    np.testing.assert_array_equal(_numpy(done), [False, False, True, True])
    assert not mask.any() and not done.requires_grad


# -- gradients ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dev", DEVICES)
def test_gradients_match_torch_autograd_of_the_law(drag_fn, dev, mode):
    c = _case(_device(dev), mode)
    (drag_fn(c["v"], c["cd"], c["t"]) * c["w"]).sum().backward()
    _check_grads(c, (c["v"].grad, c["cd"].grad), mode)
    assert not c["v"].grad[:, 2].any()


@pytest.mark.parametrize("dev", DEVICES)
def test_gradients_pass_gradcheck(drag_fn, dev):
    c = _case(_device(dev), n=4)
    assert torch.autograd.gradcheck(
        lambda v, cd: drag_fn(v, cd, c["t"]), (c["v"], c["cd"])
    )


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dev", DEVICES)
def test_gradients_of_a_sum_and_its_param(totals_fn, dev, mode):
    """A loss on both outputs: the cell's cotangent seeds the reverse, the ``Param``
    gradient is the library's sum, and a finished sample contributes to neither."""
    n = 300
    rng = np.random.default_rng(8)
    x = _tensor(rng.uniform(-1, 1, n), _device(dev), mode, requires_grad=True)
    w = _tensor(rng.uniform(-1, 1, n), dev, mode)
    c = _tensor([1.3], dev, mode, requires_grad=True)
    term = torch.arange(n, device=dev) % 5 == 2
    y, s = totals_fn(x, c, term)
    ((y * w).sum() + 0.7 * s[0]).backward()
    seed = np.where(_numpy(term), 0.0, _numpy(w).astype(np.float64) + 0.7)
    np.testing.assert_allclose(
        _numpy(x.grad), 1.3 * seed, rtol=0, atol=8 * _eps(mode) * 1.3
    )
    terms = _numpy(x).astype(np.float64) * seed
    assert abs(float(c.grad[0]) - math.fsum(terms)) <= (
        4 * _eps(mode) * np.abs(terms).sum()
    )


# -- a Param, and planes narrower than the call -------------------------------------------


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dev", DEVICES)
def test_a_param_is_a_number_or_a_one_element_tensor(drag_fn, dev, mode):
    c = _case(_device(dev), mode)
    forms = [0.3, _tensor(0.3, dev, mode, requires_grad=True), c["cd"]]
    for cd in forms:
        a = drag_fn(c["v"], cd, c["t"])
        v = _numpy(c["v"]).astype(np.float64)
        want = np.where(_numpy(c["t"]), 0.0, -0.3 * np.linalg.norm(v, axis=0) * v)
        np.testing.assert_allclose(_numpy(a), want, rtol=8 * _eps(mode), atol=0)
        c["v"].grad = None
        (a * c["w"]).sum().backward()
        # a number carries no gradient, and the planes' gradient is the same
        _check_grads(c, (c["v"].grad,), mode)
    _check_grads(c, (c["v"].grad, c["cd"].grad), mode)
    assert forms[1].grad.shape == ()
    assert float(forms[1].grad) == float(c["cd"].grad[0])


def test_an_integer_param_takes_an_integer(cache):
    fn = _wrap(shift, cache)
    x = _tensor(np.arange(3.0), "cpu")
    np.testing.assert_array_equal(_numpy(fn(x, 2)), [2.0, 3.0, 4.0])
    with pytest.raises(TypeError, match="'s' is an integer Param"):
        fn(x, 2.5)


@pytest.mark.gpu
def test_a_param_tensor_on_the_host_serves_planes_on_a_card(drag_fn):
    c = _case(_device(CUDA))
    cd = _tensor([0.3], "cpu", requires_grad=True)
    (drag_fn(c["v"], cd, c["t"]) * c["w"]).sum().backward()
    assert cd.grad.device.type == "cpu"
    _check_grads(c, (c["v"].grad, cd.grad.to(CUDA)), "float64")


@pytest.mark.parametrize("dev", DEVICES)
def test_a_narrower_plane_is_cast_up_with_a_warning_and_keeps_its_gradient(
    drag_fn, dev
):
    c = _case(_device(dev))
    narrow = c["v"].detach().float().requires_grad_()
    with pytest.warns(
        LayoutWarning, match="'v' is float32; promoted to float64"
    ) as seen:
        a = drag_fn(narrow, c["cd"], c["t"])
    assert seen[0].filename == __file__
    assert a.dtype == torch.float64
    (a * c["w"]).sum().backward()
    assert narrow.grad.dtype == torch.float32
    wide = dict(c, v=narrow.detach().double())
    _check_grads(wide, (narrow.grad.double(), c["cd"].grad), "float32")


# -- layouts ---------------------------------------------------------------------------


@hawk.kernel
def pair(v: Vector[3], u: Vector[2], a: Mutable[Vector[3]]):
    a = v * u[0] + u[1]


@hawk.kernel(steps=1)
def push(terminated: Terminated, p: Mutable[Vector[2]]):
    p = p * 2.0


def _pair_case(dev, n, seed=0):
    """``v``, ``u``, weights ``w`` (component-major, as NumPy), and the law's values and
    gradients of ``sum(w * a)`` worked by hand."""
    rng = np.random.default_rng(seed)
    v, u, w = (rng.normal(size=(width, n)) for width in (3, 2, 3))
    value = v * u[0] + u[1]
    g_u = np.stack([(w * v).sum(axis=0), w.sum(axis=0)])
    return v, u, w, value, (w * u[0], g_u)


def _as(layout, array, dev, **kwargs):
    """The component-major NumPy ``array`` as a contiguous tensor of ``layout``."""
    return _tensor(array.T if layout == "sample" else array, dev, **kwargs)


def _from(layout, tensor):
    """A tensor of ``layout`` as a component-major NumPy array."""
    array = _numpy(tensor)
    return array.T if layout == "sample" else array


@pytest.mark.parametrize("stated", ["auto", "component", "sample"])
@pytest.mark.parametrize("layout", ["component", "sample"])
@pytest.mark.parametrize("dev", DEVICES)
def test_values_and_gradients_in_either_layout_match_numpy(cache, dev, layout, stated):
    fn = _wrap(pair, cache, layout=stated)
    v, u, w, value, (g_v, g_u) = _pair_case(_device(dev), 7)
    tv = _as(layout, v, dev, requires_grad=True)
    tu = _as(layout, u, dev, requires_grad=True)
    if stated not in ("auto", layout):  # a stated layout takes its own arrays only
        with pytest.raises(ValueError, match=r"'v' has shape"):
            fn(tv, tu)
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LayoutWarning)
        a = fn(tv, tu)
    assert a.shape == ((7, 3) if layout == "sample" else (3, 7))
    assert a.is_contiguous()
    (a * _as(layout, w, dev)).sum().backward()
    np.testing.assert_allclose(_from(layout, a), value, rtol=1e-15, atol=1e-15)
    np.testing.assert_allclose(_from(layout, tv.grad), g_v, rtol=1e-15, atol=1e-15)
    np.testing.assert_allclose(_from(layout, tu.grad), g_u, rtol=1e-14, atol=1e-14)
    assert tv.grad.shape == tv.shape


@pytest.mark.parametrize("dev", DEVICES)
def test_a_square_plane_is_refused_alone_settled_by_another_or_by_a_statement(
    cache, dev
):
    v, u, _, value, _ = _pair_case(_device(dev), 3)
    auto = _wrap(pair, cache)
    square = _wrap(drag, cache)
    cd, mask = _tensor([0.3], dev), torch.zeros(3, dtype=torch.bool, device=dev)
    with pytest.raises(HawkError, match=r"'v' has shape \(3, 3\), which reads both"):
        square(_tensor(v, dev), cd, mask)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LayoutWarning)
        settled = auto(_as("sample", v, dev), _as("sample", u, dev))
    np.testing.assert_allclose(_numpy(settled).T, value, rtol=1e-15, atol=1e-15)
    for stated, rows in (("component", v), ("sample", v.T)):
        a = _wrap(drag, cache, layout=stated)(_tensor(rows, dev), cd, mask)
        want = -0.3 * np.linalg.norm(v, axis=0) * v
        np.testing.assert_allclose(_from(stated, a), want, rtol=1e-14, atol=0)


def test_arrays_that_disagree_on_the_layout_are_refused(cache):
    v, u, *_ = _pair_case("cpu", 7)
    with pytest.raises(HawkError, match="share one layout"):
        _wrap(pair, cache)(_as("sample", v, "cpu"), _tensor(u, "cpu"))


def test_a_sample_major_call_warns_once_for_a_function(cache):
    v, u, *_ = _pair_case("cpu", 7)
    fn = _wrap(pair, cache)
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
    v, u, w, value, (g_v, _) = _pair_case(_device(dev), 7)
    base = _tensor(np.repeat(v, 2, axis=1), dev, requires_grad=True)
    with pytest.warns(LayoutWarning, match="'v' is not contiguous") as seen:
        a = _wrap(pair, cache)(base[:, ::2], _tensor(u, dev))
    assert seen[0].filename == __file__
    np.testing.assert_allclose(_numpy(a), value, rtol=1e-15, atol=1e-15)
    (a * _tensor(w, dev)).sum().backward()
    np.testing.assert_allclose(_numpy(base.grad[:, ::2]), g_v, rtol=1e-15, atol=1e-15)
    assert not base.grad[:, 1::2].any()


@pytest.mark.parametrize("dev", DEVICES)
def test_out_is_written_in_the_layout_of_the_call(cache, dev):
    v, u, _, value, _ = _pair_case(_device(dev), 7)
    fn = _wrap(pair, cache, layout="sample")
    args = _as("sample", v, dev), _as("sample", u, dev)
    out = torch.empty((7, 3), dtype=torch.float64, device=dev)
    version = out._version
    assert fn(*args, out=(out,)) is out and out._version > version
    np.testing.assert_allclose(_numpy(out).T, value, rtol=1e-15, atol=1e-15)
    for bad, match in (
        (torch.empty((3, 7), dtype=torch.float64, device=dev), "component-major"),
        (torch.empty((14, 3), dtype=torch.float64, device=dev)[::2], "not contiguous"),
    ):
        with pytest.raises((HawkError, ValueError), match=match):
            _wrap(pair, cache)(*args, out=(bad,))


@pytest.mark.parametrize("dev", DEVICES)
def test_a_sample_major_state_plane_steps_in_place(cache, dev):
    fn = _wrap(push, cache, layout="sample")
    p = _tensor(np.arange(10.0).reshape(5, 2), _device(dev))
    mask = torch.arange(5, device=dev) == 2
    assert fn(mask, p, out=(p,)) is p
    want = np.arange(10.0).reshape(5, 2) * 2
    want[2] /= 2
    np.testing.assert_array_equal(_numpy(p), want)


def test_a_free_transposed_view_is_bound_without_a_copy(cache):
    v, u, *_ = _pair_case("cpu", 7)
    fn = _wrap(pair, cache, layout="sample")
    held = _tensor(v, "cpu"), _tensor(u, "cpu")
    with torch.no_grad():
        a = fn(held[0].T, held[1].T)
    np.testing.assert_allclose(_numpy(a).T, v * u[0] + u[1], rtol=1e-15, atol=1e-15)


def test_prepare_refuses_a_sample_major_call(cache):
    v, u, *_ = _pair_case("cpu", 7)
    fn = _wrap(pair, cache, layout="sample")
    with pytest.raises(HawkError, match="'v' is sample-major"):
        fn.prepare(_as("sample", v, "cpu"), _as("sample", u, "cpu"))


# -- carried state -------------------------------------------------------------------------

_N, _STEPS, _RATE, _NSTOP = 6, 6, 0.1, 4.0


def _grow_case(dev, mode, grad):
    """Sample 1 is finished from the start; the others finish at different steps."""
    mask = torch.zeros(_N, dtype=torch.bool, device=dev)
    mask[1] = True
    return dict(
        rate=_tensor([_RATE], dev, mode, requires_grad=grad),
        nstop=_tensor([_NSTOP], dev, mode),
        m=mask,
        k=_tensor(np.linspace(0.2, 0.7, _N), dev, mode, requires_grad=grad),
        n=_tensor(np.arange(_N), dev, mode),
        w=_tensor(np.random.default_rng(1).normal(size=_N), dev, mode),
    )


def _grow_law(c):
    """The loop in torch ops: final ``k``, ``n``, mask and ``d(sum w k)/d(k, rate)``."""
    k0 = c["k"].detach().double().requires_grad_()
    rate = c["rate"].detach().double().requires_grad_()
    k, n, m = k0, c["n"].double(), c["m"]
    for _ in range(_STEPS):
        k = torch.where(m, k, k + rate * k * k)
        n = torch.where(m, n, n + 1.0)
        m = m | (n >= _NSTOP)
    return k, n, m, torch.autograd.grad((k * c["w"].double()).sum(), (k0, rate))


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dev", DEVICES)
def test_a_state_loop_and_its_gradients_match_the_law(grow_fn, dev, mode):
    c = _grow_case(_device(dev), mode, grad=True)
    k, n, m = c["k"], c["n"], c["m"]
    for _ in range(_STEPS):
        k, n, m = grow_fn(c["rate"], c["nstop"], m, k, n)
    (k * c["w"]).sum().backward()
    want_k, want_n, want_m, (g_k, g_rate) = _grow_law(c)
    tol = 64 * _eps(mode)
    np.testing.assert_allclose(_numpy(k), _numpy(want_k), rtol=tol, atol=0)
    np.testing.assert_array_equal(_numpy(n), _numpy(want_n))
    np.testing.assert_array_equal(_numpy(m), _numpy(want_m))
    np.testing.assert_allclose(
        _numpy(c["k"].grad), _numpy(g_k), rtol=0, atol=tol * float(g_k.abs().max())
    )
    assert float(c["rate"].grad[0]) == pytest.approx(float(g_rate), rel=tol)
    # a sample that never stepped passes its incoming gradient through
    assert float(c["k"].grad[1]) == float(c["w"][1])


# -- derivatives of the gradient ---------------------------------------------------------


@hawk.kernel
def cube(x: Scalar, y: Mutable[Scalar]):
    y = x * x * x


@pytest.mark.parametrize("dev", DEVICES)
def test_a_gradient_is_differentiable_to_the_third_order(cache, dev):
    at = np.linspace(-1.0, 2.0, 5)
    x = _tensor(at, _device(dev), requires_grad=True)
    derivative = _wrap(cube, cache)(x)
    for want in (3 * at**2, 6 * at, np.full(5, 6.0)):
        (derivative,) = torch.autograd.grad(derivative.sum(), x, create_graph=True)
        np.testing.assert_allclose(_numpy(derivative.detach()), want, rtol=1e-15)


@pytest.mark.parametrize("dev", DEVICES)
def test_second_derivatives_match_torch_autograd_of_the_law(drag_fn, dev):
    """Hessian products of ``sum(w * a)`` along a direction in ``v`` and ``cd``, the
    mixed terms included; the finished sample has none."""
    c = _case(_device(dev))
    rng = np.random.default_rng(3)
    along = _tensor(rng.normal(size=(3, 7)), dev), _tensor([0.7], dev)

    def product(law):
        primals = [c[k].detach().clone().requires_grad_() for k in ("v", "cd")]
        loss = (law(*primals, c["t"]) * c["w"]).sum()
        grads = torch.autograd.grad(loss, primals, create_graph=True)
        slope = sum((g * a).sum() for g, a in zip(grads, along))
        return torch.autograd.grad(slope, primals)

    for got, want in zip(product(drag_fn), product(_law)):
        scale = float(want.abs().max())
        np.testing.assert_allclose(
            _numpy(got), _numpy(want), rtol=0, atol=1e-13 * scale
        )


@pytest.mark.parametrize("dev", DEVICES)
def test_second_derivatives_pass_gradgradcheck(drag_fn, dev):
    c = _case(_device(dev), n=4)
    assert torch.autograd.gradgradcheck(
        lambda v, cd: drag_fn(v, cd, c["t"]), (c["v"], c["cd"])
    )


@pytest.mark.parametrize("dev", DEVICES)
def test_second_derivatives_through_a_sum_and_its_param(totals_fn, dev):
    """``s = sum(c x)`` over the live samples, so ``d(s^2)/dc`` is
    ``2 c (sum x)^2``; its derivatives are written down."""
    at = np.linspace(-0.5, 1.5, 8)
    live = np.arange(8) % 5 != 2
    x = _tensor(at, _device(dev), requires_grad=True)
    c = _tensor([1.3], dev, requires_grad=True)
    _, s = totals_fn(x, c, torch.arange(8, device=dev) % 5 == 2)
    (slope,) = torch.autograd.grad((s * s).sum(), c, create_graph=True)
    by_c, by_x = torch.autograd.grad(slope.sum(), (c, x))
    total = math.fsum(at[live])
    assert float(by_c[0]) == pytest.approx(2 * total**2, rel=1e-14)
    np.testing.assert_allclose(
        _numpy(by_x), np.where(live, 4 * 1.3 * total, 0.0), rtol=1e-14
    )


@pytest.mark.parametrize("dev", DEVICES)
def test_second_derivatives_through_a_state_loop_match_the_law(grow_fn, dev):
    c = _grow_case(_device(dev), "float64", grad=False)

    def second(step):
        k0 = c["k"].clone().requires_grad_()
        rate = c["rate"].clone().requires_grad_()
        k, n, m = k0, c["n"], c["m"]
        for _ in range(_STEPS):
            k, n, m = step(rate, m, k, n)
        (g,) = torch.autograd.grad((k * c["w"]).sum(), rate, create_graph=True)
        return torch.autograd.grad(g.sum(), (k0, rate))

    def by_torch(rate, m, k, n):
        k = torch.where(m, k, k + rate * k * k)
        n = torch.where(m, n, n + 1.0)
        return k, n, m | (n >= _NSTOP)

    def by_hawk(rate, m, k, n):
        return grow_fn(rate, c["nstop"], m, k, n)

    for got, want in zip(second(by_hawk), second(by_torch)):
        scale = float(want.abs().max())
        np.testing.assert_allclose(
            _numpy(got), _numpy(want), rtol=0, atol=1e-12 * scale
        )


# -- forward mode ------------------------------------------------------------------------


def _forward(law, primals, tangents):
    """The tangents of ``law``'s outputs at ``primals`` along ``tangents``, by torch's
    forward-mode AD."""
    with forward_ad.dual_level():
        duals = [forward_ad.make_dual(p, t) for p, t in zip(primals, tangents)]
        made = law(*duals)
        made = made if isinstance(made, tuple) else (made,)
        return [forward_ad.unpack_dual(m).tangent for m in made]


def _drag_directions(dev):
    rng = np.random.default_rng(5)
    return _tensor(rng.normal(size=(3, 7)), dev), _tensor([0.4], dev)


@pytest.mark.parametrize("layout", ["component", "sample"])
@pytest.mark.parametrize("dev", DEVICES)
def test_tangents_match_torch_forward_mode_of_the_law(cache, dev, layout):
    c = _case(_device(dev), grad=False)
    along = _drag_directions(dev)
    fn = _wrap(drag, cache, layout=layout)
    turn = (lambda a: a.T.contiguous()) if layout == "sample" else (lambda a: a)
    (got,) = _forward(
        lambda v, cd: fn(v, cd, c["t"]),
        (turn(c["v"]), c["cd"]),
        (turn(along[0]), along[1]),
    )
    (want,) = _forward(lambda v, cd: _law(v, cd, c["t"]), (c["v"], c["cd"]), along)
    np.testing.assert_allclose(
        _numpy(turn(got)), _numpy(want), rtol=0, atol=1e-14 * float(want.abs().max())
    )
    assert not turn(got)[:, 2].any()


@pytest.mark.parametrize("dev", DEVICES)
def test_tangents_of_a_sum_and_its_param(totals_fn, dev):
    at = np.linspace(-0.5, 1.5, 8)
    live = np.arange(8) % 5 != 2
    x = _tensor(at, _device(dev))
    c = _tensor([1.3], dev)
    term = torch.arange(8, device=dev) % 5 == 2
    along = _tensor(np.cos(at), dev), _tensor([0.25], dev)
    y, s = _forward(lambda x, c: totals_fn(x, c, term), (x, c), along)
    want = np.where(live, 1.3 * np.cos(at) + 0.25 * at, 0.0)
    np.testing.assert_allclose(_numpy(y), want, rtol=1e-15)
    assert float(s[0]) == pytest.approx(math.fsum(want), rel=1e-14)


@pytest.mark.parametrize("dev", DEVICES)
def test_tangents_through_a_state_loop_match_the_law(grow_fn, dev):
    c = _grow_case(_device(dev), "float64", grad=False)
    along = _tensor(np.linspace(1.0, 2.0, _N), dev), _tensor([0.5], dev)

    def loop(step):
        def run(k, rate):
            n, m = c["n"], c["m"]
            for _ in range(_STEPS):
                k, n, m = step(rate, m, k, n)
            return k

        return run

    def by_torch(rate, m, k, n):
        k = torch.where(m, k, k + rate * k * k)
        n = torch.where(m, n, n + 1.0)
        return k, n, m | (n >= _NSTOP)

    def by_hawk(rate, m, k, n):
        return grow_fn(rate, c["nstop"], m, k, n)

    (got,) = _forward(loop(by_hawk), (c["k"], c["rate"]), along)
    (want,) = _forward(loop(by_torch), (c["k"], c["rate"]), along)
    np.testing.assert_allclose(_numpy(got), _numpy(want), rtol=1e-13)
    # a sample that never stepped keeps its tangent
    assert float(got[1]) == float(along[0][1])


@pytest.mark.parametrize("create_graph", [False, True])
@pytest.mark.parametrize("dev", DEVICES)
def test_the_tangent_of_a_gradient_matches_the_law(drag_fn, dev, create_graph):
    c = _case(_device(dev), grad=False)
    along = _drag_directions(dev)

    def gradient(law):
        def run(v, cd):
            v, cd = v.requires_grad_(), cd.requires_grad_()
            loss = (law(v, cd, c["t"]) * c["w"]).sum()
            return torch.autograd.grad(loss, (v, cd), create_graph=create_graph)

        return _forward(run, (c["v"].clone(), c["cd"].clone()), along)

    for got, want in zip(gradient(drag_fn), gradient(_law)):
        scale = float(want.abs().max())
        np.testing.assert_allclose(
            _numpy(got), _numpy(want), rtol=0, atol=1e-13 * scale
        )


def test_a_tangent_the_function_cannot_carry_is_refused(cache, grow_fn):
    c = _case("cpu", grad=False)
    along = _drag_directions("cpu")
    only_v = _wrap(drag, cache, wrt=("v",))
    with pytest.raises(HawkError, match="'cd' carries a tangent and is not in wrt"):
        _forward(lambda v, cd: only_v(v, cd, c["t"]), (c["v"], c["cd"]), along)
    with pytest.raises(HawkError, match="forward-only"):
        none = _wrap(drag, cache, wrt=())
        _forward(lambda v, cd: none(v, cd, c["t"]), (c["v"], c["cd"]), along)
    state = _grow_case("cpu", "float64", grad=False)
    k, n, m = state["k"], state["n"], state["m"]
    with pytest.raises(ValueError, match="overwrites the value its gradient needs"):
        _forward(
            lambda k: grow_fn(state["rate"], state["nstop"], m, k, n, out=(k, n, m)),
            (k,),
            (torch.ones_like(k),),
        )


# -- torch.func --------------------------------------------------------------------------


def _same(got, want, rtol=1e-13):
    """Two tensors, or nests of tensors, agree to ``rtol`` of the largest value."""
    if isinstance(want, (tuple, list)):
        for one, other in zip(got, want, strict=True):
            _same(one, other, rtol)
        return
    assert got.shape == want.shape
    scale = max(float(want.abs().max()), 1.0)
    np.testing.assert_allclose(_numpy(got), _numpy(want), rtol=0, atol=rtol * scale)


def _func_case(dev, n=4):
    c = _case(_device(dev), n=n, grad=False)
    loss = lambda law: lambda v, cd: (law(v, cd, c["t"]) * c["w"]).sum()  # noqa: E731
    return c, loss


@pytest.mark.parametrize("dev", DEVICES)
def test_func_grad_vjp_and_jvp_match_those_of_the_law(drag_fn, dev):
    c, loss = _func_case(dev)
    primals = c["v"], c["cd"]
    along = _tensor(np.ones((3, 4)), dev), _tensor([0.5], dev)

    def run(law):
        value, pull = torch.func.vjp(lambda v, cd: law(v, cd, c["t"]), *primals)
        _, tangent = torch.func.jvp(lambda v, cd: law(v, cd, c["t"]), primals, along)
        grads = torch.func.grad(loss(law), argnums=(0, 1))(*primals)
        return value, pull(c["w"]), tangent, grads

    _same(run(drag_fn), run(_law))


@pytest.mark.parametrize("dev", DEVICES)
def test_func_jacobians_and_hessian_match_those_of_the_law(drag_fn, dev):
    c, loss = _func_case(dev)

    def run(law):
        kernel = lambda v: law(v, c["cd"], c["t"])  # noqa: E731
        total = lambda v: loss(law)(v, c["cd"])  # noqa: E731
        return (
            torch.func.jacrev(kernel)(c["v"]),
            torch.func.jacfwd(kernel)(c["v"]),
            torch.func.hessian(total)(c["v"]),
        )

    _same(run(drag_fn), run(_law))


@pytest.mark.parametrize("batched", ["planes", "planes and the Param"])
@pytest.mark.parametrize("dev", DEVICES)
def test_vmap_of_a_call_and_of_its_gradient_matches_the_law(drag_fn, dev, batched):
    c, loss = _func_case(dev)
    rng = np.random.default_rng(11)
    vs = _tensor(rng.normal(size=(5, 3, 4)), dev).movedim(0, 1)
    both = batched == "planes and the Param"
    cds = _tensor(rng.uniform(0.1, 1.0, (5, 1)), dev) if both else c["cd"]
    dims = (1, 0 if both else None)

    def run(law):
        call = lambda v, cd: law(v, cd, c["t"])  # noqa: E731
        grads = torch.func.grad(loss(law), argnums=(0, 1))
        return (
            torch.func.vmap(call, in_dims=dims)(vs, cds),
            torch.func.vmap(grads, in_dims=dims)(vs, cds),
        )

    _same(run(drag_fn), run(_law))


@pytest.mark.parametrize("dev", DEVICES)
def test_vmap_keeps_the_sums_of_the_entries_apart(totals_fn, dev):
    at = np.arange(12.0).reshape(3, 4) / 7
    x = _tensor(at, _device(dev))
    c = _tensor([1.3], dev)
    term = torch.arange(4, device=dev) == 1
    y, s = torch.func.vmap(lambda x: totals_fn(x, c, term))(x)
    want = np.where(np.arange(4) == 1, 0.0, 1.3 * at)
    np.testing.assert_allclose(_numpy(y), want, rtol=1e-15)
    np.testing.assert_allclose(_numpy(s)[:, 0], want.sum(axis=1), rtol=1e-15)


@pytest.mark.parametrize("dev", DEVICES)
def test_func_grad_through_a_step_of_a_state_kernel(grow_fn, dev):
    c = _grow_case(_device(dev), "float64", grad=False)

    def total(k):
        return (grow_fn(c["rate"], c["nstop"], c["m"], k, c["n"])[0] * c["w"]).sum()

    slope = torch.where(c["m"], 1.0, 1.0 + 2 * _RATE * c["k"])
    _same(torch.func.grad(total)(c["k"]), c["w"] * slope)


@pytest.mark.parametrize(
    ("transform", "shape"), [(torch.func.vmap, (4, 4)), (torch.func.jacfwd, (4,))]
)
def test_a_transform_refuses_out_by_name(square_fn, transform, shape):
    y = torch.zeros(4, dtype=torch.float64)
    with pytest.raises(HawkError, match="out= is not served under a torch.func"):
        transform(lambda x: square_fn(x, out=(y,)))(torch.ones(shape).double())


@pytest.mark.parametrize("dev", DEVICES)
def test_a_loss_on_one_output_seeds_the_others_with_zero(totals_fn, dev):
    """A kept plan holds the cotangent of the backward before: an output the next loss
    does not read must not be seeded by it."""
    x = _tensor(np.arange(1.0, 5.0), _device(dev), requires_grad=True)
    c = _tensor([2.0], dev)
    term = torch.zeros(4, dtype=torch.bool, device=dev)
    y = torch.empty(4, dtype=torch.float64, device=dev)
    s = torch.empty(1, dtype=torch.float64, device=dev)
    for which, want in ((1, 2.0), (0, 2.0), (1, 2.0)):
        made = totals_fn(x, c, term, out=(y.detach(), s.detach()))
        (grad,) = torch.autograd.grad(made[which].sum(), x)
        np.testing.assert_array_equal(_numpy(grad), np.full(4, want))


# -- torch.compile -----------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("dev", DEVICES)
def test_a_compiled_call_and_its_gradient_match_the_law(drag_fn, dev, backend):
    c = _case(_device(dev), n=7)
    if backend == "inductor" and dev == CUDA:
        if torch.cuda.get_device_capability(dev) < (7, 0):
            pytest.skip("torch's inductor compiles for CUDA capability 7.0 and above")

    def run(call):
        primals = [c[k].detach().clone().requires_grad_() for k in ("v", "cd")]
        value = call(*primals, c["t"])
        return value.detach(), torch.autograd.grad((value * c["w"]).sum(), primals)

    compiled = torch.compile(
        lambda v, cd, t: drag_fn(v, cd, t) * 1.0, fullgraph=True, backend=backend
    )
    _same(run(compiled), run(_law))


@pytest.mark.parametrize("dev", DEVICES)
def test_a_compiled_sum_param_number_and_state_step_match_eager(
    totals_fn, grow_fn, dev
):
    x = _tensor(np.linspace(-1.0, 1.0, 6), _device(dev), requires_grad=True)
    term = torch.arange(6, device=dev) == 2
    c = _grow_case(dev, "float64", grad=True)

    def run(compiled):
        def both(x, term, k):
            y, s = totals_fn(x, 1.5, term)
            k, n, m = grow_fn(c["rate"], c["nstop"], c["m"], k, c["n"])
            return y, s, k, n, m

        call = both
        if compiled:
            call = torch.compile(both, fullgraph=True, backend="aot_eager")
        y, s, k, n, m = call(x, term, c["k"])
        loss = y.sum() + s.sum() * s.sum() + (k * c["w"]).sum()
        return (y, s, k, n, m.double()), torch.autograd.grad(
            loss, (x, c["k"], c["rate"])
        )

    _same(run(True), run(False), rtol=1e-14)


def test_a_call_only_eager_code_serves_breaks_a_compiled_graph(cache):
    v, u, _, value, _ = _pair_case("cpu", 7)
    fn = _wrap(pair, cache, layout="sample")
    args = _as("sample", v, "cpu"), _as("sample", u, "cpu")
    broken = torch.compile(lambda v, u: fn(v, u) * 1.0, backend="aot_eager")
    np.testing.assert_allclose(_numpy(broken(*args)).T, value, rtol=1e-15, atol=1e-15)
    whole = torch.compile(
        lambda v, u: fn(v, u) * 1.0, fullgraph=True, backend="aot_eager"
    )
    with pytest.raises(Exception, match="compiler.disable|disabled|skip"):
        whole(*args)


# -- outputs written in place ------------------------------------------------------------


@pytest.mark.parametrize("dev", DEVICES)
def test_an_output_given_with_out_is_written_in_place(square_fn, dev):
    x = _tensor(np.arange(5.0), _device(dev))
    y = torch.full((5,), 7.0, dtype=torch.float64, device=dev)
    version = y._version
    assert square_fn(x, out=(y,)) is y
    assert y._version > version
    np.testing.assert_array_equal(_numpy(y), np.arange(5.0) ** 2)


@pytest.mark.parametrize("dev", DEVICES)
def test_writing_out_invalidates_a_value_torch_saved(square_fn, dev):
    x = _tensor(np.arange(3.0), _device(dev))
    w = _tensor(np.ones(3), dev, requires_grad=True)
    y = _tensor(np.ones(3), dev)
    loss = (w * y).sum()  # torch saves ``y`` for the gradient of ``w``
    square_fn(x, out=(y,))
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()


@pytest.mark.parametrize("dev", DEVICES)
def test_gradients_through_calls_that_reuse_their_out(square_fn, dev):
    x = _tensor(np.arange(1.0, 5.0), _device(dev), requires_grad=True)
    y = torch.empty(4, dtype=torch.float64, device=dev)
    # ``y.detach()`` is the same memory without the history of the call before
    (first,) = torch.autograd.grad(square_fn(x, out=(y.detach(),)).sum(), x)
    (second,) = torch.autograd.grad((3 * square_fn(x, out=(y.detach(),))).sum(), x)
    # the plans are kept, and the first gradient is not the second one's memory
    np.testing.assert_array_equal(_numpy(first), 2 * np.arange(1.0, 5.0))
    np.testing.assert_array_equal(_numpy(second), 6 * np.arange(1.0, 5.0))


@pytest.mark.parametrize("dev", DEVICES)
def test_a_state_plane_steps_in_place_only_without_a_gradient(grow_fn, dev):
    c = _grow_case(_device(dev), "float64", grad=False)
    k0 = _numpy(c["k"]).copy()
    k, n, m = c["k"], c["n"], c["m"]
    grow_fn(c["rate"], c["nstop"], m, k, n, out=(k, n, m))
    want = np.where(np.arange(_N) == 1, k0, k0 + _RATE * k0**2)
    np.testing.assert_allclose(_numpy(k), want, rtol=1e-15, atol=0)
    c = _grow_case(dev, "float64", grad=True)
    for out in ({"k": c["k"]}, {"terminated": c["m"]}):
        with pytest.raises(ValueError, match="is the input tensor.*gradient needs"):
            grow_fn(c["rate"], c["nstop"], c["m"], c["k"], c["n"], out=out)


def test_an_out_that_would_overwrite_an_input_is_refused(square_fn):
    x = _tensor(np.arange(3.0), "cpu")
    with pytest.raises(ValueError, match="memory of the input 'x'"):
        square_fn(x, out=(x,))


# -- wrt and refusals ------------------------------------------------------------------------


def test_only_the_names_in_wrt_get_a_gradient(cache):
    fn = _wrap(drag, cache, wrt=("v",))
    c = _case("cpu")
    (fn(c["v"], c["cd"], c["t"]) * c["w"]).sum().backward()
    _check_grads(c, (c["v"].grad,), "float64")
    assert c["cd"].grad is None
    assert not fn(c["v"].detach(), c["cd"], c["t"]).requires_grad


def test_a_forward_only_function_runs_and_refuses_a_gradient(cache):
    fn = _wrap(square, cache, wrt=())
    x = _tensor(np.arange(3.0), "cpu", requires_grad=True)
    with pytest.raises(HawkError, match="forward-only"):
        fn(x)
    with torch.no_grad():
        np.testing.assert_array_equal(_numpy(fn(x)), [0.0, 1.0, 4.0])


def test_wrong_arguments_are_refused_by_name(drag_fn):
    c = _case("cpu", grad=False)
    v, cd, t = c["v"], c["cd"], c["t"]
    refused = [
        ((v[:2].clone(), cd, t), {}, ValueError, "'v' has shape"),
        (
            (v[:, :3].clone(), cd, t[:4].clone()),
            {},
            ValueError,
            r"'v' has shape \(3, 3\), expected \(3, 4\) for n=4, the length of 'terminated'",
        ),
        ((v, "0.3", t), {}, TypeError, "Param 'cd' is a number or"),
        ((v, torch.ones(2, dtype=torch.float64), t), {}, ValueError, "is one number"),
        ((v, cd, t.long()), {}, TypeError, "'terminated' is torch.int64"),
        ((v.half(), cd.half(), t), {}, TypeError, "float16, which is not supported"),
        ((v.bfloat16(), cd.bfloat16(), t), {}, TypeError, "bfloat16"),
        ((v.cfloat(), cd.cfloat(), t), {}, TypeError, "complex64"),
        ((v.numpy(), cd, t), {}, TypeError, "'v' must be a torch.Tensor"),
        ((v, cd), {}, TypeError, "missing input"),
        ((v, cd, t), {"out": {"b": v}}, ValueError, "not outputs"),
        ((v, cd, t), {"out": (v[0].clone(),)}, ValueError, r"out\['a'\] must be"),
    ]
    for args, kwargs, error, match in refused:
        with pytest.raises(error, match=match):
            drag_fn(*args, **kwargs)


@pytest.mark.gpu
def test_planes_of_one_call_on_two_devices_are_refused(drag_fn):
    c = _case(_device(CUDA), grad=False)
    with pytest.raises(ValueError, match="live on one device"):
        drag_fn(c["v"], c["cd"], c["t"].cpu())


def test_prepare_refuses_an_input_it_would_have_to_make(drag_fn):
    c = _case("cpu", grad=False)
    for v, cd, match in (
        (c["v"], 0.3, "'cd' is a number"),
        (c["v"].float(), c["cd"], "'v' is float32"),
    ):
        with pytest.raises(HawkError, match=match):
            drag_fn.prepare(v, cd, c["t"])


#: two kernels of one name and different bodies; argv states what the process does first, in order
#: (``wrap:<kernel>`` wraps one more function, ``compiled:<kernel>`` takes the gradient of a
#: compiled call of it), then the gradient of a compiled call of ``tripled`` is printed
_ORDERED_WRAPS = """
import sys

import torch

import hawk
from hawk import Mutable, Scalar
from hawk.frameworks import torch as hawk_torch


@hawk.kernel
def scaled(x: Scalar, y: Mutable[Scalar]):
    y = x * 2.0


doubled = scaled


@hawk.kernel
def scaled(x: Scalar, y: Mutable[Scalar]):
    y = x * 3.0


tripled = scaled
kernels = {"doubled": doubled, "tripled": tripled}
wrapped = {}


def gradient(call):
    x = torch.ones(4, dtype=torch.float64, requires_grad=True)
    (grad,) = torch.autograd.grad(call(x).sum(), x)
    return float(grad[0])


def compiled(name):
    function = wrapped[name]
    return torch.compile(lambda x: function(x) * 1.0, fullgraph=True, backend="inductor")


for step in sys.argv[2:]:
    verb, name = step.split(":")
    if verb == "wrap":
        wrapped[name] = hawk_torch.function(kernels[name], cache_dir=sys.argv[1])
    else:
        gradient(compiled(name))
print(gradient(compiled("tripled")))
"""


@pytest.mark.parametrize(
    "steps",
    [
        ["wrap:doubled", "wrap:tripled"],
        ["wrap:doubled", "wrap:tripled", "compiled:doubled"],
    ],
    ids=["the-same-order", "another-compiled-gradient-first"],
)
def test_a_compiled_gradient_from_the_compilers_disk_cache_calls_the_function_it_was_compiled_for(
    tmp_path, steps
):
    """The compiler keeps a graph and its gradient across processes, and they name the functions
    they call by the keys they were compiled with: a second process runs the same functions,
    never none (a derivative it has not made yet) nor another (one it made in another order)."""
    script = tmp_path / "ordered_wraps.py"
    script.write_text(_ORDERED_WRAPS)
    env = {**os.environ, "TORCHINDUCTOR_CACHE_DIR": str(tmp_path / "compiled")}
    cache_dir = str(tmp_path / "built")

    def gradient_after(steps):
        done = subprocess.run(
            [sys.executable, str(script), cache_dir, *steps],
            env=env,
            capture_output=True,
            text=True,
        )
        assert done.returncode == 0, done.stderr[-1500:]
        return float(done.stdout.split()[-1])

    assert gradient_after(["wrap:doubled", "wrap:tripled"]) == 3.0
    assert gradient_after(steps) == 3.0


def test_importing_hawk_and_its_bridges_package_imports_no_torch():
    code = "import sys, hawk, hawk.frameworks; sys.exit('torch' in sys.modules)"
    subprocess.run([sys.executable, "-c", code], check=True)


# -- which bound plans are kept ------------------------------------------------------------


@pytest.mark.parametrize("dev", DEVICES)
def test_a_call_that_makes_its_outputs_keeps_no_tensor(square_fn, dev):
    x = _tensor(np.arange(5.0), _device(dev), requires_grad=True)
    y = square_fn(x)
    y.sum().backward()
    kept = [weakref.ref(x), weakref.ref(y)]
    del x, y
    gc.collect()
    assert [ref() for ref in kept] == [None, None]


def test_a_prepared_set_is_kept_and_used_by_a_later_call(cache):
    fn = _wrap(square, cache)
    x = _tensor(np.arange(5.0), "cpu")
    y = fn.prepare(x)
    pointer = x.data_ptr()
    del x
    for _ in range(20):
        fn(
            torch.zeros(5, dtype=torch.float64),
            out=(torch.empty(5, dtype=torch.float64),),
        )
    gc.collect()
    # the kept set holds the input's memory, so a new tensor cannot take its address
    assert torch.zeros(5, dtype=torch.float64).data_ptr() != pointer
    assert not y.requires_grad


# -- CUDA: stream order and graph capture -------------------------------------------------


def _slow_fill(x, value):
    """About a second of work on the current stream, then ``x`` filled with ``value``."""
    torch.cuda._sleep(1_000_000_000)
    x.fill_(value)


@pytest.mark.gpu
@pytest.mark.parametrize("which", ["a new stream", "the default stream"])
def test_a_call_and_its_backward_ride_torchs_stream_and_never_wait(square_fn, which):
    dev = _device(CUDA)
    stream = (
        torch.cuda.Stream(dev)
        if which == "a new stream"
        else torch.cuda.default_stream(dev)
    )
    x = torch.zeros(8, dtype=torch.float64, device=dev, requires_grad=True)
    out = torch.empty(8, dtype=torch.float64, device=dev)
    with torch.cuda.stream(stream):
        square_fn(x).sum().backward()  # builds both kernels
        square_fn(x.detach(), out=(out,))
        torch.cuda.synchronize()
        with torch.no_grad():
            _slow_fill(x, 3.0)
        y = square_fn(x)
        square_fn(x.detach(), out=(out,))
        (g,) = torch.autograd.grad(y.sum(), x)
        # everything is queued behind the spin and nothing waited for it
        assert not stream.query()
        read = torch.stack([y.detach(), out, g])
    stream.synchronize()
    np.testing.assert_array_equal(_numpy(read), np.outer([9.0, 9.0, 6.0], np.ones(8)))


#: what a call that would queue work is told while another library's capture is open
CAPTURE_OPEN = r"a stream capture is open \(torch\).*nothing is launched while a capture is open"


def _refused_in_a_capture(call):
    """``call``, made while the caller's capture is open, is refused by name; the caller goes on with the capture."""
    with pytest.raises(HawkError, match=CAPTURE_OPEN):
        call()


@pytest.mark.gpu
def test_a_prepared_call_is_refused_in_a_capture_and_the_captured_graph_joins_a_hawk_graph(totals_fn, cache):
    """The capture holds torch's own product alone and replays right after the refusal. A hawk graph of the kernel, then the
    captured graph, replays on new values. Oracle: NumPy and ``math.fsum``."""
    dev = _device(CUDA)
    x, c, z = _tensor(np.zeros(500), dev), _tensor([2.0], dev), _tensor(np.zeros(500), dev)
    mask = torch.zeros(500, dtype=torch.bool, device=dev)
    stream = torch.cuda.Stream(dev)
    with torch.cuda.stream(stream):
        y, s = totals_fn.prepare(x, c, mask)
        y.fill_(3.0)
        s.fill_(5.0)
    torch.cuda.synchronize()
    captured = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(captured, stream=stream):
        _refused_in_a_capture(lambda: totals_fn(x, c, mask, out=(y, s)))
        torch.mul(y, s, out=z)
    captured.replay()
    torch.cuda.synchronize()
    np.testing.assert_array_equal(_numpy(z), np.full(500, 15.0))
    plan = hawk.deploy(totals, targets=("cuda",), cache_dir=cache)
    graph = hawk.Graph().add(plan.bind(x=x, c=2.0, terminated=mask, y=y, s=s))
    graph.add(subgraph=captured, reads={"y": y, "s": s}, writes={"z": z}, name="product").build()
    for seed in (1, 2):
        values = np.random.default_rng(seed).uniform(-1, 1, 500)
        x.copy_(_tensor(values, dev))
        torch.cuda.synchronize()
        graph.launch()
        graph.synchronize()
        np.testing.assert_array_equal(_numpy(y), 2 * values)
        assert float(s[0]) == pytest.approx(math.fsum(2 * values), rel=4e-16)
        np.testing.assert_array_equal(_numpy(z), 2 * values * float(s[0]))


@pytest.mark.gpu
def test_a_forward_and_a_backward_are_refused_in_a_capture_and_the_captured_weights_join_a_hawk_graph(drag_fn, cache):
    """The loss is computed before the capture, on its stream, so the backward reaches hawk's reverse inside it. The
    weights join with a captured reverse, a product too. Oracle: the law in torch ops, differentiated by torch's autograd."""
    c = _case(_device(CUDA), n=200)
    weighted = torch.zeros_like(c["w"])
    stream = torch.cuda.Stream(CUDA)
    with torch.cuda.stream(stream):
        out = drag_fn.prepare(c["v"], c["cd"], c["t"], backward=True)
        loss = (drag_fn(c["v"], c["cd"], c["t"]) * c["w"]).sum()
        out.fill_(1.0)
    torch.cuda.synchronize()
    captured = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(captured, stream=stream):
        _refused_in_a_capture(lambda: drag_fn(c["v"].detach(), c["cd"].detach(), c["t"], out=(out,)))
        _refused_in_a_capture(lambda: torch.autograd.grad(loss, (c["v"], c["cd"])))
        torch.mul(out.detach(), c["w"], out=weighted)
    captured.replay()
    torch.cuda.synchronize()
    np.testing.assert_array_equal(_numpy(weighted), _numpy(c["w"]))
    v, cd, a = (tensor.detach() for tensor in (c["v"], c["cd"], out))
    a.zero_()  # a launch leaves the output of a finished sample as it is
    seeds, back = torch.zeros_like(weighted), torch.zeros_like(a)
    reverse = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(reverse, stream=stream):
        torch.mul(seeds, c["w"], out=back)
    plan = hawk.deploy(drag, targets=("cuda",), cache_dir=cache, reverse=True)
    graph = hawk.Graph(record=True).add(plan.bind(v=v, cd=0.3, terminated=c["t"], a=a), name="drag")
    graph.add(
        subgraph=captured,
        reads={"a": a, "w": c["w"]},
        writes={"weighted": weighted},
        name="weights",
        vjp=reverse,
        cotangent={"weighted": seeds},
        gradient={"a": back},
    )
    graph.build()
    for seed in (3, 4):
        v.copy_(_case(CUDA, n=200, seed=seed, grad=False)["v"])
        torch.cuda.synchronize()
        graph.launch()
        graph.synchronize()
        np.testing.assert_allclose(_numpy(a), _numpy(_law(v, cd, c["t"])), rtol=8 * _eps("float64"), atol=0)
        np.testing.assert_array_equal(_numpy(weighted), _numpy(a) * _numpy(c["w"]))
        grads = hawk.reverse(graph.record, {"weighted": torch.ones_like(weighted)}, wrt=["v"])
        _check_grads(c, (grads["v"],), "float64")


@pytest.mark.gpu
@pytest.mark.parametrize("which", ["forward", "backward"])
def test_a_refused_call_adds_no_node_to_the_callers_capture(drag_fn, which):
    """Oracle: the driver's node count of the same capture without the call."""
    c = _case(_device(CUDA))
    side, stream = torch.zeros(4, device=CUDA), torch.cuda.Stream(CUDA)
    with torch.cuda.stream(stream):
        out = drag_fn.prepare(c["v"], c["cd"], c["t"], backward=True)
        a = drag_fn(c["v"], c["cd"], c["t"])

    def call():
        if which == "backward":
            torch.autograd.grad(a, (c["v"], c["cd"]), grad_outputs=c["w"], retain_graph=True)
        else:
            drag_fn(c["v"].detach(), c["cd"].detach(), c["t"], out=(out,))

    counts = []
    for asked in (False, True):
        captured = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(captured, stream=stream):
            side.fill_(2.0)
            if asked:
                _refused_in_a_capture(call)
        counts.append(node_count(captured.raw_cuda_graph()))
    assert counts[0] > 0 and counts[1] == counts[0]


@pytest.mark.gpu
@pytest.mark.parametrize("wrt", [None, ["x"]], ids=["every input", "by name"])
def test_a_reverse_of_a_graph_over_torch_card_tensors_gives_torch_gradients(cache, wrt):
    """The dtype of an array of another library is read from its DLPack, not from the library's own dtype object. The
    reference is the derivative of the kernel, ``2 * x`` for ``x * x``."""
    dev = _device(CUDA)
    x, y = _tensor(np.arange(5.0), dev), _tensor(np.zeros(5), dev)
    plan = hawk.deploy(square, targets=("cuda",), cache_dir=cache, reverse=True)
    graph = hawk.Graph(record=True).add(plan.bind(x=x, y=y), name="square").build()
    graph.launch()
    grads = hawk.reverse(graph.record, {"y": _tensor(np.ones(5), dev)}, wrt=wrt)
    assert isinstance(grads["x"], torch.Tensor) and grads["x"].dtype == torch.float64
    np.testing.assert_array_equal(_numpy(grads["x"]), 2 * np.arange(5.0))


@pytest.mark.gpu
def test_what_a_capture_cannot_bind_is_refused_by_name(cache):
    dev = _device(CUDA)
    fn = _wrap(square, cache)
    x = _tensor(np.arange(5.0), dev)
    y = fn(x)
    stream = torch.cuda.Stream(dev)
    for kwargs, match in (({}, "pass out="), ({"out": (y,)}, "no plan bound")):
        with pytest.raises(HawkError, match=match):
            with torch.cuda.graph(torch.cuda.CUDAGraph(), stream=stream):
                fn(x, **kwargs)
    total = _wrap(totals, cache)
    mask = torch.zeros(5, dtype=torch.bool, device=dev)
    c = _tensor([2.0], dev)
    for args, match in (
        ((x, 2.0, mask), "'c' is a number"),
        ((x.float(), c, mask), "'x' is float32"),
    ):
        with pytest.raises(HawkError, match=match):
            with torch.cuda.graph(torch.cuda.CUDAGraph(), stream=stream):
                total(*args)
    with pytest.raises(HawkError, match="prepare.. binds a plan"):
        with torch.cuda.graph(torch.cuda.CUDAGraph(), stream=stream):
            fn.prepare(x)


# -- CUDA: another card current --------------------------------------------------------


@pytest.fixture
def card_1_current():
    """Card 1 current while the row runs (torch then exports no tensor of card 0 unless
    the bridge makes card 0 current), the card current before it again after it."""
    _device(CUDA)
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two CUDA devices")
    before = torch.cuda.current_device()
    torch.cuda.set_device(1)
    yield
    torch.cuda.set_device(before)


def _drag_want(c):
    """The drag law of case ``c`` in NumPy, computed by hand."""
    v, cd = _numpy(c["v"]), float(c["cd"][0])
    return np.where(_numpy(c["t"]), 0.0, -cd * np.linalg.norm(v, axis=0) * v)


@pytest.mark.gpu
def test_a_call_runs_on_the_card_of_its_tensors_and_leaves_the_callers_current(
    drag_fn, card_1_current
):
    c = _case(CUDA, grad=False)
    a = drag_fn(c["v"], c["cd"], terminated=c["t"])
    assert torch.cuda.current_device() == 1
    assert str(a.device) == CUDA
    np.testing.assert_allclose(
        _numpy(a), _drag_want(c), rtol=8 * _eps("float64"), atol=0
    )


@pytest.mark.gpu
def test_a_prepared_call_binds_on_the_card_of_its_tensors(cache, card_1_current):
    c = _case(CUDA, grad=False)
    fn = _wrap(drag, cache)
    out = fn.prepare(c["v"], c["cd"], c["t"])
    assert torch.cuda.current_device() == 1
    a = fn(c["v"], c["cd"], c["t"], out=(out,))
    assert a is out and torch.cuda.current_device() == 1
    np.testing.assert_allclose(
        _numpy(a), _drag_want(c), rtol=8 * _eps("float64"), atol=0
    )


@pytest.mark.gpu
def test_a_gradient_runs_on_the_card_of_its_tensors_and_leaves_the_callers_current(
    drag_fn, card_1_current
):
    c = _case(CUDA)
    with torch.cuda.device(
        0
    ):  # the forward on its own card: this row is the backward's
        loss = (drag_fn(c["v"], c["cd"], c["t"]) * c["w"]).sum()
    loss.backward()
    assert torch.cuda.current_device() == 1
    _check_grads(c, (c["v"].grad, c["cd"].grad), "float64")


@pytest.mark.gpu
def test_a_tangent_runs_on_the_card_of_its_tensors_and_leaves_the_callers_current(
    drag_fn, card_1_current
):
    c = _case(CUDA, grad=False)
    along = _drag_directions(CUDA)
    (got,) = _forward(lambda v, cd: drag_fn(v, cd, c["t"]), (c["v"], c["cd"]), along)
    assert torch.cuda.current_device() == 1
    (want,) = _forward(lambda v, cd: _law(v, cd, c["t"]), (c["v"], c["cd"]), along)
    np.testing.assert_allclose(
        _numpy(got), _numpy(want), rtol=0, atol=1e-14 * float(want.abs().max())
    )


@pytest.mark.gpu
def test_a_pass_that_raises_leaves_the_callers_card_current(
    drag_fn, card_1_current, monkeypatch
):
    def refused(entry):
        raise RuntimeError("the launch is refused")

    monkeypatch.setattr(hawk_torch, "launch", refused)
    c = _case(CUDA, grad=False)
    with pytest.raises(RuntimeError, match="the launch is refused"):
        drag_fn(c["v"], c["cd"], c["t"])
    assert torch.cuda.current_device() == 1


# -- threads -----------------------------------------------------------------------------


@pytest.mark.ft
@pytest.mark.parametrize("dev", DEVICES)
def test_first_calls_and_backwards_from_eight_threads(tmp_path, dev):
    fresh = _wrap(drag, tmp_path)
    cases = [_case(_device(dev), seed=i) for i in range(8)]
    barrier = threading.Barrier(8)
    errors, grads = [], [None] * 8

    def work(i):
        try:
            barrier.wait()
            c = cases[i]
            loss = (fresh(c["v"], c["cd"], c["t"]) * c["w"]).sum()
            grads[i] = torch.autograd.grad(loss, (c["v"], c["cd"]))
        except BaseException:  # surfaced below
            errors.append(traceback.format_exc())

    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors, "\n".join(errors)
    for c, got in zip(cases, grads):
        _check_grads(c, got, "float64")


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_a_gradient_kernel_is_compiled_when_a_gradient_is_first_asked(tmp_path, monkeypatch, compiled):
    """Oracle: the compiler's own invocation count. A forward whose inputs require a gradient, traced or not, runs the
    compiler no more than a forward without one; the first gradient runs it; a second gradient does not."""
    wrapper, runs = _counting_compiler(tmp_path)
    monkeypatch.setenv("HAWK_CXX", str(wrapper))
    count = lambda: len(runs.read_text().split()) if runs.exists() else 0  # noqa: E731
    c = _case(_device("cpu"), n=7)
    fn = _wrap(drag, tmp_path / "cache")
    run = torch.compile(lambda v, cd, t: fn(v, cd, t) * 1.0, backend="aot_eager") if compiled else fn
    with torch.no_grad():
        run(c["v"], c["cd"], c["t"])
    forward_only = count()
    assert forward_only > 0
    value = run(c["v"], c["cd"], c["t"])
    assert count() == forward_only
    first = torch.autograd.grad((value * c["w"]).sum(), (c["v"], c["cd"]), retain_graph=True)
    with_gradient = count()
    assert with_gradient > forward_only
    second = torch.autograd.grad((value * c["w"]).sum(), (c["v"], c["cd"]))
    assert count() == with_gradient
    _same(first, _law_grads(c))
    _same(second, _law_grads(c))


def _value_of_a_dropped_function(c, cache):
    """The compiled forward of a function made here, which only the returned value's graph reaches when this returns."""
    fn = _wrap(drag, cache)
    compiled = torch.compile(lambda v, cd, t: fn(v, cd, t) * 1.0, backend="aot_eager")
    return compiled(c["v"], c["cd"], c["t"])


def test_a_backward_after_del_of_the_torch_function_runs(cache):
    c = _case(_device("cpu"), n=7)
    value = _value_of_a_dropped_function(c, cache)
    torch._dynamo.reset()
    gc.collect()
    grads = torch.autograd.grad((value * c["w"]).sum(), (c["v"], c["cd"]))
    _same(
        (value.detach(), grads),
        (_law(c["v"], c["cd"], c["t"]).detach(), _law_grads(c)),
    )
