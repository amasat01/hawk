# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A bind of a kernel's resolved program answers every call as the checked bind of the earlier release did: it accepts
the same calls and refuses the others with the same sentence, byte for byte. The sentences below were recorded by running
these calls on that release; the values of an accepted run are its outputs' sums, from the same compiled kernels.

An accepted call never reaches the checks that word refusals, a rebind of one array keeps the planes of the others, a
plane the door refuses while hawk's checks accept it is refused with the door's own sentence, and the plan holds what it
binds: the launches of a plan whose caller dropped every wrapper of its arrays fold its cells and sort its keys."""

from __future__ import annotations

import numpy as np
import pytest

import hawk
import hawk.math as M
from hawk import (
    HawkError,
    Index,
    Mutable,
    Param,
    Scalar,
    Terminated,
    Vector,
    _ir,
    runtime,
)

N = 64
#: the counter of finished samples a caller may bind beside a kernel's planes
FINISHED = _ir.FINISHED_PLANE


@hawk.kernel(steps=1)
def six(
    a: Scalar,
    b: Scalar,
    c: Scalar,
    x: Mutable[Scalar],
    y: Mutable[Scalar],
    z: Mutable[Scalar],
):
    x = a + b
    y = b * c
    z = a - c


@hawk.kernel
def doubled(v: Vector[3], w: Mutable[Vector[3]]):
    w = v * 2.0


@hawk.kernel
def affine(x: Scalar, a: Param, b: Param, y: Mutable[Scalar]):
    y = a * x + b


@hawk.kernel
def switched(k: Index, a: Scalar, x: Scalar, y: Mutable[Scalar]):
    y = M.dispatch(k, [a * x, M.exp(x), x * x], strategy="switch")


@hawk.kernel
def ignores(unused: Scalar, x: Scalar, out: Mutable[Scalar]):
    out = x * x


@hawk.kernel
def ranked(x: Scalar, place: Mutable[Index], size: Mutable[Index], y: Mutable[Scalar]):
    with hawk.group(lanes=8) as g:
        t = g.scratch("t", Scalar)
        t[g.rank] = x * 2.0
        place = g.rank
        size = g.size
        y = t[g.rank]


@hawk.kernel
def floor_reached(h: Scalar, terminated: Terminated):
    terminated = h <= 0.0


@hawk.kernel
def peak(x: Scalar, hi: Mutable[Scalar]):
    hi = hawk.max(x)


@hawk.kernel
def totals(v: Vector[2], s: Mutable[Vector[2]]):
    s = hawk.sum(v)


@hawk.kernel
def binned(
    cell: Index,
    x: Scalar,
    y: Mutable[Scalar],
    acc: Mutable[Scalar, "bin":4],  # noqa: F821 axis label
):
    hawk.scatter(acc, contract="plain")[cell] += 4.0 * x
    y = x * 2.0


@hawk.kernel
def keyed(cell: Index, x: Scalar, y: Mutable[Scalar]):
    with hawk.group(key=cell, keys=4, max_size=16) as g:
        y = g.sum(x)


KERNELS = (
    six,
    doubled,
    affine,
    switched,
    ignores,
    ranked,
    floor_reached,
    peak,
    totals,
    binned,
)


def _ramp(i: int, shape=(N,)):
    return np.linspace(0.0, 1.0, int(np.prod(shape))).reshape(shape) + i


def base(kernel: str) -> dict:
    """The arrays of an accepted call of ``kernel``, made afresh."""
    zeros, ints = np.zeros, (lambda n=N: np.arange(n, dtype=np.int32) % 3)
    return {
        "six": lambda: (
            {k: _ramp(i) for i, k in enumerate("abc")} | {k: zeros(N) for k in "xyz"}
        ),
        "doubled": lambda: {"v": _ramp(0, (3, N)), "w": zeros((3, N))},
        "affine": lambda: {"x": _ramp(0), "a": 2.0, "b": 1.0, "y": zeros(N)},
        "switched": lambda: {"k": ints(), "a": _ramp(1), "x": _ramp(0), "y": zeros(N)},
        "ignores": lambda: {"x": _ramp(0), "out": zeros(N)},
        "ranked": lambda: {
            "x": _ramp(0),
            "place": zeros(N, dtype=np.int32),
            "size": zeros(N, dtype=np.int32),
            "y": zeros(N),
        },
        "floor_reached": lambda: {"h": _ramp(-0.5), "terminated": zeros(N, dtype=bool)},
        "peak": lambda: {"x": _ramp(0), "hi": zeros(1)},
        "totals": lambda: {"v": _ramp(0, (2, N)), "s": zeros(2)},
        "binned": lambda: {
            "cell": np.arange(N, dtype=np.int32) % 4,
            "x": _ramp(0),
            "y": zeros(N),
            "acc": zeros(4),
        },
    }[kernel]()


class _Sub(np.ndarray):
    pass


def _read_only(value):
    value = np.array(value)
    value.flags.writeable = False
    return value


#: what each hostile form makes of a one-component plane
HOSTILE_FORMS = {
    "float32": lambda v: v.astype(np.float32),
    "int64": lambda v: v.astype(np.int64),
    "strided": lambda v: np.repeat(v, 2, axis=-1)[..., ::2],
    "readonly": _read_only,
    "short": lambda v: v[..., :-1],
    "2d": lambda v: v.reshape(1, -1) if v.ndim == 1 else v.reshape(-1),
    "0d": lambda v: v.reshape(-1)[0:1].reshape(()),
    "number": lambda v: 1.5,
    "list": lambda v: v.tolist(),
    "subclass": lambda v: v.view(_Sub),
    "fortran": lambda v: np.asfortranarray(np.stack([v, v])),
    "empty": lambda v: v[..., :0],
    "marked": lambda v: hawk.samples_last(v),
}


def corpus() -> list:
    """``(label, kernel, form, arrays maker)`` of every call: each plane of each kernel in each hostile form, the extra
    forms a kernel's features take, and the run of each kernel with and without its outputs."""
    calls = []
    for kernel in KERNELS:
        name = kernel.name
        calls.append((f"{name}-bind", name, "bind", lambda name=name: base(name)))
        calls.append((f"{name}-run", name, "run", lambda name=name: base(name)))
        for plane, value in base(name).items():
            if not isinstance(value, np.ndarray):
                continue
            for label, make in HOSTILE_FORMS.items():
                calls.append(
                    (
                        f"{name}-{plane}-{label}",
                        name,
                        "bind",
                        lambda name=name, plane=plane, make=make: (
                            base(name) | {plane: make(base(name)[plane])}
                        ),
                    )
                )
        calls.append(
            (
                f"{name}-missing",
                name,
                "bind",
                lambda name=name: dict(list(base(name).items())[1:]),
            )
        )
        calls.append(
            (
                f"{name}-stray",
                name,
                "bind",
                lambda name=name: base(name) | {"stray": np.zeros(N)},
            )
        )
    extra = {
        "six-outputs-left-out": (
            "six",
            "run",
            lambda: {k: v for k, v in base("six").items() if k in "abc"},
        ),
        "six-n-stated": ("six", "bind", lambda: base("six") | {"n_samples": N}),
        "six-n-wrong": ("six", "bind", lambda: base("six") | {"n_samples": N - 1}),
        "six-layout": ("six", "bind", lambda: base("six") | {"layout": "samples_last"}),
        "doubled-sample-major": (
            "doubled",
            "bind",
            lambda: base("doubled") | {"v": _ramp(0, (N, 3))},
        ),
        "doubled-sample-major-run": ("doubled", "run", lambda: {"v": _ramp(0, (N, 3))}),
        "doubled-single": (
            "doubled",
            "bind",
            lambda: base("doubled") | {"v": _ramp(0, (3,))},
        ),
        "doubled-width-4": (
            "doubled",
            "bind",
            lambda: base("doubled") | {"v": _ramp(0, (4, N))},
        ),
        "doubled-output-left-out": ("doubled", "run", lambda: {"v": _ramp(0, (3, N))}),
        "affine-a-numpy-scalar": (
            "affine",
            "run",
            lambda: base("affine") | {"a": np.float64(3.0)},
        ),
        "affine-a-0d": ("affine", "run", lambda: base("affine") | {"a": np.array(3.0)}),
        "affine-a-vector": (
            "affine",
            "bind",
            lambda: base("affine") | {"a": np.ones(2)},
        ),
        "affine-a-text": ("affine", "bind", lambda: base("affine") | {"a": "two"}),
        "affine-b-bool": ("affine", "run", lambda: base("affine") | {"b": True}),
        "affine-a-missing": (
            "affine",
            "bind",
            lambda: {k: v for k, v in base("affine").items() if k != "a"},
        ),
        "switched-k-int64-run": (
            "switched",
            "run",
            lambda: base("switched") | {"k": np.arange(N) % 3},
        ),
        "switched-k-int64-bind": (
            "switched",
            "bind",
            lambda: base("switched") | {"k": np.arange(N) % 3},
        ),
        "ignores-unused-given": (
            "ignores",
            "run",
            lambda: base("ignores") | {"unused": np.zeros(N)},
        ),
        "ranked-scratch-given": (
            "ranked",
            "bind",
            lambda: base("ranked") | {"group_scratch_t": np.zeros(N)},
        ),
        "peak-cell-left-out": ("peak", "run", lambda: {"x": _ramp(0)}),
        "peak-hi-2": ("peak", "bind", lambda: base("peak") | {"hi": np.zeros(2)}),
        "peak-hi-0d-run": ("peak", "run", lambda: base("peak") | {"hi": np.zeros(())}),
        "peak-hi-number": ("peak", "bind", lambda: base("peak") | {"hi": 0.0}),
        "totals-s-3": ("totals", "bind", lambda: base("totals") | {"s": np.zeros(3)}),
        "totals-s-2d": (
            "totals",
            "run",
            lambda: base("totals") | {"s": np.zeros((2, 1))},
        ),
        "totals-s-column": (
            "totals",
            "run",
            lambda: base("totals") | {"s_0": np.zeros(1)},
        ),
        "totals-s-left-out": ("totals", "run", lambda: {"v": _ramp(0, (2, N))}),
        "totals-s-left-out-bind": ("totals", "bind", lambda: {"v": _ramp(0, (2, N))}),
        "floor-finished-given": (
            "floor_reached",
            "run",
            lambda: base("floor_reached") | {FINISHED: np.zeros(1, dtype=np.uint32)},
        ),
        "floor-finished-float": (
            "floor_reached",
            "bind",
            lambda: base("floor_reached") | {FINISHED: np.zeros(1)},
        ),
        "floor-finished-read-only": (
            "floor_reached",
            "bind",
            lambda: (
                base("floor_reached")
                | {FINISHED: _read_only(np.zeros(1, dtype=np.uint32))}
            ),
        ),
        "floor-finished-2": (
            "floor_reached",
            "bind",
            lambda: base("floor_reached") | {FINISHED: np.zeros(2, dtype=np.uint32)},
        ),
        "floor-finished-list": (
            "floor_reached",
            "bind",
            lambda: base("floor_reached") | {FINISHED: [0]},
        ),
        "floor-terminated-left-out": (
            "floor_reached",
            "bind",
            lambda: {"h": _ramp(-0.5)},
        ),
        "binned-acc-left-out": (
            "binned",
            "run",
            lambda: {k: v for k, v in base("binned").items() if k != "acc"},
        ),
        "binned-acc-5": (
            "binned",
            "bind",
            lambda: base("binned") | {"acc": np.zeros(5)},
        ),
    }
    calls += [(label, *rest) for label, rest in extra.items()]
    return calls


CORPUS = {label: (kernel, form, make) for label, kernel, form, make in corpus()}


@pytest.fixture(scope="module")
def plans(tmp_path_factory):
    built = (*KERNELS, keyed)
    bundle = hawk.build(
        list(built), tmp_path_factory.mktemp("bind_program"), targets=("host",)
    )
    return {
        k.name: hawk.plan(hawk.load(bundle.directory, k.name), hawk.HostSerial)
        for k in built
    }


def outcome(plan, form: str, arrays: dict) -> str:
    """What a call answers: accepted (a run with its outputs' sums) or the sentence of its refusal."""
    stated = {k: arrays.pop(k) for k in ("n_samples", "layout") if k in arrays}
    try:
        if form == "bind":
            plan.bind(**stated, **arrays).close()
            return "accepted"
        out = plan.run(**stated, **arrays)
        out = out if isinstance(out, dict) else {"": out}
        return "accepted " + " ".join(
            f"{k}={float(np.sum(hawk.to_numpy(v)))!r}" for k, v in sorted(out.items())
        )
    except Exception as refusal:  # the kind of a refusal is part of the answer
        return f"refused, {type(refusal).__name__}: {refusal}"


@pytest.mark.parametrize("label", sorted(CORPUS))
def test_every_call_is_accepted_or_refused_as_the_checked_bind_answered_it(
    plans, label
):
    kernel, form, make = CORPUS[label]
    assert outcome(plans[kernel], form, make()) == RECORDED[label]


def test_an_accepted_call_reaches_none_of_the_checks_that_word_refusals(
    plans, monkeypatch
):
    def planted(*args, **kwargs):
        raise AssertionError("an accepted call reached the checks that word refusals")

    monkeypatch.setattr(runtime, "_check_bind", planted)
    for kernel in (
        "six",
        "doubled",
        "affine",
        "switched",
        "ignores",
        "ranked",
        "floor_reached",
        "peak",
        "totals",
        "binned",
    ):
        plans[kernel].bind(**base(kernel)).close()
        if plans[kernel].kernel.output_names():
            plans[kernel].run(**base(kernel))
    plans["switched"].run(**base("switched") | {"k": np.arange(N) % 3})
    plans["six"].run(**{k: v for k, v in base("six").items() if k in "abc"})
    plans["peak"].run(x=_ramp(0))
    plans["totals"].run(v=_ramp(0, (2, N)))
    counted = np.zeros(1, dtype=np.uint32)
    bound = plans["floor_reached"].bind(**base("floor_reached"), **{FINISHED: counted})
    bound.launch()
    bound.launch()
    # a sample finishes once: the second launch over the finished mask adds none (the checked bind counts so too)
    assert counted[0] == np.count_nonzero(_ramp(-0.5) <= 0.0)


def test_a_rebind_of_one_array_keeps_the_planes_of_the_others(plans):
    arrays = base("six")
    bound = plans["six"].bind(**arrays)
    fresh = _ramp(7)
    bound.rebind(a=fresh)
    bound.launch()
    np.testing.assert_array_equal(arrays["x"], fresh + arrays["b"])
    np.testing.assert_array_equal(arrays["y"], arrays["b"] * arrays["c"])
    np.testing.assert_array_equal(arrays["z"], fresh - arrays["c"])
    wide = base("doubled")
    bound = plans["doubled"].bind(**wide)
    fresh = _ramp(3, (3, N)).T  # sample-major, bound as the view of its transpose
    bound.rebind(v=fresh)
    bound.launch()
    np.testing.assert_array_equal(wide["w"], 2.0 * fresh.T)


def test_a_plane_the_door_refuses_and_the_checks_accept_is_refused_with_the_doors_sentence(
    plans, monkeypatch
):
    monkeypatch.setattr(runtime, "_check_bind", lambda *args, **kwargs: None)
    plan = plans["six"]
    with pytest.raises(HawkError) as refusal:
        plan.bind(**base("six") | {"a": base("six")["a"].astype(np.float32)})
    assert (
        f"slot {plan.kernel.slot('a')} ('a'): dtype (code 2, bits 32) is not the slot's"
        in str(refusal.value)
    )


RECORDED = {
    "affine-a-0d": "accepted =160.0",
    "affine-a-missing": "refused, HawkError: kernel 'affine': argument 'a': this kernel declares a 'uniform' slot for it, but no value was bound",
    "affine-a-numpy-scalar": "accepted =160.0",
    "affine-a-text": "refused, HawkError: kernel 'affine': argument 'a': a uniform binds a Python number (or a 0-d array), got str",
    "affine-a-vector": "refused, HawkError: kernel 'affine': argument 'a': a uniform is a single broadcast value, expected a 0-d array, got shape (2,) — pass a Python number or a.item()",
    "affine-b-bool": "refused, HawkError: unit 'affine': slot 3 ('b'): true is a bool",
    "affine-bind": "accepted",
    "affine-missing": "refused, HawkError: kernel 'affine': argument 'x': this kernel declares a 'plane_in' slot for it, but no value was bound",
    "affine-run": "accepted =127.99999999999999",
    "affine-stray": "refused, HawkError: kernel 'affine': ['stray'] are not planes it declares (declared: ['a', 'b', 'x', 'y'])",
    "affine-x-0d": "refused, HawkError: hawk.runtime.run: 'x' is one sample (shape ()) but 'y' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, x)",
    "affine-x-2d": "refused, HawkError: kernel 'affine': plane 'x' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (1, 64); pass a slice of 64 samples",
    "affine-x-empty": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('x', 0), ('y', 64)] — pass n_samples= explicitly to say which is right",
    "affine-x-float32": "refused, HawkError: kernel 'affine': argument 'x': expected dtype float64, got float32 — pass np.asarray(x, dtype=np.float64)",
    "affine-x-fortran": "refused, HawkError: kernel 'affine': 2 arguments failed validation:\n  - argument 'x': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(x)\n  - plane 'x' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (2, 64); pass a slice of 64 samples",
    "affine-x-int64": "refused, HawkError: kernel 'affine': argument 'x': expected dtype float64, got int64 — pass np.asarray(x, dtype=np.float64)",
    "affine-x-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "affine-x-marked": "accepted",
    "affine-x-number": "refused, HawkError: hawk.runtime.run: 'x' is one sample (shape ()) but 'y' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, x)",
    "affine-x-readonly": "accepted",
    "affine-x-short": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('x', 63), ('y', 64)] — pass n_samples= explicitly to say which is right",
    "affine-x-strided": "refused, HawkError: kernel 'affine': argument 'x': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(x)",
    "affine-x-subclass": "accepted",
    "affine-y-0d": "refused, HawkError: hawk.runtime.run: 'y' is one sample (shape ()) but 'x' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, y)",
    "affine-y-2d": "refused, HawkError: kernel 'affine': plane 'y' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (1, 64); pass a slice of 64 samples",
    "affine-y-empty": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('x', 64), ('y', 0)] — pass n_samples= explicitly to say which is right",
    "affine-y-float32": "refused, HawkError: kernel 'affine': argument 'y': expected dtype float64, got float32 — pass np.asarray(y, dtype=np.float64)",
    "affine-y-fortran": "refused, HawkError: kernel 'affine': 2 arguments failed validation:\n  - argument 'y': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(y)\n  - plane 'y' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (2, 64); pass a slice of 64 samples",
    "affine-y-int64": "refused, HawkError: kernel 'affine': argument 'y': expected dtype float64, got int64 — pass np.asarray(y, dtype=np.float64)",
    "affine-y-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "affine-y-marked": "accepted",
    "affine-y-number": "refused, HawkError: hawk.runtime.run: argument 'y' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(y))",
    "affine-y-readonly": "refused, HawkError: kernel 'affine': argument 'y': role 'mutable' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(y) rather than a read-only view",
    "affine-y-short": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('x', 64), ('y', 63)] — pass n_samples= explicitly to say which is right",
    "affine-y-strided": "refused, HawkError: kernel 'affine': argument 'y': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(y)",
    "affine-y-subclass": "accepted",
    "binned-acc-0d": "refused, HawkError: kernel 'binned': argument 'acc': declared with the axes (bin=4), so it is bound (4,) (payload first), got ()",
    "binned-acc-2d": "refused, HawkError: kernel 'binned': argument 'acc': declared with the axes (bin=4), so it is bound (4,) (payload first), got (1, 4)",
    "binned-acc-5": "refused, HawkError: kernel 'binned': argument 'acc': declared with the axes (bin=4), so it is bound (4,) (payload first), got (5,)",
    "binned-acc-empty": "refused, HawkError: kernel 'binned': argument 'acc': declared with the axes (bin=4), so it is bound (4,) (payload first), got (0,)",
    "binned-acc-float32": "refused, HawkError: kernel 'binned': argument 'acc': expected dtype float64, got float32 — pass np.asarray(acc, dtype=np.float64)",
    "binned-acc-fortran": "refused, HawkError: kernel 'binned': 2 arguments failed validation:\n  - argument 'acc': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(acc)\n  - argument 'acc': declared with the axes (bin=4), so it is bound (4,) (payload first), got (2, 4)",
    "binned-acc-int64": "refused, HawkError: kernel 'binned': argument 'acc': expected dtype float64, got int64 — pass np.asarray(acc, dtype=np.float64)",
    "binned-acc-left-out": "accepted acc=128.0 y=64.0",
    "binned-acc-list": "refused, HawkError: kernel 'binned': argument 'acc': expected an array (a numpy array or anything that exports DLPack), got list, a plain buffer — wrap it in numpy.asarray(acc, ...)",
    "binned-acc-marked": "accepted",
    "binned-acc-number": "refused, HawkError: kernel 'binned': argument 'acc' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(acc))",
    "binned-acc-readonly": "refused, HawkError: kernel 'binned': argument 'acc': role 'plane_out' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(acc) rather than a read-only view",
    "binned-acc-short": "refused, HawkError: kernel 'binned': argument 'acc': declared with the axes (bin=4), so it is bound (4,) (payload first), got (3,)",
    "binned-acc-strided": "refused, HawkError: kernel 'binned': argument 'acc': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(acc)",
    "binned-acc-subclass": "accepted",
    "binned-bind": "accepted",
    "binned-cell-0d": "refused, HawkError: hawk.runtime.run: 'cell' is one sample (shape ()) but 'y' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, cell)",
    "binned-cell-2d": "refused, HawkError: kernel 'binned': plane 'cell' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (1, 64); pass a slice of 64 samples",
    "binned-cell-empty": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('cell', 0), ('x', 64), ('y', 64)] — pass n_samples= explicitly to say which is right",
    "binned-cell-float32": "refused, HawkError: kernel 'binned': argument 'cell': expected dtype int32, got float32 — pass np.asarray(cell, dtype=np.int32)",
    "binned-cell-fortran": "refused, HawkError: kernel 'binned': 2 arguments failed validation:\n  - argument 'cell': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(cell)\n  - plane 'cell' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (2, 64); pass a slice of 64 samples",
    "binned-cell-int64": "refused, HawkError: kernel 'binned': argument 'cell': expected dtype int32, got int64 — pass np.asarray(cell, dtype=np.int32)",
    "binned-cell-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "binned-cell-marked": "accepted",
    "binned-cell-number": "refused, HawkError: argument 'cell': the Python float 1.5 does not fit the plane's dtype int32",
    "binned-cell-readonly": "accepted",
    "binned-cell-short": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('cell', 63), ('x', 64), ('y', 64)] — pass n_samples= explicitly to say which is right",
    "binned-cell-strided": "refused, HawkError: kernel 'binned': argument 'cell': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(cell)",
    "binned-cell-subclass": "accepted",
    "binned-missing": "refused, HawkError: kernel 'binned': argument 'cell': this kernel declares a 'plane_in' slot for it, but no value was bound",
    "binned-run": "accepted acc=128.0 y=64.0",
    "binned-stray": "refused, HawkError: kernel 'binned': ['stray'] are not planes it declares (declared: ['acc', 'cell', 'x', 'y'])",
    "binned-x-0d": "refused, HawkError: hawk.runtime.run: 'x' is one sample (shape ()) but 'y' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, x)",
    "binned-x-2d": "refused, HawkError: kernel 'binned': plane 'x' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (1, 64); pass a slice of 64 samples",
    "binned-x-empty": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('cell', 64), ('x', 0), ('y', 64)] — pass n_samples= explicitly to say which is right",
    "binned-x-float32": "refused, HawkError: kernel 'binned': argument 'x': expected dtype float64, got float32 — pass np.asarray(x, dtype=np.float64)",
    "binned-x-fortran": "refused, HawkError: kernel 'binned': 2 arguments failed validation:\n  - argument 'x': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(x)\n  - plane 'x' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (2, 64); pass a slice of 64 samples",
    "binned-x-int64": "refused, HawkError: kernel 'binned': argument 'x': expected dtype float64, got int64 — pass np.asarray(x, dtype=np.float64)",
    "binned-x-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "binned-x-marked": "accepted",
    "binned-x-number": "refused, HawkError: hawk.runtime.run: 'x' is one sample (shape ()) but 'y' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, x)",
    "binned-x-readonly": "accepted",
    "binned-x-short": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('cell', 64), ('x', 63), ('y', 64)] — pass n_samples= explicitly to say which is right",
    "binned-x-strided": "refused, HawkError: kernel 'binned': argument 'x': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(x)",
    "binned-x-subclass": "accepted",
    "binned-y-0d": "refused, HawkError: hawk.runtime.run: 'y' is one sample (shape ()) but 'cell' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, y)",
    "binned-y-2d": "refused, HawkError: kernel 'binned': plane 'y' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (1, 64); pass a slice of 64 samples",
    "binned-y-empty": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('cell', 64), ('x', 64), ('y', 0)] — pass n_samples= explicitly to say which is right",
    "binned-y-float32": "refused, HawkError: kernel 'binned': argument 'y': expected dtype float64, got float32 — pass np.asarray(y, dtype=np.float64)",
    "binned-y-fortran": "refused, HawkError: kernel 'binned': 2 arguments failed validation:\n  - argument 'y': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(y)\n  - plane 'y' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (2, 64); pass a slice of 64 samples",
    "binned-y-int64": "refused, HawkError: kernel 'binned': argument 'y': expected dtype float64, got int64 — pass np.asarray(y, dtype=np.float64)",
    "binned-y-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "binned-y-marked": "accepted",
    "binned-y-number": "refused, HawkError: hawk.runtime.run: argument 'y' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(y))",
    "binned-y-readonly": "refused, HawkError: kernel 'binned': argument 'y': role 'mutable' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(y) rather than a read-only view",
    "binned-y-short": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('cell', 64), ('x', 64), ('y', 63)] — pass n_samples= explicitly to say which is right",
    "binned-y-strided": "refused, HawkError: kernel 'binned': argument 'y': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(y)",
    "binned-y-subclass": "accepted",
    "doubled-bind": "accepted",
    "doubled-missing": "refused, HawkError: kernel 'doubled': argument 'v': this kernel declares a 'plane_in' slot for it, but no value was bound",
    "doubled-output-left-out": "accepted =192.0",
    "doubled-run": "accepted =192.0",
    "doubled-sample-major": "refused, HawkError: kernel 'doubled': argument 'v': given sample-major, shape (64, 3), but this kernel's plane is component-major (3, L). hawk.runtime binds by address and never copies, so it accepts a sample-major plane only as a zero-copy transposed view (the .T of a contiguous (3, L) array). Pass np.ascontiguousarray(v.T), mark a free view with hawk.samples_first(v), allocate it as (3, L), or pass layout=\"samples_first\", which copies it",
    "doubled-sample-major-run": "refused, HawkError: kernel 'doubled': argument 'v': given sample-major, shape (64, 3), but this kernel's plane is component-major (3, L). hawk.runtime binds by address and never copies, so it accepts a sample-major plane only as a zero-copy transposed view (the .T of a contiguous (3, L) array). Pass np.ascontiguousarray(v.T), mark a free view with hawk.samples_first(v), allocate it as (3, L), or pass layout=\"samples_first\", which copies it",
    "doubled-single": "refused, HawkError: hawk.runtime.run: 'v' is one sample (shape (3,)) but 'w' is a batch of 64 (shape (3, 64)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.repeat(v.reshape(-1, 1), 64, axis=1)",
    "doubled-stray": "refused, HawkError: kernel 'doubled': ['stray'] are not planes it declares (declared: ['v', 'w'])",
    "doubled-v-0d": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('v', 0), ('w', 64)] — pass n_samples= explicitly to say which is right",
    "doubled-v-2d": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('v', 192), ('w', 64)] — pass n_samples= explicitly to say which is right",
    "doubled-v-empty": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('v', 0), ('w', 64)] — pass n_samples= explicitly to say which is right",
    "doubled-v-float32": "refused, HawkError: kernel 'doubled': argument 'v': expected dtype float64, got float32 — pass np.asarray(v, dtype=np.float64)",
    "doubled-v-fortran": "refused, HawkError: kernel 'doubled': 2 arguments failed validation:\n  - argument 'v': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(v)\n  - plane 'v' is declared 3 component(s) wide, so at n=64 its plane is (3, 64); got (2, 3, 64); pass a slice of 64 samples",
    "doubled-v-int64": "refused, HawkError: kernel 'doubled': argument 'v': expected dtype float64, got int64 — pass np.asarray(v, dtype=np.float64)",
    "doubled-v-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "doubled-v-marked": "accepted",
    "doubled-v-number": "refused, HawkError: hawk.runtime.run: argument 'v' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(v))",
    "doubled-v-readonly": "accepted",
    "doubled-v-short": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('v', 63), ('w', 64)] — pass n_samples= explicitly to say which is right",
    "doubled-v-strided": "refused, HawkError: kernel 'doubled': argument 'v': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(v)",
    "doubled-v-subclass": "accepted",
    "doubled-w-0d": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('v', 64), ('w', 0)] — pass n_samples= explicitly to say which is right",
    "doubled-w-2d": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('v', 64), ('w', 192)] — pass n_samples= explicitly to say which is right",
    "doubled-w-empty": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('v', 64), ('w', 0)] — pass n_samples= explicitly to say which is right",
    "doubled-w-float32": "refused, HawkError: kernel 'doubled': argument 'w': expected dtype float64, got float32 — pass np.asarray(w, dtype=np.float64)",
    "doubled-w-fortran": "refused, HawkError: kernel 'doubled': 2 arguments failed validation:\n  - argument 'w': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(w)\n  - plane 'w' is declared 3 component(s) wide, so at n=64 its plane is (3, 64); got (2, 3, 64); pass a slice of 64 samples",
    "doubled-w-int64": "refused, HawkError: kernel 'doubled': argument 'w': expected dtype float64, got int64 — pass np.asarray(w, dtype=np.float64)",
    "doubled-w-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "doubled-w-marked": "accepted",
    "doubled-w-number": "refused, HawkError: hawk.runtime.run: argument 'w' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(w))",
    "doubled-w-readonly": "refused, HawkError: kernel 'doubled': argument 'w': role 'mutable' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(w) rather than a read-only view",
    "doubled-w-short": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('v', 64), ('w', 63)] — pass n_samples= explicitly to say which is right",
    "doubled-w-strided": "refused, HawkError: kernel 'doubled': argument 'w': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(w)",
    "doubled-w-subclass": "accepted",
    "doubled-width-4": "refused, HawkError: kernel 'doubled': plane 'v' is declared 3 component(s) wide, so at n=64 its plane is (3, 64); got (4, 64); pass a slice of 64 samples",
    "floor-finished-2": "refused, HawkError: kernel 'floor_reached': argument 'finished_count': this counter has 1 cell(s), got shape (2,)",
    "floor-finished-float": "accepted",
    "floor-finished-given": "refused, HawkError: units: this kernel declares no output plane, so run() has nothing to return",
    "floor-finished-list": "refused, HawkError: kernel 'floor_reached': argument 'finished_count': the library fills this counter after the launch; pass a writable array, numpy.zeros(1, dtype=numpy.uint32)",
    "floor-finished-read-only": "refused, HawkError: kernel 'floor_reached': argument 'finished_count': the library fills this counter after the launch, so it must be writable, got a read-only array",
    "floor-terminated-left-out": "refused, HawkError: kernel 'floor_reached': argument 'terminated': this kernel declares a 'terminated' slot for it, but no value was bound",
    "floor_reached-bind": "accepted",
    "floor_reached-h-0d": "refused, HawkError: hawk.runtime.run: 'h' is one sample (shape ()) but 'terminated' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, h)",
    "floor_reached-h-2d": "refused, HawkError: kernel 'floor_reached': plane 'h' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (1, 64); pass a slice of 64 samples",
    "floor_reached-h-empty": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('h', 0), ('terminated', 64)] — pass n_samples= explicitly to say which is right",
    "floor_reached-h-float32": "refused, HawkError: kernel 'floor_reached': argument 'h': expected dtype float64, got float32 — pass np.asarray(h, dtype=np.float64)",
    "floor_reached-h-fortran": "refused, HawkError: kernel 'floor_reached': 2 arguments failed validation:\n  - argument 'h': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(h)\n  - plane 'h' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (2, 64); pass a slice of 64 samples",
    "floor_reached-h-int64": "refused, HawkError: kernel 'floor_reached': argument 'h': expected dtype float64, got int64 — pass np.asarray(h, dtype=np.float64)",
    "floor_reached-h-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "floor_reached-h-marked": "accepted",
    "floor_reached-h-number": "refused, HawkError: hawk.runtime.run: 'h' is one sample (shape ()) but 'terminated' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, h)",
    "floor_reached-h-readonly": "accepted",
    "floor_reached-h-short": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('h', 63), ('terminated', 64)] — pass n_samples= explicitly to say which is right",
    "floor_reached-h-strided": "refused, HawkError: kernel 'floor_reached': argument 'h': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(h)",
    "floor_reached-h-subclass": "accepted",
    "floor_reached-missing": "refused, HawkError: kernel 'floor_reached': argument 'h': this kernel declares a 'plane_in' slot for it, but no value was bound",
    "floor_reached-run": "refused, HawkError: units: this kernel declares no output plane, so run() has nothing to return",
    "floor_reached-stray": "refused, HawkError: kernel 'floor_reached': ['stray'] are not planes it declares (declared: ['finished_count', 'h', 'terminated'])",
    "floor_reached-terminated-0d": "refused, HawkError: hawk.runtime.run: 'terminated' is one sample (shape ()) but 'h' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, terminated)",
    "floor_reached-terminated-2d": "refused, HawkError: kernel 'floor_reached': plane 'terminated' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (1, 64); pass a slice of 64 samples",
    "floor_reached-terminated-empty": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('h', 64), ('terminated', 0)] — pass n_samples= explicitly to say which is right",
    "floor_reached-terminated-float32": "refused, HawkError: kernel 'floor_reached': argument 'terminated': expected dtype bool, got float32 — pass np.asarray(terminated, dtype=bool)",
    "floor_reached-terminated-fortran": "refused, HawkError: kernel 'floor_reached': 2 arguments failed validation:\n  - argument 'terminated': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(terminated)\n  - plane 'terminated' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (2, 64); pass a slice of 64 samples",
    "floor_reached-terminated-int64": "refused, HawkError: kernel 'floor_reached': argument 'terminated': expected dtype bool, got int64 — pass np.asarray(terminated, dtype=bool)",
    "floor_reached-terminated-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "floor_reached-terminated-marked": "accepted",
    "floor_reached-terminated-number": "refused, HawkError: hawk.runtime.run: argument 'terminated' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(terminated))",
    "floor_reached-terminated-readonly": "refused, HawkError: slot 2 ('terminated'): a read-only plane in a written slot",
    "floor_reached-terminated-short": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('h', 64), ('terminated', 63)] — pass n_samples= explicitly to say which is right",
    "floor_reached-terminated-strided": "refused, HawkError: kernel 'floor_reached': argument 'terminated': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(terminated)",
    "floor_reached-terminated-subclass": "accepted",
    "ignores-bind": "accepted",
    "ignores-missing": "refused, HawkError: kernel 'ignores': argument 'x': this kernel declares a 'plane_in' slot for it, but no value was bound",
    "ignores-out-0d": "refused, HawkError: hawk.runtime.run: 'out' is one sample (shape ()) but 'x' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, out)",
    "ignores-out-2d": "refused, HawkError: kernel 'ignores': plane 'out' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (1, 64); pass a slice of 64 samples",
    "ignores-out-empty": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('out', 0), ('x', 64)] — pass n_samples= explicitly to say which is right",
    "ignores-out-float32": "refused, HawkError: kernel 'ignores': argument 'out': expected dtype float64, got float32 — pass np.asarray(out, dtype=np.float64)",
    "ignores-out-fortran": "refused, HawkError: kernel 'ignores': 2 arguments failed validation:\n  - argument 'out': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(out)\n  - plane 'out' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (2, 64); pass a slice of 64 samples",
    "ignores-out-int64": "refused, HawkError: kernel 'ignores': argument 'out': expected dtype float64, got int64 — pass np.asarray(out, dtype=np.float64)",
    "ignores-out-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "ignores-out-marked": "accepted",
    "ignores-out-number": "refused, HawkError: hawk.runtime.run: argument 'out' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(out))",
    "ignores-out-readonly": "refused, HawkError: kernel 'ignores': argument 'out': role 'mutable' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(out) rather than a read-only view",
    "ignores-out-short": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('out', 63), ('x', 64)] — pass n_samples= explicitly to say which is right",
    "ignores-out-strided": "refused, HawkError: kernel 'ignores': argument 'out': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(out)",
    "ignores-out-subclass": "accepted",
    "ignores-run": "accepted =21.5026455026455",
    "ignores-stray": "refused, HawkError: kernel 'ignores': ['stray'] are not planes it declares (declared: ['out', 'x'])",
    "ignores-unused-given": "accepted =21.5026455026455",
    "ignores-x-0d": "refused, HawkError: hawk.runtime.run: 'x' is one sample (shape ()) but 'out' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, x)",
    "ignores-x-2d": "refused, HawkError: kernel 'ignores': plane 'x' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (1, 64); pass a slice of 64 samples",
    "ignores-x-empty": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('out', 64), ('x', 0)] — pass n_samples= explicitly to say which is right",
    "ignores-x-float32": "refused, HawkError: kernel 'ignores': argument 'x': expected dtype float64, got float32 — pass np.asarray(x, dtype=np.float64)",
    "ignores-x-fortran": "refused, HawkError: kernel 'ignores': 2 arguments failed validation:\n  - argument 'x': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(x)\n  - plane 'x' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (2, 64); pass a slice of 64 samples",
    "ignores-x-int64": "refused, HawkError: kernel 'ignores': argument 'x': expected dtype float64, got int64 — pass np.asarray(x, dtype=np.float64)",
    "ignores-x-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "ignores-x-marked": "accepted",
    "ignores-x-number": "refused, HawkError: hawk.runtime.run: 'x' is one sample (shape ()) but 'out' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, x)",
    "ignores-x-readonly": "accepted",
    "ignores-x-short": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('out', 64), ('x', 63)] — pass n_samples= explicitly to say which is right",
    "ignores-x-strided": "refused, HawkError: kernel 'ignores': argument 'x': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(x)",
    "ignores-x-subclass": "accepted",
    "peak-bind": "accepted",
    "peak-cell-left-out": "accepted =1.0",
    "peak-hi-0d": "accepted",
    "peak-hi-0d-run": "accepted =1.0",
    "peak-hi-2": "refused, HawkError: kernel 'peak': the cell 'hi' holds 2 value(s); it is one value per column, 1 here",
    "peak-hi-2d": "accepted",
    "peak-hi-empty": "refused, HawkError: kernel 'peak': the cell 'hi' holds 0 value(s); it is one value per column, 1 here",
    "peak-hi-float32": "refused, HawkError: kernel 'peak': argument 'hi': expected dtype float64, got float32 — pass np.asarray(hi, dtype=np.float64)",
    "peak-hi-fortran": "refused, HawkError: kernel 'peak': the cell 'hi' holds 2 value(s); it is one value per column, 1 here",
    "peak-hi-int64": "refused, HawkError: kernel 'peak': argument 'hi': expected dtype float64, got int64 — pass np.asarray(hi, dtype=np.float64)",
    "peak-hi-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "peak-hi-marked": "accepted",
    "peak-hi-number": "refused, TypeError: float exports neither the buffer protocol nor DLPack",
    "peak-hi-readonly": "refused, HawkError: kernel 'peak': argument 'hi': role 'plane_out' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(hi) rather than a read-only view",
    "peak-hi-short": "refused, HawkError: kernel 'peak': the cell 'hi' holds 0 value(s); it is one value per column, 1 here",
    "peak-hi-strided": "accepted",
    "peak-hi-subclass": "accepted",
    "peak-missing": "refused, HawkError: hawk.runtime.run: no bound PER-SAMPLE plane to read the sample count from (arg_spec carries none of ('plane_in', 'terminated', 'mutable', 'out') bound in arrays) — a lookup/wide_in/plane_out plane's own length is a runtime quantity unrelated to n_samples and never votes; pass n_samples= explicitly",
    "peak-run": "accepted =1.0",
    "peak-stray": "refused, HawkError: kernel 'peak': ['stray'] are not planes it declares (declared: ['hi', 'x'])",
    "peak-x-0d": "accepted",
    "peak-x-2d": "refused, HawkError: kernel 'peak': plane 'x' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (1, 64); pass a slice of 64 samples",
    "peak-x-empty": "accepted",
    "peak-x-float32": "refused, HawkError: kernel 'peak': argument 'x': expected dtype float64, got float32 — pass np.asarray(x, dtype=np.float64)",
    "peak-x-fortran": "refused, HawkError: kernel 'peak': 2 arguments failed validation:\n  - argument 'x': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(x)\n  - plane 'x' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (2, 64); pass a slice of 64 samples",
    "peak-x-int64": "refused, HawkError: kernel 'peak': argument 'x': expected dtype float64, got int64 — pass np.asarray(x, dtype=np.float64)",
    "peak-x-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "peak-x-marked": "accepted",
    "peak-x-number": "accepted",
    "peak-x-readonly": "accepted",
    "peak-x-short": "accepted",
    "peak-x-strided": "refused, HawkError: kernel 'peak': argument 'x': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(x)",
    "peak-x-subclass": "accepted",
    "ranked-bind": "accepted",
    "ranked-missing": "refused, HawkError: kernel 'ranked': argument 'x': this kernel declares a 'plane_in' slot for it, but no value was bound",
    "ranked-place-0d": "refused, HawkError: hawk.runtime.run: 'place' is one sample (shape ()) but 'size' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, place)",
    "ranked-place-2d": "refused, HawkError: kernel 'ranked': plane 'place' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (1, 64); pass a slice of 64 samples",
    "ranked-place-empty": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('place', 0), ('size', 64), ('x', 64), ('y', 64)] — pass n_samples= explicitly to say which is right",
    "ranked-place-float32": "refused, HawkError: kernel 'ranked': argument 'place': expected dtype int32, got float32 — pass np.asarray(place, dtype=np.int32)",
    "ranked-place-fortran": "refused, HawkError: kernel 'ranked': 2 arguments failed validation:\n  - argument 'place': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(place)\n  - plane 'place' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (2, 64); pass a slice of 64 samples",
    "ranked-place-int64": "refused, HawkError: kernel 'ranked': argument 'place': expected dtype int32, got int64 — pass np.asarray(place, dtype=np.int32)",
    "ranked-place-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "ranked-place-marked": "accepted",
    "ranked-place-number": "refused, HawkError: hawk.runtime.run: argument 'place' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(place))",
    "ranked-place-readonly": "refused, HawkError: kernel 'ranked': argument 'place': role 'mutable' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(place) rather than a read-only view",
    "ranked-place-short": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('place', 63), ('size', 64), ('x', 64), ('y', 64)] — pass n_samples= explicitly to say which is right",
    "ranked-place-strided": "refused, HawkError: kernel 'ranked': argument 'place': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(place)",
    "ranked-place-subclass": "accepted",
    "ranked-run": "accepted place=224.0 size=512.0 y=64.0",
    "ranked-scratch-given": "refused, HawkError: slot 4 ('group_scratch_t') is a companion or compensation plane: eagle makes it, do not pass it",
    "ranked-size-0d": "refused, HawkError: hawk.runtime.run: 'size' is one sample (shape ()) but 'place' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, size)",
    "ranked-size-2d": "refused, HawkError: kernel 'ranked': plane 'size' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (1, 64); pass a slice of 64 samples",
    "ranked-size-empty": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('place', 64), ('size', 0), ('x', 64), ('y', 64)] — pass n_samples= explicitly to say which is right",
    "ranked-size-float32": "refused, HawkError: kernel 'ranked': argument 'size': expected dtype int32, got float32 — pass np.asarray(size, dtype=np.int32)",
    "ranked-size-fortran": "refused, HawkError: kernel 'ranked': 2 arguments failed validation:\n  - argument 'size': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(size)\n  - plane 'size' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (2, 64); pass a slice of 64 samples",
    "ranked-size-int64": "refused, HawkError: kernel 'ranked': argument 'size': expected dtype int32, got int64 — pass np.asarray(size, dtype=np.int32)",
    "ranked-size-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "ranked-size-marked": "accepted",
    "ranked-size-number": "refused, HawkError: hawk.runtime.run: argument 'size' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(size))",
    "ranked-size-readonly": "refused, HawkError: kernel 'ranked': argument 'size': role 'mutable' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(size) rather than a read-only view",
    "ranked-size-short": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('place', 64), ('size', 63), ('x', 64), ('y', 64)] — pass n_samples= explicitly to say which is right",
    "ranked-size-strided": "refused, HawkError: kernel 'ranked': argument 'size': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(size)",
    "ranked-size-subclass": "accepted",
    "ranked-stray": "refused, HawkError: kernel 'ranked': ['stray'] are not planes it declares (declared: ['group_scratch_t', 'place', 'size', 'x', 'y'])",
    "ranked-x-0d": "refused, HawkError: hawk.runtime.run: 'x' is one sample (shape ()) but 'place' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, x)",
    "ranked-x-2d": "refused, HawkError: kernel 'ranked': plane 'x' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (1, 64); pass a slice of 64 samples",
    "ranked-x-empty": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('place', 64), ('size', 64), ('x', 0), ('y', 64)] — pass n_samples= explicitly to say which is right",
    "ranked-x-float32": "refused, HawkError: kernel 'ranked': argument 'x': expected dtype float64, got float32 — pass np.asarray(x, dtype=np.float64)",
    "ranked-x-fortran": "refused, HawkError: kernel 'ranked': 2 arguments failed validation:\n  - argument 'x': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(x)\n  - plane 'x' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (2, 64); pass a slice of 64 samples",
    "ranked-x-int64": "refused, HawkError: kernel 'ranked': argument 'x': expected dtype float64, got int64 — pass np.asarray(x, dtype=np.float64)",
    "ranked-x-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "ranked-x-marked": "accepted",
    "ranked-x-number": "refused, HawkError: hawk.runtime.run: 'x' is one sample (shape ()) but 'place' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, x)",
    "ranked-x-readonly": "accepted",
    "ranked-x-short": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('place', 64), ('size', 64), ('x', 63), ('y', 64)] — pass n_samples= explicitly to say which is right",
    "ranked-x-strided": "refused, HawkError: kernel 'ranked': argument 'x': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(x)",
    "ranked-x-subclass": "accepted",
    "ranked-y-0d": "refused, HawkError: hawk.runtime.run: 'y' is one sample (shape ()) but 'place' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, y)",
    "ranked-y-2d": "refused, HawkError: kernel 'ranked': plane 'y' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (1, 64); pass a slice of 64 samples",
    "ranked-y-empty": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('place', 64), ('size', 64), ('x', 64), ('y', 0)] — pass n_samples= explicitly to say which is right",
    "ranked-y-float32": "refused, HawkError: kernel 'ranked': argument 'y': expected dtype float64, got float32 — pass np.asarray(y, dtype=np.float64)",
    "ranked-y-fortran": "refused, HawkError: kernel 'ranked': 2 arguments failed validation:\n  - argument 'y': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(y)\n  - plane 'y' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (2, 64); pass a slice of 64 samples",
    "ranked-y-int64": "refused, HawkError: kernel 'ranked': argument 'y': expected dtype float64, got int64 — pass np.asarray(y, dtype=np.float64)",
    "ranked-y-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "ranked-y-marked": "accepted",
    "ranked-y-number": "refused, HawkError: hawk.runtime.run: argument 'y' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(y))",
    "ranked-y-readonly": "refused, HawkError: kernel 'ranked': argument 'y': role 'mutable' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(y) rather than a read-only view",
    "ranked-y-short": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('place', 64), ('size', 64), ('x', 64), ('y', 63)] — pass n_samples= explicitly to say which is right",
    "ranked-y-strided": "refused, HawkError: kernel 'ranked': argument 'y': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(y)",
    "ranked-y-subclass": "accepted",
    "six-a-0d": "refused, HawkError: hawk.runtime.run: 'a' is one sample (shape ()) but 'x' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, a)",
    "six-a-2d": "refused, HawkError: kernel 'six': plane 'a' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (1, 64); pass a slice of 64 samples",
    "six-a-empty": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('a', 0), ('b', 64), ('c', 64), ('x', 64), ('y', 64), ('z', 64)] — pass n_samples= explicitly to say which is right",
    "six-a-float32": "refused, HawkError: kernel 'six': argument 'a': expected dtype float64, got float32 — pass np.asarray(a, dtype=np.float64)",
    "six-a-fortran": "refused, HawkError: kernel 'six': 2 arguments failed validation:\n  - argument 'a': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(a)\n  - plane 'a' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (2, 64); pass a slice of 64 samples",
    "six-a-int64": "refused, HawkError: kernel 'six': argument 'a': expected dtype float64, got int64 — pass np.asarray(a, dtype=np.float64)",
    "six-a-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "six-a-marked": "accepted",
    "six-a-number": "refused, HawkError: hawk.runtime.run: 'a' is one sample (shape ()) but 'x' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, a)",
    "six-a-readonly": "accepted",
    "six-a-short": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('a', 63), ('b', 64), ('c', 64), ('x', 64), ('y', 64), ('z', 64)] — pass n_samples= explicitly to say which is right",
    "six-a-strided": "refused, HawkError: kernel 'six': argument 'a': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(a)",
    "six-a-subclass": "accepted",
    "six-b-0d": "refused, HawkError: hawk.runtime.run: 'b' is one sample (shape ()) but 'x' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, b)",
    "six-b-2d": "refused, HawkError: kernel 'six': plane 'b' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (1, 64); pass a slice of 64 samples",
    "six-b-empty": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('a', 64), ('b', 0), ('c', 64), ('x', 64), ('y', 64), ('z', 64)] — pass n_samples= explicitly to say which is right",
    "six-b-float32": "refused, HawkError: kernel 'six': argument 'b': expected dtype float64, got float32 — pass np.asarray(b, dtype=np.float64)",
    "six-b-fortran": "refused, HawkError: kernel 'six': 2 arguments failed validation:\n  - argument 'b': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(b)\n  - plane 'b' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (2, 64); pass a slice of 64 samples",
    "six-b-int64": "refused, HawkError: kernel 'six': argument 'b': expected dtype float64, got int64 — pass np.asarray(b, dtype=np.float64)",
    "six-b-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "six-b-marked": "accepted",
    "six-b-number": "refused, HawkError: hawk.runtime.run: 'b' is one sample (shape ()) but 'x' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, b)",
    "six-b-readonly": "accepted",
    "six-b-short": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('a', 64), ('b', 63), ('c', 64), ('x', 64), ('y', 64), ('z', 64)] — pass n_samples= explicitly to say which is right",
    "six-b-strided": "refused, HawkError: kernel 'six': argument 'b': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(b)",
    "six-b-subclass": "accepted",
    "six-bind": "accepted",
    "six-c-0d": "refused, HawkError: hawk.runtime.run: 'c' is one sample (shape ()) but 'x' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, c)",
    "six-c-2d": "refused, HawkError: kernel 'six': plane 'c' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (1, 64); pass a slice of 64 samples",
    "six-c-empty": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('a', 64), ('b', 64), ('c', 0), ('x', 64), ('y', 64), ('z', 64)] — pass n_samples= explicitly to say which is right",
    "six-c-float32": "refused, HawkError: kernel 'six': argument 'c': expected dtype float64, got float32 — pass np.asarray(c, dtype=np.float64)",
    "six-c-fortran": "refused, HawkError: kernel 'six': 2 arguments failed validation:\n  - argument 'c': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(c)\n  - plane 'c' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (2, 64); pass a slice of 64 samples",
    "six-c-int64": "refused, HawkError: kernel 'six': argument 'c': expected dtype float64, got int64 — pass np.asarray(c, dtype=np.float64)",
    "six-c-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "six-c-marked": "accepted",
    "six-c-number": "refused, HawkError: hawk.runtime.run: 'c' is one sample (shape ()) but 'x' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, c)",
    "six-c-readonly": "accepted",
    "six-c-short": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('a', 64), ('b', 64), ('c', 63), ('x', 64), ('y', 64), ('z', 64)] — pass n_samples= explicitly to say which is right",
    "six-c-strided": "refused, HawkError: kernel 'six': argument 'c': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(c)",
    "six-c-subclass": "accepted",
    "six-layout": "accepted",
    "six-missing": "refused, HawkError: kernel 'six': argument 'a': this kernel declares a 'plane_in' slot for it, but no value was bound",
    "six-n-stated": "accepted",
    "six-n-wrong": "refused, HawkError: kernel 'six': 6 arguments failed validation:\n  - plane 'x' is declared 1 component(s) wide, so at n=63 its plane is (63,); got (64,); pass a slice of 63 samples\n  - plane 'y' is declared 1 component(s) wide, so at n=63 its plane is (63,); got (64,); pass a slice of 63 samples\n  - plane 'z' is declared 1 component(s) wide, so at n=63 its plane is (63,); got (64,); pass a slice of 63 samples\n  - plane 'a' is declared 1 component(s) wide, so at n=63 its plane is (63,); got (64,); pass a slice of 63 samples\n  - plane 'b' is declared 1 component(s) wide, so at n=63 its plane is (63,); got (64,); pass a slice of 63 samples\n  - plane 'c' is declared 1 component(s) wide, so at n=63 its plane is (63,); got (64,); pass a slice of 63 samples",
    "six-outputs-left-out": "accepted x=127.99999999999999 y=245.50264550264552 z=-128.0",
    "six-run": "accepted x=127.99999999999999 y=245.50264550264552 z=-128.0",
    "six-stray": "refused, HawkError: kernel 'six': ['stray'] are not planes it declares (declared: ['a', 'b', 'c', 'x', 'y', 'z'])",
    "six-x-0d": "refused, HawkError: hawk.runtime.run: 'x' is one sample (shape ()) but 'y' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, x)",
    "six-x-2d": "refused, HawkError: kernel 'six': plane 'x' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (1, 64); pass a slice of 64 samples",
    "six-x-empty": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('a', 64), ('b', 64), ('c', 64), ('x', 0), ('y', 64), ('z', 64)] — pass n_samples= explicitly to say which is right",
    "six-x-float32": "refused, HawkError: kernel 'six': argument 'x': expected dtype float64, got float32 — pass np.asarray(x, dtype=np.float64)",
    "six-x-fortran": "refused, HawkError: kernel 'six': 2 arguments failed validation:\n  - argument 'x': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(x)\n  - plane 'x' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (2, 64); pass a slice of 64 samples",
    "six-x-int64": "refused, HawkError: kernel 'six': argument 'x': expected dtype float64, got int64 — pass np.asarray(x, dtype=np.float64)",
    "six-x-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "six-x-marked": "accepted",
    "six-x-number": "refused, HawkError: hawk.runtime.run: argument 'x' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(x))",
    "six-x-readonly": "refused, HawkError: kernel 'six': argument 'x': role 'mutable' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(x) rather than a read-only view",
    "six-x-short": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('a', 64), ('b', 64), ('c', 64), ('x', 63), ('y', 64), ('z', 64)] — pass n_samples= explicitly to say which is right",
    "six-x-strided": "refused, HawkError: kernel 'six': argument 'x': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(x)",
    "six-x-subclass": "accepted",
    "six-y-0d": "refused, HawkError: hawk.runtime.run: 'y' is one sample (shape ()) but 'x' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, y)",
    "six-y-2d": "refused, HawkError: kernel 'six': plane 'y' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (1, 64); pass a slice of 64 samples",
    "six-y-empty": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('a', 64), ('b', 64), ('c', 64), ('x', 64), ('y', 0), ('z', 64)] — pass n_samples= explicitly to say which is right",
    "six-y-float32": "refused, HawkError: kernel 'six': argument 'y': expected dtype float64, got float32 — pass np.asarray(y, dtype=np.float64)",
    "six-y-fortran": "refused, HawkError: kernel 'six': 2 arguments failed validation:\n  - argument 'y': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(y)\n  - plane 'y' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (2, 64); pass a slice of 64 samples",
    "six-y-int64": "refused, HawkError: kernel 'six': argument 'y': expected dtype float64, got int64 — pass np.asarray(y, dtype=np.float64)",
    "six-y-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "six-y-marked": "accepted",
    "six-y-number": "refused, HawkError: hawk.runtime.run: argument 'y' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(y))",
    "six-y-readonly": "refused, HawkError: kernel 'six': argument 'y': role 'mutable' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(y) rather than a read-only view",
    "six-y-short": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('a', 64), ('b', 64), ('c', 64), ('x', 64), ('y', 63), ('z', 64)] — pass n_samples= explicitly to say which is right",
    "six-y-strided": "refused, HawkError: kernel 'six': argument 'y': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(y)",
    "six-y-subclass": "accepted",
    "six-z-0d": "refused, HawkError: hawk.runtime.run: 'z' is one sample (shape ()) but 'x' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, z)",
    "six-z-2d": "refused, HawkError: kernel 'six': plane 'z' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (1, 64); pass a slice of 64 samples",
    "six-z-empty": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('a', 64), ('b', 64), ('c', 64), ('x', 64), ('y', 64), ('z', 0)] — pass n_samples= explicitly to say which is right",
    "six-z-float32": "refused, HawkError: kernel 'six': argument 'z': expected dtype float64, got float32 — pass np.asarray(z, dtype=np.float64)",
    "six-z-fortran": "refused, HawkError: kernel 'six': 2 arguments failed validation:\n  - argument 'z': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(z)\n  - plane 'z' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (2, 64); pass a slice of 64 samples",
    "six-z-int64": "refused, HawkError: kernel 'six': argument 'z': expected dtype float64, got int64 — pass np.asarray(z, dtype=np.float64)",
    "six-z-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "six-z-marked": "accepted",
    "six-z-number": "refused, HawkError: hawk.runtime.run: argument 'z' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(z))",
    "six-z-readonly": "refused, HawkError: kernel 'six': argument 'z': role 'mutable' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(z) rather than a read-only view",
    "six-z-short": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('a', 64), ('b', 64), ('c', 64), ('x', 64), ('y', 64), ('z', 63)] — pass n_samples= explicitly to say which is right",
    "six-z-strided": "refused, HawkError: kernel 'six': argument 'z': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(z)",
    "six-z-subclass": "accepted",
    "switched-a-0d": "refused, HawkError: hawk.runtime.run: 'a' is one sample (shape ()) but 'y' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, a)",
    "switched-a-2d": "refused, HawkError: kernel 'switched': plane 'a' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (1, 64); pass a slice of 64 samples",
    "switched-a-empty": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('a', 0), ('k', 64), ('x', 64), ('y', 64)] — pass n_samples= explicitly to say which is right",
    "switched-a-float32": "refused, HawkError: kernel 'switched': argument 'a': expected dtype float64, got float32 — pass np.asarray(a, dtype=np.float64)",
    "switched-a-fortran": "refused, HawkError: kernel 'switched': 2 arguments failed validation:\n  - argument 'a': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(a)\n  - plane 'a' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (2, 64); pass a slice of 64 samples",
    "switched-a-int64": "refused, HawkError: kernel 'switched': argument 'a': expected dtype float64, got int64 — pass np.asarray(a, dtype=np.float64)",
    "switched-a-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "switched-a-marked": "accepted",
    "switched-a-number": "refused, HawkError: hawk.runtime.run: 'a' is one sample (shape ()) but 'y' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, a)",
    "switched-a-readonly": "accepted",
    "switched-a-short": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('a', 63), ('k', 64), ('x', 64), ('y', 64)] — pass n_samples= explicitly to say which is right",
    "switched-a-strided": "refused, HawkError: kernel 'switched': argument 'a': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(a)",
    "switched-a-subclass": "accepted",
    "switched-bind": "accepted",
    "switched-k-0d": "refused, HawkError: hawk.runtime.run: 'k' is one sample (shape ()) but 'y' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, k)",
    "switched-k-2d": "refused, HawkError: kernel 'switched': plane 'k' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (1, 64); pass a slice of 64 samples",
    "switched-k-empty": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('a', 64), ('k', 0), ('x', 64), ('y', 64)] — pass n_samples= explicitly to say which is right",
    "switched-k-float32": "refused, HawkError: kernel 'switched': argument 'k': expected dtype int32, got float32 — pass np.asarray(k, dtype=np.int32)",
    "switched-k-fortran": "refused, HawkError: kernel 'switched': 2 arguments failed validation:\n  - argument 'k': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(k)\n  - plane 'k' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (2, 64); pass a slice of 64 samples",
    "switched-k-int64": "refused, HawkError: kernel 'switched': argument 'k': expected dtype int32, got int64 — pass np.asarray(k, dtype=np.int32)",
    "switched-k-int64-bind": "refused, HawkError: kernel 'switched': argument 'k': expected dtype int32, got int64 — pass np.asarray(k, dtype=np.int32)",
    "switched-k-int64-run": "accepted =61.46724707926994",
    "switched-k-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "switched-k-marked": "accepted",
    "switched-k-number": "refused, HawkError: argument 'k': the Python float 1.5 does not fit the plane's dtype int32",
    "switched-k-readonly": "accepted",
    "switched-k-short": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('a', 64), ('k', 63), ('x', 64), ('y', 64)] — pass n_samples= explicitly to say which is right",
    "switched-k-strided": "refused, HawkError: kernel 'switched': argument 'k': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(k)",
    "switched-k-subclass": "accepted",
    "switched-missing": "refused, HawkError: kernel 'switched': argument 'k': this kernel declares a 'plane_in' slot for it, but no value was bound",
    "switched-run": "accepted =61.46724707926994",
    "switched-stray": "refused, HawkError: kernel 'switched': ['stray'] are not planes it declares (declared: ['a', 'k', 'x', 'y'])",
    "switched-x-0d": "refused, HawkError: hawk.runtime.run: 'x' is one sample (shape ()) but 'y' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, x)",
    "switched-x-2d": "refused, HawkError: kernel 'switched': plane 'x' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (1, 64); pass a slice of 64 samples",
    "switched-x-empty": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('a', 64), ('k', 64), ('x', 0), ('y', 64)] — pass n_samples= explicitly to say which is right",
    "switched-x-float32": "refused, HawkError: kernel 'switched': argument 'x': expected dtype float64, got float32 — pass np.asarray(x, dtype=np.float64)",
    "switched-x-fortran": "refused, HawkError: kernel 'switched': 2 arguments failed validation:\n  - argument 'x': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(x)\n  - plane 'x' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (2, 64); pass a slice of 64 samples",
    "switched-x-int64": "refused, HawkError: kernel 'switched': argument 'x': expected dtype float64, got int64 — pass np.asarray(x, dtype=np.float64)",
    "switched-x-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "switched-x-marked": "accepted",
    "switched-x-number": "refused, HawkError: hawk.runtime.run: 'x' is one sample (shape ()) but 'y' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, x)",
    "switched-x-readonly": "accepted",
    "switched-x-short": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('a', 64), ('k', 64), ('x', 63), ('y', 64)] — pass n_samples= explicitly to say which is right",
    "switched-x-strided": "refused, HawkError: kernel 'switched': argument 'x': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(x)",
    "switched-x-subclass": "accepted",
    "switched-y-0d": "refused, HawkError: hawk.runtime.run: 'y' is one sample (shape ()) but 'a' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, y)",
    "switched-y-2d": "refused, HawkError: kernel 'switched': plane 'y' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (1, 64); pass a slice of 64 samples",
    "switched-y-empty": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('a', 64), ('k', 64), ('x', 64), ('y', 0)] — pass n_samples= explicitly to say which is right",
    "switched-y-float32": "refused, HawkError: kernel 'switched': argument 'y': expected dtype float64, got float32 — pass np.asarray(y, dtype=np.float64)",
    "switched-y-fortran": "refused, HawkError: kernel 'switched': 2 arguments failed validation:\n  - argument 'y': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(y)\n  - plane 'y' is declared 1 component(s) wide, so at n=64 its plane is (64,); got (2, 64); pass a slice of 64 samples",
    "switched-y-int64": "refused, HawkError: kernel 'switched': argument 'y': expected dtype float64, got int64 — pass np.asarray(y, dtype=np.float64)",
    "switched-y-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "switched-y-marked": "accepted",
    "switched-y-number": "refused, HawkError: hawk.runtime.run: argument 'y' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(y))",
    "switched-y-readonly": "refused, HawkError: kernel 'switched': argument 'y': role 'mutable' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(y) rather than a read-only view",
    "switched-y-short": "refused, HawkError: hawk.runtime.run: the bound per-sample planes disagree on the sample count: [('a', 64), ('k', 64), ('x', 64), ('y', 63)] — pass n_samples= explicitly to say which is right",
    "switched-y-strided": "refused, HawkError: kernel 'switched': argument 'y': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(y)",
    "switched-y-subclass": "accepted",
    "totals-bind": "accepted",
    "totals-missing": "refused, HawkError: hawk.runtime.run: no bound PER-SAMPLE plane to read the sample count from (arg_spec carries none of ('plane_in', 'terminated', 'mutable', 'out') bound in arrays) — a lookup/wide_in/plane_out plane's own length is a runtime quantity unrelated to n_samples and never votes; pass n_samples= explicitly",
    "totals-run": "accepted =64.0",
    "totals-s-0d": "refused, HawkError: kernel 'totals': the cell 's' holds 1 value(s); it is one value per column, 2 here",
    "totals-s-2d": "accepted =64.0",
    "totals-s-3": "refused, HawkError: kernel 'totals': the cell 's' holds 3 value(s); it is one value per column, 2 here",
    "totals-s-column": "accepted =64.0",
    "totals-s-empty": "refused, HawkError: kernel 'totals': the cell 's' holds 0 value(s); it is one value per column, 2 here",
    "totals-s-float32": "refused, HawkError: kernel 'totals': 2 arguments failed validation:\n  - argument 's_0': expected dtype float64, got float32 — pass np.asarray(s_0, dtype=np.float64)\n  - argument 's_1': expected dtype float64, got float32 — pass np.asarray(s_1, dtype=np.float64)",
    "totals-s-fortran": "refused, HawkError: kernel 'totals': the cell 's' holds 4 value(s); it is one value per column, 2 here",
    "totals-s-int64": "refused, HawkError: kernel 'totals': 2 arguments failed validation:\n  - argument 's_0': expected dtype float64, got int64 — pass np.asarray(s_0, dtype=np.float64)\n  - argument 's_1': expected dtype float64, got int64 — pass np.asarray(s_1, dtype=np.float64)",
    "totals-s-left-out": "accepted =64.0",
    "totals-s-left-out-bind": "refused, HawkError: units: this kernel reduces over samples into the cells ['s']; bind ['s'] (one value per column), not its rows",
    "totals-s-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "totals-s-marked": "accepted",
    "totals-s-number": "refused, TypeError: float exports neither the buffer protocol nor DLPack",
    "totals-s-readonly": "refused, HawkError: kernel 'totals': 2 arguments failed validation:\n  - argument 's_0': role 'plane_out' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(s_0) rather than a read-only view\n  - argument 's_1': role 'plane_out' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(s_1) rather than a read-only view",
    "totals-s-short": "refused, HawkError: kernel 'totals': the cell 's' holds 1 value(s); it is one value per column, 2 here",
    "totals-s-strided": "accepted",
    "totals-s-subclass": "accepted",
    "totals-stray": "refused, HawkError: kernel 'totals': ['stray'] are not planes it declares (declared: ['s', 's_0', 's_0_comp', 's_1', 's_1_comp', 'v'])",
    "totals-v-0d": "refused, HawkError: kernel 'totals': plane 'v' is declared 2 component(s) wide, so at n=0 its plane is (2, 0); got (); pass a slice of 0 samples",
    "totals-v-2d": "refused, HawkError: kernel 'totals': plane 'v' is declared 2 component(s) wide, so at n=128 its plane is (2, 128); got (128,); pass a slice of 128 samples",
    "totals-v-empty": "refused, HawkError: slot 4 ('v'): the plane is not contiguous",
    "totals-v-float32": "refused, HawkError: kernel 'totals': argument 'v': expected dtype float64, got float32 — pass np.asarray(v, dtype=np.float64)",
    "totals-v-fortran": "refused, HawkError: kernel 'totals': 2 arguments failed validation:\n  - argument 'v': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(v)\n  - plane 'v' is declared 2 component(s) wide, so at n=64 its plane is (2, 64); got (2, 2, 64); pass a slice of 64 samples",
    "totals-v-int64": "refused, HawkError: kernel 'totals': argument 'v': expected dtype float64, got int64 — pass np.asarray(v, dtype=np.float64)",
    "totals-v-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "totals-v-marked": "accepted",
    "totals-v-number": "refused, HawkError: hawk.runtime.run: argument 'v' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(v))",
    "totals-v-readonly": "accepted",
    "totals-v-short": "refused, HawkError: kernel 'totals': argument 'v': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(v)",
    "totals-v-strided": "refused, HawkError: kernel 'totals': argument 'v': hawk.runtime binds a plane at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(v)",
    "totals-v-subclass": "accepted",
}


class _Lent:
    """Another library's array as the door sees it: an object that exports a NumPy array's memory by DLPack and nothing
    else, so the plan's hold on that memory is the only one once the caller drops the object."""

    def __init__(self, array):
        self._array = array

    def __dlpack__(self, **kwargs):
        return self._array.__dlpack__(**kwargs)

    def __dlpack_device__(self):
        return self._array.__dlpack_device__()


def _launched_twice_after_the_wrappers_are_dropped(plan, arrays: dict) -> None:
    """Bind ``arrays`` each through a :class:`_Lent` the caller then drops, and launch twice."""
    import gc

    lent = {name: _Lent(array) for name, array in arrays.items()}
    bound = plan.bind(**lent)
    del lent
    gc.collect()
    bound.launch()
    bound.launch()
    bound.close()


def test_a_plan_folds_its_cell_after_the_caller_drops_the_wrappers_of_its_arrays(plans):
    """Reference: NumPy's maximum of the same values, exact (a maximum rounds nothing)."""
    assert plans["peak"].kernel.program.general is None
    x, hi = _ramp(0), np.zeros(1)
    _launched_twice_after_the_wrappers_are_dropped(plans["peak"], {"x": x, "hi": hi})
    assert hi[0] == x.max()


def test_a_plan_sorts_its_keys_after_the_caller_drops_the_wrappers_of_its_arrays(plans):
    """Reference: NumPy's sum over the lanes of each key; the bound is the sum's rounding over the 16 lanes of a key,
    16 units in the last place of the key's total."""
    assert plans["keyed"].kernel.program.general is None
    cell, x, y = np.arange(N, dtype=np.int32) % 4, _ramp(0), np.zeros(N)
    _launched_twice_after_the_wrappers_are_dropped(
        plans["keyed"], {"cell": cell, "x": x, "y": y}
    )
    expected = np.array([x[cell == key].sum() for key in cell])
    np.testing.assert_allclose(y, expected, rtol=16 * np.finfo(np.float64).eps, atol=0)
