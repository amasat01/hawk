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
    Grid,
    HawkError,
    Index,
    Kernel,
    Mutable,
    Param,
    Fields,
    Scalar,
    Table,
    Terminated,
    Vector,
    _ir,
    runtime,
)
from hawk.diff import vjp
from hawk.ext import Guard, Kind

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
def gridded(sample: Grid["row", "col":8], x: Scalar, y: Mutable[Scalar]):  # noqa: F821 axis labels
    y = 2.0 * x + sample.col


Point = Fields(pos=Vector[2], mass=Scalar)


@hawk.kernel
def recorded(p: Point, y: Mutable[Scalar]):
    y = p.mass * p.pos[0]


@hawk.kernel
def keyed(cell: Index, x: Scalar, y: Mutable[Scalar]):
    with hawk.group(key=cell, keys=4, max_size=16) as g:
        y = g.sum(x)


@hawk.kernel
def row_pair(sample: Grid["e"], w: Table["elem", "c":3], y: Mutable[Scalar]):  # noqa: F821 axis labels
    y = w.at(elem=sample.e, c=1) + w.at(elem=sample.e, c=2)


@hawk.kernel
def rolled(sample: Grid["row":4, "col":16], x: Scalar, y: Mutable[Scalar]):  # noqa: F821 axis labels
    with hawk.group(over="row") as g:
        t = g.scratch("t", Scalar)
        t[g.rank] = x
        g.barrier()
        y = t.at(g.rank + 1, edge="wrap") + 10.0 * g.rank


@hawk.kernel(kind=Kind("listed_rows", guard=Guard(active_set=True)), steps=1)
def listed(rate: Scalar, goal: Param, terminated: Terminated, x: Mutable[Scalar]):
    xn = x + rate
    x = xn
    terminated = xn >= goal


@hawk.kernel
def standard(x: Scalar, mu: Mutable[Scalar], z: Mutable[Scalar], t: Mutable[Scalar]):
    mu = hawk.mean(x)
    v = hawk.mean((x - mu) * (x - mu))
    z = (x - mu) / M.sqrt(v)
    t = hawk.sum(z * z)


@hawk.kernel
def ordered_rows(sample: Grid["a":4, "b":16], x: Scalar, y: Mutable["b":16]):  # noqa: F821 axis labels
    y = hawk.sum(x, over="a", contract="ordered")


@hawk.kernel
def row_weighted(
    sample: Grid["e"],  # noqa: F821 axis labels
    w: Table["elem", "c":3],  # noqa: F821 axis labels
    x: Scalar,
    y: Mutable[Scalar],
):
    y = M.sin(x) * (w.at(elem=sample.e, c=1) + 2.0 * w.at(elem=sample.e, c=2))


#: the reverse derivative over a table and an input: the gradient of the table holds as many elements as the table
row_weighted_vjp = Kernel("row_weighted_vjp", vjp(row_weighted, wrt=("x", "w")))


@hawk.kernel
def spread(v: Vector[2], s: Mutable[Vector[2]]):
    s = hawk.sum((v - hawk.mean(v)) * (v - hawk.mean(v)))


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
    gridded,
    recorded,
    row_pair,
    rolled,
    listed,
    standard,
    ordered_rows,
    spread,
    row_weighted_vjp,
)

#: the plan a deploy makes of a kernel with a Grid, which takes an input given broadcast (its twin binds it compact)
BROADCAST = "gridded-deployed"
ROWS, COLS = N // 8, 8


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
        "gridded": lambda: {"x": _ramp(0, (ROWS, COLS)), "y": zeros((ROWS, COLS))},
        "recorded": lambda: {
            "p": {"pos": _ramp(0, (2, N)), "mass": _ramp(1)},
            "y": zeros(N),
        },
        BROADCAST: lambda: {"x": _ramp(0, (1, COLS)), "y": zeros((ROWS, COLS))},
        "row_pair": lambda: {"w": _ramp(0, (N * 3,)), "y": zeros(N), "e": N},
        "rolled": lambda: {"x": _ramp(0, (4, 16)), "y": zeros((4, 16))},
        "listed": lambda: {
            "rate": _ramp(0),
            "goal": 2.0,
            "terminated": zeros(N, dtype=bool),
            "x": zeros(N),
            "active_map": np.array([40, 3, 17, 55, 0], dtype=np.int32),
            "active_count": np.array([5], dtype=np.uint32),
        },
        "standard": lambda: {
            "x": _ramp(0),
            "mu": zeros(1),
            "z": zeros(N),
            "t": zeros(1),
        },
        "ordered_rows": lambda: {"x": _ramp(0), "y": zeros(16)},
        "spread": lambda: {"v": _ramp(0, (2, N)), "s": zeros(2)},
        "row_weighted_vjp": lambda: {
            "w": _ramp(0, (N * 3,)),
            "x": _ramp(1),
            "bar_y": np.ones(N),
            "bar_x": zeros(N),
            "bar_w": zeros(N * 3),
            "e": N,
        },
        "binned": lambda: {
            "cell": np.arange(N, dtype=np.int32) % 4,
            "x": _ramp(0),
            "y": zeros(N),
            "acc": zeros(4),
        },
    }[kernel]()


class _Sub(np.ndarray):
    pass


class _Fields:
    """A record value given as an object whose attributes are its fields."""

    def __init__(self, **fields):
        self.__dict__.update(fields)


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
        "gridded-by-label": (
            "gridded",
            "bind",
            lambda: {"x": _ramp(0), "y": np.zeros(N), "row": ROWS},
        ),
        "gridded-by-label-run": (
            "gridded",
            "run",
            lambda: {"x": _ramp(0), "row": ROWS},
        ),
        "gridded-label-disagrees": (
            "gridded",
            "bind",
            lambda: base("gridded") | {"row": ROWS + 1},
        ),
        "gridded-label-static": (
            "gridded",
            "bind",
            lambda: base("gridded") | {"col": 8},
        ),
        "gridded-label-text": (
            "gridded",
            "bind",
            lambda: base("gridded") | {"row": "8"},
        ),
        "gridded-n-stated": (
            "gridded",
            "bind",
            lambda: base("gridded") | {"n_samples": N},
        ),
        "gridded-shape-contradicts": (
            "gridded",
            "bind",
            lambda: base("gridded") | {"x": _ramp(0, (COLS, ROWS + 1))},
        ),
        "gridded-shapes-disagree": (
            "gridded",
            "bind",
            lambda: base("gridded") | {"y": np.zeros((ROWS + 1, COLS))},
        ),
        "gridded-fortran": (
            "gridded",
            "bind",
            lambda: base("gridded") | {"x": np.asfortranarray(_ramp(0, (ROWS, COLS)))},
        ),
        "gridded-no-extent-run": ("gridded", "run", lambda: {}),
        "recorded-expanded": (
            "recorded",
            "bind",
            lambda: {"p_pos": _ramp(0, (2, N)), "p_mass": _ramp(1), "y": np.zeros(N)},
        ),
        "recorded-object": (
            "recorded",
            "run",
            lambda: {"p": _Fields(pos=_ramp(0, (2, N)), mass=_ramp(1))},
        ),
        "recorded-field-missing": (
            "recorded",
            "bind",
            lambda: base("recorded") | {"p": {"pos": _ramp(0, (2, N))}},
        ),
        "recorded-field-stray": (
            "recorded",
            "bind",
            lambda: (
                base("recorded")
                | {"p": {"pos": _ramp(0, (2, N)), "mass": _ramp(1), "charge": _ramp(2)}}
            ),
        ),
        "recorded-field-twice": (
            "recorded",
            "bind",
            lambda: base("recorded") | {"p_mass": _ramp(1)},
        ),
        "recorded-field-short": (
            "recorded",
            "bind",
            lambda: (
                base("recorded")
                | {"p": {"pos": _ramp(0, (2, N)), "mass": _ramp(1)[:-1]}}
            ),
        ),
        "recorded-pos-float32": (
            "recorded",
            "bind",
            lambda: (
                base("recorded")
                | {"p": {"pos": _ramp(0, (2, N)).astype(np.float32), "mass": _ramp(1)}}
            ),
        ),
        f"{BROADCAST}-bind": (BROADCAST, "bind", lambda: base(BROADCAST)),
        f"{BROADCAST}-run": (
            BROADCAST,
            "run",
            lambda: {"x": _ramp(0, (1, COLS)), "row": ROWS},
        ),
        f"{BROADCAST}-row": (
            BROADCAST,
            "bind",
            lambda: base(BROADCAST) | {"x": _ramp(0, (COLS,))},
        ),
        f"{BROADCAST}-column": (
            BROADCAST,
            "bind",
            lambda: base(BROADCAST) | {"x": _ramp(0, (ROWS, 1))},
        ),
        f"{BROADCAST}-number": (BROADCAST, "run", lambda: {"x": 1.5, "row": ROWS}),
        f"{BROADCAST}-exact": (
            BROADCAST,
            "bind",
            lambda: base(BROADCAST) | {"x": _ramp(0, (ROWS, COLS))},
        ),
        f"{BROADCAST}-mismatched": (
            BROADCAST,
            "bind",
            lambda: base(BROADCAST) | {"x": _ramp(0, (3, COLS))},
        ),
        f"{BROADCAST}-too-wide": (
            BROADCAST,
            "bind",
            lambda: base(BROADCAST) | {"x": _ramp(0, (1, COLS + 1))},
        ),
        f"{BROADCAST}-float32": (
            BROADCAST,
            "bind",
            lambda: base(BROADCAST) | {"x": _ramp(0, (1, COLS)).astype(np.float32)},
        ),
        f"{BROADCAST}-output-broadcast": (
            BROADCAST,
            "bind",
            lambda: base(BROADCAST) | {"y": np.zeros((1, COLS))},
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
        "standard-halves": ("standard", "halves", lambda: base("standard")),
        "standard-outputs-left-out": ("standard", "run", lambda: {"x": _ramp(0)}),
        "ordered_rows-halves": ("ordered_rows", "halves", lambda: base("ordered_rows")),
        "spread-halves": ("spread", "halves", lambda: base("spread")),
        "row_weighted_vjp-bar_w-one-per-sample": (
            "row_weighted_vjp",
            "bind",
            lambda: base("row_weighted_vjp") | {"bar_w": np.zeros(N)},
        ),
        "row_weighted_vjp-bar_w-left-out": (
            "row_weighted_vjp",
            "run",
            lambda: {k: v for k, v in base("row_weighted_vjp").items() if k != "bar_w"},
        ),
        "spread-s-by-column": (
            "spread",
            "bind",
            lambda: base("spread") | {"s": np.zeros((2, 1))},
        ),
    }
    calls += [(label, *rest) for label, rest in extra.items()]
    return calls


CORPUS = {label: (kernel, form, make) for label, kernel, form, make in corpus()}


def plans_in(root) -> dict:
    """The plan of each kernel of the corpus, built into ``root`` (with the primal of the derivative), and the deployed
    plan of :data:`BROADCAST`."""
    built = (*KERNELS, keyed, row_weighted)
    bundle = hawk.build(list(built), root, targets=("host",))
    made = {
        k.name: hawk.plan(hawk.load(bundle.directory, k.name), hawk.HostSerial)
        for k in built
    }
    return made | {
        BROADCAST: hawk.deploy(gridded, targets=("host",)).on(hawk.HostSerial)
    }


@pytest.fixture(scope="module")
def plans(tmp_path_factory):
    return plans_in(tmp_path_factory.mktemp("bind_program"))


def outcome(plan, form: str, arrays: dict) -> str:
    """What a call answers: accepted (a run with its outputs' sums) or the sentence of its refusal."""
    stated = {k: arrays.pop(k) for k in ("n_samples", "layout") if k in arrays}
    try:
        if form == "bind":
            plan.bind(**stated, **arrays).close()
            return "accepted"
        if form == "halves":
            halves = hawk.plan(plan.kernel, hawk.HostSerial, npartitions=2)
            halves.bind(**stated, **arrays).close()
            return "accepted"
        out = plan(**stated, **arrays)
        if out is None:  # a kernel with no output plane runs and returns nothing
            return "accepted"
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
        "gridded",
        "recorded",
        "row_pair",
        "rolled",
        "listed",
        "standard",
        "ordered_rows",
        "spread",
        "row_weighted_vjp",
        BROADCAST,
    ):
        plans[kernel].bind(**base(kernel)).close()
        if plans[kernel].kernel.output_names():
            plans[kernel](**base(kernel))
    plans["gridded"].bind(x=_ramp(0), y=np.zeros(N), row=ROWS).close()
    plans["gridded"](x=_ramp(0, (ROWS, COLS)))
    plans["recorded"](p=_Fields(pos=_ramp(0, (2, N)), mass=_ramp(1)))
    plans[BROADCAST](x=1.5, row=ROWS)
    plans["switched"](**base("switched") | {"k": np.arange(N) % 3})
    plans["six"](**{k: v for k, v in base("six").items() if k in "abc"})
    plans["peak"](x=_ramp(0))
    plans["totals"](v=_ramp(0, (2, N)))
    counted = np.zeros(1, dtype=np.uint32)
    bound = plans["floor_reached"].bind(**base("floor_reached"), **{FINISHED: counted})
    bound.launch()
    bound.launch()
    # a sample finishes once: the second launch over the finished mask adds none (the checked bind counts so too)
    assert counted[0] == np.count_nonzero(_ramp(-0.5) <= 0.0)


def test_a_plain_kernel_enters_neither_the_sample_nor_the_broadcast_module(
    plans, monkeypatch
):
    import inspect

    from hawk import _broadcast, _sample_bind

    entered = []
    for module in (_sample_bind, _broadcast):
        for name, function in inspect.getmembers(module, inspect.isfunction):
            if function.__module__ == module.__name__:

                def counted(
                    *args, _name=f"{module.__name__}.{name}", _f=function, **kwargs
                ):
                    entered.append(_name)
                    return _f(*args, **kwargs)

                monkeypatch.setattr(module, name, counted)
    bound = plans["six"].bind(**base("six"))
    bound.launch()
    bound.rebind(a=_ramp(7))
    bound.close()
    plans["six"](**{k: v for k, v in base("six").items() if k in "abc"})
    assert entered == []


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
    "affine-stray": "refused, HawkError: kernel 'affine': ['stray'] are not arrays it declares (declared: ['a', 'b', 'x', 'y'])",
    "affine-x-0d": "refused, HawkError: hawk.run: 'x' is one sample (shape ()) but 'y' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, x)",
    "affine-x-2d": "refused, HawkError: kernel 'affine': array 'x' is declared 1 component(s) wide, so at n=64 its array is (64,); got (1, 64); pass a slice of 64 samples",
    "affine-x-empty": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('x', 0), ('y', 64)] — pass n_samples= explicitly to say which is right",
    "affine-x-float32": "refused, HawkError: kernel 'affine': argument 'x': expected dtype float64, got float32 — pass np.asarray(x, dtype=np.float64)",
    "affine-x-fortran": "refused, HawkError: kernel 'affine': 2 arguments failed validation:\n  - argument 'x': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(x)\n  - array 'x' is declared 1 component(s) wide, so at n=64 its array is (64,); got (2, 64); pass a slice of 64 samples",
    "affine-x-int64": "refused, HawkError: kernel 'affine': argument 'x': expected dtype float64, got int64 — pass np.asarray(x, dtype=np.float64)",
    "affine-x-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "affine-x-marked": "accepted",
    "affine-x-number": "refused, HawkError: hawk.run: 'x' is one sample (shape ()) but 'y' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, x)",
    "affine-x-readonly": "accepted",
    "affine-x-short": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('x', 63), ('y', 64)] — pass n_samples= explicitly to say which is right",
    "affine-x-strided": "refused, HawkError: kernel 'affine': argument 'x': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(x)",
    "affine-x-subclass": "accepted",
    "affine-y-0d": "refused, HawkError: hawk.run: 'y' is one sample (shape ()) but 'x' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, y)",
    "affine-y-2d": "refused, HawkError: kernel 'affine': array 'y' is declared 1 component(s) wide, so at n=64 its array is (64,); got (1, 64); pass a slice of 64 samples",
    "affine-y-empty": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('x', 64), ('y', 0)] — pass n_samples= explicitly to say which is right",
    "affine-y-float32": "refused, HawkError: kernel 'affine': argument 'y': expected dtype float64, got float32 — pass np.asarray(y, dtype=np.float64)",
    "affine-y-fortran": "refused, HawkError: kernel 'affine': 2 arguments failed validation:\n  - argument 'y': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(y)\n  - array 'y' is declared 1 component(s) wide, so at n=64 its array is (64,); got (2, 64); pass a slice of 64 samples",
    "affine-y-int64": "refused, HawkError: kernel 'affine': argument 'y': expected dtype float64, got int64 — pass np.asarray(y, dtype=np.float64)",
    "affine-y-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "affine-y-marked": "accepted",
    "affine-y-number": "refused, HawkError: hawk.run: argument 'y' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(y))",
    "affine-y-readonly": "refused, HawkError: kernel 'affine': argument 'y': role 'mutable' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(y) rather than a read-only view",
    "affine-y-short": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('x', 64), ('y', 63)] — pass n_samples= explicitly to say which is right",
    "affine-y-strided": "refused, HawkError: kernel 'affine': argument 'y': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(y)",
    "affine-y-subclass": "accepted",
    "binned-acc-0d": "refused, HawkError: kernel 'binned': argument 'acc': declared with the axes (bin=4), so it is bound (4,) (payload first), got ()",
    "binned-acc-2d": "refused, HawkError: kernel 'binned': argument 'acc': declared with the axes (bin=4), so it is bound (4,) (payload first), got (1, 4)",
    "binned-acc-5": "refused, HawkError: kernel 'binned': argument 'acc': declared with the axes (bin=4), so it is bound (4,) (payload first), got (5,)",
    "binned-acc-empty": "refused, HawkError: kernel 'binned': argument 'acc': declared with the axes (bin=4), so it is bound (4,) (payload first), got (0,)",
    "binned-acc-float32": "refused, HawkError: kernel 'binned': argument 'acc': expected dtype float64, got float32 — pass np.asarray(acc, dtype=np.float64)",
    "binned-acc-fortran": "refused, HawkError: kernel 'binned': 2 arguments failed validation:\n  - argument 'acc': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(acc)\n  - argument 'acc': declared with the axes (bin=4), so it is bound (4,) (payload first), got (2, 4)",
    "binned-acc-int64": "refused, HawkError: kernel 'binned': argument 'acc': expected dtype float64, got int64 — pass np.asarray(acc, dtype=np.float64)",
    "binned-acc-left-out": "accepted acc=128.0 y=64.0",
    "binned-acc-list": "refused, HawkError: kernel 'binned': argument 'acc': expected an array (a numpy array or anything that exports DLPack), got list, a plain buffer — wrap it in numpy.asarray(acc, ...)",
    "binned-acc-marked": "accepted",
    "binned-acc-number": "refused, HawkError: kernel 'binned': argument 'acc' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(acc))",
    "binned-acc-readonly": "refused, HawkError: kernel 'binned': argument 'acc': role 'plane_out' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(acc) rather than a read-only view",
    "binned-acc-short": "refused, HawkError: kernel 'binned': argument 'acc': declared with the axes (bin=4), so it is bound (4,) (payload first), got (3,)",
    "binned-acc-strided": "refused, HawkError: kernel 'binned': argument 'acc': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(acc)",
    "binned-acc-subclass": "accepted",
    "binned-bind": "accepted",
    "binned-cell-0d": "refused, HawkError: hawk.run: 'cell' is one sample (shape ()) but 'y' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, cell)",
    "binned-cell-2d": "refused, HawkError: kernel 'binned': array 'cell' is declared 1 component(s) wide, so at n=64 its array is (64,); got (1, 64); pass a slice of 64 samples",
    "binned-cell-empty": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('cell', 0), ('x', 64), ('y', 64)] — pass n_samples= explicitly to say which is right",
    "binned-cell-float32": "refused, HawkError: kernel 'binned': argument 'cell': expected dtype int32, got float32 — pass np.asarray(cell, dtype=np.int32)",
    "binned-cell-fortran": "refused, HawkError: kernel 'binned': 2 arguments failed validation:\n  - argument 'cell': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(cell)\n  - array 'cell' is declared 1 component(s) wide, so at n=64 its array is (64,); got (2, 64); pass a slice of 64 samples",
    "binned-cell-int64": "refused, HawkError: kernel 'binned': argument 'cell': expected dtype int32, got int64 — pass np.asarray(cell, dtype=np.int32)",
    "binned-cell-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "binned-cell-marked": "accepted",
    "binned-cell-number": "refused, HawkError: argument 'cell': the Python float 1.5 does not fit the array's dtype int32",
    "binned-cell-readonly": "accepted",
    "binned-cell-short": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('cell', 63), ('x', 64), ('y', 64)] — pass n_samples= explicitly to say which is right",
    "binned-cell-strided": "refused, HawkError: kernel 'binned': argument 'cell': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(cell)",
    "binned-cell-subclass": "accepted",
    "binned-missing": "refused, HawkError: kernel 'binned': argument 'cell': this kernel declares a 'plane_in' slot for it, but no value was bound",
    "binned-run": "accepted acc=128.0 y=64.0",
    "binned-stray": "refused, HawkError: kernel 'binned': ['stray'] are not arrays it declares (declared: ['acc', 'cell', 'x', 'y'])",
    "binned-x-0d": "refused, HawkError: hawk.run: 'x' is one sample (shape ()) but 'y' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, x)",
    "binned-x-2d": "refused, HawkError: kernel 'binned': array 'x' is declared 1 component(s) wide, so at n=64 its array is (64,); got (1, 64); pass a slice of 64 samples",
    "binned-x-empty": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('cell', 64), ('x', 0), ('y', 64)] — pass n_samples= explicitly to say which is right",
    "binned-x-float32": "refused, HawkError: kernel 'binned': argument 'x': expected dtype float64, got float32 — pass np.asarray(x, dtype=np.float64)",
    "binned-x-fortran": "refused, HawkError: kernel 'binned': 2 arguments failed validation:\n  - argument 'x': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(x)\n  - array 'x' is declared 1 component(s) wide, so at n=64 its array is (64,); got (2, 64); pass a slice of 64 samples",
    "binned-x-int64": "refused, HawkError: kernel 'binned': argument 'x': expected dtype float64, got int64 — pass np.asarray(x, dtype=np.float64)",
    "binned-x-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "binned-x-marked": "accepted",
    "binned-x-number": "refused, HawkError: hawk.run: 'x' is one sample (shape ()) but 'y' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, x)",
    "binned-x-readonly": "accepted",
    "binned-x-short": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('cell', 64), ('x', 63), ('y', 64)] — pass n_samples= explicitly to say which is right",
    "binned-x-strided": "refused, HawkError: kernel 'binned': argument 'x': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(x)",
    "binned-x-subclass": "accepted",
    "binned-y-0d": "refused, HawkError: hawk.run: 'y' is one sample (shape ()) but 'cell' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, y)",
    "binned-y-2d": "refused, HawkError: kernel 'binned': array 'y' is declared 1 component(s) wide, so at n=64 its array is (64,); got (1, 64); pass a slice of 64 samples",
    "binned-y-empty": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('cell', 64), ('x', 64), ('y', 0)] — pass n_samples= explicitly to say which is right",
    "binned-y-float32": "refused, HawkError: kernel 'binned': argument 'y': expected dtype float64, got float32 — pass np.asarray(y, dtype=np.float64)",
    "binned-y-fortran": "refused, HawkError: kernel 'binned': 2 arguments failed validation:\n  - argument 'y': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(y)\n  - array 'y' is declared 1 component(s) wide, so at n=64 its array is (64,); got (2, 64); pass a slice of 64 samples",
    "binned-y-int64": "refused, HawkError: kernel 'binned': argument 'y': expected dtype float64, got int64 — pass np.asarray(y, dtype=np.float64)",
    "binned-y-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "binned-y-marked": "accepted",
    "binned-y-number": "refused, HawkError: hawk.run: argument 'y' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(y))",
    "binned-y-readonly": "refused, HawkError: kernel 'binned': argument 'y': role 'mutable' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(y) rather than a read-only view",
    "binned-y-short": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('cell', 64), ('x', 64), ('y', 63)] — pass n_samples= explicitly to say which is right",
    "binned-y-strided": "refused, HawkError: kernel 'binned': argument 'y': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(y)",
    "binned-y-subclass": "accepted",
    "doubled-bind": "accepted",
    "doubled-missing": "refused, HawkError: kernel 'doubled': argument 'v': this kernel declares a 'plane_in' slot for it, but no value was bound",
    "doubled-output-left-out": "accepted =192.0",
    "doubled-run": "accepted =192.0",
    "doubled-sample-major": "refused, HawkError: kernel 'doubled': argument 'v': given sample-major, shape (64, 3), but this kernel's array is component-major (3, L). hawk.runtime binds by address and never copies, so it accepts a sample-major array only as a zero-copy transposed view (the .T of a contiguous (3, L) array). Pass np.ascontiguousarray(v.T), mark a free view with hawk.samples_first(v), allocate it as (3, L), or pass layout=\"samples_first\", which copies it",
    "doubled-sample-major-run": "refused, HawkError: kernel 'doubled': argument 'v': given sample-major, shape (64, 3), but this kernel's array is component-major (3, L). hawk.runtime binds by address and never copies, so it accepts a sample-major array only as a zero-copy transposed view (the .T of a contiguous (3, L) array). Pass np.ascontiguousarray(v.T), mark a free view with hawk.samples_first(v), allocate it as (3, L), or pass layout=\"samples_first\", which copies it",
    "doubled-single": "refused, HawkError: hawk.run: 'v' is one sample (shape (3,)) but 'w' is a batch of 64 (shape (3, 64)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.repeat(v.reshape(-1, 1), 64, axis=1)",
    "doubled-stray": "refused, HawkError: kernel 'doubled': ['stray'] are not arrays it declares (declared: ['v', 'w'])",
    "doubled-v-0d": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('v', 0), ('w', 64)] — pass n_samples= explicitly to say which is right",
    "doubled-v-2d": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('v', 192), ('w', 64)] — pass n_samples= explicitly to say which is right",
    "doubled-v-empty": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('v', 0), ('w', 64)] — pass n_samples= explicitly to say which is right",
    "doubled-v-float32": "refused, HawkError: kernel 'doubled': argument 'v': expected dtype float64, got float32 — pass np.asarray(v, dtype=np.float64)",
    "doubled-v-fortran": "refused, HawkError: kernel 'doubled': 2 arguments failed validation:\n  - argument 'v': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(v)\n  - array 'v' is declared 3 component(s) wide, so at n=64 its array is (3, 64); got (2, 3, 64); pass a slice of 64 samples",
    "doubled-v-int64": "refused, HawkError: kernel 'doubled': argument 'v': expected dtype float64, got int64 — pass np.asarray(v, dtype=np.float64)",
    "doubled-v-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "doubled-v-marked": "accepted",
    "doubled-v-number": "refused, HawkError: hawk.run: argument 'v' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(v))",
    "doubled-v-readonly": "accepted",
    "doubled-v-short": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('v', 63), ('w', 64)] — pass n_samples= explicitly to say which is right",
    "doubled-v-strided": "refused, HawkError: kernel 'doubled': argument 'v': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(v)",
    "doubled-v-subclass": "accepted",
    "doubled-w-0d": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('v', 64), ('w', 0)] — pass n_samples= explicitly to say which is right",
    "doubled-w-2d": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('v', 64), ('w', 192)] — pass n_samples= explicitly to say which is right",
    "doubled-w-empty": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('v', 64), ('w', 0)] — pass n_samples= explicitly to say which is right",
    "doubled-w-float32": "refused, HawkError: kernel 'doubled': argument 'w': expected dtype float64, got float32 — pass np.asarray(w, dtype=np.float64)",
    "doubled-w-fortran": "refused, HawkError: kernel 'doubled': 2 arguments failed validation:\n  - argument 'w': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(w)\n  - array 'w' is declared 3 component(s) wide, so at n=64 its array is (3, 64); got (2, 3, 64); pass a slice of 64 samples",
    "doubled-w-int64": "refused, HawkError: kernel 'doubled': argument 'w': expected dtype float64, got int64 — pass np.asarray(w, dtype=np.float64)",
    "doubled-w-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "doubled-w-marked": "accepted",
    "doubled-w-number": "refused, HawkError: hawk.run: argument 'w' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(w))",
    "doubled-w-readonly": "refused, HawkError: kernel 'doubled': argument 'w': role 'mutable' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(w) rather than a read-only view",
    "doubled-w-short": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('v', 64), ('w', 63)] — pass n_samples= explicitly to say which is right",
    "doubled-w-strided": "refused, HawkError: kernel 'doubled': argument 'w': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(w)",
    "doubled-w-subclass": "accepted",
    "doubled-width-4": "refused, HawkError: kernel 'doubled': array 'v' is declared 3 component(s) wide, so at n=64 its array is (3, 64); got (4, 64); pass a slice of 64 samples",
    "floor-finished-2": "refused, HawkError: kernel 'floor_reached': argument 'finished_count': this counter has 1 cell(s), got shape (2,)",
    "floor-finished-float": "accepted",
    "floor-finished-given": "accepted",
    "floor-finished-list": "refused, HawkError: kernel 'floor_reached': argument 'finished_count': the library fills this counter after the launch; pass a writable array, numpy.zeros(1, dtype=numpy.uint32)",
    "floor-finished-read-only": "refused, HawkError: kernel 'floor_reached': argument 'finished_count': the library fills this counter after the launch, so it must be writable, got a read-only array",
    "floor-terminated-left-out": "refused, HawkError: kernel 'floor_reached': argument 'terminated': this kernel declares a 'terminated' slot for it, but no value was bound",
    "floor_reached-bind": "accepted",
    "floor_reached-h-0d": "refused, HawkError: hawk.run: 'h' is one sample (shape ()) but 'terminated' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, h)",
    "floor_reached-h-2d": "refused, HawkError: kernel 'floor_reached': array 'h' is declared 1 component(s) wide, so at n=64 its array is (64,); got (1, 64); pass a slice of 64 samples",
    "floor_reached-h-empty": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('h', 0), ('terminated', 64)] — pass n_samples= explicitly to say which is right",
    "floor_reached-h-float32": "refused, HawkError: kernel 'floor_reached': argument 'h': expected dtype float64, got float32 — pass np.asarray(h, dtype=np.float64)",
    "floor_reached-h-fortran": "refused, HawkError: kernel 'floor_reached': 2 arguments failed validation:\n  - argument 'h': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(h)\n  - array 'h' is declared 1 component(s) wide, so at n=64 its array is (64,); got (2, 64); pass a slice of 64 samples",
    "floor_reached-h-int64": "refused, HawkError: kernel 'floor_reached': argument 'h': expected dtype float64, got int64 — pass np.asarray(h, dtype=np.float64)",
    "floor_reached-h-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "floor_reached-h-marked": "accepted",
    "floor_reached-h-number": "refused, HawkError: hawk.run: 'h' is one sample (shape ()) but 'terminated' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, h)",
    "floor_reached-h-readonly": "accepted",
    "floor_reached-h-short": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('h', 63), ('terminated', 64)] — pass n_samples= explicitly to say which is right",
    "floor_reached-h-strided": "refused, HawkError: kernel 'floor_reached': argument 'h': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(h)",
    "floor_reached-h-subclass": "accepted",
    "floor_reached-missing": "refused, HawkError: kernel 'floor_reached': argument 'h': this kernel declares a 'plane_in' slot for it, but no value was bound",
    "floor_reached-run": "accepted",
    "floor_reached-stray": "refused, HawkError: kernel 'floor_reached': ['stray'] are not arrays it declares (declared: ['finished_count', 'h', 'terminated'])",
    "floor_reached-terminated-0d": "refused, HawkError: hawk.run: 'terminated' is one sample (shape ()) but 'h' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, terminated)",
    "floor_reached-terminated-2d": "refused, HawkError: kernel 'floor_reached': array 'terminated' is declared 1 component(s) wide, so at n=64 its array is (64,); got (1, 64); pass a slice of 64 samples",
    "floor_reached-terminated-empty": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('h', 64), ('terminated', 0)] — pass n_samples= explicitly to say which is right",
    "floor_reached-terminated-float32": "refused, HawkError: kernel 'floor_reached': argument 'terminated': expected dtype bool, got float32 — pass np.asarray(terminated, dtype=bool)",
    "floor_reached-terminated-fortran": "refused, HawkError: kernel 'floor_reached': 2 arguments failed validation:\n  - argument 'terminated': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(terminated)\n  - array 'terminated' is declared 1 component(s) wide, so at n=64 its array is (64,); got (2, 64); pass a slice of 64 samples",
    "floor_reached-terminated-int64": "refused, HawkError: kernel 'floor_reached': argument 'terminated': expected dtype bool, got int64 — pass np.asarray(terminated, dtype=bool)",
    "floor_reached-terminated-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "floor_reached-terminated-marked": "accepted",
    "floor_reached-terminated-number": "refused, HawkError: hawk.run: argument 'terminated' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(terminated))",
    "floor_reached-terminated-readonly": "refused, HawkError: slot 2 ('terminated'): a read-only plane in a written slot",
    "floor_reached-terminated-short": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('h', 64), ('terminated', 63)] — pass n_samples= explicitly to say which is right",
    "floor_reached-terminated-strided": "refused, HawkError: kernel 'floor_reached': argument 'terminated': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(terminated)",
    "floor_reached-terminated-subclass": "accepted",
    "ignores-bind": "accepted",
    "ignores-missing": "refused, HawkError: kernel 'ignores': argument 'x': this kernel declares a 'plane_in' slot for it, but no value was bound",
    "ignores-out-0d": "refused, HawkError: hawk.run: 'out' is one sample (shape ()) but 'x' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, out)",
    "ignores-out-2d": "refused, HawkError: kernel 'ignores': array 'out' is declared 1 component(s) wide, so at n=64 its array is (64,); got (1, 64); pass a slice of 64 samples",
    "ignores-out-empty": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('out', 0), ('x', 64)] — pass n_samples= explicitly to say which is right",
    "ignores-out-float32": "refused, HawkError: kernel 'ignores': argument 'out': expected dtype float64, got float32 — pass np.asarray(out, dtype=np.float64)",
    "ignores-out-fortran": "refused, HawkError: kernel 'ignores': 2 arguments failed validation:\n  - argument 'out': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(out)\n  - array 'out' is declared 1 component(s) wide, so at n=64 its array is (64,); got (2, 64); pass a slice of 64 samples",
    "ignores-out-int64": "refused, HawkError: kernel 'ignores': argument 'out': expected dtype float64, got int64 — pass np.asarray(out, dtype=np.float64)",
    "ignores-out-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "ignores-out-marked": "accepted",
    "ignores-out-number": "refused, HawkError: hawk.run: argument 'out' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(out))",
    "ignores-out-readonly": "refused, HawkError: kernel 'ignores': argument 'out': role 'mutable' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(out) rather than a read-only view",
    "ignores-out-short": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('out', 63), ('x', 64)] — pass n_samples= explicitly to say which is right",
    "ignores-out-strided": "refused, HawkError: kernel 'ignores': argument 'out': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(out)",
    "ignores-out-subclass": "accepted",
    "ignores-run": "accepted =21.5026455026455",
    "ignores-stray": "refused, HawkError: kernel 'ignores': ['stray'] are not arrays it declares (declared: ['out', 'x'])",
    "ignores-unused-given": "accepted =21.5026455026455",
    "ignores-x-0d": "refused, HawkError: hawk.run: 'x' is one sample (shape ()) but 'out' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, x)",
    "ignores-x-2d": "refused, HawkError: kernel 'ignores': array 'x' is declared 1 component(s) wide, so at n=64 its array is (64,); got (1, 64); pass a slice of 64 samples",
    "ignores-x-empty": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('out', 64), ('x', 0)] — pass n_samples= explicitly to say which is right",
    "ignores-x-float32": "refused, HawkError: kernel 'ignores': argument 'x': expected dtype float64, got float32 — pass np.asarray(x, dtype=np.float64)",
    "ignores-x-fortran": "refused, HawkError: kernel 'ignores': 2 arguments failed validation:\n  - argument 'x': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(x)\n  - array 'x' is declared 1 component(s) wide, so at n=64 its array is (64,); got (2, 64); pass a slice of 64 samples",
    "ignores-x-int64": "refused, HawkError: kernel 'ignores': argument 'x': expected dtype float64, got int64 — pass np.asarray(x, dtype=np.float64)",
    "ignores-x-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "ignores-x-marked": "accepted",
    "ignores-x-number": "refused, HawkError: hawk.run: 'x' is one sample (shape ()) but 'out' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, x)",
    "ignores-x-readonly": "accepted",
    "ignores-x-short": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('out', 64), ('x', 63)] — pass n_samples= explicitly to say which is right",
    "ignores-x-strided": "refused, HawkError: kernel 'ignores': argument 'x': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(x)",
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
    "peak-missing": "refused, HawkError: hawk.run: no bound PER-SAMPLE array to read the sample count from (arg_spec carries none of ('plane_in', 'terminated', 'mutable', 'out') bound in arrays) — a lookup/wide_in/plane_out array's own length is a runtime quantity unrelated to n_samples and never votes; pass n_samples= explicitly",
    "peak-run": "accepted =1.0",
    "peak-stray": "refused, HawkError: kernel 'peak': ['stray'] are not arrays it declares (declared: ['hi', 'x'])",
    "peak-x-0d": "accepted",
    "peak-x-2d": "refused, HawkError: kernel 'peak': array 'x' is declared 1 component(s) wide, so at n=64 its array is (64,); got (1, 64); pass a slice of 64 samples",
    "peak-x-empty": "accepted",
    "peak-x-float32": "refused, HawkError: kernel 'peak': argument 'x': expected dtype float64, got float32 — pass np.asarray(x, dtype=np.float64)",
    "peak-x-fortran": "refused, HawkError: kernel 'peak': 2 arguments failed validation:\n  - argument 'x': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(x)\n  - array 'x' is declared 1 component(s) wide, so at n=64 its array is (64,); got (2, 64); pass a slice of 64 samples",
    "peak-x-int64": "refused, HawkError: kernel 'peak': argument 'x': expected dtype float64, got int64 — pass np.asarray(x, dtype=np.float64)",
    "peak-x-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "peak-x-marked": "accepted",
    "peak-x-number": "accepted",
    "peak-x-readonly": "accepted",
    "peak-x-short": "accepted",
    "peak-x-strided": "refused, HawkError: kernel 'peak': argument 'x': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(x)",
    "peak-x-subclass": "accepted",
    "ranked-bind": "accepted",
    "ranked-missing": "refused, HawkError: kernel 'ranked': argument 'x': this kernel declares a 'plane_in' slot for it, but no value was bound",
    "ranked-place-0d": "refused, HawkError: hawk.run: 'place' is one sample (shape ()) but 'size' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, place)",
    "ranked-place-2d": "refused, HawkError: kernel 'ranked': array 'place' is declared 1 component(s) wide, so at n=64 its array is (64,); got (1, 64); pass a slice of 64 samples",
    "ranked-place-empty": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('place', 0), ('size', 64), ('x', 64), ('y', 64)] — pass n_samples= explicitly to say which is right",
    "ranked-place-float32": "refused, HawkError: kernel 'ranked': argument 'place': expected dtype int32, got float32 — pass np.asarray(place, dtype=np.int32)",
    "ranked-place-fortran": "refused, HawkError: kernel 'ranked': 2 arguments failed validation:\n  - argument 'place': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(place)\n  - array 'place' is declared 1 component(s) wide, so at n=64 its array is (64,); got (2, 64); pass a slice of 64 samples",
    "ranked-place-int64": "refused, HawkError: kernel 'ranked': argument 'place': expected dtype int32, got int64 — pass np.asarray(place, dtype=np.int32)",
    "ranked-place-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "ranked-place-marked": "accepted",
    "ranked-place-number": "refused, HawkError: hawk.run: argument 'place' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(place))",
    "ranked-place-readonly": "refused, HawkError: kernel 'ranked': argument 'place': role 'mutable' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(place) rather than a read-only view",
    "ranked-place-short": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('place', 63), ('size', 64), ('x', 64), ('y', 64)] — pass n_samples= explicitly to say which is right",
    "ranked-place-strided": "refused, HawkError: kernel 'ranked': argument 'place': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(place)",
    "ranked-place-subclass": "accepted",
    "ranked-run": "accepted place=224.0 size=512.0 y=64.0",
    "ranked-scratch-given": "refused, HawkError: slot 4 ('group_scratch_t') is a companion or compensation plane: eagle makes it, do not pass it",
    "ranked-size-0d": "refused, HawkError: hawk.run: 'size' is one sample (shape ()) but 'place' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, size)",
    "ranked-size-2d": "refused, HawkError: kernel 'ranked': array 'size' is declared 1 component(s) wide, so at n=64 its array is (64,); got (1, 64); pass a slice of 64 samples",
    "ranked-size-empty": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('place', 64), ('size', 0), ('x', 64), ('y', 64)] — pass n_samples= explicitly to say which is right",
    "ranked-size-float32": "refused, HawkError: kernel 'ranked': argument 'size': expected dtype int32, got float32 — pass np.asarray(size, dtype=np.int32)",
    "ranked-size-fortran": "refused, HawkError: kernel 'ranked': 2 arguments failed validation:\n  - argument 'size': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(size)\n  - array 'size' is declared 1 component(s) wide, so at n=64 its array is (64,); got (2, 64); pass a slice of 64 samples",
    "ranked-size-int64": "refused, HawkError: kernel 'ranked': argument 'size': expected dtype int32, got int64 — pass np.asarray(size, dtype=np.int32)",
    "ranked-size-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "ranked-size-marked": "accepted",
    "ranked-size-number": "refused, HawkError: hawk.run: argument 'size' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(size))",
    "ranked-size-readonly": "refused, HawkError: kernel 'ranked': argument 'size': role 'mutable' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(size) rather than a read-only view",
    "ranked-size-short": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('place', 64), ('size', 63), ('x', 64), ('y', 64)] — pass n_samples= explicitly to say which is right",
    "ranked-size-strided": "refused, HawkError: kernel 'ranked': argument 'size': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(size)",
    "ranked-size-subclass": "accepted",
    "ranked-stray": "refused, HawkError: kernel 'ranked': ['stray'] are not arrays it declares (declared: ['group_scratch_t', 'place', 'size', 'x', 'y'])",
    "ranked-x-0d": "refused, HawkError: hawk.run: 'x' is one sample (shape ()) but 'place' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, x)",
    "ranked-x-2d": "refused, HawkError: kernel 'ranked': array 'x' is declared 1 component(s) wide, so at n=64 its array is (64,); got (1, 64); pass a slice of 64 samples",
    "ranked-x-empty": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('place', 64), ('size', 64), ('x', 0), ('y', 64)] — pass n_samples= explicitly to say which is right",
    "ranked-x-float32": "refused, HawkError: kernel 'ranked': argument 'x': expected dtype float64, got float32 — pass np.asarray(x, dtype=np.float64)",
    "ranked-x-fortran": "refused, HawkError: kernel 'ranked': 2 arguments failed validation:\n  - argument 'x': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(x)\n  - array 'x' is declared 1 component(s) wide, so at n=64 its array is (64,); got (2, 64); pass a slice of 64 samples",
    "ranked-x-int64": "refused, HawkError: kernel 'ranked': argument 'x': expected dtype float64, got int64 — pass np.asarray(x, dtype=np.float64)",
    "ranked-x-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "ranked-x-marked": "accepted",
    "ranked-x-number": "refused, HawkError: hawk.run: 'x' is one sample (shape ()) but 'place' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, x)",
    "ranked-x-readonly": "accepted",
    "ranked-x-short": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('place', 64), ('size', 64), ('x', 63), ('y', 64)] — pass n_samples= explicitly to say which is right",
    "ranked-x-strided": "refused, HawkError: kernel 'ranked': argument 'x': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(x)",
    "ranked-x-subclass": "accepted",
    "ranked-y-0d": "refused, HawkError: hawk.run: 'y' is one sample (shape ()) but 'place' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, y)",
    "ranked-y-2d": "refused, HawkError: kernel 'ranked': array 'y' is declared 1 component(s) wide, so at n=64 its array is (64,); got (1, 64); pass a slice of 64 samples",
    "ranked-y-empty": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('place', 64), ('size', 64), ('x', 64), ('y', 0)] — pass n_samples= explicitly to say which is right",
    "ranked-y-float32": "refused, HawkError: kernel 'ranked': argument 'y': expected dtype float64, got float32 — pass np.asarray(y, dtype=np.float64)",
    "ranked-y-fortran": "refused, HawkError: kernel 'ranked': 2 arguments failed validation:\n  - argument 'y': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(y)\n  - array 'y' is declared 1 component(s) wide, so at n=64 its array is (64,); got (2, 64); pass a slice of 64 samples",
    "ranked-y-int64": "refused, HawkError: kernel 'ranked': argument 'y': expected dtype float64, got int64 — pass np.asarray(y, dtype=np.float64)",
    "ranked-y-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "ranked-y-marked": "accepted",
    "ranked-y-number": "refused, HawkError: hawk.run: argument 'y' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(y))",
    "ranked-y-readonly": "refused, HawkError: kernel 'ranked': argument 'y': role 'mutable' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(y) rather than a read-only view",
    "ranked-y-short": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('place', 64), ('size', 64), ('x', 64), ('y', 63)] — pass n_samples= explicitly to say which is right",
    "ranked-y-strided": "refused, HawkError: kernel 'ranked': argument 'y': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(y)",
    "ranked-y-subclass": "accepted",
    "six-a-0d": "refused, HawkError: hawk.run: 'a' is one sample (shape ()) but 'x' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, a)",
    "six-a-2d": "refused, HawkError: kernel 'six': array 'a' is declared 1 component(s) wide, so at n=64 its array is (64,); got (1, 64); pass a slice of 64 samples",
    "six-a-empty": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('a', 0), ('b', 64), ('c', 64), ('x', 64), ('y', 64), ('z', 64)] — pass n_samples= explicitly to say which is right",
    "six-a-float32": "refused, HawkError: kernel 'six': argument 'a': expected dtype float64, got float32 — pass np.asarray(a, dtype=np.float64)",
    "six-a-fortran": "refused, HawkError: kernel 'six': 2 arguments failed validation:\n  - argument 'a': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(a)\n  - array 'a' is declared 1 component(s) wide, so at n=64 its array is (64,); got (2, 64); pass a slice of 64 samples",
    "six-a-int64": "refused, HawkError: kernel 'six': argument 'a': expected dtype float64, got int64 — pass np.asarray(a, dtype=np.float64)",
    "six-a-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "six-a-marked": "accepted",
    "six-a-number": "refused, HawkError: hawk.run: 'a' is one sample (shape ()) but 'x' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, a)",
    "six-a-readonly": "accepted",
    "six-a-short": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('a', 63), ('b', 64), ('c', 64), ('x', 64), ('y', 64), ('z', 64)] — pass n_samples= explicitly to say which is right",
    "six-a-strided": "refused, HawkError: kernel 'six': argument 'a': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(a)",
    "six-a-subclass": "accepted",
    "six-b-0d": "refused, HawkError: hawk.run: 'b' is one sample (shape ()) but 'x' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, b)",
    "six-b-2d": "refused, HawkError: kernel 'six': array 'b' is declared 1 component(s) wide, so at n=64 its array is (64,); got (1, 64); pass a slice of 64 samples",
    "six-b-empty": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('a', 64), ('b', 0), ('c', 64), ('x', 64), ('y', 64), ('z', 64)] — pass n_samples= explicitly to say which is right",
    "six-b-float32": "refused, HawkError: kernel 'six': argument 'b': expected dtype float64, got float32 — pass np.asarray(b, dtype=np.float64)",
    "six-b-fortran": "refused, HawkError: kernel 'six': 2 arguments failed validation:\n  - argument 'b': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(b)\n  - array 'b' is declared 1 component(s) wide, so at n=64 its array is (64,); got (2, 64); pass a slice of 64 samples",
    "six-b-int64": "refused, HawkError: kernel 'six': argument 'b': expected dtype float64, got int64 — pass np.asarray(b, dtype=np.float64)",
    "six-b-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "six-b-marked": "accepted",
    "six-b-number": "refused, HawkError: hawk.run: 'b' is one sample (shape ()) but 'x' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, b)",
    "six-b-readonly": "accepted",
    "six-b-short": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('a', 64), ('b', 63), ('c', 64), ('x', 64), ('y', 64), ('z', 64)] — pass n_samples= explicitly to say which is right",
    "six-b-strided": "refused, HawkError: kernel 'six': argument 'b': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(b)",
    "six-b-subclass": "accepted",
    "six-bind": "accepted",
    "six-c-0d": "refused, HawkError: hawk.run: 'c' is one sample (shape ()) but 'x' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, c)",
    "six-c-2d": "refused, HawkError: kernel 'six': array 'c' is declared 1 component(s) wide, so at n=64 its array is (64,); got (1, 64); pass a slice of 64 samples",
    "six-c-empty": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('a', 64), ('b', 64), ('c', 0), ('x', 64), ('y', 64), ('z', 64)] — pass n_samples= explicitly to say which is right",
    "six-c-float32": "refused, HawkError: kernel 'six': argument 'c': expected dtype float64, got float32 — pass np.asarray(c, dtype=np.float64)",
    "six-c-fortran": "refused, HawkError: kernel 'six': 2 arguments failed validation:\n  - argument 'c': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(c)\n  - array 'c' is declared 1 component(s) wide, so at n=64 its array is (64,); got (2, 64); pass a slice of 64 samples",
    "six-c-int64": "refused, HawkError: kernel 'six': argument 'c': expected dtype float64, got int64 — pass np.asarray(c, dtype=np.float64)",
    "six-c-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "six-c-marked": "accepted",
    "six-c-number": "refused, HawkError: hawk.run: 'c' is one sample (shape ()) but 'x' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, c)",
    "six-c-readonly": "accepted",
    "six-c-short": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('a', 64), ('b', 64), ('c', 63), ('x', 64), ('y', 64), ('z', 64)] — pass n_samples= explicitly to say which is right",
    "six-c-strided": "refused, HawkError: kernel 'six': argument 'c': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(c)",
    "six-c-subclass": "accepted",
    "six-layout": "accepted",
    "six-missing": "refused, HawkError: kernel 'six': argument 'a': this kernel declares a 'plane_in' slot for it, but no value was bound",
    "six-n-stated": "accepted",
    "six-n-wrong": "refused, HawkError: kernel 'six': 6 arguments failed validation:\n  - array 'x' is declared 1 component(s) wide, so at n=63 its array is (63,); got (64,); pass a slice of 63 samples\n  - array 'y' is declared 1 component(s) wide, so at n=63 its array is (63,); got (64,); pass a slice of 63 samples\n  - array 'z' is declared 1 component(s) wide, so at n=63 its array is (63,); got (64,); pass a slice of 63 samples\n  - array 'a' is declared 1 component(s) wide, so at n=63 its array is (63,); got (64,); pass a slice of 63 samples\n  - array 'b' is declared 1 component(s) wide, so at n=63 its array is (63,); got (64,); pass a slice of 63 samples\n  - array 'c' is declared 1 component(s) wide, so at n=63 its array is (63,); got (64,); pass a slice of 63 samples",
    "six-outputs-left-out": "accepted x=127.99999999999999 y=245.50264550264552 z=-128.0",
    "six-run": "accepted x=127.99999999999999 y=245.50264550264552 z=-128.0",
    "six-stray": "refused, HawkError: kernel 'six': ['stray'] are not arrays it declares (declared: ['a', 'b', 'c', 'x', 'y', 'z'])",
    "six-x-0d": "refused, HawkError: hawk.run: 'x' is one sample (shape ()) but 'y' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, x)",
    "six-x-2d": "refused, HawkError: kernel 'six': array 'x' is declared 1 component(s) wide, so at n=64 its array is (64,); got (1, 64); pass a slice of 64 samples",
    "six-x-empty": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('a', 64), ('b', 64), ('c', 64), ('x', 0), ('y', 64), ('z', 64)] — pass n_samples= explicitly to say which is right",
    "six-x-float32": "refused, HawkError: kernel 'six': argument 'x': expected dtype float64, got float32 — pass np.asarray(x, dtype=np.float64)",
    "six-x-fortran": "refused, HawkError: kernel 'six': 2 arguments failed validation:\n  - argument 'x': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(x)\n  - array 'x' is declared 1 component(s) wide, so at n=64 its array is (64,); got (2, 64); pass a slice of 64 samples",
    "six-x-int64": "refused, HawkError: kernel 'six': argument 'x': expected dtype float64, got int64 — pass np.asarray(x, dtype=np.float64)",
    "six-x-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "six-x-marked": "accepted",
    "six-x-number": "refused, HawkError: hawk.run: argument 'x' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(x))",
    "six-x-readonly": "refused, HawkError: kernel 'six': argument 'x': role 'mutable' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(x) rather than a read-only view",
    "six-x-short": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('a', 64), ('b', 64), ('c', 64), ('x', 63), ('y', 64), ('z', 64)] — pass n_samples= explicitly to say which is right",
    "six-x-strided": "refused, HawkError: kernel 'six': argument 'x': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(x)",
    "six-x-subclass": "accepted",
    "six-y-0d": "refused, HawkError: hawk.run: 'y' is one sample (shape ()) but 'x' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, y)",
    "six-y-2d": "refused, HawkError: kernel 'six': array 'y' is declared 1 component(s) wide, so at n=64 its array is (64,); got (1, 64); pass a slice of 64 samples",
    "six-y-empty": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('a', 64), ('b', 64), ('c', 64), ('x', 64), ('y', 0), ('z', 64)] — pass n_samples= explicitly to say which is right",
    "six-y-float32": "refused, HawkError: kernel 'six': argument 'y': expected dtype float64, got float32 — pass np.asarray(y, dtype=np.float64)",
    "six-y-fortran": "refused, HawkError: kernel 'six': 2 arguments failed validation:\n  - argument 'y': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(y)\n  - array 'y' is declared 1 component(s) wide, so at n=64 its array is (64,); got (2, 64); pass a slice of 64 samples",
    "six-y-int64": "refused, HawkError: kernel 'six': argument 'y': expected dtype float64, got int64 — pass np.asarray(y, dtype=np.float64)",
    "six-y-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "six-y-marked": "accepted",
    "six-y-number": "refused, HawkError: hawk.run: argument 'y' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(y))",
    "six-y-readonly": "refused, HawkError: kernel 'six': argument 'y': role 'mutable' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(y) rather than a read-only view",
    "six-y-short": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('a', 64), ('b', 64), ('c', 64), ('x', 64), ('y', 63), ('z', 64)] — pass n_samples= explicitly to say which is right",
    "six-y-strided": "refused, HawkError: kernel 'six': argument 'y': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(y)",
    "six-y-subclass": "accepted",
    "six-z-0d": "refused, HawkError: hawk.run: 'z' is one sample (shape ()) but 'x' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, z)",
    "six-z-2d": "refused, HawkError: kernel 'six': array 'z' is declared 1 component(s) wide, so at n=64 its array is (64,); got (1, 64); pass a slice of 64 samples",
    "six-z-empty": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('a', 64), ('b', 64), ('c', 64), ('x', 64), ('y', 64), ('z', 0)] — pass n_samples= explicitly to say which is right",
    "six-z-float32": "refused, HawkError: kernel 'six': argument 'z': expected dtype float64, got float32 — pass np.asarray(z, dtype=np.float64)",
    "six-z-fortran": "refused, HawkError: kernel 'six': 2 arguments failed validation:\n  - argument 'z': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(z)\n  - array 'z' is declared 1 component(s) wide, so at n=64 its array is (64,); got (2, 64); pass a slice of 64 samples",
    "six-z-int64": "refused, HawkError: kernel 'six': argument 'z': expected dtype float64, got int64 — pass np.asarray(z, dtype=np.float64)",
    "six-z-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "six-z-marked": "accepted",
    "six-z-number": "refused, HawkError: hawk.run: argument 'z' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(z))",
    "six-z-readonly": "refused, HawkError: kernel 'six': argument 'z': role 'mutable' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(z) rather than a read-only view",
    "six-z-short": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('a', 64), ('b', 64), ('c', 64), ('x', 64), ('y', 64), ('z', 63)] — pass n_samples= explicitly to say which is right",
    "six-z-strided": "refused, HawkError: kernel 'six': argument 'z': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(z)",
    "six-z-subclass": "accepted",
    "switched-a-0d": "refused, HawkError: hawk.run: 'a' is one sample (shape ()) but 'y' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, a)",
    "switched-a-2d": "refused, HawkError: kernel 'switched': array 'a' is declared 1 component(s) wide, so at n=64 its array is (64,); got (1, 64); pass a slice of 64 samples",
    "switched-a-empty": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('a', 0), ('k', 64), ('x', 64), ('y', 64)] — pass n_samples= explicitly to say which is right",
    "switched-a-float32": "refused, HawkError: kernel 'switched': argument 'a': expected dtype float64, got float32 — pass np.asarray(a, dtype=np.float64)",
    "switched-a-fortran": "refused, HawkError: kernel 'switched': 2 arguments failed validation:\n  - argument 'a': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(a)\n  - array 'a' is declared 1 component(s) wide, so at n=64 its array is (64,); got (2, 64); pass a slice of 64 samples",
    "switched-a-int64": "refused, HawkError: kernel 'switched': argument 'a': expected dtype float64, got int64 — pass np.asarray(a, dtype=np.float64)",
    "switched-a-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "switched-a-marked": "accepted",
    "switched-a-number": "refused, HawkError: hawk.run: 'a' is one sample (shape ()) but 'y' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, a)",
    "switched-a-readonly": "accepted",
    "switched-a-short": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('a', 63), ('k', 64), ('x', 64), ('y', 64)] — pass n_samples= explicitly to say which is right",
    "switched-a-strided": "refused, HawkError: kernel 'switched': argument 'a': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(a)",
    "switched-a-subclass": "accepted",
    "switched-bind": "accepted",
    "switched-k-0d": "refused, HawkError: hawk.run: 'k' is one sample (shape ()) but 'y' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, k)",
    "switched-k-2d": "refused, HawkError: kernel 'switched': array 'k' is declared 1 component(s) wide, so at n=64 its array is (64,); got (1, 64); pass a slice of 64 samples",
    "switched-k-empty": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('a', 64), ('k', 0), ('x', 64), ('y', 64)] — pass n_samples= explicitly to say which is right",
    "switched-k-float32": "refused, HawkError: kernel 'switched': argument 'k': expected dtype int32, got float32 — pass np.asarray(k, dtype=np.int32)",
    "switched-k-fortran": "refused, HawkError: kernel 'switched': 2 arguments failed validation:\n  - argument 'k': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(k)\n  - array 'k' is declared 1 component(s) wide, so at n=64 its array is (64,); got (2, 64); pass a slice of 64 samples",
    "switched-k-int64": "refused, HawkError: kernel 'switched': argument 'k': expected dtype int32, got int64 — pass np.asarray(k, dtype=np.int32)",
    "switched-k-int64-bind": "refused, HawkError: kernel 'switched': argument 'k': expected dtype int32, got int64 — pass np.asarray(k, dtype=np.int32)",
    "switched-k-int64-run": "accepted =61.46724707926994",
    "switched-k-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "switched-k-marked": "accepted",
    "switched-k-number": "refused, HawkError: argument 'k': the Python float 1.5 does not fit the array's dtype int32",
    "switched-k-readonly": "accepted",
    "switched-k-short": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('a', 64), ('k', 63), ('x', 64), ('y', 64)] — pass n_samples= explicitly to say which is right",
    "switched-k-strided": "refused, HawkError: kernel 'switched': argument 'k': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(k)",
    "switched-k-subclass": "accepted",
    "switched-missing": "refused, HawkError: kernel 'switched': argument 'k': this kernel declares a 'plane_in' slot for it, but no value was bound",
    "switched-run": "accepted =61.46724707926994",
    "switched-stray": "refused, HawkError: kernel 'switched': ['stray'] are not arrays it declares (declared: ['a', 'k', 'x', 'y'])",
    "switched-x-0d": "refused, HawkError: hawk.run: 'x' is one sample (shape ()) but 'y' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, x)",
    "switched-x-2d": "refused, HawkError: kernel 'switched': array 'x' is declared 1 component(s) wide, so at n=64 its array is (64,); got (1, 64); pass a slice of 64 samples",
    "switched-x-empty": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('a', 64), ('k', 64), ('x', 0), ('y', 64)] — pass n_samples= explicitly to say which is right",
    "switched-x-float32": "refused, HawkError: kernel 'switched': argument 'x': expected dtype float64, got float32 — pass np.asarray(x, dtype=np.float64)",
    "switched-x-fortran": "refused, HawkError: kernel 'switched': 2 arguments failed validation:\n  - argument 'x': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(x)\n  - array 'x' is declared 1 component(s) wide, so at n=64 its array is (64,); got (2, 64); pass a slice of 64 samples",
    "switched-x-int64": "refused, HawkError: kernel 'switched': argument 'x': expected dtype float64, got int64 — pass np.asarray(x, dtype=np.float64)",
    "switched-x-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "switched-x-marked": "accepted",
    "switched-x-number": "refused, HawkError: hawk.run: 'x' is one sample (shape ()) but 'y' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, x)",
    "switched-x-readonly": "accepted",
    "switched-x-short": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('a', 64), ('k', 64), ('x', 63), ('y', 64)] — pass n_samples= explicitly to say which is right",
    "switched-x-strided": "refused, HawkError: kernel 'switched': argument 'x': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(x)",
    "switched-x-subclass": "accepted",
    "switched-y-0d": "refused, HawkError: hawk.run: 'y' is one sample (shape ()) but 'a' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, y)",
    "switched-y-2d": "refused, HawkError: kernel 'switched': array 'y' is declared 1 component(s) wide, so at n=64 its array is (64,); got (1, 64); pass a slice of 64 samples",
    "switched-y-empty": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('a', 64), ('k', 64), ('x', 64), ('y', 0)] — pass n_samples= explicitly to say which is right",
    "switched-y-float32": "refused, HawkError: kernel 'switched': argument 'y': expected dtype float64, got float32 — pass np.asarray(y, dtype=np.float64)",
    "switched-y-fortran": "refused, HawkError: kernel 'switched': 2 arguments failed validation:\n  - argument 'y': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(y)\n  - array 'y' is declared 1 component(s) wide, so at n=64 its array is (64,); got (2, 64); pass a slice of 64 samples",
    "switched-y-int64": "refused, HawkError: kernel 'switched': argument 'y': expected dtype float64, got int64 — pass np.asarray(y, dtype=np.float64)",
    "switched-y-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "switched-y-marked": "accepted",
    "switched-y-number": "refused, HawkError: hawk.run: argument 'y' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(y))",
    "switched-y-readonly": "refused, HawkError: kernel 'switched': argument 'y': role 'mutable' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(y) rather than a read-only view",
    "switched-y-short": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('a', 64), ('k', 64), ('x', 64), ('y', 63)] — pass n_samples= explicitly to say which is right",
    "switched-y-strided": "refused, HawkError: kernel 'switched': argument 'y': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(y)",
    "switched-y-subclass": "accepted",
    "totals-bind": "accepted",
    "totals-missing": "refused, HawkError: hawk.run: no bound PER-SAMPLE array to read the sample count from (arg_spec carries none of ('plane_in', 'terminated', 'mutable', 'out') bound in arrays) — a lookup/wide_in/plane_out array's own length is a runtime quantity unrelated to n_samples and never votes; pass n_samples= explicitly",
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
    "totals-stray": "refused, HawkError: kernel 'totals': ['stray'] are not arrays it declares (declared: ['s', 's_0', 's_0_comp', 's_1', 's_1_comp', 'v'])",
    "totals-v-0d": "refused, HawkError: kernel 'totals': array 'v' is declared 2 component(s) wide, so at n=0 its array is (2, 0); got (); pass a slice of 0 samples",
    "totals-v-2d": "refused, HawkError: kernel 'totals': array 'v' is declared 2 component(s) wide, so at n=128 its array is (2, 128); got (128,); pass a slice of 128 samples",
    "totals-v-empty": "refused, HawkError: slot 4 ('v'): the plane is not contiguous",
    "totals-v-float32": "refused, HawkError: kernel 'totals': argument 'v': expected dtype float64, got float32 — pass np.asarray(v, dtype=np.float64)",
    "totals-v-fortran": "refused, HawkError: kernel 'totals': 2 arguments failed validation:\n  - argument 'v': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(v)\n  - array 'v' is declared 2 component(s) wide, so at n=64 its array is (2, 64); got (2, 2, 64); pass a slice of 64 samples",
    "totals-v-int64": "refused, HawkError: kernel 'totals': argument 'v': expected dtype float64, got int64 — pass np.asarray(v, dtype=np.float64)",
    "totals-v-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "totals-v-marked": "accepted",
    "totals-v-number": "refused, HawkError: hawk.run: argument 'v' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(v))",
    "totals-v-readonly": "accepted",
    "totals-v-short": "refused, HawkError: kernel 'totals': argument 'v': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(v)",
    "totals-v-strided": "refused, HawkError: kernel 'totals': argument 'v': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(v)",
    "totals-v-subclass": "accepted",
    "gridded-bind": "accepted",
    "gridded-by-label": "accepted",
    "gridded-by-label-run": "accepted =288.0",
    "gridded-deployed-bind": "accepted",
    "gridded-deployed-column": "accepted",
    "gridded-deployed-exact": "accepted",
    "gridded-deployed-float32": "refused, HawkError: kernel 'gridded': argument 'x': expected dtype float64, got float32 — pass np.asarray(x, dtype=np.float64)",
    "gridded-deployed-mismatched": "refused, HawkError: gridded: argument 'x' has shape (3, 8), which does not broadcast against (row, 8): a read-only per-sample input may be a scalar, have axes of size 1, or have fewer axes (right-aligned, as in NumPy)",
    "gridded-deployed-number": "accepted =416.0",
    "gridded-deployed-output-broadcast": "accepted",
    "gridded-deployed-row": "accepted",
    "gridded-deployed-run": "accepted =288.0",
    "gridded-deployed-too-wide": "refused, HawkError: gridded: argument 'x' has shape (1, 9), which does not broadcast against (row, 8): a read-only per-sample input may be a scalar, have axes of size 1, or have fewer axes (right-aligned, as in NumPy)",
    "gridded-fortran": 'refused, HawkError: hawk.run: Grid["row", "col":8]: sample-shaped argument \'x\' (shape (8, 8)) must be C-contiguous to bind without a copy — pass np.ascontiguousarray(x)',
    "gridded-label-disagrees": 'refused, HawkError: hawk.run: Grid["row", "col":8]: row=9 gives 72 samples, but the sample-shaped arrays bound hold 64',
    "gridded-label-static": 'refused, HawkError: hawk.run: Grid["row", "col":8]: the axis \'col\' is static (8); drop col=',
    "gridded-label-text": 'refused, HawkError: hawk.run: Grid["row", "col":8]: row= is the extent of the first axis, a positive int; got \'8\'',
    "gridded-missing": "refused, HawkError: kernel 'gridded': argument 'x': this kernel declares a 'plane_in' slot for it, but no value was bound",
    "gridded-n-stated": 'refused, HawkError: hawk.run: Grid["row", "col":8] takes its extent by label, not as a total: pass row=<extent of \'row\'> instead of n=/n_samples=',
    "gridded-no-extent-run": "refused, HawkError: hawk.run: Grid[\"row\", \"col\":8] has a runtime first axis 'row' and this launch binds no per-sample array to read it from; pass row=<extent of 'row'> (a Table's or buffer's length is never the sample count)",
    "gridded-run": "accepted =288.0",
    "gridded-shape-contradicts": 'refused, HawkError: hawk.run: Grid["row", "col":8]: argument \'x\' has shape (8, 9), which does not broadcast against (row, 8): a read-only per-sample input may be a scalar, have axes of size 1, or have fewer axes (right-aligned, as in NumPy)',
    "gridded-shapes-disagree": 'refused, HawkError: hawk.run: Grid["row", "col":8]: sample-shaped arguments disagree on the sample shape: (9, 8) vs (8, 8) (\'x\')',
    "gridded-stray": "refused, HawkError: kernel 'gridded': ['stray'] are not arrays it declares (declared: ['x', 'y'])",
    "gridded-x-0d": "refused, HawkError: gridded: argument 'x' has shape (), which broadcasts against (row, 8) along [] only; this plan was made from a loaded artifact, which reads it per sample; deploy the kernel (hawk.deploy) to bind it as given",
    "gridded-x-2d": "accepted",
    "gridded-x-empty": 'refused, HawkError: hawk.run: Grid["row", "col":8]: argument \'x\' has shape (8, 0), which does not broadcast against (row, 8): a read-only per-sample input may be a scalar, have axes of size 1, or have fewer axes (right-aligned, as in NumPy)',
    "gridded-x-float32": "refused, HawkError: kernel 'gridded': argument 'x': expected dtype float64, got float32 — pass np.asarray(x, dtype=np.float64)",
    "gridded-x-fortran": 'refused, HawkError: hawk.run: Grid["row", "col":8]: argument \'x\' has shape (2, 8, 8), which does not broadcast against (row, 8): a read-only per-sample input may be a scalar, have axes of size 1, or have fewer axes (right-aligned, as in NumPy)',
    "gridded-x-int64": "refused, HawkError: kernel 'gridded': argument 'x': expected dtype float64, got int64 — pass np.asarray(x, dtype=np.float64)",
    "gridded-x-list": "refused, HawkError: kernel 'gridded': argument 'x': expected an array (a numpy array or anything that exports DLPack), got list, a plain buffer — wrap it in numpy.asarray(x, ...)",
    "gridded-x-marked": "refused, HawkError: kernel 'gridded': array 'x' is declared 1 component(s) wide, so at n=64 its array is (64,); got (8, 8); pass a slice of 64 samples",
    "gridded-x-number": "refused, HawkError: gridded: argument 'x' has shape (), which broadcasts against (row, 8) along [] only; this plan was made from a loaded artifact, which reads it per sample; deploy the kernel (hawk.deploy) to bind it as given",
    "gridded-x-readonly": "accepted",
    "gridded-x-short": 'refused, HawkError: hawk.run: Grid["row", "col":8]: argument \'x\' has shape (8, 7), which does not broadcast against (row, 8): a read-only per-sample input may be a scalar, have axes of size 1, or have fewer axes (right-aligned, as in NumPy)',
    "gridded-x-strided": 'refused, HawkError: hawk.run: Grid["row", "col":8]: sample-shaped argument \'x\' (shape (8, 8)) must be C-contiguous to bind without a copy — pass np.ascontiguousarray(x)',
    "gridded-x-subclass": "accepted",
    "gridded-y-0d": 'refused, HawkError: hawk.run: Grid["row", "col":8]: argument \'y\' has shape (), but it is written per sample and takes the exact shape (row, 8); only a read-only per-sample input broadcasts',
    "gridded-y-2d": "accepted",
    "gridded-y-empty": "refused, HawkError: hawk.run: Grid[\"row\", \"col\":8]: argument 'y' has shape (8, 0), which contradicts the declaration; expected (row, 8) (the static extents are part of the kernel, only 'row' is the caller's)",
    "gridded-y-float32": "refused, HawkError: kernel 'gridded': argument 'y': expected dtype float64, got float32 — pass np.asarray(y, dtype=np.float64)",
    "gridded-y-fortran": "refused, HawkError: kernel 'gridded': 2 arguments failed validation:\n  - argument 'y': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(y)\n  - array 'y' is declared 1 component(s) wide, so at n=64 its array is (64,); got (2, 8, 8); pass a slice of 64 samples",
    "gridded-y-int64": "refused, HawkError: kernel 'gridded': argument 'y': expected dtype float64, got int64 — pass np.asarray(y, dtype=np.float64)",
    "gridded-y-list": "refused, HawkError: kernel 'gridded': argument 'y': expected an array (a numpy array or anything that exports DLPack), got list, a plain buffer — wrap it in numpy.asarray(y, ...)",
    "gridded-y-marked": "refused, HawkError: kernel 'gridded': array 'y' is declared 1 component(s) wide, so at n=64 its array is (64,); got (8, 8); pass a slice of 64 samples",
    "gridded-y-number": 'refused, HawkError: hawk.run: Grid["row", "col":8]: argument \'y\' has shape (), but it is written per sample and takes the exact shape (row, 8); only a read-only per-sample input broadcasts',
    "gridded-y-readonly": "refused, HawkError: kernel 'gridded': argument 'y': role 'mutable' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(y) rather than a read-only view",
    "gridded-y-short": "refused, HawkError: hawk.run: Grid[\"row\", \"col\":8]: argument 'y' has shape (8, 7), which contradicts the declaration; expected (row, 8) (the static extents are part of the kernel, only 'row' is the caller's)",
    "gridded-y-strided": 'refused, HawkError: hawk.run: Grid["row", "col":8]: sample-shaped argument \'y\' (shape (8, 8)) must be C-contiguous to bind without a copy — pass np.ascontiguousarray(y)',
    "gridded-y-subclass": "accepted",
    "recorded-bind": "accepted",
    "recorded-expanded": "accepted",
    "recorded-field-missing": "refused, HawkError: kernel 'recorded': record 'p' declares the fields ['mass', 'pos']; the value lacks ['mass']",
    "recorded-field-short": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('p_mass', 63), ('p_pos', 64), ('y', 64)] — pass n_samples= explicitly to say which is right",
    "recorded-field-stray": "refused, HawkError: kernel 'recorded': record 'p' declares the fields ['mass', 'pos']; ['charge'] are not fields of it",
    "recorded-field-twice": "refused, HawkError: kernel 'recorded': 'p_mass' is given both by itself and as the field 'mass' of 'p'",
    "recorded-missing": "refused, HawkError: kernel 'recorded': 2 arguments failed validation:\n  - argument 'p_pos': this kernel declares a 'plane_in' slot for it, but no value was bound\n  - argument 'p_mass': this kernel declares a 'plane_in' slot for it, but no value was bound",
    "recorded-object": "accepted =26.540682414698164",
    "recorded-pos-float32": "refused, HawkError: kernel 'recorded': argument 'p_pos': expected dtype float64, got float32 — pass np.asarray(p_pos, dtype=np.float64)",
    "recorded-run": "accepted =26.540682414698164",
    "recorded-stray": "refused, HawkError: kernel 'recorded': ['stray'] are not arrays it declares (declared: ['p_mass', 'p_pos', 'y'])",
    "recorded-y-0d": "refused, HawkError: hawk.run: 'y' is one sample (shape ()) but 'p_pos' is a batch of 64 (shape (2, 64)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, y)",
    "recorded-y-2d": "refused, HawkError: kernel 'recorded': array 'y' is declared 1 component(s) wide, so at n=64 its array is (64,); got (1, 64); pass a slice of 64 samples",
    "recorded-y-empty": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('p_mass', 64), ('p_pos', 64), ('y', 0)] — pass n_samples= explicitly to say which is right",
    "recorded-y-float32": "refused, HawkError: kernel 'recorded': argument 'y': expected dtype float64, got float32 — pass np.asarray(y, dtype=np.float64)",
    "recorded-y-fortran": "refused, HawkError: kernel 'recorded': 2 arguments failed validation:\n  - argument 'y': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(y)\n  - array 'y' is declared 1 component(s) wide, so at n=64 its array is (64,); got (2, 64); pass a slice of 64 samples",
    "recorded-y-int64": "refused, HawkError: kernel 'recorded': argument 'y': expected dtype float64, got int64 — pass np.asarray(y, dtype=np.float64)",
    "recorded-y-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "recorded-y-marked": "accepted",
    "recorded-y-number": "refused, HawkError: hawk.run: argument 'y' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(y))",
    "recorded-y-readonly": "refused, HawkError: kernel 'recorded': argument 'y': role 'mutable' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(y) rather than a read-only view",
    "recorded-y-short": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('p_mass', 64), ('p_pos', 64), ('y', 63)] — pass n_samples= explicitly to say which is right",
    "recorded-y-strided": "refused, HawkError: kernel 'recorded': argument 'y': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(y)",
    "recorded-y-subclass": "accepted",
    "listed-active_count-0d": "refused, HawkError: slot 2 ('active_count'): a table needs at least one dimension",
    "listed-active_count-2d": "refused, HawkError: slot 2 ('active_count'): the index count is one cell, shape (1,)",
    "listed-active_count-empty": "refused, HawkError: slot 2 ('active_count'): the index count is one cell, shape (1,)",
    "listed-active_count-float32": "refused, HawkError: kernel 'listed': argument 'active_count': expected dtype uint32, got float32 — pass np.asarray(active_count, dtype=np.uint32)",
    "listed-active_count-fortran": "refused, HawkError: slot 2 ('active_count'): the index count is one cell, shape (1,)",
    "listed-active_count-int64": "refused, HawkError: kernel 'listed': argument 'active_count': expected dtype uint32, got int64 — pass np.asarray(active_count, dtype=np.uint32)",
    "listed-active_count-list": "refused, HawkError: kernel 'listed': argument 'active_count': expected an array (a numpy array or anything that exports DLPack), got list, a plain buffer — wrap it in numpy.asarray(active_count, ...)",
    "listed-active_count-marked": "accepted",
    "listed-active_count-number": "refused, HawkError: kernel 'listed': argument 'active_count' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(active_count))",
    "listed-active_count-readonly": "accepted",
    "listed-active_count-short": "refused, HawkError: slot 2 ('active_count'): the index count is one cell, shape (1,)",
    "listed-active_count-strided": "accepted",
    "listed-active_count-subclass": "accepted",
    "listed-active_map-0d": "refused, HawkError: slot 3 ('active_map'): a table needs at least one dimension",
    "listed-active_map-2d": "refused, HawkError: slot 3 ('active_map'): the index map is one dimension",
    "listed-active_map-empty": "accepted",
    "listed-active_map-float32": "refused, HawkError: kernel 'listed': argument 'active_map': expected dtype int32, got float32 — pass np.asarray(active_map, dtype=np.int32)",
    "listed-active_map-fortran": "refused, HawkError: kernel 'listed': argument 'active_map': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(active_map)",
    "listed-active_map-int64": "refused, HawkError: kernel 'listed': argument 'active_map': expected dtype int32, got int64 — pass np.asarray(active_map, dtype=np.int32)",
    "listed-active_map-list": "refused, HawkError: kernel 'listed': argument 'active_map': expected an array (a numpy array or anything that exports DLPack), got list, a plain buffer — wrap it in numpy.asarray(active_map, ...)",
    "listed-active_map-marked": "accepted",
    "listed-active_map-number": "refused, HawkError: kernel 'listed': argument 'active_map' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(active_map))",
    "listed-active_map-readonly": "accepted",
    "listed-active_map-short": "accepted",
    "listed-active_map-strided": "refused, HawkError: kernel 'listed': argument 'active_map': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(active_map)",
    "listed-active_map-subclass": "accepted",
    "listed-bind": "accepted",
    "listed-missing": "refused, HawkError: kernel 'listed': argument 'rate': this kernel declares a 'plane_in' slot for it, but no value was bound",
    "listed-rate-0d": "refused, HawkError: hawk.run: 'rate' is one sample (shape ()) but 'x' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, rate)",
    "listed-rate-2d": "refused, HawkError: kernel 'listed': array 'rate' is declared 1 component(s) wide, so at n=64 its array is (64,); got (1, 64); pass a slice of 64 samples",
    "listed-rate-empty": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('rate', 0), ('terminated', 64), ('x', 64)] — pass n_samples= explicitly to say which is right",
    "listed-rate-float32": "refused, HawkError: kernel 'listed': argument 'rate': expected dtype float64, got float32 — pass np.asarray(rate, dtype=np.float64)",
    "listed-rate-fortran": "refused, HawkError: kernel 'listed': 2 arguments failed validation:\n  - argument 'rate': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(rate)\n  - array 'rate' is declared 1 component(s) wide, so at n=64 its array is (64,); got (2, 64); pass a slice of 64 samples",
    "listed-rate-int64": "refused, HawkError: kernel 'listed': argument 'rate': expected dtype float64, got int64 — pass np.asarray(rate, dtype=np.float64)",
    "listed-rate-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "listed-rate-marked": "accepted",
    "listed-rate-number": "refused, HawkError: hawk.run: 'rate' is one sample (shape ()) but 'x' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, rate)",
    "listed-rate-readonly": "accepted",
    "listed-rate-short": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('rate', 63), ('terminated', 64), ('x', 64)] — pass n_samples= explicitly to say which is right",
    "listed-rate-strided": "refused, HawkError: kernel 'listed': argument 'rate': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(rate)",
    "listed-rate-subclass": "accepted",
    "listed-run": "accepted =1.8253968253968254",
    "listed-stray": "refused, HawkError: kernel 'listed': ['stray'] are not arrays it declares (declared: ['active_count', 'active_map', 'finished_count', 'goal', 'rate', 'terminated', 'x'])",
    "listed-terminated-0d": "refused, HawkError: hawk.run: 'terminated' is one sample (shape ()) but 'x' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, terminated)",
    "listed-terminated-2d": "refused, HawkError: kernel 'listed': array 'terminated' is declared 1 component(s) wide, so at n=64 its array is (64,); got (1, 64); pass a slice of 64 samples",
    "listed-terminated-empty": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('rate', 64), ('terminated', 0), ('x', 64)] — pass n_samples= explicitly to say which is right",
    "listed-terminated-float32": "refused, HawkError: kernel 'listed': argument 'terminated': expected dtype bool, got float32 — pass np.asarray(terminated, dtype=bool)",
    "listed-terminated-fortran": "refused, HawkError: kernel 'listed': 2 arguments failed validation:\n  - argument 'terminated': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(terminated)\n  - array 'terminated' is declared 1 component(s) wide, so at n=64 its array is (64,); got (2, 64); pass a slice of 64 samples",
    "listed-terminated-int64": "refused, HawkError: kernel 'listed': argument 'terminated': expected dtype bool, got int64 — pass np.asarray(terminated, dtype=bool)",
    "listed-terminated-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "listed-terminated-marked": "accepted",
    "listed-terminated-number": "refused, HawkError: hawk.run: argument 'terminated' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(terminated))",
    "listed-terminated-readonly": "refused, HawkError: slot 5 ('terminated'): a read-only plane in a written slot",
    "listed-terminated-short": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('rate', 64), ('terminated', 63), ('x', 64)] — pass n_samples= explicitly to say which is right",
    "listed-terminated-strided": "refused, HawkError: kernel 'listed': argument 'terminated': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(terminated)",
    "listed-terminated-subclass": "accepted",
    "listed-x-0d": "refused, HawkError: hawk.run: 'x' is one sample (shape ()) but 'rate' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, x)",
    "listed-x-2d": "refused, HawkError: kernel 'listed': array 'x' is declared 1 component(s) wide, so at n=64 its array is (64,); got (1, 64); pass a slice of 64 samples",
    "listed-x-empty": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('rate', 64), ('terminated', 64), ('x', 0)] — pass n_samples= explicitly to say which is right",
    "listed-x-float32": "refused, HawkError: kernel 'listed': argument 'x': expected dtype float64, got float32 — pass np.asarray(x, dtype=np.float64)",
    "listed-x-fortran": "refused, HawkError: kernel 'listed': 2 arguments failed validation:\n  - argument 'x': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(x)\n  - array 'x' is declared 1 component(s) wide, so at n=64 its array is (64,); got (2, 64); pass a slice of 64 samples",
    "listed-x-int64": "refused, HawkError: kernel 'listed': argument 'x': expected dtype float64, got int64 — pass np.asarray(x, dtype=np.float64)",
    "listed-x-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "listed-x-marked": "accepted",
    "listed-x-number": "refused, HawkError: hawk.run: argument 'x' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(x))",
    "listed-x-readonly": "refused, HawkError: kernel 'listed': argument 'x': role 'mutable' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(x) rather than a read-only view",
    "listed-x-short": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('rate', 64), ('terminated', 64), ('x', 63)] — pass n_samples= explicitly to say which is right",
    "listed-x-strided": "refused, HawkError: kernel 'listed': argument 'x': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(x)",
    "listed-x-subclass": "accepted",
    "rolled-bind": "accepted",
    "rolled-missing": "refused, HawkError: kernel 'rolled': argument 'x': this kernel declares a 'plane_in' slot for it, but no value was bound",
    "rolled-run": "accepted =992.0",
    "rolled-stray": "refused, HawkError: kernel 'rolled': ['stray'] are not arrays it declares (declared: ['group_scratch_t', 'x', 'y'])",
    "rolled-x-0d": "refused, HawkError: rolled: argument 'x' has shape (), which broadcasts against (4, 16) along [] only; this plan was made from a loaded artifact, which reads it per sample; deploy the kernel (hawk.deploy) to bind it as given",
    "rolled-x-2d": "accepted",
    "rolled-x-empty": 'refused, HawkError: hawk.run: Grid["row":4, "col":16]: argument \'x\' has shape (4, 0), which does not broadcast against (4, 16): a read-only per-sample input may be a scalar, have axes of size 1, or have fewer axes (right-aligned, as in NumPy)',
    "rolled-x-float32": "refused, HawkError: kernel 'rolled': argument 'x': expected dtype float64, got float32 — pass np.asarray(x, dtype=np.float64)",
    "rolled-x-fortran": 'refused, HawkError: hawk.run: Grid["row":4, "col":16]: argument \'x\' has shape (2, 4, 16), which does not broadcast against (4, 16): a read-only per-sample input may be a scalar, have axes of size 1, or have fewer axes (right-aligned, as in NumPy)',
    "rolled-x-int64": "refused, HawkError: kernel 'rolled': argument 'x': expected dtype float64, got int64 — pass np.asarray(x, dtype=np.float64)",
    "rolled-x-list": "refused, HawkError: kernel 'rolled': argument 'x': expected an array (a numpy array or anything that exports DLPack), got list, a plain buffer — wrap it in numpy.asarray(x, ...)",
    "rolled-x-marked": "refused, HawkError: kernel 'rolled': array 'x' is declared 1 component(s) wide, so at n=64 its array is (64,); got (4, 16); pass a slice of 64 samples",
    "rolled-x-number": "refused, HawkError: rolled: argument 'x' has shape (), which broadcasts against (4, 16) along [] only; this plan was made from a loaded artifact, which reads it per sample; deploy the kernel (hawk.deploy) to bind it as given",
    "rolled-x-readonly": "accepted",
    "rolled-x-short": 'refused, HawkError: hawk.run: Grid["row":4, "col":16]: argument \'x\' has shape (4, 15), which does not broadcast against (4, 16): a read-only per-sample input may be a scalar, have axes of size 1, or have fewer axes (right-aligned, as in NumPy)',
    "rolled-x-strided": 'refused, HawkError: hawk.run: Grid["row":4, "col":16]: sample-shaped argument \'x\' (shape (4, 16)) must be C-contiguous to bind without a copy — pass np.ascontiguousarray(x)',
    "rolled-x-subclass": "accepted",
    "rolled-y-0d": 'refused, HawkError: hawk.run: Grid["row":4, "col":16]: argument \'y\' has shape (), but it is written per sample and takes the exact shape (4, 16); only a read-only per-sample input broadcasts',
    "rolled-y-2d": "accepted",
    "rolled-y-empty": 'refused, HawkError: hawk.run: Grid["row":4, "col":16]: argument \'y\' has shape (4, 0), which contradicts the declaration; expected (4, 16) (the static extents are part of the kernel)',
    "rolled-y-float32": "refused, HawkError: kernel 'rolled': argument 'y': expected dtype float64, got float32 — pass np.asarray(y, dtype=np.float64)",
    "rolled-y-fortran": "refused, HawkError: kernel 'rolled': 2 arguments failed validation:\n  - argument 'y': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(y)\n  - array 'y' is declared 1 component(s) wide, so at n=64 its array is (64,); got (2, 4, 16); pass a slice of 64 samples",
    "rolled-y-int64": "refused, HawkError: kernel 'rolled': argument 'y': expected dtype float64, got int64 — pass np.asarray(y, dtype=np.float64)",
    "rolled-y-list": "refused, HawkError: kernel 'rolled': argument 'y': expected an array (a numpy array or anything that exports DLPack), got list, a plain buffer — wrap it in numpy.asarray(y, ...)",
    "rolled-y-marked": "refused, HawkError: kernel 'rolled': array 'y' is declared 1 component(s) wide, so at n=64 its array is (64,); got (4, 16); pass a slice of 64 samples",
    "rolled-y-number": 'refused, HawkError: hawk.run: Grid["row":4, "col":16]: argument \'y\' has shape (), but it is written per sample and takes the exact shape (4, 16); only a read-only per-sample input broadcasts',
    "rolled-y-readonly": "refused, HawkError: kernel 'rolled': argument 'y': role 'mutable' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(y) rather than a read-only view",
    "rolled-y-short": 'refused, HawkError: hawk.run: Grid["row":4, "col":16]: argument \'y\' has shape (4, 15), which contradicts the declaration; expected (4, 16) (the static extents are part of the kernel)',
    "rolled-y-strided": 'refused, HawkError: hawk.run: Grid["row":4, "col":16]: sample-shaped argument \'y\' (shape (4, 16)) must be C-contiguous to bind without a copy — pass np.ascontiguousarray(y)',
    "rolled-y-subclass": "accepted",
    "row_pair-bind": "accepted",
    "row_pair-missing": "refused, HawkError: kernel 'row_pair': argument 'w': this kernel declares a 'lookup' slot for it, but no value was bound",
    "row_pair-run": "accepted =64.33507853403142",
    "row_pair-stray": "refused, HawkError: kernel 'row_pair': ['stray'] are not arrays it declares (declared: ['w', 'w_elem', 'y'])",
    "row_pair-w-0d": "refused, HawkError: slot 1 ('w'): a plane of one dimension or more is expected",
    "row_pair-w-2d": "accepted",
    "row_pair-w-empty": "accepted",
    "row_pair-w-float32": "refused, HawkError: kernel 'row_pair': argument 'w': expected dtype float64, got float32 — pass np.asarray(w, dtype=np.float64)",
    "row_pair-w-fortran": "refused, HawkError: kernel 'row_pair': argument 'w': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(w)",
    "row_pair-w-int64": "refused, HawkError: kernel 'row_pair': argument 'w': expected dtype float64, got int64 — pass np.asarray(w, dtype=np.float64)",
    "row_pair-w-list": "refused, HawkError: kernel 'row_pair': argument 'w': expected an array (a numpy array or anything that exports DLPack), got list, a plain buffer — wrap it in numpy.asarray(w, ...)",
    "row_pair-w-marked": "accepted",
    "row_pair-w-number": "refused, HawkError: kernel 'row_pair': argument 'w' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(w))",
    "row_pair-w-readonly": "accepted",
    "row_pair-w-short": "refused, HawkError: slot 1 ('w'): a plane of 2 dimension(s) is expected; 191 elements do not fit the plane either: the payload and the stated axes take 3 each, the runtime axis the rest",
    "row_pair-w-strided": "refused, HawkError: kernel 'row_pair': argument 'w': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(w)",
    "row_pair-w-subclass": "accepted",
    "row_pair-y-0d": "refused, HawkError: hawk.run: Grid[\"e\"]: argument 'y' has shape (), but it is written per sample and takes the exact shape (e); only a read-only per-sample input broadcasts",
    "row_pair-y-2d": "refused, HawkError: kernel 'row_pair': array 'y' is declared 1 component(s) wide, so at n=64 its array is (64,); got (1, 64); pass a slice of 64 samples",
    "row_pair-y-empty": "refused, HawkError: kernel 'row_pair': array 'y' is declared 1 component(s) wide, so at n=64 its array is (64,); got (0,); pass a slice of 64 samples",
    "row_pair-y-float32": "refused, HawkError: kernel 'row_pair': argument 'y': expected dtype float64, got float32 — pass np.asarray(y, dtype=np.float64)",
    "row_pair-y-fortran": "refused, HawkError: kernel 'row_pair': 2 arguments failed validation:\n  - argument 'y': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(y)\n  - array 'y' is declared 1 component(s) wide, so at n=64 its array is (64,); got (2, 64); pass a slice of 64 samples",
    "row_pair-y-int64": "refused, HawkError: kernel 'row_pair': argument 'y': expected dtype float64, got int64 — pass np.asarray(y, dtype=np.float64)",
    "row_pair-y-list": "refused, HawkError: kernel 'row_pair': argument 'y': expected an array (a numpy array or anything that exports DLPack), got list, a plain buffer — wrap it in numpy.asarray(y, ...)",
    "row_pair-y-marked": "accepted",
    "row_pair-y-number": "refused, HawkError: hawk.run: Grid[\"e\"]: argument 'y' has shape (), but it is written per sample and takes the exact shape (e); only a read-only per-sample input broadcasts",
    "row_pair-y-readonly": "refused, HawkError: kernel 'row_pair': argument 'y': role 'mutable' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(y) rather than a read-only view",
    "row_pair-y-short": "refused, HawkError: kernel 'row_pair': array 'y' is declared 1 component(s) wide, so at n=64 its array is (64,); got (63,); pass a slice of 64 samples",
    "row_pair-y-strided": "refused, HawkError: kernel 'row_pair': argument 'y': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(y)",
    "row_pair-y-subclass": "accepted",
    "ordered_rows-bind": "accepted",
    "ordered_rows-halves": "refused, HawkError: units: this kernel reads a value reduced over every sample, so it runs over every sample (no base= or count=)",
    "ordered_rows-missing": "refused, HawkError: kernel 'ordered_rows': argument 'x': this kernel declares a 'plane_in' slot for it, but no value was bound",
    "ordered_rows-run": "accepted =32.0",
    "ordered_rows-stray": "refused, HawkError: kernel 'ordered_rows': ['stray'] are not arrays it declares (declared: ['tmb0_gp', 'x', 'y'])",
    "ordered_rows-x-0d": "refused, HawkError: ordered_rows: argument 'x' has shape (), which broadcasts against (4, 16) along [] only; this plan was made from a loaded artifact, which reads it per sample; deploy the kernel (hawk.deploy) to bind it as given",
    "ordered_rows-x-2d": 'refused, HawkError: hawk.run: Grid["a":4, "b":16]: argument \'x\' has shape (1, 64), which does not broadcast against (4, 16): a read-only per-sample input may be a scalar, have axes of size 1, or have fewer axes (right-aligned, as in NumPy)',
    "ordered_rows-x-empty": "refused, HawkError: kernel 'ordered_rows': array 'x' is declared 1 component(s) wide, so at n=64 its array is (64,); got (0,); pass a slice of 64 samples",
    "ordered_rows-x-float32": "refused, HawkError: kernel 'ordered_rows': argument 'x': expected dtype float64, got float32 — pass np.asarray(x, dtype=np.float64)",
    "ordered_rows-x-fortran": 'refused, HawkError: hawk.run: Grid["a":4, "b":16]: argument \'x\' has shape (2, 64), which does not broadcast against (4, 16): a read-only per-sample input may be a scalar, have axes of size 1, or have fewer axes (right-aligned, as in NumPy)',
    "ordered_rows-x-int64": "refused, HawkError: kernel 'ordered_rows': argument 'x': expected dtype float64, got int64 — pass np.asarray(x, dtype=np.float64)",
    "ordered_rows-x-list": "refused, HawkError: kernel 'ordered_rows': argument 'x': expected an array (a numpy array or anything that exports DLPack), got list, a plain buffer — wrap it in numpy.asarray(x, ...)",
    "ordered_rows-x-marked": "accepted",
    "ordered_rows-x-number": "refused, HawkError: ordered_rows: argument 'x' has shape (), which broadcasts against (4, 16) along [] only; this plan was made from a loaded artifact, which reads it per sample; deploy the kernel (hawk.deploy) to bind it as given",
    "ordered_rows-x-readonly": "accepted",
    "ordered_rows-x-short": "refused, HawkError: kernel 'ordered_rows': array 'x' is declared 1 component(s) wide, so at n=64 its array is (64,); got (63,); pass a slice of 64 samples",
    "ordered_rows-x-strided": "refused, HawkError: kernel 'ordered_rows': argument 'x': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(x)",
    "ordered_rows-x-subclass": "accepted",
    "ordered_rows-y-0d": "refused, HawkError: kernel 'ordered_rows': argument 'y': declared with the axes (b=16), so it is bound (16,) (payload first), got ()",
    "ordered_rows-y-2d": "refused, HawkError: kernel 'ordered_rows': argument 'y': declared with the axes (b=16), so it is bound (16,) (payload first), got (1, 16)",
    "ordered_rows-y-empty": "refused, HawkError: kernel 'ordered_rows': argument 'y': declared with the axes (b=16), so it is bound (16,) (payload first), got (0,)",
    "ordered_rows-y-float32": "refused, HawkError: kernel 'ordered_rows': argument 'y': expected dtype float64, got float32 — pass np.asarray(y, dtype=np.float64)",
    "ordered_rows-y-fortran": "refused, HawkError: kernel 'ordered_rows': 2 arguments failed validation:\n  - argument 'y': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(y)\n  - argument 'y': declared with the axes (b=16), so it is bound (16,) (payload first), got (2, 16)",
    "ordered_rows-y-int64": "refused, HawkError: kernel 'ordered_rows': argument 'y': expected dtype float64, got int64 — pass np.asarray(y, dtype=np.float64)",
    "ordered_rows-y-list": "refused, HawkError: kernel 'ordered_rows': argument 'y': expected an array (a numpy array or anything that exports DLPack), got list, a plain buffer — wrap it in numpy.asarray(y, ...)",
    "ordered_rows-y-marked": "accepted",
    "ordered_rows-y-number": "refused, HawkError: kernel 'ordered_rows': argument 'y' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(y))",
    "ordered_rows-y-readonly": "refused, HawkError: kernel 'ordered_rows': argument 'y': role 'plane_out' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(y) rather than a read-only view",
    "ordered_rows-y-short": "refused, HawkError: kernel 'ordered_rows': argument 'y': declared with the axes (b=16), so it is bound (16,) (payload first), got (15,)",
    "ordered_rows-y-strided": "refused, HawkError: kernel 'ordered_rows': argument 'y': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(y)",
    "ordered_rows-y-subclass": "accepted",
    "spread-bind": "accepted",
    "spread-halves": "refused, HawkError: units: this kernel reads a value reduced over every sample, so it runs over every sample (no base= or count=)",
    "spread-missing": "refused, HawkError: hawk.run: no bound PER-SAMPLE array to read the sample count from (arg_spec carries none of ('plane_in', 'terminated', 'mutable', 'out') bound in arrays) — a lookup/wide_in/plane_out array's own length is a runtime quantity unrelated to n_samples and never votes; pass n_samples= explicitly",
    "spread-run": "accepted",
    "spread-s-0d": "refused, HawkError: kernel 'spread': the cell 's' holds 1 value(s); it is one value per column, 2 here",
    "spread-s-2d": "accepted",
    "spread-s-by-column": "accepted",
    "spread-s-empty": "refused, HawkError: kernel 'spread': the cell 's' holds 0 value(s); it is one value per column, 2 here",
    "spread-s-float32": "refused, HawkError: kernel 'spread': 2 arguments failed validation:\n  - argument 's_0': expected dtype float64, got float32 — pass np.asarray(s_0, dtype=np.float64)\n  - argument 's_1': expected dtype float64, got float32 — pass np.asarray(s_1, dtype=np.float64)",
    "spread-s-fortran": "refused, HawkError: kernel 'spread': the cell 's' holds 4 value(s); it is one value per column, 2 here",
    "spread-s-int64": "refused, HawkError: kernel 'spread': 2 arguments failed validation:\n  - argument 's_0': expected dtype float64, got int64 — pass np.asarray(s_0, dtype=np.float64)\n  - argument 's_1': expected dtype float64, got int64 — pass np.asarray(s_1, dtype=np.float64)",
    "spread-s-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "spread-s-marked": "accepted",
    "spread-s-number": "refused, TypeError: float exports neither the buffer protocol nor DLPack",
    "spread-s-readonly": "refused, HawkError: kernel 'spread': 2 arguments failed validation:\n  - argument 's_0': role 'plane_out' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(s_0) rather than a read-only view\n  - argument 's_1': role 'plane_out' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(s_1) rather than a read-only view",
    "spread-s-short": "refused, HawkError: kernel 'spread': the cell 's' holds 1 value(s); it is one value per column, 2 here",
    "spread-s-strided": "accepted",
    "spread-s-subclass": "accepted",
    "spread-stray": "refused, HawkError: kernel 'spread': ['stray'] are not arrays it declares (declared: ['cut0', 'cut0_0', 'cut0_0_comp', 'cut0_1', 'cut0_1_comp', 'cut1', 'cut1_0', 'cut1_0_comp', 'cut1_1', 'cut1_1_comp', 'n_samples', 's', 's_0', 's_0_comp', 's_1', 's_1_comp', 'v'])",
    "spread-v-0d": "refused, HawkError: kernel 'spread': array 'v' is declared 2 component(s) wide, so at n=0 its array is (2, 0); got (); pass a slice of 0 samples",
    "spread-v-2d": "refused, HawkError: kernel 'spread': array 'v' is declared 2 component(s) wide, so at n=128 its array is (2, 128); got (128,); pass a slice of 128 samples",
    "spread-v-empty": "refused, HawkError: slot 4 ('v'): the plane is not contiguous",
    "spread-v-float32": "refused, HawkError: kernel 'spread': argument 'v': expected dtype float64, got float32 — pass np.asarray(v, dtype=np.float64)",
    "spread-v-fortran": "refused, HawkError: kernel 'spread': 2 arguments failed validation:\n  - argument 'v': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(v)\n  - array 'v' is declared 2 component(s) wide, so at n=64 its array is (2, 64); got (2, 2, 64); pass a slice of 64 samples",
    "spread-v-int64": "refused, HawkError: kernel 'spread': argument 'v': expected dtype float64, got int64 — pass np.asarray(v, dtype=np.float64)",
    "spread-v-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "spread-v-marked": "accepted",
    "spread-v-number": "refused, HawkError: hawk.run: argument 'v' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(v))",
    "spread-v-readonly": "accepted",
    "spread-v-short": "refused, HawkError: kernel 'spread': argument 'v': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(v)",
    "spread-v-strided": "refused, HawkError: kernel 'spread': argument 'v': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(v)",
    "spread-v-subclass": "accepted",
    "standard-bind": "accepted",
    "standard-halves": "refused, HawkError: units: this kernel reads a value reduced over every sample, so it runs over every sample (no base= or count=)",
    "standard-missing": "refused, HawkError: kernel 'standard': argument 'x': this kernel declares a 'plane_in' slot for it, but no value was bound",
    "standard-mu-0d": "accepted",
    "standard-mu-2d": "accepted",
    "standard-mu-empty": "refused, HawkError: kernel 'standard': the cell 'mu' holds 0 value(s); it is one value per column, 1 here",
    "standard-mu-float32": "refused, HawkError: kernel 'standard': argument 'mu': expected dtype float64, got float32 — pass np.asarray(mu, dtype=np.float64)",
    "standard-mu-fortran": "refused, HawkError: kernel 'standard': the cell 'mu' holds 2 value(s); it is one value per column, 1 here",
    "standard-mu-int64": "refused, HawkError: kernel 'standard': argument 'mu': expected dtype float64, got int64 — pass np.asarray(mu, dtype=np.float64)",
    "standard-mu-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "standard-mu-marked": "accepted",
    "standard-mu-number": "refused, TypeError: float exports neither the buffer protocol nor DLPack",
    "standard-mu-readonly": "refused, HawkError: kernel 'standard': argument 'mu': role 'plane_out' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(mu) rather than a read-only view",
    "standard-mu-short": "refused, HawkError: kernel 'standard': the cell 'mu' holds 0 value(s); it is one value per column, 1 here",
    "standard-mu-strided": "accepted",
    "standard-mu-subclass": "accepted",
    "standard-outputs-left-out": "accepted =-3.9968028886505635e-15",
    "standard-run": "accepted =-3.9968028886505635e-15",
    "standard-stray": "refused, HawkError: kernel 'standard': ['stray'] are not arrays it declares (declared: ['cut0', 'cut0_comp', 'mu', 'mu_comp', 'n_samples', 't', 't_comp', 'x', 'z'])",
    "standard-t-0d": "accepted",
    "standard-t-2d": "accepted",
    "standard-t-empty": "refused, HawkError: kernel 'standard': the cell 't' holds 0 value(s); it is one value per column, 1 here",
    "standard-t-float32": "refused, HawkError: kernel 'standard': argument 't': expected dtype float64, got float32 — pass np.asarray(t, dtype=np.float64)",
    "standard-t-fortran": "refused, HawkError: kernel 'standard': the cell 't' holds 2 value(s); it is one value per column, 1 here",
    "standard-t-int64": "refused, HawkError: kernel 'standard': argument 't': expected dtype float64, got int64 — pass np.asarray(t, dtype=np.float64)",
    "standard-t-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "standard-t-marked": "accepted",
    "standard-t-number": "refused, TypeError: float exports neither the buffer protocol nor DLPack",
    "standard-t-readonly": "refused, HawkError: kernel 'standard': argument 't': role 'plane_out' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(t) rather than a read-only view",
    "standard-t-short": "refused, HawkError: kernel 'standard': the cell 't' holds 0 value(s); it is one value per column, 1 here",
    "standard-t-strided": "accepted",
    "standard-t-subclass": "accepted",
    "standard-x-0d": "refused, HawkError: hawk.run: 'x' is one sample (shape ()) but 'z' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, x)",
    "standard-x-2d": "refused, HawkError: kernel 'standard': array 'x' is declared 1 component(s) wide, so at n=64 its array is (64,); got (1, 64); pass a slice of 64 samples",
    "standard-x-empty": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('x', 0), ('z', 64)] — pass n_samples= explicitly to say which is right",
    "standard-x-float32": "refused, HawkError: kernel 'standard': argument 'x': expected dtype float64, got float32 — pass np.asarray(x, dtype=np.float64)",
    "standard-x-fortran": "refused, HawkError: kernel 'standard': 2 arguments failed validation:\n  - argument 'x': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(x)\n  - array 'x' is declared 1 component(s) wide, so at n=64 its array is (64,); got (2, 64); pass a slice of 64 samples",
    "standard-x-int64": "refused, HawkError: kernel 'standard': argument 'x': expected dtype float64, got int64 — pass np.asarray(x, dtype=np.float64)",
    "standard-x-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "standard-x-marked": "accepted",
    "standard-x-number": "refused, HawkError: hawk.run: 'x' is one sample (shape ()) but 'z' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, x)",
    "standard-x-readonly": "accepted",
    "standard-x-short": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('x', 63), ('z', 64)] — pass n_samples= explicitly to say which is right",
    "standard-x-strided": "refused, HawkError: kernel 'standard': argument 'x': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(x)",
    "standard-x-subclass": "accepted",
    "standard-z-0d": "refused, HawkError: hawk.run: 'z' is one sample (shape ()) but 'x' is a batch of 64 (shape (64,)); a call is one sample or one batch, never both. A value shared by every sample is a Param (scalar) or a Table (vector); a Grid kernel's per-sample input also takes a scalar; or tile it once: np.full(64, z)",
    "standard-z-2d": "refused, HawkError: kernel 'standard': array 'z' is declared 1 component(s) wide, so at n=64 its array is (64,); got (1, 64); pass a slice of 64 samples",
    "standard-z-empty": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('x', 64), ('z', 0)] — pass n_samples= explicitly to say which is right",
    "standard-z-float32": "refused, HawkError: kernel 'standard': argument 'z': expected dtype float64, got float32 — pass np.asarray(z, dtype=np.float64)",
    "standard-z-fortran": "refused, HawkError: kernel 'standard': 2 arguments failed validation:\n  - argument 'z': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(z)\n  - array 'z' is declared 1 component(s) wide, so at n=64 its array is (64,); got (2, 64); pass a slice of 64 samples",
    "standard-z-int64": "refused, HawkError: kernel 'standard': argument 'z': expected dtype float64, got int64 — pass np.asarray(z, dtype=np.float64)",
    "standard-z-list": "refused, TypeError: list exports neither the buffer protocol nor DLPack",
    "standard-z-marked": "accepted",
    "standard-z-number": "refused, HawkError: hawk.run: argument 'z' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(z))",
    "standard-z-readonly": "refused, HawkError: kernel 'standard': argument 'z': role 'mutable' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(z) rather than a read-only view",
    "standard-z-short": "refused, HawkError: hawk.run: the bound per-sample arrays disagree on the sample count: [('x', 64), ('z', 63)] — pass n_samples= explicitly to say which is right",
    "standard-z-strided": "refused, HawkError: kernel 'standard': argument 'z': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(z)",
    "standard-z-subclass": "accepted",
    "row_weighted_vjp-bar_w-0d": "refused, HawkError: kernel 'row_weighted_vjp': 2 arguments failed validation:\n  - argument 'bar_w': the gradient of the lookup array 'w' (shape (192,)) needs that many elements, got shape ()\n  - argument 'bar_w': 1 elements do not divide by the 3 the payload and the other axes take, so the runtime axis 'elem' has no extent",
    "row_weighted_vjp-bar_w-2d": "refused, HawkError: kernel 'row_weighted_vjp': argument 'bar_w': declared with the axes (elem, c=3), so it is bound (1, 3) (payload first), got (1, 192)",
    "row_weighted_vjp-bar_w-empty": "refused, HawkError: kernel 'row_weighted_vjp': argument 'bar_w': the gradient of the lookup array 'w' (shape (192,)) needs that many elements, got shape (0,)",
    "row_weighted_vjp-bar_w-float32": "refused, HawkError: kernel 'row_weighted_vjp': argument 'bar_w': expected dtype float64, got float32 — pass np.asarray(bar_w, dtype=np.float64)",
    "row_weighted_vjp-bar_w-fortran": "refused, HawkError: kernel 'row_weighted_vjp': 2 arguments failed validation:\n  - argument 'bar_w': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(bar_w)\n  - argument 'bar_w': declared with the axes (elem, c=3), so it is bound (2, 3) (payload first), got (2, 192)",
    "row_weighted_vjp-bar_w-int64": "refused, HawkError: kernel 'row_weighted_vjp': argument 'bar_w': expected dtype float64, got int64 — pass np.asarray(bar_w, dtype=np.float64)",
    "row_weighted_vjp-bar_w-left-out": "accepted bar_w=183.39124508489596 bar_x=-9.329885409661367",
    "row_weighted_vjp-bar_w-list": "refused, HawkError: kernel 'row_weighted_vjp': argument 'bar_w': expected an array (a numpy array or anything that exports DLPack), got list, a plain buffer — wrap it in numpy.asarray(bar_w, ...)",
    "row_weighted_vjp-bar_w-marked": "accepted",
    "row_weighted_vjp-bar_w-number": "refused, HawkError: kernel 'row_weighted_vjp': argument 'bar_w' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(bar_w))",
    "row_weighted_vjp-bar_w-one-per-sample": "refused, HawkError: kernel 'row_weighted_vjp': 2 arguments failed validation:\n  - argument 'bar_w': the gradient of the lookup array 'w' (shape (192,)) needs that many elements, got shape (64,)\n  - argument 'bar_w': 64 elements do not divide by the 3 the payload and the other axes take, so the runtime axis 'elem' has no extent",
    "row_weighted_vjp-bar_w-readonly": "refused, HawkError: kernel 'row_weighted_vjp': argument 'bar_w': role 'plane_out' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(bar_w) rather than a read-only view",
    "row_weighted_vjp-bar_w-short": "refused, HawkError: kernel 'row_weighted_vjp': 2 arguments failed validation:\n  - argument 'bar_w': the gradient of the lookup array 'w' (shape (192,)) needs that many elements, got shape (191,)\n  - argument 'bar_w': 191 elements do not divide by the 3 the payload and the other axes take, so the runtime axis 'elem' has no extent",
    "row_weighted_vjp-bar_w-strided": "refused, HawkError: kernel 'row_weighted_vjp': argument 'bar_w': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(bar_w)",
    "row_weighted_vjp-bar_w-subclass": "accepted",
    "row_weighted_vjp-bar_x-0d": "refused, HawkError: hawk.run: Grid[\"e\"]: argument 'bar_x' has shape (), but it is written per sample and takes the exact shape (e); only a read-only per-sample input broadcasts",
    "row_weighted_vjp-bar_x-2d": "refused, HawkError: kernel 'row_weighted_vjp': array 'bar_x' is declared 1 component(s) wide, so at n=64 its array is (64,); got (1, 64); pass a slice of 64 samples",
    "row_weighted_vjp-bar_x-empty": "refused, HawkError: kernel 'row_weighted_vjp': array 'bar_x' is declared 1 component(s) wide, so at n=64 its array is (64,); got (0,); pass a slice of 64 samples",
    "row_weighted_vjp-bar_x-float32": "refused, HawkError: kernel 'row_weighted_vjp': argument 'bar_x': expected dtype float64, got float32 — pass np.asarray(bar_x, dtype=np.float64)",
    "row_weighted_vjp-bar_x-fortran": "refused, HawkError: kernel 'row_weighted_vjp': 2 arguments failed validation:\n  - argument 'bar_x': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(bar_x)\n  - array 'bar_x' is declared 1 component(s) wide, so at n=64 its array is (64,); got (2, 64); pass a slice of 64 samples",
    "row_weighted_vjp-bar_x-int64": "refused, HawkError: kernel 'row_weighted_vjp': argument 'bar_x': expected dtype float64, got int64 — pass np.asarray(bar_x, dtype=np.float64)",
    "row_weighted_vjp-bar_x-list": "refused, HawkError: kernel 'row_weighted_vjp': argument 'bar_x': expected an array (a numpy array or anything that exports DLPack), got list, a plain buffer — wrap it in numpy.asarray(bar_x, ...)",
    "row_weighted_vjp-bar_x-marked": "accepted",
    "row_weighted_vjp-bar_x-number": "refused, HawkError: hawk.run: Grid[\"e\"]: argument 'bar_x' has shape (), but it is written per sample and takes the exact shape (e); only a read-only per-sample input broadcasts",
    "row_weighted_vjp-bar_x-readonly": "refused, HawkError: kernel 'row_weighted_vjp': argument 'bar_x': role 'mutable' is written by the kernel, so it must be writable, got a read-only array — pass a writable array, e.g. np.array(bar_x) rather than a read-only view",
    "row_weighted_vjp-bar_x-short": "refused, HawkError: kernel 'row_weighted_vjp': array 'bar_x' is declared 1 component(s) wide, so at n=64 its array is (64,); got (63,); pass a slice of 64 samples",
    "row_weighted_vjp-bar_x-strided": "refused, HawkError: kernel 'row_weighted_vjp': argument 'bar_x': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(bar_x)",
    "row_weighted_vjp-bar_x-subclass": "accepted",
    "row_weighted_vjp-bar_y-0d": "refused, HawkError: row_weighted_vjp: argument 'bar_y' has shape (), which broadcasts against (e) along [] only; this plan was made from a loaded artifact, which reads it per sample; deploy the kernel (hawk.deploy) to bind it as given",
    "row_weighted_vjp-bar_y-2d": "refused, HawkError: hawk.run: Grid[\"e\"]: argument 'bar_y' has shape (1, 64), which does not broadcast against (e): a read-only per-sample input may be a scalar, have axes of size 1, or have fewer axes (right-aligned, as in NumPy)",
    "row_weighted_vjp-bar_y-empty": "refused, HawkError: kernel 'row_weighted_vjp': array 'bar_y' is declared 1 component(s) wide, so at n=64 its array is (64,); got (0,); pass a slice of 64 samples",
    "row_weighted_vjp-bar_y-float32": "refused, HawkError: kernel 'row_weighted_vjp': argument 'bar_y': expected dtype float64, got float32 — pass np.asarray(bar_y, dtype=np.float64)",
    "row_weighted_vjp-bar_y-fortran": "refused, HawkError: hawk.run: Grid[\"e\"]: argument 'bar_y' has shape (2, 64), which does not broadcast against (e): a read-only per-sample input may be a scalar, have axes of size 1, or have fewer axes (right-aligned, as in NumPy)",
    "row_weighted_vjp-bar_y-int64": "refused, HawkError: kernel 'row_weighted_vjp': argument 'bar_y': expected dtype float64, got int64 — pass np.asarray(bar_y, dtype=np.float64)",
    "row_weighted_vjp-bar_y-list": "refused, HawkError: kernel 'row_weighted_vjp': argument 'bar_y': expected an array (a numpy array or anything that exports DLPack), got list, a plain buffer — wrap it in numpy.asarray(bar_y, ...)",
    "row_weighted_vjp-bar_y-marked": "accepted",
    "row_weighted_vjp-bar_y-number": "refused, HawkError: row_weighted_vjp: argument 'bar_y' has shape (), which broadcasts against (e) along [] only; this plan was made from a loaded artifact, which reads it per sample; deploy the kernel (hawk.deploy) to bind it as given",
    "row_weighted_vjp-bar_y-readonly": "accepted",
    "row_weighted_vjp-bar_y-short": "refused, HawkError: kernel 'row_weighted_vjp': array 'bar_y' is declared 1 component(s) wide, so at n=64 its array is (64,); got (63,); pass a slice of 64 samples",
    "row_weighted_vjp-bar_y-strided": "refused, HawkError: kernel 'row_weighted_vjp': argument 'bar_y': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(bar_y)",
    "row_weighted_vjp-bar_y-subclass": "accepted",
    "row_weighted_vjp-bind": "accepted",
    "row_weighted_vjp-missing": "refused, HawkError: kernel 'row_weighted_vjp': argument 'w': this kernel declares a 'lookup' slot for it, but no value was bound",
    "row_weighted_vjp-run": "accepted bar_w=183.39124508489596 bar_x=-9.329885409661367",
    "row_weighted_vjp-stray": "refused, HawkError: kernel 'row_weighted_vjp': ['stray'] are not arrays it declares (declared: ['bar_w', 'bar_w_elem', 'bar_x', 'bar_y', 'w', 'w_elem', 'x'])",
    "row_weighted_vjp-w-0d": "refused, HawkError: slot 4 ('w'): a plane of one dimension or more is expected",
    "row_weighted_vjp-w-2d": "accepted",
    "row_weighted_vjp-w-empty": "accepted",
    "row_weighted_vjp-w-float32": "refused, HawkError: kernel 'row_weighted_vjp': argument 'w': expected dtype float64, got float32 — pass np.asarray(w, dtype=np.float64)",
    "row_weighted_vjp-w-fortran": "refused, HawkError: kernel 'row_weighted_vjp': 2 arguments failed validation:\n  - argument 'bar_w': the gradient of the lookup array 'w' (shape (2, 192)) needs that many elements, got shape (192,)\n  - argument 'w': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(w)",
    "row_weighted_vjp-w-int64": "refused, HawkError: kernel 'row_weighted_vjp': argument 'w': expected dtype float64, got int64 — pass np.asarray(w, dtype=np.float64)",
    "row_weighted_vjp-w-list": "refused, HawkError: kernel 'row_weighted_vjp': argument 'w': expected an array (a numpy array or anything that exports DLPack), got list, a plain buffer — wrap it in numpy.asarray(w, ...)",
    "row_weighted_vjp-w-marked": "accepted",
    "row_weighted_vjp-w-number": "refused, HawkError: kernel 'row_weighted_vjp': argument 'w' was given a Python float, which cannot be bound by address or receive a write; pass a writable 0-d array (np.array(w))",
    "row_weighted_vjp-w-readonly": "accepted",
    "row_weighted_vjp-w-short": "refused, HawkError: slot 4 ('w'): a plane of 2 dimension(s) is expected; 191 elements do not fit the plane either: the payload and the stated axes take 3 each, the runtime axis the rest",
    "row_weighted_vjp-w-strided": "refused, HawkError: kernel 'row_weighted_vjp': argument 'w': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(w)",
    "row_weighted_vjp-w-subclass": "accepted",
    "row_weighted_vjp-x-0d": "refused, HawkError: row_weighted_vjp: argument 'x' has shape (), which broadcasts against (e) along [] only; this plan was made from a loaded artifact, which reads it per sample; deploy the kernel (hawk.deploy) to bind it as given",
    "row_weighted_vjp-x-2d": "refused, HawkError: hawk.run: Grid[\"e\"]: argument 'x' has shape (1, 64), which does not broadcast against (e): a read-only per-sample input may be a scalar, have axes of size 1, or have fewer axes (right-aligned, as in NumPy)",
    "row_weighted_vjp-x-empty": "refused, HawkError: kernel 'row_weighted_vjp': array 'x' is declared 1 component(s) wide, so at n=64 its array is (64,); got (0,); pass a slice of 64 samples",
    "row_weighted_vjp-x-float32": "refused, HawkError: kernel 'row_weighted_vjp': argument 'x': expected dtype float64, got float32 — pass np.asarray(x, dtype=np.float64)",
    "row_weighted_vjp-x-fortran": "refused, HawkError: hawk.run: Grid[\"e\"]: argument 'x' has shape (2, 64), which does not broadcast against (e): a read-only per-sample input may be a scalar, have axes of size 1, or have fewer axes (right-aligned, as in NumPy)",
    "row_weighted_vjp-x-int64": "refused, HawkError: kernel 'row_weighted_vjp': argument 'x': expected dtype float64, got int64 — pass np.asarray(x, dtype=np.float64)",
    "row_weighted_vjp-x-list": "refused, HawkError: kernel 'row_weighted_vjp': argument 'x': expected an array (a numpy array or anything that exports DLPack), got list, a plain buffer — wrap it in numpy.asarray(x, ...)",
    "row_weighted_vjp-x-marked": "accepted",
    "row_weighted_vjp-x-number": "refused, HawkError: row_weighted_vjp: argument 'x' has shape (), which broadcasts against (e) along [] only; this plan was made from a loaded artifact, which reads it per sample; deploy the kernel (hawk.deploy) to bind it as given",
    "row_weighted_vjp-x-readonly": "accepted",
    "row_weighted_vjp-x-short": "refused, HawkError: kernel 'row_weighted_vjp': array 'x' is declared 1 component(s) wide, so at n=64 its array is (64,); got (63,); pass a slice of 64 samples",
    "row_weighted_vjp-x-strided": "refused, HawkError: kernel 'row_weighted_vjp': argument 'x': hawk.runtime binds an array at computed sample offsets, so it must be C-contiguous, got a strided buffer — pass np.ascontiguousarray(x)",
    "row_weighted_vjp-x-subclass": "accepted",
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


def test_a_call_whose_place_the_caller_asked_still_names_its_first_array_as_the_library_of_a_made_array(plans):
    """Reference: the object given, by identity. A made array is read by the library of the call's first array, whether
    the walk asked that array's place or the caller stated it."""
    kernel = plans["keyed"].kernel
    arrays = {"cell": np.arange(N, dtype=np.int32) % 4, "x": _ramp(0), "y": np.zeros(N)}
    lent = {name: _Lent(array) for name, array in arrays.items()}
    first = lent[kernel.program.planes[0].name]
    asked_here = kernel.program_call(dict(lent), None, None)
    stated = kernel.program_call(dict(lent), None, None, asked_here.device)
    assert asked_here.like is first
    assert stated.like is first
