"""Writes `typed_calls.jsonl`: eight kernels as the front end asks the lowering for them, one line
each.

A line holds `name`, the `request` (the typed request the lowering is asked, an object), the `dump`
(the text of the nodes the request names) and the `dialects` text, each as the front end hands them
to the library's lowering call. The request is written without its `machine` and `reserved_names`
members: those state the machine the file was regenerated on, so a reader of the file states a
machine of its own (the tests do) and the file is the same on every machine. The request asks as a
build does (no self-check block in the unit texts); a reader that wants the texts of a single kernel
sets `exports_block` to true.

The kernels cover what the tests that read the file need: a plain kernel under a lane broadcast, a
split kernel, an events kernel, a sum over every lane, an ordered sum over rows, a chain of four
kernels, and a mutable matrix and an index-lane kernel on the device. Further kernels state one
property each of the units the lowering writes: the stages of a split kernel (a mean and a standard
score, a centred vector), the block sums of a key, a sorted index, a dense contraction, an automatic
dispatch group (static and state-dependent selector, and inside a fused loop on both targets) and
a segmented one whose branch units place wide values.

Regenerate when the request format changes, from a folder that holds no Python module named like the
standard library, with the front end and the built libraries it loads on the path: `python
regen_typed_calls.py`.
"""

# The kernels are written in the front end's kernel language: a kernel names its lane axes inside an
# annotation, assigns its output parameter and needs no docstring, which the checker reads as
# undefined names and unused locals.
# ruff: noqa: F821, F841, D103
import json
import pathlib
import tempfile

import hawk
import hawk.math as m
from hawk import (
    Grid,
    Index,
    Int32,
    Matrix,
    Mutable,
    Param,
    Scalar,
    Sorted,
    Staged,
    Table,
    Terminated,
    Vector,
    _broadcast,
    backends,
    kernel,
)
from hawk.artifact import bundle
from hawk.build_settings import BuildSettings
from hawk.trace.kernel import Kernel

DATA = pathlib.Path(__file__).with_name("typed_calls.jsonl")
#: The lines whose request asks for the units of the segmented form of an automatic group beside
#: the fused unit.
ASKS_SEGMENTED_SET = ("mix_auto_set_host",)
#: The lines built recordable: the taping twin and the reverse unit of the kernel go in the
#: request beside it.
RECORDED = ("pend_recorded_host", "timed_recorded_host")
#: The lines built reversible: the reverse unit a launch of the kernel in a recorded graph takes
#: goes in the request beside it.
REVERSED = ("keyed_store_reversed_host",)
#: The members of a request that state the machine of the run that wrote it.
MACHINE_MEMBERS = ("machine", "reserved_names")


@kernel
def keyed_store(x: Scalar, key: Index, y: Mutable[Scalar]):
    hawk.scatter(y)[key] = 2.0 * x


# -- the device kernels --


@kernel
def matrix_item(mat: Mutable[Matrix[3, 3]], k: Int32, y: Mutable[Scalar]):
    y = mat[1, 2]
    mat = mat * 2.0


BATCH, N_IN, SLOT_ROW, G, K = 256, 8, 9, 5, 2
FEAT_ROW = N_IN * BATCH


def _feat(feat, slot, lane):
    return feat.at(slot * FEAT_ROW + lane)


def _edge(feat, th, lane, b):
    i = m.index(_feat(feat, 0, lane), G)
    acc = 0.0
    for r in range(K + 1):
        acc = acc + _feat(feat, 1 + r, lane) * th.at(b + 2 + i + r)
    return acc


@kernel
def forward_edges(lane: Index, feat: Table[Scalar], th: Table[Scalar], y: Mutable[Scalar]):
    j, s = m.split_index(BATCH)
    acc = 0.0 * m.real(lane)
    for e in range(N_IN):
        at = e * BATCH + s
        b = (j * N_IN + e) * SLOT_ROW
        acc = acc + th.at(b) * _feat(feat, 2 * K + 3, at) + th.at(b + 1) * _edge(feat, th, at, b)
    y = acc


# -- the host kernels --


@kernel(steps=1)
def event_untimed(dt: Param, terminated: Terminated, y: Mutable[Scalar]):
    below = y - dt
    y = below
    terminated = below < 0.0


@kernel
def scaled_sum(x: Scalar, z: Mutable[Scalar]):
    z = 2.0 * x / hawk.sum(x)


@kernel
def sum_of_outer(j: Vector[71]) -> Matrix[71, 71]:
    return hawk.sum(m.outer(j, j))


ROWS = 5
LONG = 4100


@kernel
def ordered_sum(lane: Grid["key", "row":ROWS], j: Vector[LONG], r: Scalar) -> Vector[LONG]:
    return hawk.sum(j * r, over="row", contract="ordered")


@kernel
def sine_cosine(x: Scalar, a: Mutable[Vector[3]]):
    a = m.vec(m.sin(x), m.cos(x), x * 0.5)


@kernel
def decayed(a: Vector[3], x: Scalar, b: Mutable[Scalar]):
    b = m.exp(-m.dot(a, a)) + x


@kernel
def squared_sum(b: Scalar, acc: Mutable[Scalar]):
    acc = acc + b * b


@kernel
def scaled_vector(a: Vector[3], b: Scalar, y: Mutable[Vector[3]]):
    y = a * b


@kernel
def square_lanes(lane: Grid["a", "b":4, "c":6], x: Scalar) -> Scalar:
    return x * x


def square_over_c() -> Kernel:
    """`square_lanes` with `x` given along `c` only, as the twin that reads its compact plane."""
    kept = _broadcast.kept_axes((6,), (), square_lanes.lane_space, 3)
    return _broadcast.twin(square_lanes, {"x": kept})


@kernel
def standard(x: Scalar, mu: Mutable[Scalar], z: Mutable[Scalar], t: Mutable[Scalar]):
    mu = hawk.mean(x)
    v = hawk.mean((x - mu) * (x - mu))
    z = (x - mu) / m.sqrt(v)
    t = hawk.sum(z * z)


@kernel
def centred(x: Scalar, z: Mutable[Vector[3]]):
    v = m.vec(x, x * x, 2.0 * x)
    z = v - hawk.mean(v)


BLOCK = 8


@kernel
def gram(lane: Grid["key", "row":BLOCK], j: Vector[BLOCK]) -> Matrix[BLOCK, BLOCK]:
    return hawk.sum(m.outer(j, j), over="row")


@kernel
def grad(lane: Grid["key", "row":BLOCK], j: Vector[BLOCK], r: Scalar) -> Vector[BLOCK]:
    return hawk.sum(j * r, over="row")


SEGMENTS = 5


@kernel
def by_segment(x: Scalar, seg: Sorted[Index], acc: Mutable["segment":SEGMENTS]):
    hawk.scatter(acc)[seg] += x


CONTRACT_ROWS, CONTRACT_OUT, CONTRACT_BATCH = 4, 3, 5


@kernel
def spline_contract(
    w_fold: Table["row":CONTRACT_ROWS, "neuron":CONTRACT_OUT],
    feat: Staged[Vector[CONTRACT_ROWS], CONTRACT_BATCH],
    y: Mutable[Scalar],
):
    sample, unit = m.split_index(CONTRACT_OUT)
    total = 0.0
    for r in range(CONTRACT_ROWS):
        total = total + w_fold.at(row=r, neuron=unit) * feat.at(plane=r, sample=sample)
    y = total


BRANCHES = 3


def _branches(bs):
    return [bs[j] * (j + 1.0) for j in range(BRANCHES)]


@kernel(steps=1)
def mix_auto(k: Index, bs: Vector[BRANCHES], terminated: Terminated, y: Mutable[Scalar]):
    y = m.dispatch(k, _branches(bs), strategy="auto")


@kernel(steps=1)
def mix_state(k: Mutable[Index], bs: Vector[BRANCHES], y: Mutable[Scalar]):
    y = m.dispatch(k, _branches(bs), strategy="segmented")
    k = k * 1


def _scaled_branches(bs, scale):
    return [b * scale for b in _branches(bs)]


@kernel
def walker(k: Index, bs: Vector[BRANCHES], terminated: Terminated, x: Mutable[Scalar]):
    # the branches read the carried x, so the dispatch is evaluated on every trip
    x = x + m.dispatch(k, _scaled_branches(bs, 1.0 + 1e-3 * x), strategy="auto")
    terminated = x > 1e9


STEPS_PER_RECORD = 8


@kernel(steps=1)
def pend(
    dt: Param,
    c: Param,
    t_final: Scalar,
    terminated: Terminated,
    x: Mutable[Scalar],
    v: Mutable[Scalar],
    t: Mutable[Scalar],
):
    a = -m.sin(x) - c * v * v
    vn = v + dt * a
    x = x + dt * v
    v = vn
    tn = t + dt
    t = tn
    terminated = tn >= t_final


@kernel(steps=1, time="t", time_step="dt")
def timed(
    dt: Param,
    c: Param,
    t_final: Scalar,
    terminated: Terminated,
    x: Mutable[Scalar],
    v: Mutable[Scalar],
    t: Mutable[Scalar],
):
    a = -m.sin(x) - c * v * v + 0.2 * m.sin(t)
    vn = v + dt * a
    x = x + dt * v
    v = vn
    tn = t + dt
    t = tn
    terminated = tn >= t_final


WIDE = 512
SEGMENT_STEPS = 8.0


def _wide_zeros(n):
    return m.vec([0.0 for _ in range(n)])


def _mask_vec(tbl, n):
    return m.vec([tbl.at(i) for i in range(n)])


@kernel
def fill_mask_seg(
    k: Mutable[Index],
    a: Scalar,
    swg: Table["i":WIDE],
    terminated: Terminated,
    c: Mutable[Scalar],
    bf: Mutable[Vector[WIDE]],
):
    r = _wide_zeros(WIDE)
    for j in range(WIDE):
        r[j] = a * (j + 1.5)
    bf = r * _mask_vec(swg, WIDE) + m.dispatch(k, [0.0, 1.0, 2.0], strategy="auto")
    k = m.select(k > 99, k - 1, k)
    cn = c + 1.0
    c = cn
    terminated = cn >= SEGMENT_STEPS


def segmented(one: Kernel) -> Kernel:
    """`one` with its one dispatch group built as the segmented form (branch and classify units)."""
    return hawk.resolve_dispatch(one, {"dispatch0": "segmented"})


def calls() -> list:
    """`(name, kernel, target, settings)` of each line, in file order."""
    thread_form = BuildSettings(wide_form="thread")
    return [
        ("matrix_item_device", matrix_item, "cuda", thread_form),
        ("forward_edges_device", forward_edges, "cuda", None),
        ("event_untimed_host", event_untimed, "host", None),
        ("scaled_sum_host", Kernel("scaled_sum", scaled_sum.sinks), "host", None),
        ("sum_of_outer_host", sum_of_outer, "host", None),
        ("ordered_sum_host", ordered_sum, "host", None),
        ("square_over_c_host", square_over_c(), "host", None),
        (
            "chain_host",
            hawk.chain(sine_cosine, decayed, squared_sum, scaled_vector, name="chain"),
            "host",
            None,
        ),
        ("standard_host", standard, "host", None),
        ("centred_host", centred, "host", None),
        ("gram_host", gram, "host", BuildSettings(linalg_form="team")),
        ("grad_host", grad, "host", BuildSettings(linalg_form="team")),
        ("by_segment_host", by_segment, "host", None),
        ("spline_contract_host", spline_contract, "host", None),
        ("mix_auto_host", mix_auto, "host", None),
        ("mix_auto_set_host", mix_auto, "host", None),
        ("mix_segmented_host", segmented(mix_auto), "host", None),
        ("mix_state_host", mix_state, "host", None),
        ("walker_host", walker, "host", None),
        ("walker_device", walker, "cuda", None),
        ("fill_mask_seg_device", segmented(fill_mask_seg), "cuda", None),
        ("pend_recorded_host", pend, "host", None),
        ("timed_recorded_host", timed, "host", None),
        ("keyed_store_reversed_host", keyed_store, "host", None),
    ]


def written(name: str, one, target: str, settings) -> dict:
    """The line of kernel `one` for `target`: what the front end hands the lowering to build it."""
    seen = []
    ask = backends.Backend.lower

    def record(self, request, dump, dialects):
        seen.append({"name": name, "request": request, "dump": dump, "dialects": dialects})
        return ask(self, request, dump, dialects)

    backends.Backend.lower = record
    try:
        cfg = bundle._resolved_settings(settings, (target,))
        with tempfile.TemporaryDirectory() as root:
            bundle._lowered(
                [one],
                [one.name],
                None,
                mode="float64",
                targets=(target,),
                cfg=cfg,
                options={},
                opt_level="",
                root=pathlib.Path(root),
                sizes=None,
                tools_needed=False,
                recordings=bundle._recordings(
                    [one], STEPS_PER_RECORD if name in RECORDED else None, reverse=name in REVERSED
                ),
            )
    finally:
        backends.Backend.lower = ask
    (call,) = seen
    call["request"] = {k: v for k, v in call["request"].items() if k not in MACHINE_MEMBERS}
    if name in ASKS_SEGMENTED_SET:
        call["request"].setdefault("settings", {})["auto_segmented_set"] = True
    return call


if __name__ == "__main__":
    lines = [json.dumps(written(*row), sort_keys=True) for row in calls()]
    DATA.write_text("\n".join(lines) + "\n")
