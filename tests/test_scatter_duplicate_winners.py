# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``jvp`` and ``vjp`` of ``hawk.scatter(y)[key] = v`` when samples share a key.

The element of ``y`` keeps the value of one sample, whichever the target lets arrive last. Its derivative belongs to the lowest
sample whose value equals the finished element by bits: the tangent of the element is that sample's, and only that sample receives the
element's adjoint. The oracle of every row is a NumPy scan of the finished plane for the first sample whose value has its bits.

The first group runs the derivative IR on a sample-by-sample interpreter, in the launches the kernel states, the stores of each in an
arbitrary sample order; no build is needed. The second group runs the built bundles on the host and, marked ``gpu``, on a card.
"""

from __future__ import annotations

import numpy as np
import pytest
from _eval import _address, _value
from conftest import _launch  # noqa: F401  (keeps the host-only hooks of the suite in force)

import hawk
from hawk import Index, Mutable, Scalar, Terminated, kernel
from hawk.diff import jvp, vjp, with_derivative
from hawk.trace.kernel import Kernel
from hawk._place import as_target

N = 600
CELLS = 5
#: values that make every key shared by samples of equal and of different values, signed zeros and NaN among them
VALUES = np.array([-1.5, 0.25, 7.0, 0.0, -0.0, np.nan])


@kernel
def put(key: Index, x: Scalar, y: Mutable[Scalar]):
    hawk.scatter(y)[key] = x


@kernel
def put_live(key: Index, x: Scalar, terminated: Terminated, y: Mutable[Scalar]):
    hawk.scatter(y)[key] = x


@kernel
def put_looped(key: Index, x: Scalar, y: Mutable[Scalar]):
    v = x
    for _ in range(3):
        v = 0.5 * v + 1.0
    hawk.scatter(y)[key] = v


KERNELS = {"plain": put, "terminated": put_live, "looped": put_looped}
KINDS = pytest.mark.parametrize("kind", KERNELS)


def _inputs(seed, kind):
    """Keys that repeat (the last cell is never hit), values with bit-equal and bit-different samples, the samples that are live."""
    rng = np.random.default_rng(seed)
    key = np.where(rng.random(N) < 0.5, 0, rng.integers(0, CELLS - 1, N)).astype(
        np.int32
    )
    x = rng.choice(VALUES, N)
    # the looped kernel stores 1 + x/2 + ...: the bits of its stored value are not those of x, so its inputs have no NaN
    x = np.where(np.isnan(x), 0.25, x) if kind == "looped" else x
    return key, x, rng.random(N) < 0.8 if kind == "terminated" else np.ones(N, bool)


def _stored(kind, x):
    """The value each sample stores: the closed form of the kernel body."""
    if kind != "looped":
        return x
    v = x.copy()
    for _ in range(3):
        v = 0.5 * v + 1.0
    return v


def _first_sample_winners(key, stored, live, finished):
    """Oracle: for each element, the lowest live sample whose stored value has the bits of the finished element, else -1."""
    bits = stored.view(np.int64)
    both_nan = np.isnan(stored) & np.isnan(finished[key])
    match = live & ((bits == finished.view(np.int64)[key]) | both_nan)
    winner = np.full(CELLS, -1)
    for sample in np.flatnonzero(match)[::-1]:
        winner[key[sample]] = sample
    return winner


# -- the derivative IR on a sample-by-sample interpreter ---------------------------------------------------------------------


def _apply(sinks, planes, env, order):
    """The sinks of one launch for every sample in ``order``: a store sets the element, a minimum takes the smaller, a sink
    with no index writes the sample's own cell."""
    for sample in order:
        scope = {**env(sample), "__sample__": sample, **planes}
        for sink in sinks:
            memo: dict = {}
            value = _value(sink.operands[0], scope, memo)
            target = planes[sink.field_text("name")]
            if len(sink.operands) == 1:
                target[sample] = value
                continue
            at = _address(
                [int(_value(i, scope, memo)) for i in sink.operands[1:]],
                target.shape,
                sink.field_text("edge"),
            )
            if at is not None:
                target[at] = (
                    min(target[at], value) if sink.field_text("op") == "min" else value
                )


def _in_launches(sinks, claims, planes, env, order):
    """The sinks as the launches the winner planes ``claims`` state: the stores of the ranked planes, the minimum of the sample
    numbers, then every other sink. The first two take their samples in ``order``, the order the primal run's samples arrived in."""
    stage = {ranked: 0 for ranked, _, _ in claims.values()} | dict.fromkeys(claims, 1)
    first, second, rest = (
        [s for s in sinks if stage.get(s.field_text("name"), 2) == at]
        for at in range(3)
    )
    for launch, samples in ((first, order), (second, order), (rest, range(N))):
        _apply(launch, planes, env, samples)


def _made(derived, like):
    """The planes the run makes for ``derived``: winners start at the largest unsigned sample number, values at zero."""
    planes = {}
    for winners, (run, _, made) in derived.winner_planes.items():
        planes[winners] = np.full(like.shape, np.iinfo(np.uint32).max, np.uint32)
        if made:
            planes[run] = np.zeros(like.shape)
    return planes


def _finished(kind, key, x, live, order):
    """The primal's plane after a run whose samples arrive in ``order``."""
    y = np.zeros(CELLS)
    primal = KERNELS[kind]
    for sample in order:
        if live[sample]:
            env = {
                "key": key[sample],
                "x": x[sample],
                "terminated": False,
                "__sample__": sample,
            }
            sink = primal.sinks[0]
            y[int(key[sample])] = _value(sink.operands[0], env, {})
    return y


@KINDS
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_tangent_of_an_element_is_the_tangent_of_the_lowest_sample_whose_value_is_the_element(
    kind, seed
):
    # oracle: the first-sample bit scan of the finished plane
    rng = np.random.default_rng(seed)
    order = rng.permutation(N)
    key, x, live = _inputs(seed, kind)
    finished = _finished(kind, key, x, live, order)
    won = _first_sample_winners(key, _stored(kind, x), live, finished)
    assert (won[: CELLS - 1] >= 0).all()
    dx = rng.normal(size=N)
    derived = jvp(KERNELS[kind], wrt=("x",))
    planes = {"dot_y": np.full(CELLS, 7.5), **_made(derived, finished)}
    env = lambda sample: {
        "key": key[sample],
        "x": x[sample],
        "dot_x": dx[sample],
        "terminated": not live[sample],
    }  # noqa: E731
    _in_launches(derived, derived.winner_planes, planes, env, order)
    tangent_of_sample = dx * (0.125 if kind == "looped" else 1.0)
    want = np.where(won >= 0, tangent_of_sample[np.maximum(won, 0)], 7.5)
    assert planes["dot_y"].tolist() == want.tolist()


@KINDS
@pytest.mark.parametrize("seed", [4, 5, 6])
def test_only_the_lowest_sample_whose_value_is_the_element_receives_its_adjoint(
    kind, seed
):
    # oracle: the closed form over the first-sample bit scan of the finished plane
    rng = np.random.default_rng(seed)
    order = rng.permutation(N)
    key, x, live = _inputs(seed, kind)
    finished = _finished(kind, key, x, live, order)
    won = _first_sample_winners(key, _stored(kind, x), live, finished)
    bar_y = rng.normal(size=CELLS)
    derived = vjp(KERNELS[kind], wrt=("x",))
    planes = {"bar_x": np.zeros(N), "bar_y": bar_y, **_made(derived, finished)}
    env = lambda sample: {"key": key[sample], "x": x[sample], "terminated": not live[sample]}  # noqa: E731
    _in_launches(derived, derived.winner_planes, planes, env, order)
    gain = 0.125 if kind == "looped" else 1.0
    want = np.where(won[key] == np.arange(N), gain * bar_y[key], 0.0)
    assert planes["bar_x"].tolist() == want.tolist()
    assert np.count_nonzero(planes["bar_x"]) <= CELLS - 1


def test_a_positive_and_a_negative_zero_are_different_winners():
    # every sample of a key holds a zero of one sign or the other: the element keeps one, and the lowest sample of that sign wins
    key = np.zeros(N, np.int32)
    x = np.where(np.arange(N) % 3 == 0, -0.0, 0.0)
    live = np.ones(N, bool)
    for seed in range(4):
        order = np.random.default_rng(seed).permutation(N)
        finished = _finished("plain", key, x, live, order)
        won = _first_sample_winners(key, x, live, finished)
        assert won[0] == (0 if np.signbit(finished[0]) else 1)
        derived = vjp(put, wrt=("x",))
        planes = {
            "bar_x": np.zeros(N),
            "bar_y": np.ones(CELLS),
            **_made(derived, finished),
        }
        env = lambda sample: {"key": key[sample], "x": x[sample], "terminated": False}  # noqa: E731
        _in_launches(derived, derived.winner_planes, planes, env, order)
        assert np.flatnonzero(planes["bar_x"]).tolist() == [won[0]]


def test_the_derivative_of_a_derivative_of_a_keyed_store_is_refused_by_name():
    with pytest.raises(hawk.HawkError, match="is itself differentiated"):
        jvp(vjp(put, wrt=("x",)))


def test_a_kernel_made_with_its_derivative_stores_once_and_follows_the_sample_whose_value_it_stored():
    # oracle: the first-sample bit scan of the plane the same launch stored
    both = with_derivative(put, wrt=("x",))
    assert both.winner_planes == {"dot_y_winner": ("y", "dot_y", False)}
    for seed in range(3):
        rng = np.random.default_rng(seed)
        order = rng.permutation(N)
        key, x, live = _inputs(seed, "plain")
        dx = rng.normal(size=N)
        planes = {
            "y": np.zeros(CELLS),
            "dot_y": np.full(CELLS, 7.5),
            **_made(both, np.zeros(CELLS)),
        }
        env = lambda sample: {
            "key": key[sample],
            "x": x[sample],
            "dot_x": dx[sample],
            "terminated": False,
        }  # noqa: E731
        _in_launches(both.sinks, both.winner_planes, planes, env, order)
        won = _first_sample_winners(key, x, live, planes["y"])
        assert (
            planes["y"].view(np.int64).tolist()
            == _finished("plain", key, x, live, order).view(np.int64).tolist()
        )
        assert (
            planes["dot_y"].tolist()
            == np.where(won >= 0, dx[np.maximum(won, 0)], 7.5).tolist()
        )


def test_a_derivative_made_for_a_direct_run_ranks_the_plane_the_run_makes():
    assert jvp(put, wrt=("x",)).winner_planes == {
        "dot_y_winner": ("dot_y_run", "dot_y", True)
    }
    assert vjp(put, wrt=("x",)).winner_planes == {
        "bar_y_winner": ("bar_y_run", "bar_y", True)
    }


def test_the_request_states_the_planes_the_run_makes_and_the_plane_each_takes_its_extents_from():
    from hawk.artifact.request import _member

    kernel_ = Kernel("put_vjp", vjp(put, wrt=("x",)))
    declared = _member(kernel_, "put_vjp", {s: i for i, s in enumerate(kernel_.sinks)})[
        "declared"
    ]
    made = {slot["name"]: slot for slot in declared if "like" in slot}
    assert {name: slot["like"] for name, slot in made.items()} == {
        "bar_y_run": "bar_y",
        "bar_y_winner": "bar_y",
    }
    assert (
        made["bar_y_winner"]["winner_of"] == "bar_y_run"
        and "winner_of" not in made["bar_y_run"]
    )
    assert (
        made["bar_y_run"]["dtype"] == "F64"
        and made["bar_y_winner"]["dtype"] == "Uint32"
    )


def test_the_reverse_of_a_recorded_graph_ranks_the_plane_the_recorded_run_finished():
    from hawk.artifact.request import _member
    from hawk.diff.recording import graph_reverse_unit

    unit = graph_reverse_unit(put)
    assert unit.kernel.winner_planes == {"bar_y_winner": ("y", "bar_y", False)}
    assert ("y", "Finished") in {
        (link["slot"], link["form"]) for link in unit.facts["links"]
    }
    declared = _member(
        unit.kernel, "put_vjp", {s: i for i, s in enumerate(unit.kernel.sinks)}
    )["declared"]
    assert {slot["role"] for slot in declared if slot["name"] == "y"} == {"Lookup"}
    assert {slot["name"] for slot in declared if "like" in slot} == {"bar_y_winner"}


def test_every_stage_of_a_reverse_cut_into_stages_is_the_reverse_kernels_unit(
    tmp_path, cache_dir
):
    """The primal's description names the unit the reverse kernel is loaded by, and that unit lists the reverse kernel's own
    stages: the units after the one that carries the derived record are the reverse kernel's."""
    from hawk.diff.recording import graph_reverse_unit

    name = graph_reverse_unit(put).kernel.name
    bundle = hawk.build(
        [put], tmp_path, targets=("host",), cache_dir=cache_dir, reverse=True
    )
    described = {a.name: a.description for a in bundle.artifacts}
    (record,) = described["put"]["derived"]
    assert record["role"] == "step_vjp" and record["kernel"] == name
    assert [
        stage["kernel"] for stage in as_target(described[name], "host")["stages"]
    ] == [
        name,
        f"{name}_2",
    ]


# -- the built bundles -----------------------------------------------------------------------------------------------------

STRUCTURES = pytest.mark.parametrize(
    "structure", [hawk.HostSerial, hawk.HostTeam], ids=["one_thread", "team"]
)


@pytest.fixture(scope="module")
def built(tmp_path_factory, cache_dir):
    """The bundles of each primal and its two derivatives (a bundle holds one execution axis)."""
    out = {}
    for label, primal in KERNELS.items():
        kernels = (
            primal,
            Kernel(f"{label}_jvp", jvp(primal, wrt=("x",))),
            Kernel(f"{label}_vjp", vjp(primal, wrt=("x",))),
        )
        out[label] = {
            k.name: hawk.build(
                [k],
                tmp_path_factory.mktemp(k.name),
                precision="float64",
                targets=("host",),
                cache_dir=cache_dir,
            )
            for k in kernels
        }
    return out


def _run(bundles, name, structure, **planes):
    hawk.plan(hawk.load(bundles[name].directory, name), structure).bind(
        **planes
    ).launch()


def _bundle_rows(bundles, label, structure, seed):
    """The primal run, then the forward and the reverse derivatives of the same inputs; returns the oracle's winners, the tangent
    plane and the gradient plane."""
    rng = np.random.default_rng(seed)
    key, x, live = _inputs(seed, label)
    extra = {"terminated": ~live} if label == "terminated" else {}
    finished = np.zeros(CELLS)
    _run(bundles, KERNELS[label].name, structure, key=key, x=x, y=finished, **extra)
    won = _first_sample_winners(key, _stored(label, x), live, finished)
    dx, bar_y = rng.normal(size=N), rng.normal(size=CELLS)
    dot_y, bar_x = np.full(CELLS, 7.5), np.zeros(N)
    _run(
        bundles, f"{label}_jvp", structure, key=key, x=x, dot_x=dx, dot_y=dot_y, **extra
    )
    _run(
        bundles,
        f"{label}_vjp",
        structure,
        key=key,
        x=x,
        bar_y=bar_y,
        bar_x=bar_x,
        **extra,
    )
    return key, won, (dx, dot_y), (bar_y, bar_x), (_stored(label, x), live)


def _first_samples_by_value(key, stored, live):
    """For each element, the lowest live sample of each distinct stored value (by bits): the samples a run may name the winner, since
    the sample that arrives last is the target's to choose and a derivative runs the store again."""
    bits = stored.view(np.int64)
    return [
        {
            int(np.flatnonzero(live & (key == cell) & (bits == b))[0])
            for b in np.unique(bits[live & (key == cell)])
        }
        for cell in range(CELLS)
    ]


def _assert_a_winner_each(key, stored, live, kind, rows):
    """Every element's tangent and its one adjoint sample belong to the first sample of one of the values the samples hold."""
    (dx, dot_y), (bar_y, bar_x) = rows
    gain = 0.125 if kind == "looped" else 1.0
    for cell, samples in enumerate(_first_samples_by_value(key, stored, live)[: CELLS - 1]):
        assert dot_y[cell] in {gain * dx[sample] for sample in samples}
        (sample,) = np.flatnonzero((bar_x != 0) & (key == cell))
        assert sample in samples and bar_x[sample] == gain * bar_y[cell]
    assert dot_y[CELLS - 1] == 7.5 and not bar_x[key == CELLS - 1].any()


@STRUCTURES
@KINDS
@pytest.mark.parametrize("seed", [1, 2])
def test_the_built_derivatives_follow_the_lowest_sample_of_the_value_the_element_kept(
    built, kind, structure, seed
):
    # oracle: the first-sample bit scan of the stored values, whose finished plane is that of the primal run on one thread; on a
    # team each derivative makes its own run of the store, so the winner is the first sample of one of the values the samples hold
    key, won, (dx, dot_y), (bar_y, bar_x), (stored, live) = _bundle_rows(
        built[kind], kind, structure, seed
    )
    gain = 0.125 if kind == "looped" else 1.0
    _assert_a_winner_each(key, stored, live, kind, ((dx, dot_y), (bar_y, bar_x)))
    if structure is hawk.HostSerial:
        assert (
            dot_y.tolist()
            == np.where(won >= 0, gain * dx[np.maximum(won, 0)], 7.5).tolist()
        )
        assert (
            bar_x.tolist()
            == np.where(won[key] == np.arange(N), gain * bar_y[key], 0.0).tolist()
        )


def test_the_built_reverse_is_the_transpose_of_the_built_forward_on_heavy_sharing(
    built,
):
    # oracle: <bar_y, J v> = <J^T bar_y, v> with J built by the forward kernel and J^T by the reverse kernel; one thread, where
    # both derivatives make the same run of the store
    _, _, (dx, dot_y), (bar_y, bar_x), _ = _bundle_rows(
        built["plain"], "plain", hawk.HostSerial, 3
    )
    seen = dot_y != 7.5
    assert np.isclose(bar_y[seen] @ dot_y[seen], bar_x @ dx, rtol=1e-12)


@STRUCTURES
def test_a_built_kernel_made_with_its_derivative_follows_the_sample_whose_value_it_stored(
    tmp_path, cache_dir, structure
):
    # oracle: the first-sample bit scan of the plane the same launch stored
    both = with_derivative(put, wrt=("x",))
    bundle = hawk.build(
        [both], tmp_path, precision="float64", targets=("host",), cache_dir=cache_dir
    )
    rng = np.random.default_rng(1)
    key, x, live = _inputs(1, "plain")
    dx = rng.normal(size=N)
    y, dot_y = np.zeros(CELLS), np.full(CELLS, 7.5)
    hawk.plan(hawk.load(bundle.directory, both.name), structure).bind(
        key=key, x=x, dot_x=dx, y=y, dot_y=dot_y
    ).launch()
    won = _first_sample_winners(key, x, live, y)
    assert dot_y.tolist() == np.where(won >= 0, dx[np.maximum(won, 0)], 7.5).tolist()


@pytest.mark.gpu
@KINDS
def test_the_device_derivatives_follow_the_lowest_sample_whose_value_is_the_finished_element(
    kind, tmp_path, cache_dir
):
    import cupy as cp
    from conftest import refuse_device_row

    refuse_device_row()
    primal = KERNELS[kind]
    kernels = (
        Kernel(f"{kind}_jvp", jvp(primal, wrt=("x",))),
        Kernel(f"{kind}_vjp", vjp(primal, wrt=("x",))),
    )
    bundles = {
        k.name: hawk.build(
            [k],
            tmp_path / k.name,
            precision="float64",
            targets=("cuda", "host"),
            cache_dir=cache_dir,
        )
        for k in kernels
    }

    def run(name, **planes):
        hawk.plan(hawk.load(bundles[name].directory, name), hawk.DeviceKernel).bind(
            **planes
        ).launch()
        cp.cuda.Device().synchronize()

    rng = np.random.default_rng(1)
    key, x, live = _inputs(1, kind)
    extra = {"terminated": cp.asarray(~live)} if kind == "terminated" else {}
    dx, bar_y = rng.normal(size=N), rng.normal(size=CELLS)
    dot_y, bar_x = cp.full(CELLS, 7.5), cp.zeros(N)
    run(
        f"{kind}_jvp",
        key=cp.asarray(key),
        x=cp.asarray(x),
        dot_x=cp.asarray(dx),
        dot_y=dot_y,
        **extra,
    )
    run(
        f"{kind}_vjp",
        key=cp.asarray(key),
        x=cp.asarray(x),
        bar_y=cp.asarray(bar_y),
        bar_x=bar_x,
        **extra,
    )
    # each derivative makes its own run of the store on the card, so the winner is the first sample of one of the values held
    _assert_a_winner_each(
        key, _stored(kind, x), live, kind, ((dx, dot_y.get()), (bar_y, bar_x.get()))
    )


def _recorded_reverse(kind, seed, device):
    """A graph recording one launch of the kernel, reversed: the primal's inputs, its finished plane, the seeds and the gradient."""
    key, x, live = _inputs(seed, kind)
    extra = {"terminated": ~live} if kind == "terminated" else {}
    y, seeds = np.zeros(CELLS), np.random.default_rng(seed).normal(size=CELLS)
    if device:
        import cupy as cp

        key, x, y, seeds = (cp.asarray(a) for a in (key, x, y, seeds))
        extra = {k: cp.asarray(v) for k, v in extra.items()}
    graph = hawk.Graph(record=True)
    graph.add(hawk.deploy(KERNELS[kind], reverse=True).bind(key=key, x=x, y=y, **extra))
    graph.build()
    graph.launch()
    got = hawk.reverse(graph.record, {"y": seeds.copy()})
    to_host = (lambda a: a.get()) if device else np.asarray
    return key, x, live, to_host(y), to_host(seeds), to_host(got["x"])


def _assert_the_lowest_sample_of_the_finished_element_is_the_one_given_the_cotangent(
    kind, seed, device
):
    # oracle: the first-sample bit scan of the stored values against the plane the recorded run finished; exact on any structure
    key, x, live, finished, seeds, gx = _recorded_reverse(kind, seed, device)
    key, x = (a.get() if device else a for a in (key, x))
    won = _first_sample_winners(key, _stored(kind, x), live, finished)
    gain = 0.125 if kind == "looped" else 1.0
    assert (
        gx.tolist()
        == np.where(won[key] == np.arange(N), gain * seeds[key], 0.0).tolist()
    )


@KINDS
@pytest.mark.parametrize("seed", [1, 2])
def test_the_reverse_of_a_recorded_graph_gives_the_cotangent_of_an_element_to_the_lowest_sample_that_stored_its_value(
    kind, seed
):
    _assert_the_lowest_sample_of_the_finished_element_is_the_one_given_the_cotangent(
        kind, seed, False
    )


@pytest.mark.gpu
@KINDS
def test_the_reverse_of_a_recorded_graph_on_a_card_follows_the_winners_of_the_finished_element(
    kind,
):
    from conftest import refuse_device_row

    refuse_device_row()
    _assert_the_lowest_sample_of_the_finished_element_is_the_one_given_the_cotangent(
        kind, 1, True
    )
