# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A value reduced over samples and read later is a launch boundary.

* **two stages** — ``z = x / hawk.sum(x)`` is two kernels; ``hawk.run``
  runs them with the host finish between, matches numpy, is bitwise the same
  stages run by a team plan, and is within a stated count of
  ulps of the correctly rounded value;
* **three stages** — a chain whose reduction reads an earlier cell;
* **derivative** — the vjp is taken on the unsplit kernel and then split; its
  gradient matches central differences;
* **one stage** — a kernel that reads no reduction is one kernel, as before;
* **cache** — each stage is its own compile: a change after the cut
  recompiles only the later stage;
* **sidecar** — ``stages`` names every stage's cells and recomputed values.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from _oracle import sidecar_at
from conftest import assert_within, sidecar_of, sum_bound
from test_plan_verbs import _counting_compiler

import hawk
import hawk.diff
import hawk.math
from hawk import HawkError, Kernel, Mutable, Param, Scalar, Vector, kernel, runtime
from hawk._place import as_target
from hawk.artifact import build, build_bundle

SIZES = (1, 31, 33, 1000, 65536)
RUN = 4096


@kernel
def share(x: Scalar, z: Mutable[Scalar]):
    z = x / hawk.sum(x)


@kernel
def standard(x: Scalar, mu: Mutable[Scalar], z: Mutable[Scalar], t: Mutable[Scalar]):
    mu = hawk.mean(x)
    v = hawk.mean((x - mu) * (x - mu))
    z = (x - mu) / hawk.math.sqrt(v)
    t = hawk.sum(z * z)


@kernel
def wave(x: Scalar, k: Param, z: Mutable[Scalar]):
    y = hawk.math.sin(k * x)
    z = y / hawk.sum(y * y)


@kernel
def centred(x: Scalar, z: Mutable[Vector[3]]):
    v = hawk.math.vec(x, x * x, 2.0 * x)
    z = v - hawk.mean(v)


@kernel
def scaled_two(x: Scalar, z: Mutable[Scalar]):
    z = 2.0 * x / hawk.sum(x)


@kernel
def scaled_three(x: Scalar, z: Mutable[Scalar]):
    z = 3.0 * x / hawk.sum(x)


@kernel
def rescale(y: Mutable[Scalar], z: Mutable[Scalar]):
    z = y / hawk.sum(y)
    y = 2.0 * y


@kernel
def stored_vec(x: Scalar, tot: Mutable[Vector[3]], z: Mutable[Vector[3]]):
    v = hawk.math.vec(x, x * x, 2.0 * x)
    tot = hawk.sum(v)
    z = v / hawk.sum(v)


@kernel
def split_keyed(x: Scalar, z: Mutable[Scalar], acc: Mutable[Scalar]):
    j, _ = hawk.math.split_index(RUN)
    hawk.scatter(acc)[j] += x
    z = x / hawk.sum(x)


@kernel
def plain(x: Scalar, t: Mutable[Scalar]):
    t = hawk.sum(x * x)


def _bundle(kernels, tmp, mode, cache_dir):
    return build_bundle(
        kernels,
        tmp,
        mode=mode,
        targets=("host",),
        cache_dir=cache_dir,
        options={"host.profile": "native"},
    )


def _x(n, mode, lo=0.5):
    return np.random.default_rng(n).uniform(lo, 2.0, n).astype(mode)


@pytest.fixture(scope="module", params=["float64", "float32"])
def built(request, tmp_path_factory, cache_dir):
    mode = request.param
    out = {
        k.name: _bundle(
            [k], tmp_path_factory.mktemp(f"split_{k.name}_{mode}"), mode, cache_dir
        )
        for k in (share, standard, centred)
    }
    return out, mode


def _tol(mode):
    return 1e-12 if mode == "float64" else 2e-5


# -- two stages -------------------------------------------------------------


def test_a_read_reduction_is_two_stages(tmp_path, cache_dir):
    bundle = _bundle([share], tmp_path, "float64", cache_dir)
    found = as_target(sidecar_of(bundle, "share"), "host")["stages"]
    assert [(st["cells_in"], st["cells_out"]) for st in found] == [
        ([], ["cut0"]),
        (["cut0"], []),
    ]


@pytest.mark.parametrize("n", SIZES)
def test_two_stages_through_hawk_run_match_numpy(built, n):
    bundles, mode = built
    x = _x(n, mode)
    z = np.full(n, np.nan, dtype=mode)
    runtime.run(runtime.load(bundles["share"].directory, "share"), x=x, z=z)
    want = x.astype(np.float64) / x.astype(np.float64).sum()
    np.testing.assert_allclose(z, want, rtol=_tol(mode), atol=0)


def _planned_stages(bundle, name, **inputs):
    """The stages of ``name`` run by a team plan: the host threads share each stage, where ``runtime.run`` runs it serially. A
    kernel that reads a value reduced over every sample runs over the whole range, so the plan cannot be cut into partitions."""
    hawk.plan(hawk.load(bundle.directory, name)).bind(**inputs).launch()


def _ulps_from(got, want, mode):
    """The largest distance of ``got`` from ``want`` in ulps of ``want`` at the plane's precision."""
    want = np.asarray(want, dtype=mode)
    return float(
        np.max(
            np.abs(np.asarray(got, dtype=np.float64) - want)
            / np.spacing(np.abs(want)).astype(np.float64)
        )
    )


#: The finish of a sum is a compensated sum, within one ulp of the exact sum rounded to the plane's precision. A value that
#: divides by it carries that ulp, relative to the sum, into the quotient (up to two ulps of the quotient, whose ulp may be
#: half as large relative to it) and adds the rounding of its own division and of the reference's: three ulps.
_QUOTIENT_ULPS = 3.0
_TOTAL_ULPS = 1.0


@pytest.mark.parametrize("n", SIZES)
def test_two_stages_through_hawk_run_are_bitwise_the_planned_stages_and_the_rounded_quotient(
    built, n
):
    bundles, mode = built
    x = _x(n, mode)
    z = np.full(n, np.nan, dtype=mode)
    runtime.run(runtime.load(bundles["share"].directory, "share"), x=x, z=z)
    planned = np.full(n, np.nan, dtype=mode)
    _planned_stages(bundles["share"], "share", x=x, z=planned)
    assert z.tobytes() == planned.tobytes()
    # the sum is the exactly rounded sum of the plane's values, and the quotient is formed in the plane's precision
    total = np.asarray(math.fsum(x.astype(np.float64).tolist()), dtype=mode)
    assert _ulps_from(z, x / total, mode) <= _QUOTIENT_ULPS


@pytest.mark.parametrize("n", (1, 33, 1000))
def test_a_stored_and_read_vector_sum_reuses_its_cell(tmp_path, cache_dir, n):
    bundle = _bundle([stored_vec], tmp_path, "float64", cache_dir)
    found = as_target(sidecar_of(bundle, "stored_vec"), "host")["stages"]
    assert [c for st in found for c in st["cells_out"]] == ["tot"]
    side = as_target(sidecar_at(bundle.directory, "stored_vec"), "host")
    assert set(side["cells"]) == {"tot"}
    x = _x(n, "float64")
    tot, z = np.zeros(3), np.full((3, n), np.nan)
    runtime.run(runtime.load(bundle.directory, "stored_vec"), x=x, tot=tot, z=z)
    v = np.stack([x, x * x, 2.0 * x])
    np.testing.assert_allclose(tot, v.sum(axis=1), rtol=1e-12, atol=0)
    np.testing.assert_allclose(z, v / v.sum(axis=1, keepdims=True), rtol=1e-12, atol=0)


@pytest.mark.parametrize("n", (1, 33, 1000))
def test_a_stored_and_read_vector_sum_is_bitwise_the_team_run_and_the_rounded_value(
    tmp_path, cache_dir, n
):
    bundle = _bundle([stored_vec], tmp_path, "float64", cache_dir)
    x = _x(n, "float64")
    tot, z = np.zeros(3), np.full((3, n), np.nan)
    runtime.run(runtime.load(bundle.directory, "stored_vec"), x=x, tot=tot, z=z)
    team_tot = np.zeros(3)
    team_z = hawk.deploy(stored_vec, cache_dir=cache_dir).run(x=x, tot=team_tot)
    assert (
        z.tobytes() == np.asarray(team_z, dtype=np.float64).reshape(z.shape).tobytes()
    )
    assert tot.tobytes() == team_tot.tobytes()
    # the value: each column's total is the exactly rounded sum of its terms, and the quotients divide by it
    v = np.stack([x, x * x, 2.0 * x])
    exact = np.array([math.fsum(row.tolist()) for row in v])
    assert _ulps_from(tot, exact, "float64") <= _TOTAL_ULPS
    assert _ulps_from(z, v / exact[:, None], "float64") <= _QUOTIENT_ULPS


# -- three stages -----------------------------------------------------------


@pytest.mark.parametrize("n", (1000, 65536))
def test_a_three_cut_chain_is_three_stages_and_matches_numpy(built, n):
    bundles, mode = built
    sidecar = as_target(sidecar_at(bundles["standard"].directory, "standard"), "host")
    assert [s["kernel"] for s in sidecar["stages"]] == [
        "standard",
        "standard_2",
        "standard_3",
    ]
    assert sorted(sidecar["cells"]) == ["cut0", "mu", "t"]
    x = _x(n, mode)
    mu, t = np.zeros(1, dtype=mode), np.zeros(1, dtype=mode)
    z = np.full(n, np.nan, dtype=mode)
    runtime.run(
        runtime.load(bundles["standard"].directory, "standard"), x=x, mu=mu, z=z, t=t
    )
    xd = x.astype(np.float64)
    tol = 1e-10 if mode == "float64" else 1e-3
    np.testing.assert_allclose(mu[0], xd.mean(), rtol=tol)
    np.testing.assert_allclose(z, (xd - xd.mean()) / xd.std(), rtol=tol, atol=tol)
    np.testing.assert_allclose(t[0], n, rtol=tol)


def test_a_vector_reduction_is_read_back_column_by_column(built):
    bundles, mode = built
    n = 1000
    x = _x(n, mode)
    z = np.full((3, n), np.nan, dtype=mode)
    runtime.run(runtime.load(bundles["centred"].directory, "centred"), x=x, z=z)
    v = np.stack([x, x * x, 2.0 * x]).astype(np.float64)
    np.testing.assert_allclose(
        z, v - v.mean(axis=1, keepdims=True), rtol=1e-3, atol=_tol(mode) * 10
    )


def test_a_store_waits_for_the_last_stage_reading_the_planes_earlier_value(
    tmp_path, cache_dir
):
    bundle = _bundle([rescale], tmp_path, "float64", cache_dir)
    first = as_target(sidecar_of(bundle, "rescale"), "host")["stages"]
    assert [(st["cells_in"], st["cells_out"]) for st in first] == [
        ([], ["cut0"]),
        (["cut0"], []),
    ]
    y0 = _x(100, "float64")
    y, z = y0.copy(), np.zeros(100)
    runtime.run(runtime.load(bundle.directory, "rescale"), y=y, z=z)
    np.testing.assert_allclose(z, y0 / y0.sum(), rtol=1e-12)
    np.testing.assert_array_equal(y, 2.0 * y0)


def test_a_split_kernel_runs_every_sample(built):
    bundles, mode = built
    kernel_ = runtime.load(bundles["share"].directory, "share")
    with pytest.raises(HawkError, match="every sample"):
        runtime.run(kernel_, x=_x(64, mode), z=np.zeros(64, dtype=mode), count=32)


def test_build_names_build_bundle_for_a_split_kernel(tmp_path, cache_dir):
    with pytest.raises(HawkError, match="build_bundle"):
        build(share, tmp_path, targets=("host",), cache_dir=cache_dir)


def test_a_cut_inside_a_for_is_still_refused():
    with pytest.raises(HawkError, match="a collective.*inside a branch or a `for`"):

        @kernel
        def looped(x: Scalar, z: Mutable[Scalar]):
            acc = 0.0
            for _ in range(2):
                acc = acc + hawk.sum(x)
            z = x / acc


@pytest.mark.parametrize("mode", ["float64", "float32"])
def test_a_cut_read_inside_a_for_runs_and_matches_numpy(tmp_path, cache_dir, mode):
    """A cut taken outside a ``for`` and read inside it builds, and every lane gets ``x + 3 * sum(x)``.

    Oracle: NumPy in float64. The cut's gap to the exact sum is ``sum_bound(x)`` (n - 1 roundings of
    the sum); the loop then costs 5 more roundings (two products, three adds) of at most
    ``|x| + 3 * sum(x)`` each, with ``eps / 2`` per rounding. The cut is read three times.
    """

    @kernel
    def with_index(x: Scalar, z: Mutable[Scalar]):
        s = hawk.sum(x)
        acc = x
        for i in range(3):
            acc = acc + s * i
        z = acc

    @kernel
    def alone(x: Scalar, z: Mutable[Scalar]):
        s = hawk.sum(x)
        acc = x
        for _ in range(3):
            acc = acc + s
        z = acc

    x = _x(1000, mode)
    total = float(np.sum(x, dtype=np.float64))
    want = x.astype(np.float64) + 3.0 * total
    eps = np.finfo(mode).eps
    bound = 3.0 * sum_bound(x, mode) + 5 * eps / 2 * (np.abs(x) + 3.0 * total)
    for looped in (with_index, alone):
        bundle = _bundle([looped], tmp_path / looped.name, mode, cache_dir)
        z = np.full(x.size, np.nan, dtype=mode)
        runtime.run(runtime.load(bundle.directory, looped.name), x=x, z=z)
        assert_within(z, want, bound)


def test_a_max_over_samples_read_in_the_body_has_no_derivative():
    @kernel
    def peak(x: Scalar, z: Mutable[Scalar]):
        z = x / hawk.max(x)

    with pytest.raises(HawkError, match="max over samples"):
        hawk.diff.vjp(peak)


# -- derivative -------------------------------------------------------------


@pytest.mark.parametrize("promoted", [False, True], ids=["param", "param_plane"])
def test_the_vjp_is_split_and_matches_central_differences(
    tmp_path, cache_dir, promoted
):
    primal = hawk.diff.param_planes(wave) if promoted else wave
    fwd = _bundle([wave], tmp_path / "f", "float64", cache_dir)
    grad = Kernel(primal.name + "_vjp", hawk.diff.vjp(primal, primal_unit=fwd.key))
    bundle = _bundle([grad], tmp_path / "g", "float64", cache_dir)
    # a promoted gradient is stored once by a stage of its own after the cut that sums it
    assert len(as_target(sidecar_of(bundle, grad.name), "host")["stages"]) == (
        4 if promoted else 3
    )
    n, k = 1000, 0.7
    x = _x(n, "float64", lo=-2.0)
    w = np.random.default_rng(7).uniform(-1.0, 1.0, n)

    def loss(kv):
        z = np.zeros(n)
        runtime.run(runtime.load(fwd.directory, "wave"), x=x, k=kv, z=z)
        return float(w @ z)

    bar_k = np.zeros(1) if promoted else np.zeros(n)
    runtime.run(
        runtime.load(bundle.directory, grad.name),
        x=x,
        bar_z=w,
        bar_x=np.zeros(n),
        bar_k=bar_k,
        k=np.array([k]) if promoted else k,
    )
    h = 1e-6
    fd = (loss(k + h) - loss(k - h)) / (2 * h)
    np.testing.assert_allclose(bar_k.sum(), fd, rtol=1e-6)


# -- one stage --------------------------------------------------------------


def test_a_kernel_reading_no_reduction_is_one_unchanged_kernel(tmp_path, cache_dir):
    bundle = _bundle([plain], tmp_path, "float64", cache_dir)
    assert [a.name for a in bundle.artifacts] == ["plain"]
    assert "stages" not in bundle.artifacts[0].description


# -- cache ------------------------------------------------------------------


def test_a_change_after_the_cut_recompiles_only_the_later_stage(tmp_path, monkeypatch):
    """Oracle: the compiler's own invocation count, from a wrapper around it. After the two-stage kernel is built, the kernel
    changed after its cut compiles fewer times than the same build into an empty cache: its first stage is the one already
    compiled."""
    wrapper, runs = _counting_compiler(tmp_path)
    monkeypatch.setenv("HAWK_CXX", str(wrapper))

    def count():
        return len(runs.read_text().split()) if runs.exists() else 0

    cache = str(tmp_path / "cache")
    _bundle([Kernel("scaled", scaled_two.sinks)], tmp_path / "a", "float64", cache)
    before = count()
    _bundle([Kernel("scaled", scaled_three.sinks)], tmp_path / "b", "float64", cache)
    after_change = count() - before
    _bundle(
        [Kernel("scaled", scaled_three.sinks)],
        tmp_path / "c",
        "float64",
        str(tmp_path / "empty"),
    )
    from_empty = count() - before - after_change
    assert 0 < after_change < from_empty


# -- sidecar ----------------------------------------------------------------


def test_the_first_stage_states_the_unit_that_lists_its_stages(built):
    """A split kernel runs as the unit that lists its stages, which is none of them: the first stage's sidecar names
    that unit, its digest and its slots, and the slots hold every plane of every stage the caller binds."""
    bundles, _ = built
    arts = {a.name: a.description for a in bundles["standard"].artifacts}
    source = as_target(arts["standard"], "host")["source"]
    assert source["name"] not in arts and len(source["digest"]) == 64
    caller_planes = {name for side in arts.values() for _role, name in side["arg_spec"]}
    assert (
        {"x", "mu", "z", "t"}
        <= set(source["slots"])
        <= caller_planes | {"cut0_comp", "mu_comp", "t_comp"}
    )
    assert "source" not in arts["standard_2"]


def test_the_first_stage_names_every_stage_and_cell(built):
    bundles, _ = built
    arts = {a.name: a.description for a in bundles["standard"].artifacts}
    assert list(arts) == ["standard", "standard_2", "standard_3"]
    first = as_target(arts["standard"], "host")
    stated = [
        {key: value for key, value in stage.items() if key != "description"}
        for stage in first["stages"]
    ]
    assert stated == [  # the library's record of a stage has no `recomputed` list
        {"kernel": "standard", "cells_in": [], "cells_out": ["mu"]},
        {"kernel": "standard_2", "cells_in": ["mu"], "cells_out": ["cut0"]},
        {"kernel": "standard_3", "cells_in": ["mu", "cut0"], "cells_out": ["t"]},
    ]
    for later in ("standard_2", "standard_3"):
        assert "stages" not in arts[later]
        assert ("lookup", "mu") in {tuple(p) for p in arts[later]["arg_spec"]}
    assert arts["standard_2"]["param_planes"] == ["mu"]
    assert arts["standard_3"]["cells"] == {"t": {"op": "sum", "columns": 1}}
    # a cell only a later stage reads is the kernel's own; a stored one is the caller's
    assert first["cells"] == {
        "mu": {"op": "sum", "columns": 1},
        "cut0": {"op": "sum", "columns": 1, "internal": True},
        "t": {"op": "sum", "columns": 1},
    }


# -- a keyed compensated sum inside a split kernel ---------------------------


@pytest.mark.parametrize("mode", ["float64", "float32"])
def test_a_keyed_compensated_sum_in_a_split_kernel_is_folded(tmp_path, cache_dir, mode):
    """The runtime owns the companion and folds it after the stage that
    writes it: the target alone is within eps * sum|w| (and one ulp) of ``math.fsum``."""
    bundle = _bundle([split_keyed], tmp_path, mode, cache_dir)
    n = 1 << 16
    rng = np.random.default_rng(7)
    x = (rng.uniform(-1, 1, n) * np.exp(rng.uniform(0, 8, n))).astype(mode)
    acc = np.zeros(n // RUN, dtype=mode)
    z = np.zeros(n, dtype=mode)
    runtime.run(runtime.load(bundle.directory, "split_keyed"), x=x, z=z, acc=acc)
    terms = x.astype(np.float64).reshape(-1, RUN)
    want = np.array([math.fsum(t) for t in terms])
    err = np.abs(acc.astype(np.float64) - want)
    assert np.all(err <= np.finfo(mode).eps * np.abs(terms).sum(axis=1))
    assert np.all(err <= np.abs(np.spacing(want.astype(mode))).astype(np.float64))
