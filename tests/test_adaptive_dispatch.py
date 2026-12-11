# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""An automatic dispatch group of a runner is decided by the library as the run goes: the build asks for the segmented form
beside the fused one, the run looks at the live branch mix and says what it chose (``RunReport.dispatch``,
``RunReport.class_sorts``). Every row holds the planes against the same run with ``dispatch="switch"``, bit for bit; the mix
against NumPy's count of the live classes. The rows that need a card to prefer the split form are marked ``gpu``: the host's
cost model cannot tell the branches apart until the host writer states per-branch vectorisation."""

from __future__ import annotations

import numpy as np
import pytest

import hawk
import hawk.math as M
from hawk import HawkError, Index, Mutable, Param, Scalar, Terminated, Vector
from hawk.ext import Guard, Kind

N = 256
K = 3
RNG = np.random.default_rng(5)
CLASSES = RNG.integers(0, K, N).astype(np.int32)
BRANCH = RNG.uniform(0.5, 2.0, (K, N))


def _heavy(x, rounds):
    for _ in range(rounds):
        x = M.sin(x) * 1.0001 + 0.5
    return x


@hawk.kernel(steps=1)
def grow(k: Index, bs: Vector[K], limit: Param, terminated: Terminated, y: Mutable[Scalar]):
    total = y + M.dispatch(k, [bs[0], _heavy(bs[1], 16), bs[2] * 3.0], strategy="auto")
    y = total
    terminated = total >= limit


@hawk.kernel(kind=Kind("adaptive_rows", guard=Guard(active_set=True)), steps=1)
def grow_compacting(k: Index, bs: Vector[K], limit: Param, terminated: Terminated, y: Mutable[Scalar]):
    total = y + M.dispatch(k, [bs[0], _heavy(bs[1], 16), bs[2] * 3.0], strategy="auto")
    y = total
    terminated = total >= limit


@hawk.kernel(steps="auto")
def grow_auto_steps(k: Index, bs: Vector[K], limit: Param, terminated: Terminated, y: Mutable[Scalar]):
    total = y + M.dispatch(k, [bs[0], _heavy(bs[1], 16), bs[2] * 3.0], strategy="auto")
    y = total
    terminated = total >= limit


@hawk.kernel(steps=1)
def bystander(y: Mutable[Scalar]):
    y = y + 0.0


@hawk.kernel(steps=1)
def other(terminated: Terminated, y: Mutable[Scalar]):
    y = y + 0.0
    terminated = y >= 0.0


def _run(model=grow, classes=CLASSES, **options):
    return hawk.simulate(model, max_steps=200, k=classes.copy(), bs=BRANCH.copy(), limit=20.0, y=np.zeros(N), **options)


def test_a_runner_over_an_automatic_group_reports_what_the_library_decided():
    report = _run().report
    (group, (policy, mix, gain)), = report.dispatch.items()
    assert group == "dispatch0" and policy in ("switch", "segmented") and gain > 0.0
    assert report.class_sorts >= 0 and report.launches > 0


def test_the_mix_of_a_run_that_stays_fused_is_the_count_of_the_live_classes_at_its_one_look():
    """Oracle: every sample is live at the first look, so the mix is NumPy's bincount of the classes."""
    (policy, mix, gain), = _run().report.dispatch.values()
    assert policy == "switch"
    assert mix == tuple(np.bincount(CLASSES, minlength=K))


def test_a_run_that_stays_fused_sorts_nothing_and_its_planes_equal_the_switch_run_bit_for_bit():
    adaptive, fixed = _run(), _run(dispatch="switch")
    assert adaptive.report.class_sorts == 0 and fixed.report.dispatch is None
    np.testing.assert_array_equal(adaptive.y, fixed.y)
    np.testing.assert_array_equal(adaptive.terminated, fixed.terminated)


def test_none_and_auto_are_the_same_run():
    stated = _run(dispatch="auto")
    np.testing.assert_array_equal(stated.y, _run().y)
    assert stated.report.dispatch.keys() == _run().report.dispatch.keys()


def test_a_fixed_strategy_makes_a_run_the_library_does_not_decide():
    for strategy in ("switch", "predicated"):
        report = _run(dispatch=strategy).report
        assert report.dispatch is None and report.class_sorts == 0


def test_a_group_dict_states_a_strategy_per_group_and_refuses_a_group_no_kernel_has():
    assert _run(dispatch={"dispatch0": "auto"}).report.dispatch is not None
    assert _run(dispatch={"dispatch0": "switch"}).report.dispatch is None
    with pytest.raises(HawkError, match=r"dispatch= names \['nowhere'\], which no kernel has as a dispatch group"):
        _run(dispatch={"nowhere": "switch"})


def test_an_active_set_runs_the_group_fused_by_default_and_the_library_refuses_its_segmented_set_by_name():
    """The units of a segmented form cannot read the index map of an active set, so the build refuses them for a kernel built
    for one; the default does not ask for them, and the planes are those of the fixed strategy."""
    adaptive = _run(grow_compacting, active=hawk.ActiveSet(every=8))
    fixed = _run(grow_compacting, dispatch="switch", active=hawk.ActiveSet(every=8))
    assert adaptive.report.dispatch is None
    np.testing.assert_array_equal(adaptive.y, fixed.y)
    with pytest.raises(HawkError, match="an active set cannot read an index map in a segmented unit"):
        _run(grow_compacting, dispatch="auto", active=hawk.ActiveSet(every=8))


# what a run is asked to do and what it takes as written

def test_a_recorded_run_takes_no_dispatch():
    with pytest.raises(HawkError, match="record=True runs each step fused, so dispatch= cannot be combined with it"):
        _run(record=True, dispatch="auto")


def test_a_kernel_of_automatic_steps_runs_fused_by_default_and_the_library_refuses_an_explicit_auto():
    assert _run(model=grow_auto_steps).report.dispatch is None
    with pytest.raises(HawkError, match="a steps word: not written in a SEGMENTED group"):
        _run(model=grow_auto_steps, dispatch="auto")


def test_a_model_of_several_plans_runs_fused_by_default_and_the_library_refuses_an_explicit_auto():
    state = np.zeros(N)
    runner = hawk.until_done([grow, bystander], max_steps=5, k=CLASSES.copy(), bs=BRANCH.copy(), limit=20.0, y=state)
    assert runner.run().dispatch is None
    runner.close()
    with pytest.raises(HawkError, match="is the whole step of its runner, not one plan of several"):
        hawk.until_done([grow, bystander], max_steps=5, dispatch="auto", k=CLASSES.copy(), bs=BRANCH.copy(), limit=20.0,
                        y=np.zeros(N))


def test_a_refined_run_without_dispatch_runs_fused():
    runner_options = {"events": "refine"}
    with pytest.raises(HawkError):                     # the kernel declares no time_step: refine is refused by name, not by dispatch
        _run(**runner_options)


# builds: the segmented set is built for a runner over an automatic group and for nothing else

def test_the_segmented_set_is_built_for_a_runner_and_a_plain_deploy_builds_none(tmp_path, monkeypatch):
    monkeypatch.setenv("HAWK_CACHE_DIR", str(tmp_path))

    def units() -> set:
        return {path.stem for path in tmp_path.glob("deploy/*/*.json") if path.stem != "manifest"}

    hawk.deploy(grow)
    assert units() == {"grow"}
    _run()
    assert units() == {"grow", "grow__k0", "grow__k1", "grow__k2", "grow__cls"}
    builds = len(list(tmp_path.glob("deploy/*")))
    _run()
    assert len(list(tmp_path.glob("deploy/*"))) == builds           # a second run of the same model builds nothing


def test_a_runner_over_a_kernel_with_no_automatic_group_builds_nothing_more(tmp_path, monkeypatch):
    monkeypatch.setenv("HAWK_CACHE_DIR", str(tmp_path))
    hawk.simulate(other, max_steps=2, y=np.zeros(N))
    assert {path.stem for path in tmp_path.glob("deploy/*/*.json") if path.stem != "manifest"} == {"other"}
    assert len(list(tmp_path.glob("deploy/*"))) == 1


# the rows that need a card to prefer the split form (Linux lane: `-m gpu` on a machine with a device)

def _skewed(rng, share):
    """Classes of which the share ``share`` are the heavy branch 1."""
    return np.where(rng.random(N) < share, 1, 0).astype(np.int32)


@pytest.mark.gpu
def test_on_a_card_a_skewed_mix_is_split_and_its_planes_equal_the_switch_run_bit_for_bit():
    import cupy as cp

    classes = _skewed(np.random.default_rng(1), 0.03)
    split = hawk.simulate(grow, max_steps=200, k=cp.asarray(classes), bs=cp.asarray(BRANCH), limit=20.0, y=cp.zeros(N))
    fixed = hawk.simulate(grow, max_steps=200, dispatch="switch", k=cp.asarray(classes), bs=cp.asarray(BRANCH), limit=20.0,
                          y=cp.zeros(N))
    (policy, mix, gain), = split.report.dispatch.values()
    assert policy == "segmented" and gain > 1.0 and split.report.class_sorts > 0
    np.testing.assert_array_equal(cp.asnumpy(split.y), cp.asnumpy(fixed.y))


@pytest.mark.gpu
def test_on_a_card_a_uniform_mix_stays_fused_and_sorts_nothing():
    import cupy as cp

    result = hawk.simulate(grow, max_steps=200, k=cp.asarray(CLASSES), bs=cp.asarray(BRANCH), limit=20.0, y=cp.zeros(N))
    (policy, mix, gain), = result.report.dispatch.values()
    assert policy == "switch" and result.report.class_sorts == 0


@pytest.mark.gpu
def test_on_a_card_a_mix_that_changes_mid_run_switches_once_to_fused():
    """The heavy samples stop early, so the live mix at a later look is uniform and the split is left for good."""
    import cupy as cp

    classes = _skewed(np.random.default_rng(2), 0.03)
    bs = BRANCH.copy()
    bs[1] *= 40.0                       # the heavy branch adds the most per step: its samples reach the limit first
    split = hawk.simulate(grow, max_steps=400, k=cp.asarray(classes), bs=cp.asarray(bs), limit=20.0, y=cp.zeros(N))
    fixed = hawk.simulate(grow, max_steps=400, dispatch="switch", k=cp.asarray(classes), bs=cp.asarray(bs), limit=20.0,
                          y=cp.zeros(N))
    (policy, mix, gain), = split.report.dispatch.values()
    assert policy == "switch" and split.report.class_sorts > 0
    np.testing.assert_array_equal(cp.asnumpy(split.y), cp.asnumpy(fixed.y))
