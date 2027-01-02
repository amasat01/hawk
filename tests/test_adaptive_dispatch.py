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
from hawk.artifact import read_published
from hawk import HawkError, Index, Mutable, Param, Scalar, Terminated, Vector
from hawk.ext import Guard, Kind

N = 256
K = 3
LOOP_MAX = 4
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


@hawk.kernel(steps=1)
def grow_open(k: Index, n: Index, bs: Vector[K], limit: Param, terminated: Terminated, y: Mutable[Scalar]):
    heavy = bs[1]
    for _ in range(n):
        heavy = M.sin(heavy) * 1.0001 + 0.5
    total = y + M.dispatch(k, [bs[0], heavy, bs[2] * 3.0], strategy="auto")
    y = total
    terminated = total >= limit


@hawk.kernel(steps=1)
def grow_stated(k: Index, n: Index, bs: Vector[K], limit: Param, terminated: Terminated, y: Mutable[Scalar]):
    heavy = bs[1]
    for _ in range(n, max=LOOP_MAX):
        heavy = M.sin(heavy) * 1.0001 + 0.5
    total = y + M.dispatch(k, [bs[0], heavy, bs[2] * 3.0], strategy="auto")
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
    (group, (policy, mix, gain, entries, leaves)), = report.dispatch.items()
    assert group == "dispatch0" and policy in ("switch", "segmented") and gain > 0.0
    assert report.class_sorts >= 0 and report.launches > 0


def test_the_mix_of_a_run_that_stays_fused_is_the_count_of_the_live_classes_at_its_one_look():
    """Oracle: every sample is live at the first look, so the mix is NumPy's bincount of the classes."""
    (policy, mix, gain, entries, leaves), = _run().report.dispatch.values()
    assert policy == "switch"
    assert mix == tuple(np.bincount(CLASSES, minlength=K))


def test_a_run_whose_split_never_pays_counts_no_entry_and_no_leave():
    """On the host the group has no vectorisation verdicts, so its predicted gain stays under 1 (0.44 for 8 heavy samples of 256, 0.86
    for half of them, measured) and no run enters the split form from cost alone: the entering rows are the ``gpu`` ones below and the
    door's own (``door_test.c``, the AUTO runs of its recorded decisions)."""
    for heavy_share in (0.03, 0.5):
        (policy, mix, gain, entries, leaves), = _run(classes=_skewed(np.random.default_rng(1), heavy_share)).report.dispatch.values()
        assert (policy, entries, leaves) == ("switch", 0, 0) and gain < 1.0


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


# a branch holding a loop with a run-time bound: priced only when the loop states its maximum

def _run_loop(model, **options):
    """``_run`` for the kernels with a count ``n`` of three trips per sample."""
    return _run(model, n=np.full(N, 3, dtype=np.int32), **options)


def test_a_group_with_a_range_of_no_maximum_in_a_branch_stays_a_switch_and_says_unpriced():
    report = _run_loop(grow_open).report
    (group, (policy, mix, gain, entries, leaves)), = report.dispatch.items()
    assert group == "dispatch0"
    assert (policy, mix, gain, entries, leaves) == ("unpriced", (0,) * K, 0.0, 0, 0)
    assert report.class_sorts == 0 and report.launches > 0


def test_an_unpriced_group_runs_the_fused_plan_and_its_planes_equal_the_switch_run_bit_for_bit():
    unpriced, fixed = _run_loop(grow_open), _run_loop(grow_open, dispatch="switch")
    assert fixed.report.dispatch is None
    np.testing.assert_array_equal(unpriced.y, fixed.y)
    np.testing.assert_array_equal(unpriced.terminated, fixed.terminated)


def test_a_stated_maximum_prices_the_branch_and_the_library_looks_at_the_group():
    """Oracle: the same kernel with ``max=`` is looked at, so its report is a decision with a gain and the mix of its one look."""
    (policy, mix, gain, entries, leaves), = _run_loop(grow_stated).report.dispatch.values()
    assert policy in ("switch", "segmented") and gain > 0.0
    assert mix == tuple(np.bincount(CLASSES, minlength=K))


def test_a_forced_strategy_is_not_affected_by_the_loop_being_unpriced():
    for strategy in ("switch", "predicated"):
        assert _run_loop(grow_open, dispatch=strategy).report.dispatch is None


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
        # every stored build is a folder under builds/ (record.md 3.7), whose record names its units
        return {a.name for folder in tmp_path.glob("builds/*") for a in read_published(folder).artifacts}

    hawk.deploy(grow)
    assert units() == {"grow"}
    _run()
    assert units() == {"grow", "grow__k0", "grow__k1", "grow__k2", "grow__cls"}
    builds = len(list(tmp_path.glob("builds/*")))
    _run()
    assert len(list(tmp_path.glob("builds/*"))) == builds           # a second run of the same model builds nothing


def test_a_runner_over_a_kernel_with_no_automatic_group_builds_nothing_more(tmp_path, monkeypatch):
    monkeypatch.setenv("HAWK_CACHE_DIR", str(tmp_path))
    hawk.simulate(other, max_steps=2, y=np.zeros(N))
    assert {a.name for folder in tmp_path.glob("builds/*") for a in read_published(folder).artifacts} == {"other"}
    assert len(list(tmp_path.glob("builds/*"))) == 1


# the rows that need a card to prefer the split form (Linux sample: `-m gpu` on a machine with a device)

def _skewed(rng, share, n=N):
    """``n`` classes of which the share ``share`` are the heavy branch 1."""
    return np.where(rng.random(n) < share, 1, 0).astype(np.int32)


ENTER_GAIN = 1.15   # eagle/policy/Dispatch.h: the predicted gain above which a run splits
LEAVE_GAIN = 1.05   # ... and below which a split run is fused again
HEAVY_ROUNDS = 160  # the heavy branch's work, so that its share of a fused launch outweighs a split's launches
BIG_N = 65536


@hawk.kernel(steps=1)
def grow_heavy(k: Index, bs: Vector[K], limit: Param, terminated: Terminated, y: Mutable[Scalar]):
    total = y + M.dispatch(k, [bs[0], _heavy(bs[1], HEAVY_ROUNDS), bs[2] * 3.0], strategy="auto")
    y = total
    terminated = total >= limit


def _on_card(model, classes, limit, max_steps, **options):
    """``model`` run on the card over ``classes`` (branch 0 and 1 only) with the branch values of the other rows."""
    import cupy as cp

    n = classes.size
    bs = np.random.default_rng(5).uniform(0.5, 2.0, (K, n))
    return hawk.simulate(model, max_steps=max_steps, k=cp.asarray(classes), bs=cp.asarray(bs), limit=limit, y=cp.zeros(n),
                         **options)


def _planes_equal(left, right):
    import cupy as cp

    np.testing.assert_array_equal(cp.asnumpy(left.y), cp.asnumpy(right.y))


@pytest.mark.gpu
def test_on_a_card_a_forced_split_equals_the_forced_switch_run_bit_for_bit():
    classes = _skewed(np.random.default_rng(1), 0.5)
    split = _on_card(grow, classes, 20.0, 200, dispatch="segmented")
    fixed = _on_card(grow, classes, 20.0, 200, dispatch="switch")
    assert split.report.dispatch is None and split.report.class_sorts == 0   # a stated strategy is not the library's decision
    _planes_equal(split, fixed)


@pytest.mark.gpu
def test_on_a_card_an_automatic_group_enters_the_split_while_the_heavy_class_is_live():
    """The limit is out of reach, so both classes stay live at every look and the predicted gain is that of a live mix."""
    classes = _skewed(np.random.default_rng(1), 0.5, BIG_N)
    auto = _on_card(grow_heavy, classes, 1.0e9, 40)
    fixed = _on_card(grow_heavy, classes, 1.0e9, 40, dispatch="switch")
    (policy, mix, gain, entries, leaves), = auto.report.dispatch.values()
    shown = f"policy {policy}, mix {mix}, gain {gain:.3f}, entries {entries}, leaves {leaves}, class_sorts {auto.report.class_sorts}"
    assert policy == "segmented" and auto.report.class_sorts > 0 and (entries, leaves) == (1, 0), shown
    assert mix[1] > 0 and gain > ENTER_GAIN, shown
    _planes_equal(auto, fixed)


@pytest.mark.gpu
def test_on_a_card_a_split_run_whose_heavy_class_finishes_goes_back_to_the_switch_run():
    """The heavy class reaches the limit within the first 16 steps: the run entered the split at its first look, and at the
    last look no heavy sample is live, so the predicted gain is below the leave threshold. The report carries no count of
    the switches back, so the one switch is not asserted here."""
    classes = _skewed(np.random.default_rng(1), 0.5, BIG_N)
    auto = _on_card(grow_heavy, classes, 20.0, 40)
    fixed = _on_card(grow_heavy, classes, 20.0, 40, dispatch="switch")
    (policy, mix, gain, entries, leaves), = auto.report.dispatch.values()
    shown = f"policy {policy}, mix {mix}, gain {gain:.3f}, entries {entries}, leaves {leaves}, class_sorts {auto.report.class_sorts}"
    assert auto.report.class_sorts > 0 and (entries, leaves) == (1, 1), shown
    assert policy == "switch" and mix[1] == 0 and gain < LEAVE_GAIN, shown
    _planes_equal(auto, fixed)


@pytest.mark.gpu
def test_on_a_card_a_mix_of_three_percent_heavy_samples_stays_fused_and_sorts_nothing():
    classes = _skewed(np.random.default_rng(1), 0.03)
    result = _on_card(grow, classes, 20.0, 200)
    (policy, mix, gain, entries, leaves), = result.report.dispatch.values()
    assert (policy, entries, leaves) == ("switch", 0, 0) and result.report.class_sorts == 0, f"policy {policy}, mix {mix}, gain {gain:.3f}"


@pytest.mark.gpu
def test_on_a_card_a_uniform_mix_stays_fused_and_sorts_nothing():
    import cupy as cp

    result = hawk.simulate(grow, max_steps=200, k=cp.asarray(CLASSES), bs=cp.asarray(BRANCH), limit=20.0, y=cp.zeros(N))
    (policy, mix, gain, entries, leaves), = result.report.dispatch.values()
    assert policy == "switch" and result.report.class_sorts == 0
    assert (entries, leaves) == (0, 0)


@pytest.mark.gpu
def test_on_a_card_a_group_with_an_unpriced_branch_stays_fused_and_says_unpriced():
    import cupy as cp

    classes = _skewed(np.random.default_rng(1), 0.03)
    count = cp.full(N, 3, dtype=cp.int32)
    result = hawk.simulate(grow_open, max_steps=200, k=cp.asarray(classes), n=count, bs=cp.asarray(BRANCH), limit=20.0,
                           y=cp.zeros(N))
    fixed = hawk.simulate(grow_open, max_steps=200, dispatch="switch", k=cp.asarray(classes), n=count,
                          bs=cp.asarray(BRANCH), limit=20.0, y=cp.zeros(N))
    (policy, mix, gain, entries, leaves), = result.report.dispatch.values()
    assert (policy, gain, entries, leaves) == ("unpriced", 0.0, 0, 0) and result.report.class_sorts == 0
    np.testing.assert_array_equal(cp.asnumpy(result.y), cp.asnumpy(fixed.y))


@pytest.mark.gpu
def test_on_a_card_the_same_group_with_a_stated_maximum_is_looked_at():
    import cupy as cp

    classes = _skewed(np.random.default_rng(1), 0.03)
    result = hawk.simulate(grow_stated, max_steps=200, k=cp.asarray(classes), n=cp.full(N, 3, dtype=cp.int32),
                           bs=cp.asarray(BRANCH), limit=20.0, y=cp.zeros(N))
    (policy, mix, gain, entries, leaves), = result.report.dispatch.values()
    assert policy in ("switch", "segmented") and gain > 0.0
