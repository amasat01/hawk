# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A segmented dispatch group is bound by the slot table its library states.

The planes a member makes for itself (the scratch of a sweep that keeps a wide value) are not slots of the group, so a run
passes none of them; every other plane of the group is bound as before. Oracle: the corpus's own NumPy value."""

from pathlib import Path

import _wide_kernels as W
import numpy as np
import pytest

import hawk
import hawk.math as m
from hawk import Index, Mutable, Scalar, Terminated, backends, runtime
from hawk.ext import Guard, Kind


def test_the_source_unit_of_a_staged_group_branch_names_the_other_branches_in_its_deps(monkeypatch):
    loads = []

    def load_unit(door, path, sidecar, deps=()):
        loads.append((sidecar["kernel"], list(deps)))
        return sidecar["kernel"]

    monkeypatch.setattr(runtime, "_load_unit", load_unit)
    branch = object.__new__(runtime.LoadedKernel)     # the loader's own state, with no built artifact behind it
    seen = {"kernel": "branch", "targets": {"host": {}}, "source": {"name": "source", "digest": ""}}
    branch.path, branch.sidecar, branch._stages = Path("branch.so"), seen, []
    branch._members = [{"kernel": "other", "targets": {"host": {}}}]
    class HostDoor:  # a door of the host backend, held by the loader as a key
        backend = backends.serving("host").name

    branch._door = HostDoor()
    branch._loaded_unit()
    assert loads[-1] == ("source", ["branch", "other"])


@pytest.mark.parametrize("name", ["fill_mask_seg", "matvec_in_seg"])
@pytest.mark.parametrize("mode", ["float32", "float64"])
def test_a_segmented_group_runs_without_the_scratch_plane_of_its_sweep(name, mode, tmp_path, cache_dir):
    entry, real = W.CORPUS[name], np.float32 if mode == "float32" else np.float64
    n = 4096
    seg, units = W.segmented_units(entry.kernel)
    bundle = hawk.build([seg], tmp_path, precision=mode, targets=("host",), cache_dir=cache_dir, options={"host.profile": "native"})
    kernel = hawk.load(bundle.directory, units[0])
    assert not [plane for _, plane in kernel.bind_spec if plane.startswith("hwd")], "a member's scratch is no slot of the group"
    planes = entry.planes(np.random.default_rng(7), real, n, True)
    run = {k: np.ascontiguousarray(v) for k, v in planes.items()}
    run[entry.out] = np.zeros(entry.shape(n), real)
    result = hawk.simulate(hawk.plan(kernel), max_steps=int(W.SEG_STEPS), **run)
    assert np.array_equal(np.asarray(result.state[entry.out]), entry.want(real, planes, n))


@pytest.mark.parametrize("name", ["fill_mask_seg", "matvec_in_seg"])
@pytest.mark.parametrize("mode", ["float32", "float64"])
def test_deploy_with_a_segmented_dispatch_returns_the_plan_of_the_group(name, mode, cache_dir):
    entry, real = W.CORPUS[name], np.float32 if mode == "float32" else np.float64
    n = 4096
    plan = hawk.deploy(entry.kernel, dispatch="segmented", targets=("host",), precision=mode, cache_dir=cache_dir)
    planes = entry.planes(np.random.default_rng(7), real, n, True)
    run = {k: np.ascontiguousarray(v) for k, v in planes.items()}
    run[entry.out] = np.zeros(entry.shape(n), real)
    result = hawk.simulate(plan, max_steps=int(W.SEG_STEPS), **run)
    assert np.array_equal(np.asarray(result.state[entry.out]), entry.want(real, planes, n))


def test_deploy_dispatch_is_refused_on_a_kernel_whose_group_states_its_strategy(cache_dir):
    stated = hawk.resolve_dispatch(W.CORPUS["fill_mask_seg"].kernel, {"dispatch0": "switch"})
    with pytest.raises(hawk.HawkError, match=r"dispatch='segmented'.*'fill_mask_seg'.*dispatch0='switch'"):
        hawk.deploy(stated, dispatch="segmented", targets=("host",), cache_dir=cache_dir)


def test_deploy_dispatch_refuses_a_word_that_is_no_strategy(cache_dir):
    with pytest.raises(hawk.HawkError, match=r"dispatch0.*'switch', 'segmented', 'predicated', got 'fused'"):
        hawk.deploy(W.CORPUS["fill_mask_seg"].kernel, dispatch="fused", targets=("host",), cache_dir=cache_dir)


def test_deploy_dispatch_is_refused_on_a_kernel_with_no_dispatch_group(cache_dir):
    with pytest.raises(hawk.HawkError, match=r"'fill_mask'.*no dispatch group"):
        hawk.deploy(W.CORPUS["fill_mask"].kernel, dispatch="segmented", targets=("host",), cache_dir=cache_dir)


TWO_MASKS = Kind("segmented_two_masks", guard=Guard(masks=("terminated", "rejected")))


def over_a_written_selector(k: Mutable[Index], x: Scalar, terminated: Terminated, rejected: Terminated, y: Mutable[Scalar]):
    y = y + x + m.dispatch(k, [0.0, 100.0, 200.0], strategy="auto")
    k = m.where(k > 99, k - 1, k)


def over_a_read_selector(k: Index, x: Scalar, terminated: Terminated, rejected: Terminated, y: Mutable[Scalar]):
    y = y + x + m.dispatch(k, [0.0, 100.0, 200.0], strategy="auto")


@pytest.mark.parametrize("target", ["host", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("kind, guarding", [(None, ("terminated",)), (TWO_MASKS, ("terminated", "rejected"))])
@pytest.mark.parametrize("selector", [over_a_written_selector, over_a_read_selector])
def test_a_segmented_group_leaves_alone_a_sample_set_in_a_mask_its_kernel_only_reads(
    selector, kind, guarding, target, cache_dir
):
    """Oracle: the closed form of one launch, over a selector the kernel writes (a sweep unit) and one it only reads."""
    n = 12
    xp = np if target == "host" else pytest.importorskip("cupy")
    k = np.array([2, 0, 1] * 4, dtype=np.int32)
    x = np.arange(n, dtype=np.float64)
    masks = {"terminated": np.arange(n) % 5 == 3, "rejected": np.arange(n) % 4 == 1}
    kernel = hawk.kernel(selector) if kind is None else hawk.kernel(selector, kind=kind)
    plan = hawk.deploy(kernel, dispatch="segmented", targets=(target,), precision="float64", cache_dir=cache_dir)
    planes = {name: xp.asarray(plane) for name, plane in {"k": k, "x": x, "y": np.zeros(n), **masks}.items()}
    plan(**planes)
    hawk.synchronize()
    got = {name: np.asarray(plane if xp is np else plane.get()) for name, plane in planes.items()}
    left = np.logical_or.reduce([masks[name] for name in guarding])
    np.testing.assert_array_equal(got["y"], np.where(left, 0.0, x + 100.0 * k))
    for name, mask in masks.items():
        np.testing.assert_array_equal(got[name], mask)
