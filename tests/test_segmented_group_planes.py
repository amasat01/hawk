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
from hawk import backends, runtime
from hawk.artifact import build_bundle


def test_the_source_unit_of_a_staged_group_branch_names_the_other_branches_in_its_deps(monkeypatch):
    loads = []

    def load_unit(door, path, sidecar, deps=()):
        loads.append((sidecar["kernel"], list(deps)))
        return sidecar["kernel"]

    monkeypatch.setattr(runtime, "_load_unit", load_unit)
    branch = object.__new__(runtime.LoadedKernel)     # the loader's own state, with no built artifact behind it
    seen = {"kernel": "branch", "targets": {"host": {}}, "source": {"name": "source", "digest": ""}}
    branch.path, branch.sidecar, branch._units = Path("branch.so"), seen, {}
    branch._views, branch._stages_by_target = {"host": seen}, {"host": []}
    branch._members = [{"kernel": "other", "targets": {"host": {}}}]
    class HostDoor:  # a door of the host backend, held by the loader as a key
        backend = backends.serving("host").name

    branch.unit_on(HostDoor())
    assert loads[-1] == ("source", ["branch", "other"])


@pytest.mark.parametrize("name", ["fill_mask_seg", "matvec_in_seg"])
@pytest.mark.parametrize("mode", ["float32", "float64"])
def test_a_segmented_group_runs_without_the_scratch_plane_of_its_sweep(name, mode, tmp_path, cache_dir):
    entry, real = W.CORPUS[name], np.float32 if mode == "float32" else np.float64
    n = 4096
    seg, units = W.segmented_units(entry.kernel)
    bundle = build_bundle([seg], tmp_path, mode=mode, targets=("host",), cache_dir=cache_dir, options={"host.profile": "native"})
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
    plan = hawk.deploy(entry.kernel, dispatch="segmented", targets=("host",), scalar_type=mode, cache_dir=cache_dir)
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
