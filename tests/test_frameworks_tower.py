# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The tower of derived kernels the framework bridges share: levels deployed and run once
for each float mode, with values checked against NumPy. NumPy only."""

from __future__ import annotations

import numpy as np
import pytest

from hawk.frameworks._kernel_planes import promote
from hawk.frameworks._tower import Level, finished_identity

import _deployable as dep

N = 64
MODES = ["float64", "float32"]


def _axpb(options=None) -> Level:
    return Level(promote(dep.axpb), options=options)


def _inputs(dtype):
    rng = np.random.default_rng(7)
    return {
        "x": rng.uniform(-2.0, 2.0, N).astype(dtype),
        "a": np.array([1.5], dtype),
        "b": np.array([-0.25], dtype),
        "bar_y": rng.uniform(-1.0, 1.0, N).astype(dtype),
    }


def _loss(x, a, b, bar_y):
    """The scalar whose gradient the vjp level states: ``sum(bar_y * (a * x + b))``."""
    return np.sum(bar_y * (a * x + b))


def _central(f, point, h):
    """Central finite difference of ``f`` at the float64 array ``point``, one entry at a
    time."""
    out = np.empty_like(point)
    for i in range(point.size):
        up, down = point.copy(), point.copy()
        up[i] += h
        down[i] -= h
        out[i] = (f(up) - f(down)) / (2 * h)
    return out


@pytest.mark.parametrize("mode", MODES)
def test_the_forward_level_runs_to_the_value_of_the_formula(mode):
    # oracle: NumPy's a * x + b; one rounding for the product and one for the sum
    dtype = np.dtype(mode)
    v = _inputs(dtype)
    got = _axpb().plan(mode)(x=v["x"], a=v["a"], b=v["b"])
    bound = 2 * np.finfo(dtype).eps * (np.abs(v["a"] * v["x"]) + np.abs(v["b"]))
    assert got.dtype == dtype
    assert np.all(np.abs(got - (v["a"] * v["x"] + v["b"])) <= bound)


@pytest.mark.parametrize("mode", MODES)
def test_the_vjp_level_runs_to_the_central_difference_of_the_forward_value(mode):
    # oracle: a central difference, in float64, of ``_loss``. The loss is linear in each
    # input, so the difference is exact up to rounding: with step h and a float64 loss
    # summed from N terms whose magnitudes add to S, the difference is off by at most
    # 4 * N * eps64 * S / h. The level's own value is off by at most 4 * N * eps(mode) * S
    # (a sum of N rounded terms, each term rounded a few times).
    dtype = np.dtype(mode)
    v = _inputs(dtype)
    level = _axpb().derived("vjp")
    names = _axpb().derived("vjp").derivative.gradients  # {gradient plane: input}
    seed = {"bar_y": v["bar_y"]}
    got = level.plan(mode).run(x=v["x"], a=v["a"], **seed)
    assert {gradient: got[gradient].dtype for gradient in names} == dict.fromkeys(
        names, dtype
    )

    exact = {k: np.asarray(arr, np.float64) for k, arr in v.items()}
    h = 1e-3
    scale = np.sum(np.abs(exact["bar_y"]) * (np.abs(exact["a"][0] * exact["x"]) + 0.25))
    slack = 4 * N * np.finfo(np.float64).eps * scale / h
    errors = 4 * N * np.finfo(dtype).eps * scale
    for gradient, wrt in names.items():
        point = exact[wrt] if wrt in exact else exact["b"]
        rest = {k: exact[k] for k in ("x", "a", "b")}

        def at(p, wrt=wrt, rest=rest):
            return _loss(**{**rest, wrt: p}, bar_y=exact["bar_y"])

        reference = _central(at, point.copy(), h)
        assert np.all(
            np.abs(np.asarray(got[gradient], np.float64) - reference) <= slack + errors
        )


@pytest.mark.parametrize("mode", MODES)
def test_a_cell_level_runs_to_the_sum_of_its_samples(mode):
    # oracle: NumPy's sum of the squared lengths; at most N terms rounded once each and
    # summed, so off by at most 2 * N * eps * the sum of the terms
    dtype = np.dtype(mode)
    v = np.random.default_rng(3).uniform(-1.0, 1.0, (3, N)).astype(dtype)
    got = Level(promote(dep.energy)).plan(mode)(v=v)
    terms = np.sum(np.asarray(v, np.float64) ** 2, axis=0)
    assert got.shape == (1,)
    assert abs(got[0] - terms.sum()) <= 2 * N * np.finfo(dtype).eps * terms.sum()


def test_a_second_request_for_a_level_and_mode_deploys_nothing_again():
    level = _axpb().derived("vjp")
    first = level.plan("float64")
    assert level.plan("float64") is first
    assert _axpb().derived("vjp") is not level  # a fresh tower holds its own plans
    assert level.plan("float32") is not first  # the other mode is the other build


def test_a_level_derived_twice_is_the_one_level():
    root = _axpb()
    assert root.derived("vjp") is root.derived("vjp")
    assert root.derived("vjp").base is root


def test_the_tower_reaches_any_depth_and_names_each_plane_of_the_level_below():
    root = _axpb()
    second = root.derived("jvp").derived("vjp")
    assert second.root is root
    assert root.names("vjp") == {"a": "bar_a", "x": "bar_x", "b": "bar_b", "y": "bar_y"}
    assert root.names("jvp")["y"] == "dot_y"
    assert second.plan("float64") is second.plan("float64")


def test_a_derivative_the_bridge_cannot_bind_is_refused_by_name():
    # the gradient of a gathered table is a scatter over samples, which no bridge finishes
    with pytest.raises(
        ValueError, match=r"kernel 'gather_vjp' declares bar_table \(plane_out\)"
    ):
        Level(promote(dep.gather)).derived("vjp")


def test_the_tower_deploys_every_level_with_its_options():
    # the options reach the build: a tower asked for another profile loads another
    # library, so its plans differ in the file they load, and it runs to the same values
    plain = _axpb()
    tuned = _axpb(options={"host.profile": "native"})
    assert tuned.derived("vjp").options == tuned.options
    v = _inputs(np.dtype("float64"))
    ours = tuned.plan("float64")
    assert ours.kernel.path != plain.plan("float64").kernel.path
    # oracle: NumPy's a * x + b, as in the forward test
    got = ours(x=v["x"], a=v["a"], b=v["b"])
    bound = 2 * np.finfo(np.float64).eps * (np.abs(v["a"] * v["x"]) + np.abs(v["b"]))
    assert np.all(np.abs(got - (v["a"] * v["x"] + v["b"])) <= bound)
    assert (
        tuned.derived("vjp").plan("float64").kernel.path
        != plain.derived("vjp").plan("float64").kernel.path
    )


def test_the_tower_builds_every_level_under_its_cache_folder(tmp_path):
    # the folder reaches the root and each derived level: every library the tower loads
    # sits under it
    root = Level(promote(dep.axpb), cache_dir=tmp_path)
    for level in (root, root.derived("vjp"), root.derived("jvp")):
        assert level.cache_dir == tmp_path
        assert tmp_path in level.plan("float64").kernel.path.parents


def test_a_finished_sample_passes_its_adjoint_and_a_live_one_takes_the_step():
    mask = np.array([True, False, True])
    bar_next, jt = np.array([1.0, 2.0, 3.0]), np.array([10.0, 20.0, 30.0])
    assert finished_identity(np.where, mask, bar_next, jt).tolist() == [1.0, 20.0, 3.0]
