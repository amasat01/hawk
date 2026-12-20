# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``hawk.run`` runs through the runtime door of the host library: one door per library, kept with it, and a unit's
slots named by the sidecar in the order the door binds by."""

from __future__ import annotations

import _oracle as O
import numpy as np
import pytest
from conftest import sidecar_of

import hawk
from hawk import HawkError, Mutable, Scalar, backends, kernel, runtime
from hawk.artifact import build_bundle


def test_one_door_is_made_for_a_library_and_every_kernel_runs_through_it(built):
    """The door belongs to the opened library: asked twice it is the same object, and two loaded kernels hold it."""
    door = backends.serving("host").runtime_door()
    assert backends.serving("host").runtime_door() is door
    axpb = O.load(built["axpb"].directory, "axpb", sidecar_of(built["axpb"], "axpb"))
    vec3 = O.load(
        built["vec3"].directory, "vec3_scale", sidecar_of(built["vec3"], "vec3_scale")
    )
    assert axpb._door is door and vec3._door is door


def test_the_sidecar_states_the_slot_table_a_run_binds_by(built):
    """Every plane of ``arg_spec`` is a slot of the unit, named once in the sidecar's ``slots``."""
    for bundle_name, kernel_name in (
        ("axpb", "axpb"),
        ("vec3", "vec3_scale"),
        ("gather", "gather"),
    ):
        sidecar = sidecar_of(built[bundle_name], kernel_name)
        assert sorted(sidecar["slots"]) == sorted(
            name for _role, name in sidecar["arg_spec"]
        )
        assert len(set(sidecar["slots"])) == len(sidecar["slots"])


@kernel
def share(x: Scalar, z: Mutable[Scalar]):
    z = x / hawk.sum(x)


def _share_bundle(tmp_path, cache_dir):
    """A kernel run in stages, built for the host into ``tmp_path``."""
    return build_bundle([share], tmp_path, targets=("host",), cache_dir=cache_dir)


def test_a_load_reads_the_record_of_the_build_once_through_the_binding(
    tmp_path, cache_dir, monkeypatch
):
    """A kernel in stages is loaded with the descriptions of its stages from the one record the binding answered."""
    bundle = _share_bundle(tmp_path, cache_dir)
    asked = []
    answer = backends.published
    monkeypatch.setattr(
        backends,
        "published",
        lambda folder, ask: asked.append((folder, ask)) or answer(folder, ask),
    )
    loaded = runtime.load(bundle.directory, "share")
    assert asked == [(bundle.directory, {"unit": "share"})]
    x, z = np.arange(1.0, 9.0), np.zeros(8)
    runtime.run(loaded, x=x, z=z)
    np.testing.assert_allclose(z, x / x.sum(), rtol=1e-12)


def test_a_load_of_a_build_whose_file_changed_is_refused_by_name(tmp_path, cache_dir):
    """The record a load reads is the binding's, which checks every file of the build against its digest."""
    bundle = _share_bundle(tmp_path, cache_dir)
    source = next(bundle.place.glob("*.cpp"))
    source.write_text(source.read_text() + "\n")
    with pytest.raises(HawkError, match="does not match its digest"):
        runtime.load(bundle.directory, "share")


def test_the_steps_reverse_rows_are_the_ones_the_description_states_for_a_target():
    """The rows of ``steps_reverse="auto"`` are read from the target record of the description, by target id."""
    rows = {"regime": "batch", "widths": [4], "ks": [8], "lo": [0.5], "hi": [2.0]}
    described = {
        "targets": {"host": {"steps_reverse": rows}, "cuda": {"steps_reverse": None}}
    }
    assert runtime.steps_reverse_table(described, "host") == rows
    assert runtime.steps_reverse_table(described, "cuda") == {}


def test_a_run_writes_the_callers_array_in_place_and_leaves_no_state_behind(built):
    """Repeated runs on one loaded kernel give the one answer: the planes and plans a run makes do not outlive it."""
    kernel = O.load(built["axpb"].directory, "axpb", sidecar_of(built["axpb"], "axpb"))
    x = np.arange(16, dtype=float)
    for _ in range(50):
        y = np.zeros(16)
        runtime.run(kernel, x=x, a=2.0, b=1.0, y=y)
        np.testing.assert_array_equal(y, 2.0 * x + 1.0)
