# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``hawk.run`` runs through the runtime door of the host library: one door per library, kept with it, and a unit's
slots named by the sidecar in the order the door binds by."""

from __future__ import annotations

from pathlib import Path

import _oracle as O
import numpy as np
import pytest
from conftest import sidecar_of

import hawk
from hawk import HawkError, Mutable, Scalar, _place, backends, kernel, runtime


def test_one_door_is_made_for_a_library_and_every_kernel_runs_through_it(built):
    """The door belongs to the opened library: asked twice it is the same object, and two loaded kernels hold it."""
    door = backends.serving("host")._runtime_door()
    assert backends.serving("host")._runtime_door() is door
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
    return hawk.build([share], tmp_path, targets=("host",), cache_dir=cache_dir)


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
    loaded = hawk.load(bundle.directory, "share")
    assert asked == [(bundle.directory, {"unit": "share"})]
    x, z = np.arange(1.0, 9.0), np.zeros(8)
    hawk.run(loaded, x=x, z=z)
    np.testing.assert_allclose(z, x / x.sum(), rtol=1e-12)


def test_a_load_of_a_build_whose_file_changed_is_refused_by_name(tmp_path, cache_dir):
    """The record a load reads is the binding's, which checks every file of the build against its digest."""
    bundle = _share_bundle(tmp_path, cache_dir)
    source = next(bundle.place.glob("*.cpp"))
    source.write_text(source.read_text() + "\n")
    with pytest.raises(HawkError, match="does not match its digest"):
        hawk.load(bundle.directory, "share")


def test_the_steps_reverse_rows_are_the_ones_the_description_states_for_a_target():
    """The rows of ``steps_reverse="auto"`` are read from the target record of the description, by target id."""
    rows = {"regime": "batch", "widths": [4], "ks": [8], "lo": [0.5], "hi": [2.0]}
    described = {
        "targets": {"host": {"steps_reverse": rows}, "cuda": {"steps_reverse": None}}
    }
    assert runtime.steps_reverse_table(described, "host") == rows
    assert runtime.steps_reverse_table(described, "cuda") == {}


def _derived(digest: str) -> list:
    return [
        {"role": "tape", "kernel": "k_tape", "digest": digest},
        {"role": "step_vjp", "kernel": "k_step_vjp", "digest": digest},
    ]


class _Door:
    """A runtime door of the backend serving ``target``, held by the loader as a key."""

    def __init__(self, target: str) -> None:
        self.backend = backends.serving(target).name


def test_the_derived_units_are_asked_of_a_door_by_the_digests_its_target_states(
    monkeypatch,
):
    """A kernel on either door of a two-target build loads each derived unit through that door by the digest the description's
    plan states for that door's target."""
    asked = []

    def load_unit(door, path, sidecar, deps=()):
        asked.append((door.backend, sidecar["digest"]))

    monkeypatch.setattr(runtime, "_load_unit", load_unit)
    described = {
        "kernel": "k",
        "digest": "aa",
        "finish": {"steps": 1},
        "targets": {
            "host": {"plan": {"derived": _derived("01")}},
            "cuda": {"plan": {"derived": _derived("02")}},
        },
    }
    for target, digest in (("host", "01"), ("cuda", "02")):
        asked.clear()
        loaded = object.__new__(
            runtime.LoadedKernel
        )  # the kernel on that door, with no built artifact behind it
        loaded.path, loaded._door = Path("k.so"), _Door(target)
        loaded.sidecar = _place.as_target(described, target)
        loaded.derived_units(loaded.derived_roles())
        assert asked == [(loaded._door.backend, digest)] * 2, target


class _Handed(Exception):
    """What a bind handed a door: raised by the door, so that nothing runs."""


class _Library:
    """A runtime door of the backend serving ``target``, answering as that target's library registers each unit of
    ``described``: by the digest the target's plan states, with that plan's slot table, the wide scratch of its placement
    made by the library."""

    def __init__(self, target: str, described: dict) -> None:
        self.backend, self.target = backends.serving(target).name, target
        self._described = described

    def _view(self, unit) -> dict:
        return _place.as_target(self._described[unit[0]], self.target)

    def unit_load(self, path, name, digest, deps=()):
        if self._view((name,))["digest"] != digest.hex():
            raise HawkError(
                f"{self.target}: the library holds no unit {name!r} of digest {digest.hex()[:12]}"
            )
        return (name, digest.hex())

    def unit_slot_names(self, unit):
        return list(self._view(unit)["slots"])

    def unit_made_slots(self, unit):
        slots, wide = (
            self._view(unit)["slots"],
            self._view(unit)["launch"].get("wide") or {},
        )
        return [slots.index(name) for name in wide]

    def plan_bind(self, unit, structure, policy, n, indices, arrays, *rest):
        slots = self.unit_slot_names(unit)
        named = [slots[i] if i < len(slots) else f"unknown slot {i}" for i in indices]
        raise _Handed(unit, named, arrays)


def _two_target_rows():
    import _wide_kernels as W

    return [
        (name, mode)
        for name, entry in W.CORPUS.items()
        if entry.kind is None and not entry.segmented
        for mode in entry.modes
    ]


@pytest.mark.parametrize(("name", "mode"), _two_target_rows())
def test_each_door_of_a_two_target_build_is_handed_the_slots_and_unit_its_own_target_states(
    name, mode, monkeypatch
):
    """A kernel built for the host and a device and loaded on the host is bound through either door by the slot table, the
    made scratch and the unit digest the description's plan states for THAT door's target (a target's view is the top level
    overlaid by its plan), each array in the slot its name has there."""
    import _wide_kernels as W
    from hawk.artifact import emit_source

    entry = W.CORPUS[name]
    top = emit_source(
        entry.kernel,
        precision=mode,
        targets=("host", "cuda"),
        options={"cuda.arch": "sm_61"},
    ).description
    described = {top["kernel"]: top}
    for target in top["targets"]:
        for stage in _place.as_target(top, target).get("stages") or ():
            described.setdefault(stage["kernel"], stage["description"])
    doors = {target: _Library(target, described) for target in ("host", "cuda")}
    monkeypatch.setattr(
        runtime, "_load_door", lambda path, sidecar: (doors["host"], "host")
    )
    monkeypatch.setattr(
        runtime, "_offered", lambda door, views, device: (list(views), None)
    )
    loaded = runtime.LoadedKernel(Path(f"{name}.so"), top, described)
    planes = entry.planes(np.random.default_rng(0), np.dtype(mode), 64, True)
    planes.setdefault(entry.out, np.zeros(entry.shape(64), np.dtype(mode)))
    for target, door in doors.items():
        monkeypatch.setattr(_place, "door_of", lambda device, door=door: door)
        with pytest.raises(_Handed) as handed:
            hawk.plan(loaded).bind(**planes)
        unit, slots, arrays = handed.value.args
        view = _place.as_target(top, target)
        assert unit == (view["kernel"], view["digest"]), target
        given = [
            next(n for n, a in planes.items() if np.shares_memory(a, array))
            for array in arrays
        ]
        assert slots == given, target


def test_a_run_writes_the_callers_array_in_place_and_leaves_no_state_behind(built):
    """Repeated runs on one loaded kernel give the one answer: the planes and plans a run makes do not outlive it."""
    kernel = O.load(built["axpb"].directory, "axpb", sidecar_of(built["axpb"], "axpb"))
    x = np.arange(16, dtype=float)
    for _ in range(50):
        y = np.zeros(16)
        hawk.run(kernel, x=x, a=2.0, b=1.0, y=y)
        np.testing.assert_array_equal(y, 2.0 * x + 1.0)
