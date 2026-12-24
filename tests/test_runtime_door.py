# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``hawk.run`` runs through the runtime door of the host library: one door per library, kept with it, and a unit's
slots named by the sidecar in the order the door binds by."""

from __future__ import annotations

import functools
from pathlib import Path

import _oracle as O
import numpy as np
import pytest
from conftest import sidecar_of

import hawk
from hawk import (
    HawkError,
    Mutable,
    Scalar,
    _place,
    backends,
    graph_builder,
    kernel,
    runtime,
)
from hawk.frameworks import _bound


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
    """What a bind handed a runtime: raised by the runtime, so that nothing runs."""


def _view(description: dict, target: str) -> dict:
    """The unit as ``target`` sees it, by the specification's sentence: a member the target's plan states is the plan's,
    every other member the top level's."""
    return {**description, **(description["targets"][target].get("plan") or {})}


class _Library:
    """A runtime of the backend serving ``target``, answering as a library registers each unit of ``described`` in each of the
    ``forms`` it holds (``target``'s own by default; a bundle's library holds the host form beside the device's): by the digest
    the form's view states, with that view's slot table and the slots it makes itself."""

    def __init__(
        self, target: str, described: dict, hands: bool = True, forms: tuple = ()
    ) -> None:
        self.backend, self.target = backends.serving(target).name, target
        self._described = described
        self._forms = forms or (target,)
        #: whether a bind raises what it was handed; otherwise it is taken and the plan made
        self._hands = hands

    def _views(self, name: str) -> list:
        return [_view(self._described[name], form) for form in self._forms]

    def _seen(self, unit) -> dict:
        return next(view for view in self._views(unit[0]) if view["digest"] == unit[1])

    def unit_load(self, path, name, digest, deps=()):
        if all(view["digest"] != digest.hex() for view in self._views(name)):
            raise HawkError(
                f"{self.target}: the library holds no unit {name!r} of digest {digest.hex()[:12]}"
            )
        return (name, digest.hex())

    def unit_slot_names(self, unit):
        return list(self._seen(unit)["slots"])

    def unit_made_slots(self, unit):
        """The library's own slots: the wide scratch of its placement, the finished counter of a unit that finishes, the sample count and the extents of runtime axes."""
        seen = self._seen(unit)
        made = set(seen["launch"].get("wide") or {})
        made |= {
            name for role, name in seen["arg_spec"] if role in ("nsamples", "extent")
        }
        if seen.get("finish"):
            made.add(runtime.LoadedKernel._FINISHED)
        return [i for i, name in enumerate(seen["slots"]) if name in made]

    def _named(self, unit, indices) -> list:
        slots = self.unit_slot_names(unit)
        return [slots[i] if i < len(slots) else f"unknown slot {i}" for i in indices]

    def plan_bind(self, unit, structure, policy, n, indices, arrays, *rest):
        if not self._hands:
            return unit, n, None, None
        raise _Handed(unit, self._named(unit, indices), arrays)

    def plan_free(self, handle):
        pass

    def plan_new(self, unit, *rest, **ranges):
        return unit

    def bind(self, unit, indices, arrays, *rest):
        if self._hands:
            raise _Handed(unit, self._named(unit, indices), arrays)


@functools.cache
def _described(name: str, mode: str) -> dict:
    """``{unit name: description}`` of corpus kernel ``name`` built for the host and a device, its stages included."""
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
        for stage in _view(top, target).get("stages") or ():
            described.setdefault(stage["kernel"], stage["description"])
    return described


def _two_target_rows() -> list:
    import _wide_kernels as W

    return [
        (name, mode)
        for name, entry in W.CORPUS.items()
        if entry.kind is None and not entry.segmented
        for mode in entry.modes
    ]


class _Recorder:
    """A graph builder being written: what a bind inside one records through."""

    reverse = False

    def store(self, door):
        return runtime.PlaneStore(door)


class _Level:
    """A bridge's level over ``plan``."""

    def __init__(self, plan) -> None:
        self._plan = plan

    def plan(self, mode):
        return self._plan


#: every way a call reaches a runtime: a call of the plan, a runner's bind, a bind that states its layout, a bind inside a
#: graph builder, a framework bridge's bind
_ENTRIES = {
    "call": lambda plan, planes, monkeypatch: plan.bind(**planes),
    "runner": lambda plan, planes, monkeypatch: plan.bound(
        planes, keep=True, running=True
    ),
    "layout": lambda plan, planes, monkeypatch: plan.bind(
        layout="samples_last", **planes
    ),
    "graph builder": lambda plan, planes, monkeypatch: (
        monkeypatch.setattr(graph_builder, "current", _Recorder),
        plan.bound(planes, keep=False, outputs=True),
    ),
    "bridge": lambda plan, planes, monkeypatch: _bound.bind(
        _Level(plan), None, planes, None
    ),
}


def _loaded(name: str, mode: str, monkeypatch) -> tuple:
    """The kernel of corpus row ``(name, mode)`` loaded on the host, the two runtimes it may run on, and the description."""
    described = _described(name, mode)
    top = next(iter(described.values()))
    doors = {target: _Library(target, described) for target in ("host", "cuda")}
    monkeypatch.setattr(
        runtime, "_load_door", lambda path, sidecar: (doors["host"], "host")
    )
    monkeypatch.setattr(
        runtime, "_offered", lambda door, views, device: (list(views), None)
    )
    monkeypatch.setattr(_place, "wrap", lambda door, view, device=None: view)
    return runtime.LoadedKernel(Path(f"{name}.so"), top, described), doors, top


@pytest.mark.parametrize("entry", sorted(_ENTRIES))
@pytest.mark.parametrize(("name", "mode"), _two_target_rows())
def test_each_runtime_of_a_two_target_build_is_handed_its_own_targets_slots_and_unit(
    name, mode, entry, monkeypatch
):
    """A kernel built for the host and a device and loaded on the host is bound through either runtime, by every way a call
    reaches one, by the slot table, the made scratch and the unit digest the description states for THAT runtime's target,
    each array in the slot its name has there."""
    import _wide_kernels as W

    loaded, doors, top = _loaded(name, mode, monkeypatch)
    corpus = W.CORPUS[name]
    planes = corpus.planes(np.random.default_rng(0), np.dtype(mode), 64, True)
    planes.setdefault(corpus.out, np.zeros(corpus.shape(64), np.dtype(mode)))
    for target, door in doors.items():
        monkeypatch.setattr(_place, "door_of", lambda device, door=door: door)
        with pytest.raises(_Handed) as handed:
            _ENTRIES[entry](hawk.plan(loaded), planes, monkeypatch)
        unit, slots, arrays = handed.value.args
        seen = _view(top, target)
        assert unit == (seen["kernel"], seen["digest"]), target
        given = [
            next(n for n, a in planes.items() if np.shares_memory(a, array))
            for array in arrays
        ]
        assert slots == given, target


def test_the_two_target_rows_hold_views_that_differ_by_slots_and_by_digest():
    """The row above sees a wrong runtime only where the two targets' views differ: the corpus keeps such rows."""
    views = [
        (_view(top, "host"), _view(top, "cuda"))
        for top in (next(iter(_described(*row).values())) for row in _two_target_rows())
    ]
    assert sum(host["slots"] != cuda["slots"] for host, cuda in views) >= 18
    assert sum(host["digest"] != cuda["digest"] for host, cuda in views) >= 26


def _joined(name: str, mode: str, monkeypatch) -> tuple:
    """``(unit, slots, arrays, planes, top)``: what the device's runtime is handed when a plan of corpus row ``(name, mode)``
    bound over host arrays joins the store of a device graph, the device's library holding the host form beside its own."""
    import _wide_kernels as W

    described = _described(name, mode)
    top = next(iter(described.values()))
    host = _Library("host", described, hands=False)
    cuda = _Library("cuda", described, forms=("host", "cuda"))
    monkeypatch.setattr(runtime, "_load_door", lambda path, sidecar: (host, "host"))
    monkeypatch.setattr(
        runtime, "_offered", lambda door, views, device: (list(views), None)
    )
    monkeypatch.setattr(_place, "wrap", lambda door, view, device=None: view)
    monkeypatch.setattr(_place, "door_of", lambda device: host)
    loaded = runtime.LoadedKernel(Path(f"{name}.so"), top, described)
    corpus = W.CORPUS[name]
    planes = corpus.planes(np.random.default_rng(0), np.dtype(mode), 64, True)
    planes.setdefault(corpus.out, np.zeros(corpus.shape(64), np.dtype(mode)))
    bound = hawk.plan(loaded).bind(
        layout="samples_last", **planes
    )  # the arguments a bind checks, cells included
    with pytest.raises(
        _Handed
    ) as handed:  # only the device's runtime hands what it is given
        bound.join(runtime.PlaneStore(cuda))
    return (*handed.value.args, planes, top)


def _slot_of_each(planes: dict, arrays: list) -> list:
    """The name of the caller's array each bound array is."""
    return [
        next(n for n, a in planes.items() if np.shares_memory(a, array))
        for array in arrays
    ]


@pytest.mark.parametrize(("name", "mode"), _two_target_rows())
def test_a_plan_bound_on_the_host_that_joins_a_device_store_is_made_again_through_the_device_in_the_host_form_and_bound_by_its_slots(
    name, mode, monkeypatch
):
    """A plan over host arrays that joins the store of a device graph is made again through the device's runtime, in the form of
    the target it was bound for: its arrays are checked again by that kernel and bound by name in the slots the host's target
    states, from the units the bundle's library holds for the host."""
    unit, slots, arrays, planes, top = _joined(name, mode, monkeypatch)
    seen = _view(top, "host")
    assert unit == (seen["kernel"], seen["digest"])
    assert slots == _slot_of_each(planes, arrays)


def test_a_joined_plan_of_a_kernel_whose_two_forms_differ_in_slots_and_digest_takes_the_host_forms():
    """Oracle: the host view the description states. The forms differ, so a plan made in the device's form would be handed the
    device's unit and slot table."""
    row = next(row for row in _two_target_rows() if _forms_differ(row))
    with pytest.MonkeyPatch.context() as monkeypatch:
        unit, slots, arrays, planes, top = _joined(*row, monkeypatch)
    host, cuda = _view(top, "host"), _view(top, "cuda")
    assert unit == (host["kernel"], host["digest"])
    assert unit != (cuda["kernel"], cuda["digest"])
    assert slots == _slot_of_each(planes, arrays)


def _forms_differ(row: tuple) -> bool:
    """Whether the host and device views of corpus row ``row`` differ both in their slot tables and in their digests."""
    top = next(iter(_described(*row).values()))
    host, cuda = _view(top, "host"), _view(top, "cuda")
    return host["slots"] != cuda["slots"] and host["digest"] != cuda["digest"]


def test_a_device_call_that_leaves_out_an_array_the_device_reads_first_is_refused_naming_it(
    monkeypatch,
):
    """The arrays a step reads before it writes are those the description states for the runtime of the call: the device's
    view of the eight-step fill reads ``bf`` first where the host's does not, so a device call without it is refused."""
    import _wide_kernels as W

    loaded, doors, top = _loaded("steps_fill_k8", "float32", monkeypatch)
    assert {m["name"] for m in _view(top, "cuda")["mutables"] if m.get("prior")} - {
        m["name"] for m in _view(top, "host")["mutables"] if m.get("prior")
    } == {"bf"}
    corpus = W.CORPUS["steps_fill_k8"]
    planes = corpus.planes(np.random.default_rng(0), np.float32, 64, True)
    planes.pop("bf", None)
    monkeypatch.setattr(_place, "door_of", lambda device: doors["cuda"])
    with pytest.raises(
        HawkError,
        match=r"'bf' is updated from its previous value, so it needs an initial value",
    ):
        hawk.plan(loaded)(
            **planes
        )  # a call makes the outputs it is not given: never one the device reads first


def test_a_run_writes_the_callers_array_in_place_and_leaves_no_state_behind(built):
    """Repeated runs on one loaded kernel give the one answer: the planes and plans a run makes do not outlive it."""
    kernel = O.load(built["axpb"].directory, "axpb", sidecar_of(built["axpb"], "axpb"))
    x = np.arange(16, dtype=float)
    for _ in range(50):
        y = np.zeros(16)
        hawk.run(kernel, x=x, a=2.0, b=1.0, y=y)
        np.testing.assert_array_equal(y, 2.0 * x + 1.0)
