# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The request one kernel sends to the lowering library, against a hand-written request for each body kind.

The machine answers are stood in for by plain text (they come from the backends); every other member is read from the kernel and
the build settings by the builder under test. A sink is the position of its node in the text of the dump, so each test also
checks that the handles a request states are lines of that dump.
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect

import pytest

import hawk
import hawk.math as m
from hawk import (
    Grid,
    Matrix,
    Mutable,
    Param,
    Scalar,
    Terminated,
    Vector,
    _broadcast,
    _ir,
    kernel,
)
from hawk.diff import jvp, vjp
from hawk.trace.kernel import Kernel
from hawk.artifact import request
from hawk.build_settings import BuildSettings, default_settings
from hawk.ext import Guard, Kind

build = importlib.import_module("hawk.artifact.build")

KIND = {"active_set": False, "guard": "Default", "samples": None, "sink": "Plain"}
BODY = {"exempt": ["fused_steps"]}
TERMINATED = {"dtype": "Bool", "name": "terminated", "role": "Terminated", "shape": []}


@kernel
def axpb(x: Scalar, y: Mutable[Scalar]):
    y = 2.0 * x + 1.0


@kernel
def first(x: Scalar, a: Mutable[Vector[3]]):
    a = m.vec(m.sin(x), m.cos(x), x * 0.5)


@kernel
def second(a: Vector[3], x: Scalar, b: Mutable[Scalar]):
    b = m.exp(-m.dot(a, a)) + x


@kernel
def sample_energy(x: Vector[3], sq: Mutable[Scalar]):
    sq = m.dot(x, x)


@kernel
def sample_speed(x: Vector[3], k: Param, spd: Mutable[Scalar]):
    spd = k * m.dot(x, x)


@kernel
def standard(x: Scalar, mu: Mutable[Scalar], z: Mutable[Scalar], t: Mutable[Scalar]):
    mu = hawk.mean(x)
    v = hawk.mean((x - mu) * (x - mu))
    z = (x - mu) / m.sqrt(v)
    t = hawk.sum(z * z)


@kernel
def masked(x: Scalar, terminated: Terminated, y: Mutable[Scalar]):
    y = x + 1.0


@kernel
def stepping(
    dt: Param,
    t_final: Scalar,
    terminated: Terminated,
    x: Mutable[Scalar],
    v: Mutable[Scalar],
    t: Mutable[Scalar],
):
    v_start = v
    v = v_start - dt * x
    x = x + dt * v_start
    tn = t + dt
    t = tn
    terminated = tn >= t_final


@kernel(steps=1)
def stepping_one(
    dt: Param,
    t_final: Scalar,
    terminated: Terminated,
    x: Mutable[Scalar],
    v: Mutable[Scalar],
    t: Mutable[Scalar],
):
    v_start = v
    v = v_start - dt * x
    x = x + dt * v_start
    tn = t + dt
    t = tn
    terminated = tn >= t_final


@kernel
def add_vec(key: hawk.Index, v: Vector[3], acc: Mutable[Vector[3], "bin":9]):
    hawk.scatter(acc, contract="ordered")[key] += v


@kernel
def add_one(key: hawk.Index, x: Scalar, acc: Mutable[Scalar, "bin":9]):
    hawk.scatter(acc, contract="ordered")[key] += x


@kernel
def add_compensated(key: hawk.Index, x: Scalar, acc: Mutable[Scalar, "bin":9]):
    hawk.scatter(acc, contract="compensated")[key] += x


def built(target, *, settings=None, kind=None):
    """The request of ``target``, which states no target: each step of a build states its own (:func:`request.for_step`)."""
    roots = request.sinks_of(target)
    copies = _ir.adopt(_ir.new_context(), roots)
    position = dict(zip(roots, _ir.dump_numbers(copies)))
    lines = len(_ir.dump_text(copies).splitlines())
    assert all(0 <= at < lines for at in position.values())
    return request.request(
        target,
        name=target.name,
        precision="float64",
        kind=kind or target.kind,
        settings=settings or default_settings(),
        position=position,
    )


def sinks_at(target, member):
    """The positions, in the dump of the request of ``target``, of the sinks of ``member``."""
    roots = request.sinks_of(target)
    copies = _ir.adopt(_ir.new_context(), roots)
    position = dict(zip(roots, _ir.dump_numbers(copies)))
    return [position[sink] for sink in member.sinks]


def plain(name, sinks, declared=()):
    """The ``Plain`` body a request states for a kernel ``name`` whose sinks sit at ``sinks``."""
    return {"Plain": {"name": name, "sinks": sinks, "declared": list(declared), **BODY}}


def test_a_plain_kernel_states_one_body_its_planes_and_one_step():
    assert built(axpb) == {
        "name": "axpb", "precision": "Float64", "kind": KIND,
        "body": plain("axpb", [5]), "planes": ["x", "y"], "steps": 1, "sample_space": [{}],
    }  # fmt: skip


def test_a_chain_names_each_member_as_a_body():
    chained = hawk.chain(first, second, name="c12")
    members = chained.members
    assert built(chained) == {
        "name": "c12", "precision": "Float64", "kind": KIND,
        "body": {"Chain": [
            {"name": "first", "sinks": sinks_at(chained, members[0]), "declared": [], **BODY},
            {"name": "second", "sinks": sinks_at(chained, members[1]), "declared": [], **BODY},
        ]},
        "planes": ["x", "b"], "steps": 1, "sample_space": [{}],
    }  # fmt: skip


def test_a_kernel_with_compensated_sums_states_no_companion_plane_and_no_compensated_row():
    """The library derives the companion plane of a compensated sum from the walk: the request declares nothing for it."""
    assert built(standard)["planes"] == ["x", "mu", "z", "t"]
    assert built(standard)["body"] == plain("standard", sinks_at(standard, standard))


def test_a_sink_with_named_axes_states_its_payload_in_the_ir_and_not_in_the_request():
    """The plane is bound (payload, then named axes): the sink states its declared axes and the type of its value carries the
    payload, so the request states no axes of its own."""
    assert "sink_axes" not in built(add_vec) and "sink_axes" not in built(add_one)
    vector = {_ir.field_pairs(s, "axes") for s in add_vec.sinks}
    assert vector == {(("bin", 9),)} and {
        _ir.type_of(s).shape for s in add_vec.sinks
    } == {(3,)}
    scalar = {_ir.field_pairs(s, "axes") for s in add_one.sinks}
    assert scalar == {(("bin", 9),)}


def test_a_placed_build_states_the_settings_that_differ_from_the_defaults():
    settings = dataclasses.replace(
        default_settings(), wide_form="thread", fold_rows=4, warps=2, team_threads=64
    )
    assert built(axpb, settings=settings)["settings"] == {
        "wide_form": "Thread", "fold_rows": 4, "warps": 2, "team_threads": 64,
    }  # fmt: skip
    assert "settings" not in built(axpb)


def test_an_active_set_kind_names_its_masks_and_the_map():
    got = built(masked, kind=Kind("active_probe", guard=Guard(active_set=True)))
    assert got["kind"] == {
        "active_set": True,
        "guard": {"Masks": ["terminated"]},
        "samples": None,
        "sink": "Plain",
    }
    assert got["body"] == plain("masked", [3], [TERMINATED])


def test_a_two_path_kernel_sends_its_single_step_as_a_second_body():
    got = built(stepping)
    assert got["body"] == plain("stepping", sinks_at(stepping, stepping), [TERMINATED])
    assert got["one_step"] == {
        "name": "stepping", "sinks": sinks_at(stepping, stepping.one_step), "declared": [TERMINATED], **BODY,
    }  # fmt: skip
    assert (got["steps"], got["steps_max"]) == ("auto", hawk.trace.steps.AUTO_K_MAX)


def test_a_finishing_kernel_leaves_the_finished_count_plane_to_the_library():
    got = built(stepping_one)
    assert got["body"] == plain(
        "stepping_one", sinks_at(stepping_one, stepping_one), [TERMINATED]
    )
    assert got["steps"] == 1 and "one_step" not in got and got["sample_space"] == [{}]


MACHINES = {
    "host": {"key": "M-host"},
    "cuda": {"key": "M-cuda", "stated": {"reserved_names": ["warpSize"]}},
}
#: The two steps of a plan for the device and the host, in target-id order.
DEVICE_STEP = {"target": "cuda", "aerie": "cuda", "backend": "cuda"}
HOST_STEP = {"target": "host", "aerie": "cpu", "backend": "cpu"}


def test_each_step_states_its_target_id_and_its_own_machine_answer():
    base = built(axpb)
    for step in (DEVICE_STEP, HOST_STEP):
        got = request.for_step(base, step, MACHINES)
        assert (got["target"], got["machine"]) == (
            step["target"],
            MACHINES[step["target"]],
        )
        assert (
            got["body"] == plain("axpb", [5])
            and "targets" not in got
            and "facts" not in got
        )


def test_no_step_states_the_targets_beside_it_or_their_writer_records():
    """The backend of a step reads only its own target: the request names no companion step and carries no writer record."""
    base = built(axpb)
    for step in (DEVICE_STEP, HOST_STEP):
        got = request.for_step(base, step, MACHINES)
        assert "companions" not in got and "writers" not in got


def test_every_step_is_asked_the_same_request_and_none_states_a_peer():
    """No step's answer reaches another: the two requests differ only in the target, its machine and the names it reserves."""
    base = built(axpb)
    device, host = (
        request.for_step(base, step, MACHINES) for step in (DEVICE_STEP, HOST_STEP)
    )
    assert "peer" not in device and "peer" not in host
    own = ("target", "machine", "reserved_names")
    assert {k: v for k, v in device.items() if k not in own} == {
        k: v for k, v in host.items() if k not in own
    }
    assert "peer" not in inspect.signature(request.for_step).parameters


def test_the_build_member_states_no_block_whatever_the_launch_bounds(tmp_path):
    """A launch's block is its target's own: the device library reads the launch bounds from the settings, so the build member
    holds the defines alone."""
    ids = build._target_ids(("cuda",))
    job = build._job(
        [axpb],
        [axpb.name],
        targets=ids,
        precision="float64",
        kind=axpb.kind,
        options={},
        opt_level="",
        defines=("USER=1",),
        cfg=build._resolved_settings(BuildSettings(launch_bounds=(128, 2)), ids),
        recordings=[()],
        derivatives=[None],
        root=tmp_path,
        exports_block=False,
        tools_needed=False,
    )
    [(asked, _dump)] = job.bases
    assert asked["build"] == {"defines": ["USER=1"]}


def test_a_step_states_the_reserved_names_its_machine_answer_states():
    base = built(axpb)
    assert request.for_step(base, DEVICE_STEP, MACHINES)["reserved_names"] == [
        "warpSize"
    ]
    assert "reserved_names" not in request.for_step(base, HOST_STEP, MACHINES)


SAMPLES = Grid["a", "b":4, "c":6]


@kernel
def matrix_scale(sample: SAMPLES, M: Matrix[2, 2], x: Scalar) -> Scalar:
    return M[0, 0] * M[1, 1] * x


@pytest.mark.parametrize(
    "make,planes",
    [
        (lambda: Kernel("matrix_scale_vjp", vjp(matrix_scale, wrt=("M",))), {"M"}),
        (
            lambda: Kernel("matrix_scale_jvp", jvp(matrix_scale, wrt=("M",))),
            {"M", "dot_M"},
        ),
    ],
)
def test_a_derivative_of_a_broadcast_twin_states_the_pattern_of_the_matrix_it_binds(
    make, planes
):
    twin = _broadcast.twin(make(), {"M": (True, False, True)})
    stated = {entry["plane"]: entry["axes"] for entry in built(twin)["broadcast"]}
    assert stated == dict.fromkeys(planes, [True, False, True])


def test_a_compensated_keyed_add_declares_the_plane_its_correction_plane_corrects():
    """Oracle: the request is read as written; the correction plane keeps the name the kernel gave it and states what it corrects,
    and the index plane the add is keyed by is stated tagged ``index``, which is how the description lists it among its index planes."""
    declared = built(add_compensated)["body"]["Plain"]["declared"]
    assert declared == [{
        "role": "PlaneOut", "name": "acc_c", "dtype": "F64", "shape": [], "axes": [{"label": "bin", "extent": 9}],
        "companion_of": "acc",
    }, {"role": "PlaneIn", "name": "key", "dtype": "Int32", "shape": [], "tag": "index"}]  # fmt: skip
