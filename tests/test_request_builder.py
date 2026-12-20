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
from hawk.build_settings import default_settings
from hawk.ext import Guard, Kind

KIND = {"active_set": False, "guard": "Default", "lanes": None, "sink": "Plain"}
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
def lane_energy(x: Vector[3], sq: Mutable[Scalar]):
    sq = m.dot(x, x)


@kernel
def lane_speed(x: Vector[3], k: Param, spd: Mutable[Scalar]):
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
        scalar="float64",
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
        "name": "axpb", "scalar": "Float64", "kind": KIND,
        "body": plain("axpb", [5]), "planes": ["x", "y"], "steps": 1, "lane_space": [{}],
    }  # fmt: skip


def test_a_chain_names_each_member_as_a_body():
    chained = hawk.chain(first, second, name="c12")
    members = chained.members
    assert built(chained) == {
        "name": "c12", "scalar": "Float64", "kind": KIND,
        "body": {"Chain": [
            {"name": "first", "sinks": sinks_at(chained, members[0]), "declared": [], **BODY},
            {"name": "second", "sinks": sinks_at(chained, members[1]), "declared": [], **BODY},
        ]},
        "planes": ["x", "b"], "steps": 1, "lane_space": [{}],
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
        "lanes": None,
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
    assert got["steps"] == 1 and "one_step" not in got and got["lane_space"] == [{}]


MACHINES = {
    "host": {"key": "M-host"},
    "cuda": {"key": "M-cuda", "stated": {"reserved_names": ["warpSize"]}},
}
WRITERS = {"host": "W-host", "cuda": "W-cuda"}
LEADER = {
    "target": "cuda",
    "aerie": "cuda",
    "backend": "cuda",
    "follows": None,
    "companions": ["host"],
}
FOLLOWER = {
    "target": "host",
    "aerie": "cpu",
    "backend": "cpu",
    "follows": "cuda",
    "companions": ["cuda"],
}


def test_each_step_states_its_target_id_and_its_own_machine_answer():
    base = built(axpb)
    for step in (LEADER, FOLLOWER):
        got = request.for_step(base, step, MACHINES, WRITERS)
        assert (got["target"], got["machine"]) == (
            step["target"],
            MACHINES[step["target"]],
        )
        assert (
            got["body"] == plain("axpb", [5])
            and "targets" not in got
            and "facts" not in got
        )


def test_the_leader_names_the_ids_of_the_steps_that_follow_it_and_a_follower_names_none():
    base = built(axpb)
    assert request.for_step(base, LEADER, MACHINES, WRITERS)["companions"] == ["host"]
    assert "companions" not in request.for_step(base, FOLLOWER, MACHINES, WRITERS)


def test_a_follower_states_the_leaders_peer_record_under_the_leaders_id():
    got = request.for_step(built(axpb), FOLLOWER, MACHINES, WRITERS, peer={"lanes": 32})
    assert got["peer"] == {"cuda": {"lanes": 32}}
    assert "peer" not in request.for_step(
        built(axpb), LEADER, MACHINES, WRITERS, peer={"lanes": 32}
    )


def test_a_step_states_the_reserved_names_its_machine_answer_states():
    base = built(axpb)
    assert request.for_step(base, LEADER, MACHINES, WRITERS)["reserved_names"] == [
        "warpSize"
    ]
    assert "reserved_names" not in request.for_step(base, FOLLOWER, MACHINES, WRITERS)


LANES = Grid["a", "b":4, "c":6]


@kernel
def matrix_scale(lane: LANES, M: Matrix[2, 2], x: Scalar) -> Scalar:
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


#: the module that runs a build (its package's ``build`` is the function of the same name)
building = importlib.import_module("hawk.artifact.build")


class Library:
    """A built library as a build asks it: its writer record is a text made for the call, and every call is counted."""

    def __init__(self, name):
        self.name, self.asked = name, 0

    def writer(self) -> str:
        self.asked += 1
        return "".join(["writer of ", self.name])


def three_steps():
    """A plan of a leader and two followers, each step naming the other two as its companions."""
    return {
        "steps": [
            {"target": "cuda", "aerie": "cuda", "backend": "cuda", "follows": None, "companions": ["host", "spare"]},
            {"target": "host", "aerie": "cpu", "backend": "cpu", "follows": "cuda", "companions": ["cuda", "spare"]},
            {"target": "spare", "aerie": "other", "backend": "other", "follows": "cuda", "companions": ["cuda", "host"]},
        ]
    }  # fmt: skip


def test_a_build_asks_each_of_its_libraries_for_its_writer_record_once():
    found = {name: Library(name) for name in ("cuda", "cpu", "other")}
    writers = building.writers_of(three_steps(), found)
    assert sorted(writers) == ["cuda", "host", "spare"]
    assert [library.asked for library in found.values()] == [1, 1, 1]


def test_each_step_states_the_writer_records_of_its_companions_and_its_leader_as_returned():
    plan = three_steps()
    writers = building.writers_of(
        plan, {n: Library(n) for n in ("cuda", "cpu", "other")}
    )
    machines = {**MACHINES, "spare": {"key": "M-spare"}}
    leader, follower, _ = (
        request.for_step(built(axpb), step, machines, writers) for step in plan["steps"]
    )
    assert sorted(leader["writers"]) == ["host", "spare"]
    assert sorted(follower["writers"]) == ["cuda", "spare"]
    for got in (leader, follower):
        assert all(text is writers[t] for t, text in got["writers"].items())


def test_a_build_of_one_step_asks_no_writer_record_and_states_none():
    library = Library("cpu")
    plan = {
        "steps": [
            {
                "target": "host",
                "aerie": "cpu",
                "backend": "cpu",
                "follows": None,
                "companions": [],
            }
        ]
    }
    writers = building.writers_of(plan, {"cpu": library})
    assert writers == {} and library.asked == 0
    assert "writers" not in request.for_step(
        built(axpb), plan["steps"][0], MACHINES, writers
    )
