# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A unit as each target of its build sees it: the caller surface at the top of the description, overlaid by the members the
target's own plan states. A values-only eigen solve of 32 rows in float32 runs on a device as stages worked by teams and on the
host as one unit; each target's stage list is read from its own plan, and the host loads, binds and runs the unit by the host's
facts whatever the device states. Every row here is answered with no device; the one device build runs a stand-in compiler, and
the toolkit's own where the machine has one."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from _linalg_kernels import eigh_values_kernel
from _wide_kernels import CORPUS, arch_options

import hawk
from hawk import _ir
from hawk._place import as_target
from hawk.artifact import describe

N = 32
SAMPLES = 8
CTX = _ir.new_context()
KERNEL = eigh_values_kernel(CTX, N)


def _both() -> dict:
    """The description a build of the kernel for the host and the device states, in float32."""
    return describe([KERNEL], targets=("host", "cuda"), precision="float32")[
        KERNEL.name
    ]


def test_the_device_reads_its_stages_from_its_own_plan_and_the_host_from_its_own():
    """Oracle: the device splits a values-only solve of at most 32 rows into a copy team, a solve team and a per-sample read; the
    host solves it in one unit."""
    both = _both()
    device = as_target(both, "cuda")
    assert [stage["kernel"] for stage in device["stages"]] == [
        KERNEL.name,
        f"{KERNEL.name}_2",
        f"{KERNEL.name}_3",
    ]
    assert ["team" in stage for stage in device["stages"]] == [True, True, False]
    assert device["source"]["name"] != KERNEL.name
    assert not as_target(both, "host").get("stages")
    assert not both.get("stages")


def test_what_a_caller_binds_is_the_surface_whatever_the_target():
    """Oracle: the surface at the top of the description, which the merge proves equal for every target."""
    both = _both()
    surface = sorted(name for _role, name in both["arg_spec"])
    assert surface == ["A", "info", "w"]
    assert (
        sorted(name for _role, name in as_target(both, "host")["arg_spec"]) == surface
    )


def test_a_bind_on_the_host_is_neither_refused_nor_staged_by_the_stages_of_the_device(
    tmp_path,
):
    """Oracle: ``numpy.linalg.eigvalsh`` in float64 of the float32 matrices; the bound is 4 N roundings of float32 of the
    largest eigenvalue's magnitude, the backward error of a Jacobi solve."""
    bundle = hawk.build([KERNEL], tmp_path, targets=("host",), precision="float32")
    kernel = hawk.load(bundle.directory, KERNEL.name, _both())
    assert not kernel.sidecar.get("stages")
    assert kernel.program.general is None
    rng = np.random.default_rng(3)
    a = rng.standard_normal((SAMPLES, N, N)).astype(np.float32)
    a = (a + a.transpose(0, 2, 1)) / 2
    w = np.zeros((N, SAMPLES), np.float32)
    info = np.zeros(SAMPLES, np.int32)
    hawk.run(kernel, A=np.ascontiguousarray(a.reshape(SAMPLES, -1).T), w=w, info=info)
    want = np.linalg.eigvalsh(a.astype(np.float64))
    bound = 4 * N * np.finfo(np.float32).eps * np.abs(want).max()
    assert (info == 0).all()
    np.testing.assert_allclose(np.sort(w.T, axis=1), want, rtol=0, atol=bound)


@hawk.kernel
def standard(
    x: hawk.Scalar,
    mu: hawk.Mutable[hawk.Scalar],
    z: hawk.Mutable[hawk.Scalar],
    t: hawk.Mutable[hawk.Scalar],
):
    mu = hawk.mean(x)
    v = hawk.mean((x - mu) * (x - mu))
    z = (x - mu) / hawk.math.sqrt(v)
    t = hawk.sum(z * z)


def test_a_published_build_keeps_every_member_the_lowering_states_for_its_target(
    tmp_path,
):
    """Oracle: the target's record stated before any build (``describe``: its entry, box, facts and plan, and its ``block``
    and ``team`` where the target states them); publishing adds the build's figures beside them and changes none."""
    planned = describe([standard], targets=("host",))["standard"]["targets"]["host"]
    bundle = hawk.build([standard], tmp_path, targets=("host",))
    published = next(a.description for a in bundle.artifacts if a.name == "standard")
    record = published["targets"]["host"]
    assert "plan" in planned
    assert {key: record.get(key) for key in planned} == planned


#: A stand-in device compiler: it states a toolkit version and writes an empty image where it is asked to, so a build for the
#: device publishes its records with no toolkit on the machine.
STAND_IN_COMPILER = """#!/bin/sh
case " $* " in *" --version "*) echo "Cuda compilation tools, release 12.6, V12.6.85"; exit 0;; esac
out=""
while [ $# -gt 0 ]; do case "$1" in -o) out="$2"; shift;; esac; shift; done
[ -n "$out" ] && : > "$out"
exit 0
"""


@pytest.mark.parametrize("compiler", ["stand-in", "toolkit"])
def test_a_published_device_build_keeps_the_block_and_team_its_lowering_states(
    compiler, tmp_path, monkeypatch
):
    """Oracle: the device record stated before any build (``describe``): the warp text of a row of products works one sample
    per warp of 32 threads, its block and team. The stand-in compiler answers the row on any machine; ``toolkit`` runs the
    machine's own device compiler (toolchain-absent where there is none)."""
    if compiler == "stand-in":
        stand_in = tmp_path / "nvcc"
        stand_in.write_text(STAND_IN_COMPILER)
        stand_in.chmod(0o755)
        monkeypatch.setenv("HAWK_NVCC", str(stand_in))
    kernel, options = CORPUS["matvec_in"].kernel, arch_options("sm_61")
    planned = describe([kernel], targets=("cuda",), options=options)[kernel.name]
    stated = planned["targets"]["cuda"]
    assert (stated["block"], stated["team"]) == (
        32,
        {"threads": 32, "lanes": 1, "warps": 1},
    )
    bundle = hawk.build(
        [kernel], tmp_path / "built", targets=("cuda",), options=options
    )
    published = next(a.description for a in bundle.artifacts if a.name == kernel.name)
    record = published["targets"]["cuda"]
    assert (record["block"], record["team"]) == (stated["block"], stated["team"])


def test_a_description_whose_loading_backend_serves_none_of_its_targets_is_refused_by_name(
    tmp_path,
):
    """The description is the published one with its only target renamed to a target of another backend: its loader is the
    host's backend, which serves none of its targets. The load ends in a refusal naming the backend and the targets."""
    bundle = hawk.build([standard], tmp_path, targets=("host",))
    published = next(a.description for a in bundle.artifacts if a.name == "standard")
    elsewhere = {**published, "targets": {"cuda": published["targets"]["host"]}}
    with pytest.raises(
        hawk.HawkError,
        match=r"the description says the \w+ backend loads the unit, and names no target that backend serves: \['cuda'\]",
    ):
        hawk.load(bundle.directory, "standard", sidecar=elsewhere)


def test_a_dict_of_the_old_sidecar_line_passed_as_sidecar_is_refused_by_name(tmp_path):
    """A dict that states ``schema_version`` and has no ``loads`` member is a sidecar of the earlier line; the refusal names
    the argument, what the dict is and the way out."""
    bundle = hawk.build([standard], tmp_path, targets=("host",))
    old = {"schema_version": 3, "format": "host", "pattern": "pure"}
    with pytest.raises(
        hawk.HawkError,
        match=r"sidecar= is the document of a build of the 0\.7 line: it states schema_version 3.*build the unit again with this release",
    ):
        hawk.load(bundle.directory, "standard", sidecar=old)


def test_a_dict_missing_a_member_of_a_unit_description_is_refused_naming_it(tmp_path):
    """A dict with neither ``schema_version`` nor ``loads`` is refused for the member ``loads`` it lacks, not by a KeyError."""
    bundle = hawk.build([standard], tmp_path, targets=("host",))
    published = next(a.description for a in bundle.artifacts if a.name == "standard")
    incomplete = {k: v for k, v in published.items() if k != "loads"}
    with pytest.raises(hawk.HawkError, match=r"sidecar=.*no member 'loads'"):
        hawk.load(bundle.directory, "standard", sidecar=incomplete)


def test_the_target_of_a_backend_is_none_in_a_build_with_no_target_of_that_backend():
    from hawk import _place, backends

    backend = backends.host().name
    assert _place.target_of(backend, ["cuda"]) is None
    assert _place.target_of(backend, []) is None
    assert _place.target_of(backend, ["cuda", "host"]) == "host"


def test_no_target_of_a_build_is_found_by_a_next_with_no_default():
    package = Path(hawk.__file__).parent
    found = [
        f"{path.relative_to(package)}:{number}"
        for path in sorted(package.rglob("*.py"))
        for number, line in enumerate(path.read_text().splitlines(), 1)
        if "next(" in line and "targets" in line and "None)" not in line
    ]
    assert found == []


def test_a_member_a_targets_plan_states_as_null_is_absent_from_that_targets_view():
    """A plan states ``null`` for a member the target's own description does not hold: its view holds no such key, and the
    other target's view keeps the top-level member."""
    description = {
        "kernel": "k",
        "stages": ["k_a", "k_b"],
        "source": {"name": "k_a"},
        "targets": {
            "cuda": {"plan": {}},
            "host": {"plan": {"stages": None, "source": None}},
        },
    }
    host = as_target(description, "host")
    assert "stages" not in host and "source" not in host and host["kernel"] == "k"
    assert as_target(description, "cuda")["stages"] == ["k_a", "k_b"]
    assert description["stages"] == [
        "k_a",
        "k_b",
    ]  # the description itself is not changed


#: The members a description states of the whole build, which the merge states once: the library that loads the build and the
#: costs of a dispatch. A target's own build states its own; they are no member of a target's view.
_OF_THE_BUILD = ("loads", "dispatch_costs")


def _of_the_target(description: dict) -> dict:
    """``description`` without the members of the build, in it and in the description of each of its stages, and without the
    target records, whose own members are compared apart."""
    return {
        **{
            k: v for k, v in description.items() if k not in (*_OF_THE_BUILD, "targets")
        },
        "stages": [
            {**stage, "description": _of_the_target(stage["description"])}
            for stage in description.get("stages") or ()
        ],
    }


def _record(view: dict, target: str) -> dict:
    """The record ``view`` states for ``target``, without the plan its view has read."""
    return {k: v for k, v in view["targets"][target].items() if k != "plan"}


def test_each_targets_view_of_a_kernel_with_a_textless_source_unit_is_its_view_built_alone():
    """Oracle: the target's view of the description the target states built alone, which states the entry unit's members in
    its own plan too. The view of each target of a build for the host and the device holds exactly the members, and the values,
    of that view, key for key, but the members of the build."""
    from test_unit_sidecar import ordered_sum

    both = describe(
        [ordered_sum], targets=("host", "cuda"), options=arch_options("sm_61")
    )[ordered_sum.name]
    for target in ("host", "cuda"):
        alone = describe(
            [ordered_sum],
            targets=(target,),
            options=arch_options("sm_61") if target == "cuda" else None,
        )[ordered_sum.name]
        view, own = as_target(both, target), as_target(alone, target)
        assert _of_the_target(view) == _of_the_target(own)
        assert _record(view, target) == _record(own, target)
