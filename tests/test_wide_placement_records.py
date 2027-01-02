# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""What a build beside a device places in scratch planes, read from the sidecar the build states (no device compiler is run).

A per-sample value wider than a thread's registers is placed in a scratch plane the plan of the placing target names
(``launch.wide`` and ``team_planes``) when the plane form wins over registers, and stays in registers when it does not. The
host places for its own text; the warp text of the device keeps its wide values in its team and places none. The corpus of
:mod:`_wide_kernels` gives each case a known answer: the width of the wide value is its declared extent, the number of planes is the
number of values the kernel keeps live at once, and a Mutable output is its own plane, never a scratch plane.
"""

from __future__ import annotations

import json
import re

import _wide_kernels as W
import pytest

import hawk
from hawk import Mutable, Table, Vector
from hawk._place import as_target
from _unit_sidecar import build_key
from hawk.artifact import emit_source
from hawk.build_settings import BuildSettings, SettingError

BOTH = ("cuda", "host")
ARCH = "sm_61"


def _sidecar(
    entry, *, targets=BOTH, seen_by="host", mode="float64", settings=None, arch=ARCH
):
    """The description of ``entry``'s build for ``targets`` as the target ``seen_by`` runs it."""
    kernel = entry.kernel if hasattr(entry, "kernel") else entry
    kind = {} if getattr(entry, "kind", None) is None else {"kind": entry.kind}
    side = emit_source(
        kernel,
        targets=targets,
        options=W.arch_options(arch),
        precision=mode,
        settings=settings,
        **kind,
    ).description
    return as_target(side if isinstance(side, dict) else json.loads(side), seen_by)


def _placed(entry, **given) -> dict:
    """``{plane name: size}`` of the scratch planes the build names: the elements of one slice."""
    return {
        name: row["size"]
        for name, row in (_sidecar(entry, **given).get("team_planes") or {}).items()
    }


def test_a_runtime_index_over_a_wide_value_places_it_in_a_scratch_plane_and_the_mask_lands_in_the_output_plane():
    side = _sidecar(W.CORPUS["fill_mask"], mode="float32")
    assert side["launch"]["wide"] == {"hwd0": {"layout": "warp_tiled"}}
    assert side["team_planes"] == {"hwd0": {"dtype": "real", "size": W.W}}
    assert "bf" not in side["team_planes"]  # a Mutable output is its own plane
    assert "bf" in [name for _, name in side["arg_spec"]]


@pytest.mark.parametrize("name", ["matvec_in", "matvec_in_jvp"])
def test_each_library_places_for_its_own_text_so_the_host_places_nothing_for_a_row_of_products_and_the_warp_device_text_needs_no_scratch_plane(
    name,
):
    entry = W.CORPUS[name]
    kind = {} if getattr(entry, "kind", None) is None else {"kind": entry.kind}
    built = emit_source(
        entry.kernel,
        targets=BOTH,
        options=W.arch_options(ARCH),
        precision="float64",
        **kind,
    )
    side = built.description
    side = side if isinstance(side, dict) else json.loads(side)
    for target in BOTH:
        seen = as_target(side, target)
        assert not seen.get("wide_inputs") and not seen.get("team_planes"), target
        assert "wide" not in seen["launch"], target
        assert not re.search(r"hwd\d", built.sources[target].text), target
    # the warp form: one warp of 32 threads works one sample, which its block holds alone
    device = side["targets"]["cuda"]
    assert device["team"] == {"threads": 32, "lanes": 1, "warps": 1}
    assert device["block"] == 32


def test_a_value_computed_once_is_placed_in_place_over_the_plane_it_was_filled_in():
    assert sorted(_placed(W.CORPUS["matvec_computed"])) == [
        "hwd0",
        "hwd1",
    ]  # the fill and its mask share one plane, the products another


def test_a_dispatched_sum_over_a_vector_input_has_nothing_to_place():
    side = _sidecar(W.CORPUS["masked_sum"])
    assert "wide" not in side["launch"] and "team_planes" not in side


def test_a_narrow_vector_read_at_a_runtime_index_is_placed_where_the_resident_form_is_faster():
    for name, width in (("narrow8", 8), ("narrow16", 16)):
        placed = _placed(W.CORPUS[name], mode="float64")
        assert placed and set(placed.values()) == {width}, name


def test_the_widths_registers_win_at_stay_in_registers():
    for name, mode in (
        ("narrow4", "float64"),
        ("narrow16", "float32"),
        ("narrow8", "float32"),
    ):
        assert not _placed(W.CORPUS[name], mode=mode), (name, mode)


def test_a_vector_whose_every_index_is_a_constant_keeps_its_registers():
    @hawk.kernel
    def narrow(tbl: Table["i":16], y: Mutable[Vector[16]]):  # noqa: F821
        y = W.mask_vec(tbl, 16) * 2.0

    assert not _placed(narrow)


def test_the_thread_form_places_nothing():
    side = _sidecar(W.CORPUS["fill_mask"], settings=BuildSettings(wide_form="thread"))
    assert "wide" not in side["launch"] and "team_planes" not in side


def test_a_build_setting_of_the_contraction_is_refused_by_name_and_a_wrong_wide_form_too():
    with pytest.raises(SettingError, match="contraction"):
        BuildSettings(contraction="gemm")
    with pytest.raises(SettingError, match="wide_form"):
        BuildSettings(wide_form="blas")
    assert BuildSettings(wide_form="team", launch_bounds=(128, 4)).keys() == (
        "wide_form",
        "launch_bounds",
    )


@pytest.mark.parametrize("name", ["fill_mask_jvp", "fill_mask_vjp"])
def test_the_derivatives_of_a_wide_kernel_place_what_the_primal_places(name):
    assert _placed(W.CORPUS[name])


def test_the_tangent_of_a_stepping_accumulation_lives_in_planes_across_the_trips():
    side = _sidecar(W.CORPUS["steps_acc_jvp_k8"])
    names = [n for _, n in side["arg_spec"]]
    assert {"bf", "dot_bf"} <= set(
        names
    )  # the carried value and its tangent are planes of their own
    assert len(side["team_planes"]) >= 2


def test_a_step_loop_carries_a_wide_mutable_in_its_own_plane_and_places_what_it_reads():
    side = _sidecar(W.CORPUS["steps_fill_k8"])
    assert (
        sorted(side["team_planes"]) == ["hwd0"]
        and side["team_planes"]["hwd0"]["size"] == W.W
    )
    assert "bf" in [n for _, n in side["arg_spec"]] and "bf" not in side["team_planes"]


def test_a_step_loop_places_one_scratch_plane_for_the_row_it_reads_and_keeps_one_loop():
    side = _sidecar(W.CORPUS["steps_matvec_k8"])
    assert sorted(side["team_planes"]) == ["hwd0"]


def test_the_unit_key_changes_with_the_arch_and_a_host_kernel_states_no_placement():
    """The thresholds class is the library's answer for an arch, so a build for another class is a build of another arch."""

    def key(arch):
        return build_key(
            [W.CORPUS["matvec_in"].kernel],
            targets=("cuda",),
            options=W.arch_options(arch),
        )

    assert key("sm_61") != key("sm_75") and key("sm_61") == key("sm_61")
    assert "wide" not in _sidecar(W.CORPUS["masked_sum"], targets=("host",))["launch"]


def _device_text(name):
    return (
        emit_source(W.CORPUS[name].kernel, targets=BOTH, options=W.arch_options(ARCH))
        .sources["cuda"]
        .text
    )


#: The head of a step loop in the device text: a 32-bit index counter named ``..._step`` that runs to the unrolled step count.
STEP_LOOP = re.compile(
    r"for \(std::int32_t hawk_\w+_step = 0; hawk_\w+_step < 8; \+\+hawk_\w+_step\)"
)


def test_a_step_loop_writes_the_carried_plane_once_after_the_loop_from_the_last_trip():
    """A warp per sample: the plane the steps carry is a register of the sample, set from each trip's new value; after the loop it is
    staged once (not once per trip) and written out once, by the block, after a barrier."""
    text = _device_text("steps_fill_k8")
    loops = list(STEP_LOOP.finditer(text))
    assert len(loops) == 1
    staged = [
        m.start() for m in re.finditer(r"hawk_stg_mut_bf\[[^\]]*\] = hawk_ws", text)
    ]
    assert len(staged) == 1 and staged[0] > loops[0].start()
    body = text[loops[0].start() : staged[0]]
    assert re.search(
        r"hawk_v\d+_\d+_bf = hawk_n\d+_\d+;", body
    )  # the trip hands its value on
    assert "if (hawk_x" in body  # the loop's exit test is before the store
    assert re.search(r"hawk_ws = hawk_v\d+_\d+_bf;", text[staged[0] - 200 : staged[0]])
    writes = [m.start() for m in re.finditer(r"mut_bf\[[^\n]*\]\.at\(hawk_e\) =", text)]
    assert len(writes) == 1 and writes[0] > staged[0]
    assert "__syncthreads();" in text[staged[0] : writes[0]]


def test_a_step_loop_runs_one_loop_the_finish_follows():
    assert len(STEP_LOOP.findall(_device_text("steps_matvec_k8"))) == 1
