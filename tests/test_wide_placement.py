# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Where a per-sample value wider than a thread's registers lives (:mod:`raptor.wings.base.wide`).

Rows: what the pass places and what it leaves (the corpus of :mod:`_wide_kernels`), the sidecar record and
its scratch planes, the build option ``wide_form``, the host text that places nothing, the identity that keeps
a store under a condition one store (``select(c, v, set(v, i, x))``), the 32-bit integers of a sample set,
and, on a device, the corpus values against NumPy.

Run as a script, this file is the wide gate (``make gate-wide``): it builds and runs the corpus here and in the
0.7.2 wheel's environment and prints one PASS or FAIL line per check."""

import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time
import warnings

import _wide_kernels as W
import numpy as np
import pytest
from _ptx_live import live_words
from conftest import cuda_target, refuse_device_row, sidecar_of

import hawk
from hawk import HawkError, Mutable, Scalar, Table, Vector, _ir
from hawk._place import as_target
from hawk.build_settings import BuildSettings
from hawk.ext import IndexSet, Kind

TARGETS_BOTH = ("cuda", "host")


def _unit(bundle, name, suffix=".cu"):
    return (pathlib.Path(bundle.place) / f"{name}{suffix}").read_text()


#: The arch the committed local-memory figures (``W.LOCAL_OK``, the ``sm61`` class tables) were measured on.
MEASURED_ARCH = "sm_61"


def _a1_arch() -> str:
    """The arch the A1 rows compile for: the one the committed figures were measured on."""
    return MEASURED_ARCH


def _build(entry, tmp_path, cache_dir, **options):
    options.setdefault("options", W.arch_options(_a1_arch()))
    targets = options.pop("targets", ("cuda",))
    kernel = W.CORPUS[entry].kernel
    kind = {} if W.CORPUS[entry].kind is None else {"kind": W.CORPUS[entry].kind}
    return kernel, hawk.build(
        [kernel], tmp_path, targets=targets, cache_dir=cache_dir, **kind, **options
    )


# -- what the pass places -----------------------------------------------------------------------


def test_launch_bounds_are_refused_on_a_warp_per_sample_kernel(tmp_path, cache_dir):
    with pytest.raises(HawkError, match=r"launch_bounds.*fill_mask.*warp per sample"):
        hawk.build(
            [W.fill_mask],
            tmp_path,
            targets=("cuda",),
            cache_dir=cache_dir,
            settings=BuildSettings(wide_form="team", launch_bounds=(128, 4)),
        )


#: the host library's refusal: its own card does not build the team form
TEAM_REFUSED_BY_THE_HOST = r'wide_form "team" is not one the target "host" builds: its card\'s wide_forms are \["auto", "thread"\]'


def test_a_host_build_refuses_the_team_form_from_the_host_card(tmp_path, cache_dir):
    with pytest.raises(HawkError, match=TEAM_REFUSED_BY_THE_HOST):
        hawk.build(
            [W.fill_mask],
            tmp_path,
            targets=("host",),
            cache_dir=cache_dir,
            settings=BuildSettings(wide_form="team"),
        )


def test_a_bundle_with_a_host_target_has_the_team_form_refused_by_the_host_card_only():
    """The device library builds the warp per sample beside a host; the host library refuses it from its own card."""
    from hawk.artifact import emit_source

    with pytest.raises(HawkError, match=TEAM_REFUSED_BY_THE_HOST):
        emit_source(
            W.fill_mask,
            targets=TARGETS_BOTH,
            options=W.arch_options(_a1_arch()),
            settings=BuildSettings(wide_form="team"),
        )


def test_a_segmented_kernel_whose_device_unit_is_a_warp_per_sample_is_refused_by_emit_source_as_worked_by_a_team():
    """Oracle: the backend's record of the device target states the team of the warp form, so the split is a team kernel's,
    not a reduction's."""
    from hawk.artifact import emit_source

    seg, _ = W.segmented_units(W.fill_mask_seg)
    with pytest.raises(
        HawkError, match=r"worked by a team per sample.*call hawk.build"
    ):
        emit_source(
            seg,
            targets=("cuda",),
            options=W.arch_options(_a1_arch()),
            settings=BuildSettings(wide_form="team"),
        )


# -- what the build writes -----------------------------------------------------------------------


def test_the_sidecar_names_every_plane_and_the_runtime_makes_the_scratch_ones(
    tmp_path, cache_dir
):
    refuse_device_row()
    _, bundle = _build(
        "fill_mask",
        tmp_path,
        cache_dir,
        targets=TARGETS_BOTH,
        options={"host.profile": "native"},
    )  # a host target keeps the placed form, stated in its plan
    side = as_target(sidecar_of(bundle, "fill_mask"), "host")
    assert side["launch"]["wide"] == {
        "hwd0": {"layout": "warp_tiled"}
    }  # the one fact a run reads: which scratch plane is tiled by warp
    assert side["team_planes"] == {"hwd0": {"dtype": "real", "size": W.W}}
    assert [st["kernel"] for st in side["stages"]] == ["fill_mask"] and (
        "wide_in",
        "hwd0",
    ) in map(tuple, side["arg_spec"])
    assert cuda_target(side)["measured"]["local_bytes"] == 0


@pytest.mark.gpu
@pytest.mark.parametrize(
    "name", ["matvec_in", "matvec_in_vjp", "dot_norm", "rt_write", "fill_mask_jvp"]
)
@pytest.mark.parametrize("mode", ["float32", "float64"])
@pytest.mark.parametrize(
    "n", [2048, 2045]
)  # the second leaves the last block with lanes past the end
def test_the_warp_form_is_exact_and_replays_bit_for_bit_on_the_device(
    name, mode, n, cache_dir, tmp_path
):
    entry, real = W.CORPUS[name], np.float32 if mode == "float32" else np.float64
    planes = entry.planes(np.random.default_rng(7), real, n, True)
    bound_args = {
        k: hawk.asarray(np.ascontiguousarray(v), device="cuda:0")
        for k, v in planes.items()
    }
    out = hawk.asarray(np.zeros(entry.shape(n), real), device="cuda:0")
    # the warp (team) form, asked for through the build's own wide_form; the plan runs the kernel that build wrote
    bundle = hawk.build(
        [entry.kernel],
        tmp_path / name,
        targets=("cuda",),
        precision=mode,
        cache_dir=cache_dir,
        settings=BuildSettings(wide_form="team"),
    )
    bound = hawk.plan(
        hawk.load(bundle.directory, entry.kernel.name), hawk.DeviceKernel
    ).bind(**bound_args, **{entry.out: out})
    got = []
    for _ in range(3):
        bound.launch()
        hawk.synchronize()
        got.append(hawk.to_numpy(out).copy())
    assert np.array_equal(got[0], entry.want(real, planes, n))
    assert all(np.array_equal(got[0], g) for g in got[1:])


@pytest.mark.parametrize(
    "name", ["matvec_in", "matvec_in_vjp", "dot_norm", "rt_write", "fill_mask_jvp"]
)
@pytest.mark.parametrize("mode", ["float32", "float64"])
def test_the_host_arm_of_the_warp_form_corpus_is_exact(name, mode, tmp_path, cache_dir):
    """Host arm of the device row (a device run needs a GPU): the corpus kernels the warp form is
    checked on read back from a host build against the corpus's own numpy value, bit for bit."""
    import _oracle as O

    entry, real = W.CORPUS[name], np.float32 if mode == "float32" else np.float64
    n = W.SAMPLES_HOST
    planes = entry.planes(np.random.default_rng(7), real, n, True)
    run = {k: v.copy() for k, v in planes.items()}
    run[entry.out] = np.zeros(entry.shape(n), real)
    bundle = hawk.build(
        [entry.kernel],
        tmp_path / name,
        precision=mode,
        targets=("host",),
        cache_dir=cache_dir,
        options={"host.profile": "native"},
    )
    kernel = O.load(
        bundle.directory, entry.kernel.name, sidecar_of(bundle, entry.kernel.name)
    )
    got = np.array(O.run_kernel(kernel, n, **run))
    assert np.array_equal(got, entry.want(real, planes, n))


@pytest.mark.parametrize(
    "entry", ["fill_mask", "matvec_in", "matvec_computed", "wide51"]
)
@pytest.mark.parametrize("mode", ["float32", "float64"])
def test_a_placed_corpus_kernel_holds_no_local_memory(entry, mode, tmp_path, cache_dir):
    # each target has its own plan: the device unit is the one of a cuda-only build, whatever the host's is
    refuse_device_row()
    _, bundle = _build(
        entry,
        tmp_path,
        cache_dir,
        precision=mode,
        targets=TARGETS_BOTH,
        options={"host.profile": "native"},
    )
    assert (
        cuda_target(sidecar_of(bundle, W.CORPUS[entry].kernel.name))["measured"][
            "local_bytes"
        ]
        == 0
    )


def test_the_device_text_writes_the_plane_in_a_loop_and_reads_it_back_by_the_rolled_sum(
    tmp_path, cache_dir
):
    """A grouped kernel is not a warp per sample, so its device unit keeps the wide value in a tiled plane."""
    refuse_device_row()
    _, bundle = _build(
        "matvec_in_grp",
        tmp_path,
        cache_dir,
        targets=TARGETS_BOTH,
        options={"host.profile": "native"},
    )
    text = _unit(bundle, "matvec_in_grp")
    assert (
        "hawk_abi::tiled<Real, 512>" in text and "aether::rt::sum(win_hwd0_i)" in text
    )
    assert "Item<Real, 512>" not in text and "AETHER_NO_UNROLL()" in text


#: a device entry's signature: its name and its parameter list
_DEVICE_ENTRY = re.compile(r"__global__\s+void\s+(\w+)\s*\(([^)]*)\)")
#: a parameter of a device entry that is a slot: ``p_<role>_<slot name>``
_SLOT_PARAMETER = re.compile(r"\bp_[a-z]+_(\w+)$")


def _entry_slots(text: str) -> list:
    """The slot names of the parameters of the one device entry of ``text``, in their order."""
    entries = _DEVICE_ENTRY.findall(text)
    assert len(entries) == 1, [name for name, _ in entries]
    parameters = [p.strip() for p in entries[0][1].split(",")]
    return [m.group(1) for p in parameters if (m := _SLOT_PARAMETER.search(p))]


@pytest.mark.parametrize(
    "targets", [("cuda",), TARGETS_BOTH], ids=["device", "beside-a-host"]
)
@pytest.mark.parametrize("entry", sorted(W.CORPUS))
def test_the_device_entry_takes_one_parameter_per_slot_in_the_order_the_description_states(
    entry, targets
):
    """Oracle: the ``arg_spec`` of the unit as the device sees it, which the runtime binds slot by slot, and the description's
    ``door_made``, the slots the door makes and binds itself; a text that drops or reorders a parameter would read the wrong
    plane."""
    from hawk.artifact import emit_source

    corpus = W.CORPUS[entry]
    kind = {} if corpus.kind is None else {"kind": corpus.kind}
    unit = emit_source(
        corpus.kernel, targets=targets, options=W.arch_options(_a1_arch()), **kind
    )
    stated = [name for _role, name in as_target(unit.description, "cuda")["arg_spec"]]
    door_made = unit.description.get("door_made", [])
    taken = _entry_slots(unit.sources["cuda"].text)
    assert sorted(set(taken) - set(stated)) == sorted(door_made)
    assert [name for name in taken if name not in door_made] == stated


def _device_text_beside_a_host(entry, mode):
    """The cuda text of corpus entry ``entry`` in a build with a host target, emitted without a compiler."""
    from hawk.artifact import emit_source

    corpus = W.CORPUS[entry]
    kind = {} if corpus.kind is None else {"kind": corpus.kind}
    return (
        emit_source(
            corpus.kernel,
            targets=TARGETS_BOTH,
            options=W.arch_options(_a1_arch()),
            precision=mode,
            **kind,
        )
        .sources["cuda"]
        .text
    )


@pytest.mark.parametrize("entry", ["matvec_in_grp"])
@pytest.mark.parametrize("mode", ["float32", "float64"])
def test_the_device_text_of_a_wide_row_of_a_two_axis_table_is_a_loop_not_unrolled_elements(
    entry, mode
):
    """Emitted without a compiler, so it runs wherever the lowering does: where the device writes the placed form (a grouped
    kernel is not a warp per sample), the 512 reads of a row of a table with two axes are one run over its last axis, written in
    a loop under ``AETHER_NO_UNROLL`` and never as a 512-element local."""
    text = _device_text_beside_a_host(entry, mode)
    assert "AETHER_NO_UNROLL()" in text and "Item<Real, 512>" not in text
    assert "win_hwd0_i.at(1) =" not in text


@pytest.mark.parametrize("entry", ["matvec_in", "matvec_computed"])
@pytest.mark.parametrize("mode", ["float32", "float64"])
def test_the_device_text_of_a_wide_row_of_a_two_axis_table_beside_a_host_is_a_warp_per_sample_summed_across_its_samples(
    entry, mode
):
    """The 512 reads of a row are split over the 32 lanes of a warp (16 each, from the lane's own word) and each output is the
    warp's sum of the lanes' partial sums: no lane holds the row, and nothing is placed in a loop or a scratch plane."""
    text = _device_text_beside_a_host(entry, mode)
    assert "hawk_wl = static_cast<std::int32_t>(threadIdx.x & 31)" in text
    assert "Item<Real, 16>" in text and "hawk_abi::warp_sum<Real>(" in text
    assert "Item<Real, 512>" not in text and "AETHER_NO_UNROLL()" not in text
    assert "hawk_abi::tiled<" not in text and "aether::rt::sum(" not in text


def test_the_host_text_renders_a_placement_as_its_value(tmp_path, cache_dir):
    kernel = W.fill_mask
    bundle = hawk.build(
        [kernel],
        tmp_path,
        targets=TARGETS_BOTH,
        cache_dir=cache_dir,
        options={"host.profile": "native"},
    )
    host = _unit(bundle, "fill_mask", ".cpp")
    assert "hawk_abi::tiled" not in host and "Item<Real, 512>" in host


def test_a_kernel_with_nothing_wide_is_one_kernel_as_it_was(tmp_path, cache_dir):
    _, bundle = _build("masked_sum", tmp_path, cache_dir)
    side = sidecar_of(bundle, "masked_sum")
    assert (
        "stages" not in side
        and "team_planes" not in side
        and "wide" not in side["launch"]
    )


# -- the derivatives --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "entry",
    [
        "fill_mask_vjp",
        "fill_mask_jvp",
        "matvec_in_vjp",
        "matvec_in_jvp",
        "steps_acc_jvp_k8",
    ],
)
@pytest.mark.parametrize("mode", ["float32", "float64"])
def test_a_derivative_corpus_kernel_holds_only_the_local_memory_the_register_form_wins(
    entry, mode, tmp_path, cache_dir
):
    with warnings.catch_warnings():
        if (
            (entry, mode) in W.LOCAL_OK
        ):  # the frame the register form keeps on purpose: the build's resource warning names it
            warnings.filterwarnings(
                "ignore", "hawk: kernel .* local frame", UserWarning
            )
        _, bundle = _build(entry, tmp_path, cache_dir, precision=mode)
    assert cuda_target(sidecar_of(bundle, W.CORPUS[entry].kernel.name))["measured"][
        "local_bytes"
    ] == W.LOCAL_OK.get((entry, mode), 0)


@pytest.mark.parametrize("entry", ["fill_mask_seg", "matvec_in_seg"])
def test_an_automatic_kernel_places_the_wide_values_of_its_fused_and_its_single_step_body(
    entry, tmp_path, cache_dir
):
    refuse_device_row()
    kernel, bundle = _build(
        entry,
        tmp_path,
        cache_dir,
        precision="float64",
        targets=TARGETS_BOTH,
        options={"host.profile": "native"},
    )  # a host target keeps the placed form, stated in its plan
    side = as_target(sidecar_of(bundle, kernel.name), "host")
    assert cuda_target(side)["measured"]["local_bytes"] == 0
    planes = {p for p in side["launch"]["wide"] if p != "class"}
    assert {p for p in side["team_planes"]} <= planes and len(
        side["team_planes"]
    ) >= 2  # one set of scratch planes per body


@pytest.mark.parametrize("entry", ["fill_mask_seg", "matvec_in_seg"])
@pytest.mark.parametrize("form", ["auto", "team"])
def test_the_branch_units_of_a_segmented_kernel_are_placed_for_a_device(
    entry, form, tmp_path, cache_dir
):
    """A branch unit carries no steps record: placing its wide values reads none. The test passes where the device
    compiler is absent too: the placement ran when the build reached the compile."""
    from hawk.errors import ToolchainAbsentError

    seg, units = W.segmented_units(W.CORPUS[entry].kernel)
    kind = {} if W.CORPUS[entry].kind is None else {"kind": W.CORPUS[entry].kind}
    try:
        bundle = hawk.build(
            [seg],
            tmp_path,
            targets=("cuda",),
            cache_dir=cache_dir,
            settings=BuildSettings(wide_form=form),
            **kind,
        )
    except ToolchainAbsentError:
        return
    assert all(sidecar_of(bundle, u) for u in units)


def test_a_wide_output_is_staged_through_a_block_that_serves_several_lanes(
    tmp_path, cache_dir
):
    kernel, bundle = _build("fill_mask_jvp", tmp_path, cache_dir, precision="float32")
    team = cuda_target(sidecar_of(bundle, kernel.name))["team"]
    assert team["lanes"] > 1 and team["threads"] == 32 * team["lanes"]
    kernel, bundle = _build(
        "matvec_in", tmp_path / "narrow", cache_dir, precision="float32"
    )  # 24 elements: a warp is its own block
    assert cuda_target(sidecar_of(bundle, kernel.name))["team"] == {
        "threads": 32,
        "lanes": 1,
        "warps": 1,
    }


@pytest.mark.parametrize(
    "entry", ["fill_mask_seg", "steps_matvec_k8", "steps_early_k8", "dot_norm"]
)
def test_a_stepped_or_automatic_kernel_is_a_warp_per_sample_on_a_device_bundle(
    entry, tmp_path, cache_dir
):
    kernel, bundle = _build(entry, tmp_path, cache_dir, precision="float32")
    side = sidecar_of(bundle, kernel.name)
    team = cuda_target(side)["team"]
    assert (
        team["threads"] == 32 * team.get("lanes", 1)
        and cuda_target(side)["measured"]["local_bytes"] == 0
    )
    assert (
        "team_planes" not in side
    )  # nothing is placed in a scratch plane: the value is sliced across the samples


def test_the_text_of_the_one_measured_class_does_not_depend_on_the_arch(
    tmp_path, cache_dir
):
    texts = {
        arch: _unit(
            _build(
                "matvec_in", tmp_path / arch, cache_dir, options=W.arch_options(arch)
            )[1],
            "matvec_in",
        )
        for arch in ("sm_61", "sm_75")
    }
    assert texts["sm_61"] == texts["sm_75"]


# -- a stepping kernel ---------------------------------------------------------------------------


def _step_loops(sinks):
    """The loops of the sinks that stop on an exit condition (the step loops), each once."""
    return [
        n
        for n in _ir.post_order(sinks)
        if _ir.is_a(n, "loop") and n.field_kind("exit_cond")
    ]


@pytest.mark.parametrize(
    "entry",
    [
        "steps_fill_k1",
        "steps_fill_k8",
        "steps_early_k8",
        "steps_matvec_k1",
        "steps_matvec_k8",
        "narrow4",
        "narrow16",
        "rotate16",
    ],
)
@pytest.mark.parametrize("mode", ["float32", "float64"])
def test_a_stepping_or_narrow_corpus_kernel_holds_no_local_memory(
    entry, mode, tmp_path, cache_dir
):
    _, bundle = _build(entry, tmp_path, cache_dir, precision=mode)
    assert cuda_target(sidecar_of(bundle, W.CORPUS[entry].kernel.name))["measured"][
        "local_bytes"
    ] == W.LOCAL_OK.get((entry, mode), 0)


# -- the identity ------------------------------------------------------------------------------


def _vector_selects(kernel):
    found, nodes = [], list(_ir.canonical_nodes(kernel.sinks)[0])
    while nodes:
        n = nodes.pop()
        if _ir.is_a(n, "loop"):
            nodes.extend(_ir.body_nodes(n))
        elif n.cls == "Select" and _ir.type_of(n).shape:
            found.append(n)
    return found


def test_a_store_under_a_condition_is_one_store_of_one_element_for_a_wide_vector():
    assert not _vector_selects(
        W.wide51
    )  # set(v, i, select(c, v[i], x)), not select(c, v, set(v, i, x))


def test_a_narrow_vector_stored_under_a_condition_is_one_store_too():
    @hawk.kernel
    def both(c: Vector[8], y: Mutable[Vector[8]]):
        r = W.zeros(8)
        for j in range(8):
            if c[j] > 0.5:
                r[j] = 1.0
        y = r

    assert not _vector_selects(both)


# -- the integers of a sample set ---------------------------------------------------------------


def _set_text(tmp_path, cache_dir, kind, name):
    def body(sample: hawk.Index, th: Table[hawk.Scalar], y: Mutable[Scalar]):
        y = th.at(sample * 3 + 1) + 1.0

    kernel = hawk.kernel(body, kind=kind)
    return _unit(
        hawk.build(
            [kernel], tmp_path / name, targets=("cuda",), cache_dir=cache_dir, kind=kind
        ),
        "body",
    )


def test_a_sample_set_of_32_bit_width_computes_its_sample_in_32_bits(
    tmp_path, cache_dir
):
    text = _set_text(tmp_path, cache_dir, Kind("s32", samples=IndexSet(width=32)), "a")
    assert "using Int" not in text and "std::int32_t" in text


def test_a_sample_set_of_64_bit_width_computes_its_sample_in_64_bits(
    tmp_path, cache_dir
):
    text = _set_text(tmp_path, cache_dir, Kind("s64", samples=IndexSet(width=64)), "b")
    assert "using Int" not in text and "std::int64_t" in text


def test_a_kernel_on_every_sample_has_no_integer_of_its_own(tmp_path, cache_dir):
    _, bundle = _build("fill_mask", tmp_path, cache_dir)
    assert "using Int" not in _unit(bundle, "fill_mask")


# -- the corpus on a device -------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.parametrize(
    "entry,mode", [(e, m_) for e in W.CORPUS for m_ in W.CORPUS[e].modes]
)
def test_the_corpus_is_exact_on_the_device(entry, mode, cache_dir):
    with warnings.catch_warnings():
        if (
            (entry, mode) in W.LOCAL_OK
        ):  # the frame the register form keeps on purpose (the A1 row pins its size)
            warnings.filterwarnings(
                "ignore", "hawk: kernel .* local frame", UserWarning
            )
        if W.CORPUS[
            entry
        ].segmented:  # the rows rewrite their selector on purpose: eagle's advice to stay fused is expected
            warnings.filterwarnings("ignore", "eagle.simulate: dispatch='segmented'")
        got = W.run_device(entry, mode, 4096, cache_dir=cache_dir, repeats=1)
    assert np.array_equal(got["out"], got["want"])


# -- the gate (``make gate-wide``) -----------------------------------------------------------------

HERE = pathlib.Path(__file__).resolve().parent
#: The environment of the published 0.7.2 release `make compare-0.7.2` installs from ci/compare_0.7.2.txt (the target sets this).
TWIN = (
    pathlib.Path(os.environ["HAWK_TWIN_VENV"])
    if os.environ.get("HAWK_TWIN_VENV")
    else None
)


# the arch the gate states, or none: the backend library then builds for the device it finds
ARCH = W.device_arch() if __name__ == "__main__" else None

_CLOCK = [time.perf_counter()]


def _line(name: str, ok: bool, detail: str) -> bool:
    now = time.perf_counter()
    print(
        f"{'PASS' if ok else 'FAIL'}  {name:<8} {detail}  [{now - _CLOCK[0]:.0f}s]",
        flush=True,
    )
    _CLOCK[0] = now
    return ok


def _not_run(name: str, why: str) -> str:
    """Print that check ``name`` did not run and why, and give its name: a check not run is never a pass."""
    now = time.perf_counter()
    print(f"NOT RUN  {name:<8} {why}  [{now - _CLOCK[0]:.0f}s]", flush=True)
    _CLOCK[0] = now
    return name


def _work(root: str) -> pathlib.Path:
    path = pathlib.Path(root)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _resources(root: pathlib.Path, cache: pathlib.Path, arch: str = ARCH) -> dict:
    """``{(entry, mode): resources}`` of the corpus built for ``arch``."""
    out = {}
    for entry in W.CORPUS:
        for mode in W.CORPUS[entry].modes:
            bundle = W.build(entry, mode, arch, root / f"{entry}_{mode}_{arch}", cache)
            out[entry, mode] = W.resources(bundle, entry)
            out[entry, mode]["text"] = W.unit_text(bundle, entry)
    return out


def _set_registers(root: pathlib.Path, cache: pathlib.Path, arch: str) -> dict:
    """``{(arch, bits): resources}`` of the kernel over a set of samples at ``arch`` and at sm_80, for sets of 32 and 64 bits."""
    out = {}
    for at in dict.fromkeys((arch, "sm_80")):
        for bits in (32, 64):
            kind = Kind(f"gate_set{bits}", samples=IndexSet(width=bits))
            kernel = W.sample_set_kernel(kind)
            bundle = hawk.build(
                [kernel],
                root / f"c8_{bits}_{at}",
                precision="float32",
                targets=("cuda",),
                options=W.arch_options(at),
                cache_dir=cache,
                kind=kind,
            )
            out[at, bits] = W.unit_resources(bundle, kernel.name)
    return out


def _set_live(root: pathlib.Path) -> dict:
    """``{bits: (words live at most, words live at most in its loop)}`` of the emitted code of the kernel over a set of samples
    of 32 and of 64 bits. With no card in sight and no architecture stated the build leaves the text it emitted (PTX)."""
    out = {}
    for bits in (32, 64):
        kind = Kind(f"gate_set{bits}", samples=IndexSet(width=bits))
        where = root / f"c8_text_{bits}"
        hawk.build(
            [W.sample_set_kernel(kind)],
            where,
            precision="float32",
            targets=("cuda",),
            cache_dir=where / "cache",
            kind=kind,
        )
        (text,) = where.rglob("*.ptx")
        out[bits] = live_words(text.read_text())
    return out


def _gate_arch() -> str:
    """The architecture A1 and C8 compile for: the stated one (``HAWK_GATE_ARCH``), else the card's."""
    if ARCH:
        return ARCH
    card = hawk.device_props("cuda:0")
    return f"sm_{card['cc_major']}{card['cc_minor']}"


def _figures(root: pathlib.Path, arch: str) -> None:
    """Build what A1 and C8 read, launching nothing, and write its resources to ``root/figures.json``."""
    builds = _resources(root / "tree", CACHE / "tree", arch)
    regs = _set_registers(root, CACHE / "tree", arch)
    live = _set_live(root)
    for resources in builds.values():
        del resources["text"]
    (root / "figures.json").write_text(
        json.dumps(
            {
                "builds": [*builds.items()],
                "regs": [*regs.items()],
                "live": [*live.items()],
            }
        )
    )


def _figures_with_no_card(root: pathlib.Path, arch: str) -> dict:
    """``{"builds": {(entry, mode): resources}, "regs": {(arch, bits): resources}, "live": {bits: words}}`` of :func:`_figures`,
    from a process that sees no card."""
    # Only a compiled image has register and spill figures. The backend writes PTX, which has none, when the card's driver can
    # load what the compiler writes, and compiles the image itself when it knows no driver: so the card is hidden here. With
    # no card to ask, the architecture has to be stated, or the backend builds for a virtual one, which is PTX again.
    done = subprocess.run(
        [
            sys.executable,
            str(HERE / "test_wide_placement.py"),
            "figures",
            str(root),
            arch,
        ],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
    )
    if done.returncode:
        raise SystemExit(f"FAIL  A1, C8  the builds failed:\n{done.stderr[-2000:]}")
    figures = json.loads((root / "figures.json").read_text())
    return {
        part: {tuple(k) if isinstance(k, list) else k: v for k, v in rows}
        for part, rows in figures.items()
    }


def _no_figures(made: set) -> str:
    """Why a check of figures did not run: ``made`` are the ``(form of image, compiler)`` of the builds that state none."""
    return (
        "no figures: this build made "
        + ", ".join(f"{image} with {compiler}" for image, compiler in sorted(made))
        + ", and only an image compiled offline (a cubin made by nvcc) states them all"
    )


def _run_memory(python: str, mode: str) -> subprocess.CompletedProcess:
    """The memory row of the corpus script under ``python``, in a process of its own: a first launch is measured only in a
    process that has made no other."""
    return subprocess.run(
        [python, str(HERE / "_wide_kernels.py"), "--memory", mode],
        capture_output=True,
        text=True,
    )


def gate(which: str = "gpu") -> int:
    """``gpu``: the correctness checks (A1, C8, A3-numpy, A3-fd, A5); ``compare``: the checks against the published 0.7.2
    release (A3-twin, SPEED), which need ``HAWK_TWIN_VENV``."""
    if which == "compare" and TWIN is None:
        print(
            "FAIL  compare  HAWK_TWIN_VENV is unset: run `make compare-0.7.2`, which installs the release"
        )
        return 1
    with tempfile.TemporaryDirectory(
        prefix="gate_wide_", dir=os.environ.get("TMPDIR")
    ) as scratch:
        return (_gate if which == "gpu" else _compare)(pathlib.Path(scratch))


#: Compiled kernels persist between runs (a cache is content-addressed: a stale entry cannot be served): a cold gate compiles the
#: 0.7.2 wheel's spilling kernels, which takes minutes, and a warm one takes about two.
CACHE = pathlib.Path(
    os.environ.get(
        "HAWK_GATE_CACHE", pathlib.Path(tempfile.gettempdir()) / "hawk_gate_wide_cache"
    )
)
# CACHE also keeps digests of the NumPy references and of the release's values (under "want" and "twin/results"), keyed by the
# digest of the corpus source: a missing one is recomputed, and no verdict depends on one being there.


def _gate(root: pathlib.Path) -> int:
    """The correctness checks, which need no other release: A1, C8, A3-numpy, A3-fd, A5. Exits 0 when all pass, 1 when one
    fails, and 2 when none fails but one did not run (a check whose figures the device compiler does not state)."""
    ok, not_run = True, []
    # A1 and C8: ptxas, from the build
    arch = _gate_arch()
    figures = _figures_with_no_card(root, arch)
    mine, regs = figures["builds"], figures["regs"]
    unstated = {
        (v["image"], v["compiler"])
        for v in mine.values()
        if None in (v["spill_store_B"], v["stack_B"], v["local_bytes"])
    }
    if unstated:
        not_run.append(_not_run("A1", _no_figures(unstated)))
    else:
        bad = {
            k: v
            for k, v in mine.items()
            if (v["spill_store_B"] and k not in W.LOCAL_OK)
            or max(v["stack_B"], v["local_bytes"]) > W.LOCAL_OK.get(k, 0)
        }
        ok &= _line(
            "A1",
            not bad,
            f"{len(mine)} builds at {arch}: no spill, stack or local bytes but in the rows the register form wins (W.LOCAL_OK)"
            if not bad
            else f"nonzero: { {f'{k[0]}/{k[1]}': (v['stack_B'], v['spill_store_B'], v['local_bytes']) for k, v in bad.items()} }",
        )
    unstated = {(v["image"], v["compiler"]) for v in regs.values() if v["regs"] is None}
    if unstated:
        not_run.append(_not_run("C8", _no_figures(unstated)))
    else:
        # what the code needs is counted in the emitted text; ptxas's own count is what it chose to use, held to the bound alone
        regs = {f"{at} {bits} bits": v["regs"] for (at, bits), v in regs.items()}
        live = figures["live"]
        ok &= _line(
            "C8",
            max(regs.values()) <= 124
            and all(narrow <= wide for narrow, wide in zip(live[32], live[64])),
            f"index set: words live at most (anywhere, in the loop) {tuple(live[32])} with 32-bit indices, "
            f"{tuple(live[64])} with 64-bit ones (no more); registers {regs} (<= 124)",
        )
    # A3: the corpus against NumPy's bits
    values = []
    for entry in W.CORPUS:
        for mode in W.CORPUS[entry].modes:
            got = W.run_device(
                entry,
                mode,
                W.SAMPLES[entry],
                cache_dir=CACHE / "tree",
                repeats=1,
                want_dir=CACHE / "want",
            )
            values.append(W.array_digest(got["out"]) == got["want_sha"])
    ok &= _line(
        "A3-numpy", all(values), f"{len(values)} corpus values bit-identical to NumPy"
    )
    # the derivative rows against central differences of their primals' NumPy references (float64, exact data)
    fd = {}
    for entry in ("fill_mask_jvp", "matvec_in_jvp", "fill_mask_vjp", "matvec_in_vjp"):
        n = W.SAMPLES[entry]
        got = W.run_device(entry, "float64", n, cache_dir=CACHE / "tree", repeats=1)
        planes = W.CORPUS[entry].planes(np.random.default_rng(7), np.float64, n, True)
        fd[entry] = bool(
            np.allclose(
                got["out"], W.finite_difference(entry, planes, n), rtol=1e-12, atol=0
            )
        )
    ok &= _line(
        "A3-fd",
        all(fd.values()),
        "derivative rows against central finite differences of their primals: "
        + ", ".join(f"{k} {'ok' if v else 'WRONG'}" for k, v in fd.items()),
    )
    # A5: a fresh process each
    deltas = {}
    for mode in ("float32", "float64"):
        out = _run_memory(sys.executable, mode)
        deltas[mode] = (
            float(out.stdout.strip().splitlines()[-1])
            if out.returncode == 0 and out.stdout.strip()
            else float("inf")
        )
    ok &= _line(
        "A5",
        all(d <= 4.0 for d in deltas.values()),
        f"first launch of a trivial Vector[512] kernel, device MB: f32 {deltas['float32']:.1f}, f64 {deltas['float64']:.1f} (<= 4)",
    )
    if not_run:
        print(f"NOT RUN: {', '.join(not_run)}", flush=True)
    return 1 if not ok else 2 if not_run else 0


def _within_rounding(entry: str, mode: str, out) -> bool:
    """Whether ``out``, a corpus row on rounding data, is within the summation bound ``2 W eps sum|terms|`` of the exact result
    (the planes taken in float64; the terms' magnitudes from the absolute planes, which bound a multilinear row)."""
    real = np.float32 if mode == "float32" else np.float64
    n = W.SAMPLES[entry]
    planes = {
        k: np.asarray(v, np.float64)
        for k, v in W.CORPUS[entry]
        .planes(np.random.default_rng(7), real, n, False)
        .items()
    }
    want = W.CORPUS[entry].want(np.float64, planes, n)
    scale = W.CORPUS[entry].want(
        np.float64, {k: np.abs(v) for k, v in planes.items()}, n
    )
    return bool(
        np.all(
            np.abs(np.asarray(out, np.float64) - want)
            <= 2 * W.W * np.finfo(real).eps * scale
        )
    )


def _compare(root: pathlib.Path) -> int:
    """The checks against the published 0.7.2 release (``TWIN``, its environment): A3-twin, SPEED, and the A5 control
    (the release does reserve the memory, or the instrument of A5 is blind)."""
    ok = True
    mine = _resources(root / "tree", CACHE / "tree")
    twin = _work(str(root / "twin"))
    done = _run_twin(HERE / "_wide_kernels.py", twin, "--twin", cache=CACHE / "twin")
    if done.returncode:
        print(done.stderr[-2000:])
        return (
            1
            if not _line("A3", False, "the 0.7.2 environment did not run the corpus")
            else 1
        )
    twin_times, twin_texts = (
        json.loads((twin / "times.json").read_text()),
        json.loads((twin / "texts.json").read_text()),
    )
    identical, ratios, slower = [], {}, []
    for entry in W.CORPUS:
        for mode in W.CORPUS[entry].modes:
            for exact in (True, False):
                got = W.run_device(
                    entry,
                    mode,
                    W.SAMPLES[entry],
                    cache_dir=CACHE / "tree",
                    exact=exact,
                    repeats=W.REPEATS.get(entry, 7) if exact else 1,
                )
                same = (
                    W.array_digest(got["out"])
                    == (twin / f"{entry}_{mode}_{int(exact)}.sha").read_text()
                )
                if (
                    not same and "hawk_wl" in mine[entry, mode]["text"]
                ):  # a warp per sample sums in another order: held to the rounding bound
                    same = _within_rounding(entry, mode, got["out"])
                identical.append(same)
                key = f"{entry}_{mode}_{int(exact)}"
                if exact:
                    ratios[entry, mode] = twin_times[key] / got["ns"]
                    if (
                        mine[entry, mode]["text"] != twin_texts[f"{entry}_{mode}"]
                        and ratios[entry, mode] < 0.98
                    ):
                        slower.append((entry, mode))
    ok &= _line(
        "A3-twin",
        all(identical),
        f"{len(identical)} corpus values (exact and rounding data) bit-identical to the 0.7.2 wheel",
    )
    ok &= _line(
        "SPEED",
        not slower,
        "ns/sample 0.7.2 / this tree (a changed kernel must be >= 0.98x, the timing noise): "
        + ", ".join(f"{e}/{m_[-2:]} {r:.2f}x" for (e, m_), r in ratios.items()),
    )
    control = {}
    for mode in ("float32", "float64"):
        out = _run_memory(str(TWIN / "bin" / "python"), mode)
        control[mode] = (
            float(out.stdout.strip().splitlines()[-1])
            if out.returncode == 0 and out.stdout.strip()
            else float("inf")
        )
    ok &= _line(
        "A5-ctl",
        all(c > 4.0 for c in control.values()),
        f"the 0.7.2 wheel's first launch of the trivial kernel takes f32 {control['float32']:.1f}, f64 {control['float64']:.1f} MB (> 4)",
    )
    return 0 if ok else 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["figures"]:
        raise SystemExit(_figures(pathlib.Path(sys.argv[2]), sys.argv[3]))
    raise SystemExit(gate(sys.argv[1] if len(sys.argv) > 1 else "gpu"))


@pytest.mark.parametrize("arch, stated", [("", {}), ("sm_61", {"cuda.arch": "sm_61"})])
def test_the_gate_build_states_the_architecture_only_when_one_is_given(
    monkeypatch, tmp_path, arch, stated
):
    """The device gate's build leaves ``cuda.arch`` out when no architecture is given, so the backend picks its own."""
    asked = {}
    monkeypatch.setattr(hawk, "build", lambda *args, **kwargs: asked.update(kwargs))
    W.build(next(iter(W.CORPUS)), "float64", arch, tmp_path, tmp_path / "cache")
    assert asked["options"] == stated


#: A sum over a table with a 64-bit counter, as a hand-written entry.
_LOOP_TEXT = """
.visible .entry loop(.param .u64 loop_param_0)
{
\t.reg .pred \t%p<3>;
\t.reg .f32 \t%f<4>;
\t.reg .b32 \t%r<2>;
\t.reg .b64 \t%rd<5>;

\tld.param.u64 \t%rd1, [loop_param_0];
\tld.global.u32 \t%r1, [%rd1];
\tmov.f32 \t%f1, 0f00000000;
\tmov.u64 \t%rd2, 0;
$L__BB0_1:
\tadd.s64 \t%rd3, %rd1, %rd2;
\tld.global.f32 \t%f2, [%rd3];
\tadd.f32 \t%f1, %f1, %f2;
\tadd.s64 \t%rd2, %rd2, 4;
\tcvt.u32.u64 \t%r1, %rd2;
\tsetp.lt.u32 \t%p1, %r1, 64;
\t@%p1 bra \t$L__BB0_1;
\tst.global.f32 \t[%rd1], %f1;
\tret;
}
"""


def test_the_live_words_of_a_text_are_the_values_a_later_instruction_reads():
    start = "mov.u64 \t%rd2, 0;"
    # at the load: the base, the counter and the address read through (two words each) and the sum
    assert live_words(_LOOP_TEXT) == (7, 7)
    # a value the loop reads and never writes is live all through it
    step = _LOOP_TEXT.replace(start, start + "\n\tmov.u64 \t%rd4, 4;")
    assert live_words(step.replace("%rd2, %rd2, 4", "%rd2, %rd2, %rd4")) == (9, 9)
    # a value written again before it is read is dead until then, but a guarded write may not happen
    early = _LOOP_TEXT.replace(start, start + "\n\tmov.f32 \t%f3, 0f00000000;")
    for guard, words in (("", 7), ("@%p1 ", 8)):
        late = f"{guard}mov.f32 \t%f3, %f1;\n\tst.global.f32 \t[%rd1], %f3;\n\tret;"
        assert live_words(early.replace("ret;", late)) == (words, words)
    assert live_words(_LOOP_TEXT.replace("@%p1 bra \t$L__BB0_1;", "")) == (7, 0)
    with pytest.raises(ValueError, match="does not follow 'call"):
        live_words(_LOOP_TEXT.replace("ret;", "call.uni f;\n\tret;"))


#: Builds one corpus kernel for the architecture given (or none) and prints its form of image and its register count.
_ONE_BUILD = """
import pathlib, sys
import _wide_kernels as W
where, arch = pathlib.Path(sys.argv[1]), sys.argv[2]
made = W.resources(W.build("fill_mask", "float32", arch, where, where / "cache"), "fill_mask")
print(made["image"], made["regs"])
"""


@pytest.mark.gpu
def test_a_build_that_sees_no_card_states_figures_for_a_stated_architecture(tmp_path):
    """What the gate's A1 and C8 rest on. With the card in sight the form of image follows the compiler's release against the
    driver's: PTX, with no figures, unless the compiler is newer. With no card in sight a stated architecture is compiled to an
    image, with figures, whatever the releases are, and no stated architecture is PTX again."""
    machine = hawk.targets.machine("cuda")
    compiler = machine["tools"].get("compiler")
    if compiler is None:
        pytest.skip(
            "no offline device compiler: the runtime one states no spill figures in any form"
        )

    def release(text):
        return tuple(int(part) for part in text.split("."))

    newer = release(compiler["release"]) > release(machine["device"]["driver_release"])
    seen = {}
    for folder, (case, hidden, arch) in enumerate(
        (
            ("card", False, machine["device"]["gpu_arch"]),
            ("no card", True, machine["device"]["gpu_arch"]),
            ("no card, no arch", True, ""),
        )
    ):
        env = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join([str(HERE), str(HERE.parent)]),
        }
        if hidden:
            env["CUDA_VISIBLE_DEVICES"] = ""
        done = subprocess.run(
            [
                sys.executable,
                "-c",
                _ONE_BUILD,
                str(tmp_path / str(folder)),
                arch,
            ],
            env=env,
            capture_output=True,
            text=True,
        )
        assert done.returncode == 0, done.stderr[-2000:]
        image, regs = done.stdout.split()
        seen[case] = image, regs != "None"
    assert seen == {
        "card": ("cubin", True) if newer else ("ptx", False),
        "no card": ("cubin", True),
        "no card, no arch": ("ptx", False),
    }
