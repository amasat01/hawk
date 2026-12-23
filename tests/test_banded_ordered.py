# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The ordered team stages at ``precision="emulated"``. Their partial sums live in a scratch array of 16-byte
``emulated_partial`` elements, each stage folds them in the same fixed order the float64 stages add in, and a stored cell
is encoded once: the bits do not depend on the run, and the fold is the compensated one the emulated sum promises. A
float build keeps its ``real`` partials array."""

from __future__ import annotations

import pytest
from conftest import sidecar_of

import hawk
from hawk.build_settings import BuildSettings
from hawk.artifact import describe
from hawk._place import as_target

TARGETS = [pytest.param("cuda", marks=pytest.mark.gpu)]


@hawk.kernel
def ordered(sample: hawk.Grid["key", "col":64], x: hawk.Scalar) -> hawk.Scalar:
    return hawk.sum(x, over="col", contract="ordered")


@hawk.kernel
def leading(
    sample: hawk.Grid["col":64, "key":8], x: hawk.Scalar, y: hawk.Mutable["key":8]
):
    y = hawk.sum(x, over="col", contract="ordered")


@hawk.kernel
def add(key: hawk.Index, x: hawk.Scalar, acc: hawk.Mutable[hawk.Scalar]):
    hawk.scatter(acc, contract="ordered")[key] += x


@hawk.kernel
def scattered(key: hawk.Index, x: hawk.Scalar, acc: hawk.Mutable[hawk.Scalar]):
    hawk.scatter(acc)[key] += x


@hawk.kernel
def colsum(sample: hawk.Grid["key", "col":64], x: hawk.Scalar, y: hawk.Mutable["key"]):
    y = hawk.sum(x, over="col")


@hawk.kernel
def colsum_compensated(
    sample: hawk.Grid["key", "col":64], x: hawk.Scalar, y: hawk.Mutable["key"]
):
    y = hawk.sum(x, over="col", contract="compensated")


def _partial_dtypes(bundle, name, target):
    """The dtypes of the team planes the build of ``name`` states for ``target``, read from that target's view: a target's plan
    may state its own team planes over the top level."""
    side = as_target(sidecar_of(bundle, name), target)
    return {
        p["dtype"]
        for p in (side.get("team_planes") or {}).values()
        if p["dtype"] != "int32"
    }


@pytest.mark.parametrize("target", ["cuda"])
@pytest.mark.parametrize(
    "kernel",
    (ordered, add, scattered, colsum, colsum_compensated),
    ids=lambda k: k.name,
)
def test_an_ordered_or_default_contract_reduction_builds_emulated_on_the_ordered_stages_with_16_byte_partials(
    kernel, target, tmp_path
):
    banded = hawk.build(
        [kernel],
        tmp_path / "banded",
        precision="emulated",
        targets=(target,),
        options={"host.profile": "native"},
    )
    assert "emulated_partial" in _partial_dtypes(banded, kernel.name, target)
    f64 = hawk.build(
        [kernel],
        tmp_path / "f64",
        precision="float64",
        targets=(target,),
        options={"host.profile": "native"},
    )
    assert "emulated_partial" not in _partial_dtypes(f64, kernel.name, target)


@pytest.mark.parametrize("target", ["cuda"])
def test_an_ordered_sum_over_a_leading_axis_builds_emulated_on_the_ordered_stages_with_16_byte_partials(
    target, tmp_path
):
    banded = hawk.build(
        [leading],
        tmp_path,
        precision="emulated",
        targets=(target,),
        options={"host.profile": "native"},
    )
    assert "emulated_partial" in _partial_dtypes(banded, leading.name, target)


@hawk.kernel
def colsum_plane(
    sample: hawk.Grid["key", "col":64], x: hawk.Scalar, y: hawk.Mutable["key"]
):
    y = hawk.sum(x, over="col", contract="ordered")


@hawk.kernel
def colsum_squares(
    sample: hawk.Grid["key", "col":64], x: hawk.Scalar, y: hawk.Mutable["key"]
):
    y = hawk.sum(x * x, over="col", contract="ordered")


@pytest.mark.parametrize("target", ["cuda"])
@pytest.mark.parametrize("mode", ("float64", "float32", "emulated"))
def test_a_column_sum_of_a_plane_read_has_no_copy_in_team_scratch_and_a_computed_input_keeps_it(
    mode, target, tmp_path
):
    """A reduction input that is a bare read of an input plane is read in place by the block stage: no ``_u`` scratch plane and no
    copy stage. A computed input is stored to its scratch plane first."""
    planes = {}
    for kernel in (colsum_plane, colsum_squares):
        bundle = hawk.build(
            [kernel],
            tmp_path / f"{mode}_{kernel.name}",
            precision=mode,
            targets=(target,),
            options={"host.profile": "native"},
        )
        side = as_target(sidecar_of(bundle, kernel.name), target)
        planes[kernel.name] = (
            sorted(p for p in (side.get("team_planes") or {}) if p.endswith("_u")),
            len(side["stages"]),
        )
    assert planes["colsum_plane"] == ([], 2)
    assert planes["colsum_squares"][0] and planes["colsum_squares"][1] == 3


def _exact(x):
    from fractions import Fraction

    return sum(Fraction(float(v)) for v in x)


def _cancelling(n):
    import numpy as np

    return (
        np.tile([2.0**30, 1.0, -(2.0**30), 1.0], n // 4 + 1)[:n]
        .astype(np.float32)
        .astype(np.float64)
    )


def _uniform(n):
    import numpy as np

    return (
        np.random.default_rng(n)
        .uniform(-2.0, 2.0, n)
        .astype(np.float32)
        .astype(np.float64)
    )


def _total(contract, n):
    @hawk.kernel
    def total(grid: hawk.Grid["key", "sample":n], x: hawk.Scalar) -> hawk.Scalar:
        return hawk.sum(x, over="sample", contract=contract)

    return total


@pytest.mark.parametrize(
    "kernel",
    (scattered, colsum_compensated, _total("compensated", 1024)),
    ids=lambda k: k.name,
)
def test_a_banded_device_kernel_that_compensates_asks_the_caller_for_no_correction_plane_and_needs_no_compiler(
    kernel,
):
    """The lowering for the device is the library's and needs no compiler: the document of a build, asked before it, lowers the
    kernel, and every plane its stages take is one the caller binds or one of the library's own scratch planes (``team_planes``).
    The stages hold the compensation in the partials they fold, so the correction plane the kernel declares is no slot of theirs: a
    bind that names the kernel's own planes leaves nothing unbound."""
    document = as_target(
        describe([kernel], targets=("cuda",), precision="emulated")[kernel.name], "cuda"
    )
    callers = {name for name, plane in kernel.arrays.items() if not plane.companion_of}
    stages = [document, *(stage["description"] for stage in document["stages"])]
    taken = {
        name
        for stage in stages
        for role, name in stage["arg_spec"]
        if role not in ("extent", "nsamples")
    }
    scratch = set(document["team_planes"])
    assert taken - callers - scratch == set()
    assert any(plane.companion_of for plane in kernel.arrays.values())


def _launch_cells(kernel, target, tmp_path, planes, out, runs=3):
    """The cells of plane ``out`` after ``runs`` fresh launches of ``kernel`` through its plan, stages included."""
    import numpy as np

    bundle = hawk.build(
        [kernel],
        tmp_path / target,
        precision="emulated",
        targets=(target,),
        options={"host.profile": "native"},
    )
    plan = hawk.plan(
        hawk.load(bundle.directory, kernel.name),
        hawk.DeviceKernel if target == "cuda" else hawk.HostTeam,
    )
    cells = []
    for _ in range(runs):
        bound = {
            k: hawk.emulated_pack(hawk.asarray(v))
            if v.dtype.kind == "f"
            else hawk.asarray(v)
            for k, v in {**planes, out: np.zeros_like(planes[out])}.items()
        }
        if target == "cuda":
            bound = {k: hawk.asarray(v, device="cuda:0") for k, v in bound.items()}
        plan.bind(**bound).launch()
        if target == "cuda":
            hawk.synchronize()
        got = hawk.to_numpy(bound[out])
        cells.append(np.asarray(got).view(np.uint64).copy())
        last = got
    return cells, last


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("contract", ("auto", "compensated", "ordered"))
@pytest.mark.parametrize("data", (_cancelling, _uniform), ids=("cancelling", "uniform"))
@pytest.mark.parametrize("n", (1000, 3 * 65536 + 777))
def test_a_banded_column_sum_is_the_same_cell_every_run_and_within_half_an_ulp_of_the_exact_sum(
    n, data, contract, target, tmp_path
):
    """The delivered cell (the carrier's figure is pinned in aether) on the cancel-2^-30 and the uniform class."""
    import numpy as np
    from fractions import Fraction

    x = data(n)
    cells, last = _launch_cells(
        _total(contract, n), target, tmp_path, {"x": x, "out": np.zeros(1)}, "out"
    )
    assert cells[0].tobytes() == cells[1].tobytes() == cells[2].tobytes()
    got = float(hawk.emulated_unpack(last)[0])
    want = _exact(x)
    ulp = abs(Fraction(got) - want) / Fraction(float(np.spacing(abs(float(want)))))
    assert ulp <= 0.5, float(ulp)


@pytest.mark.gpu
def test_a_banded_warp_sum_is_the_same_cells_every_run_and_close_to_the_exact_dot_product(
    cache_dir, tmp_path
):
    """A wide dot product in the warp form sums its samples' slices with ``warp_sum``: the accumulators fan in through
    the device library's sample exchange and every sample ends with the same bits, run after run."""
    import numpy as np
    from fractions import Fraction

    import _wide_kernels as W

    n = 64
    rng = np.random.default_rng(11)
    f32 = lambda a: a.astype(np.float32).astype(np.float64)  # noqa: E731
    x, w = (
        f32(rng.uniform(0.5, 2.0, (W.W, n))),
        f32(rng.uniform(0.5, 2.0, (W.ROWS, W.W))),
    )
    # the warp (team) form on a banded build, asked for through the build's own wide_form; the plan runs the plugin it wrote
    bundle = hawk.build(
        [W.matvec_in],
        tmp_path / "banded",
        targets=("cuda",),
        precision="emulated",
        cache_dir=cache_dir,
        settings=BuildSettings(wide_form="team"),
    )
    plan = hawk.plan(hawk.load(bundle.directory, W.matvec_in.name), hawk.DeviceKernel)
    runs = []
    for _ in range(3):
        planes = {
            k: hawk.asarray(hawk.emulated_pack(hawk.asarray(v)), device="cuda:0")
            for k, v in {"x": x, "w": w, "y": np.zeros((W.ROWS, n))}.items()
        }
        plan.bind(**planes).launch()
        hawk.synchronize()
        held = hawk.to_numpy(planes["y"])
        runs.append(np.asarray(held).view(np.uint64).copy())
    assert runs[0].tobytes() == runs[1].tobytes() == runs[2].tobytes()
    got = hawk.emulated_unpack(held)
    worst = 0.0
    for r in range(W.ROWS):
        for sample in range(0, n, 9):
            want = sum(
                Fraction(float(x[i, sample])) * Fraction(float(w[r, i]))
                for i in range(W.W)
            )
            err = float(
                abs(Fraction(float(got[r, sample])) - want)
                / Fraction(float(np.spacing(float(want))))
            )
            if err > worst:
                worst, where = err, (r, sample, float(got[r, sample]), float(want))
    print("warp_sum worst ULP53", round(worst, 4))
    assert worst <= 3.0, (worst, where)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("kernel", (scattered, add), ids=("default", "ordered"))
@pytest.mark.parametrize("data", (_cancelling, _uniform), ids=("cancelling", "uniform"))
@pytest.mark.parametrize("cells", (7, 1000))
def test_a_banded_scatter_is_the_same_cells_every_run_and_within_half_an_ulp_per_cell(
    cells, data, kernel, target, tmp_path
):
    """A keyed accumulate (default contract, routed to the ordered stages, and ``contract="ordered"``) over the
    cancel-2^-30 and the uniform class: each cell within 0.5 ULP53 of its exact sum, three runs the same cells."""
    import numpy as np
    from fractions import Fraction

    n = 30000
    key = (np.random.default_rng(cells).integers(0, cells, n)).astype(np.int32)
    key[::7] = -1
    x = data(n)
    got_cells, last = _launch_cells(
        kernel, target, tmp_path, {"key": key, "x": x, "acc": np.zeros(cells)}, "acc"
    )
    assert got_cells[0].tobytes() == got_cells[1].tobytes() == got_cells[2].tobytes()
    got = hawk.emulated_unpack(last)
    worst = 0.0
    for c in range(cells):
        want = _exact(x[key == c])
        if want == 0:
            assert got[c] == 0
            continue
        worst = max(
            worst,
            float(
                abs(Fraction(float(got[c])) - want)
                / Fraction(float(np.spacing(abs(float(want)))))
            ),
        )
    assert worst <= 0.5, worst


@pytest.mark.parametrize("kernel", (colsum, colsum_compensated), ids=lambda k: k.name)
def test_a_banded_default_column_sum_builds_the_block_stages_and_not_the_scatter_log(
    kernel, tmp_path
):
    """A sum over sample axes is a block sum in a banded build, whatever its contract; a keyed scatter keeps the log."""
    steps = lambda k: {
        st["team"]["grid"]
        for st in as_target(  # noqa: E731
            sidecar_of(
                hawk.build(
                    [k],
                    tmp_path / f"{k.name}",
                    precision="emulated",
                    targets=("cuda",),
                    options={"host.profile": "native"},
                ),
                k.name,
            ),
            "cuda",
        )["stages"]
        if st.get("team")
    }
    assert steps(kernel) == {"keys"}
    assert "chunks" in steps(scattered)
