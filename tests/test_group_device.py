# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A kernel with a group runs on the card: a block serves a group, each phase a loop over the group's lanes strided over the block's threads.

Every row (the ``gpu`` mark) builds the kernels of ``test_group_host`` for the card, runs them and compares with NumPy written there
(the slice of each group read with ``np.roll``, ``np.clip`` or a mask; ``arange % N`` for a rank); the text rows read the device text:

* a neighbour read, the rank and the size of a lane, two scratch planes (one vector-valued) across a barrier, a partial last group;
* a group over the trailing, the leading or two separated axes of the lane grid;
* the scratch is carved from the block's dynamic shared memory, the barrier is ``__syncthreads()``, and a phase is a strided loop;
* a scratch past the block's shared memory is the block's slice of a device plane the runtime holds.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_group_host import (
    EDGES,
    RNG,
    _groups,
    _moved,
    _ring,
    _ring_oracle,
    _scratch_ring,
    _scratch_ring_oracle,
    beside,
    fill,
    over_cols,
    over_rows,
    over_two,
    ranked,
    two_phase,
)

import hawk
from hawk import Mutable, Scalar, Vector
from hawk.artifact import build_bundle, emit_source

@hawk.kernel
def rank_only(x: Scalar, y: Mutable[Scalar]):
    with hawk.group(lanes=8) as g:
        y = x + g.rank


KERNELS = (
    [_ring(edge, lanes) for edge in EDGES for lanes in (8, 64)]
    + [ranked, two_phase, over_cols, over_rows, over_two, beside, fill, rank_only]
)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory, cache_dir):
    """Every kernel above built for the card and the host, once."""
    return build_bundle(
        KERNELS,
        tmp_path_factory.mktemp("group_device"),
        targets=("cuda", "host"),
        cache_dir=cache_dir,
        options={"host.profile": "native"},
    )


def _run(bundle, name, **planes):
    """The kernel ``name`` run on the card over the NumPy ``planes``; each is copied back into its array."""
    cupy = pytest.importorskip("cupy")
    on_card = {key: cupy.asarray(value) for key, value in planes.items()}
    bound = hawk.plan(hawk.load(bundle.directory, name), hawk.DeviceKernel).bind(**on_card)
    bound.launch()
    bound.wait()
    for key, value in planes.items():
        value[...] = on_card[key].get()


def _device_text(kernel):
    """The device text of ``kernel``."""
    return emit_source(kernel, targets=("cuda",)).sources["cuda"].text


def test_the_device_text_of_a_group_is_a_block_per_group_with_strided_phases_and_syncthreads():
    text = _device_text(_ring("clamp", 8))
    assert "extern __shared__ __align__(8) char hawk_scratch[];" in text
    assert "const std::int64_t hawk_g = base + static_cast<std::int64_t>(blockIdx.x);" in text
    assert "hawk_rank = threadIdx.x; hawk_rank < hawk_size; hawk_rank += blockDim.x" in text
    assert text.count("__syncthreads();") == 1
    assert text.index("__syncthreads();") < text.rindex("hawk_rank += blockDim.x")


def test_a_group_with_no_scratch_carves_no_shared_memory():
    assert "__shared__" not in _device_text(rank_only)


@pytest.mark.gpu
@pytest.mark.parametrize("lanes", (8, 64))
@pytest.mark.parametrize("edge", EDGES)
@pytest.mark.parametrize("n", (64, 128, 19, 150))
def test_a_neighbour_read_in_a_group_equals_the_numpy_move_of_its_slice_with_a_partial_last_group(
    bundle, edge, lanes, n
):
    x = RNG.normal(size=n)
    y = np.zeros(n)
    _run(bundle, f"ring_{edge}_{lanes}", x=x, y=y)
    np.testing.assert_allclose(y, _ring_oracle(x, edge, lanes), rtol=1e-14, atol=1e-14)


@pytest.mark.gpu
@pytest.mark.parametrize("n", (5, 8, 300_003), ids=("short only", "one whole", "short last of many"))
def test_a_group_of_eight_is_right_for_a_short_only_group_a_whole_one_and_a_short_last_of_many_blocks(bundle, n):
    x = RNG.normal(size=n)
    y = np.zeros(n)
    _run(bundle, "ring_wrap_8", x=x, y=y)
    np.testing.assert_allclose(y, _ring_oracle(x, "wrap", 8), rtol=1e-14, atol=1e-14)


@pytest.mark.gpu
def test_the_rank_and_the_size_of_a_lane_are_its_place_in_its_group_and_the_length_of_its_group(bundle):
    x = RNG.normal(size=19)
    place, size, y = np.zeros(19, dtype=np.int32), np.zeros(19, dtype=np.int32), np.zeros(19)
    _run(bundle, "ranked", x=x, place=place, size=size, y=y)
    np.testing.assert_array_equal(place, np.arange(19) % 8)
    np.testing.assert_array_equal(size, np.concatenate([np.full(len(g), len(g)) for g in _groups(x, 8)]))
    np.testing.assert_array_equal(y, 2.0 * x)


@pytest.mark.gpu
def test_two_scratch_planes_and_a_vector_valued_one_survive_the_barrier(bundle):
    n = 11
    x, v = RNG.normal(size=n), RNG.normal(size=(3, n))
    out = {name: np.zeros(n) for name in ("first", "second", "third", "z")}
    _run(bundle, "two_phase", x=x, v=v, **out)
    want = {name: np.zeros(n) for name in out}
    for start in range(0, n, 4):
        lanes = slice(start, min(start + 4, n))
        w = v[:, lanes] + x[lanes]
        a = 2.0 * x[lanes]
        moved = np.roll(w, -1, axis=1)
        want["first"][lanes] = moved[0]
        want["second"][lanes] = moved[1] + w[1]
        want["third"][lanes] = moved[2]
        want["z"][lanes] = a[np.clip(np.arange(a.size) - 1, 0, a.size - 1)] + a
    for name in out:
        np.testing.assert_allclose(out[name], want[name], rtol=1e-14, atol=1e-14, err_msg=name)


@pytest.mark.gpu
@pytest.mark.parametrize("rows", (2, 5))
def test_a_group_over_the_trailing_axis_reads_its_neighbour_along_that_axis(bundle, rows):
    x = RNG.normal(size=(rows, 4))
    y = np.zeros_like(x)
    _run(bundle, "over_cols", x=x, y=y)
    np.testing.assert_allclose(y, np.roll(x, -1, axis=1) + 10.0 * np.arange(4), rtol=1e-14)


@pytest.mark.gpu
def test_a_group_over_the_leading_axis_reads_its_neighbour_along_that_axis(bundle):
    x = RNG.normal(size=(3, 5))
    y = np.zeros_like(x)
    _run(bundle, "over_rows", x=x, y=y)
    np.testing.assert_allclose(y, np.roll(x, -1, axis=0) + 10.0 * np.arange(3)[:, None], rtol=1e-14)


@pytest.mark.gpu
def test_a_group_over_two_axes_with_one_between_them_ranks_its_lanes_in_lane_order(bundle):
    x = RNG.normal(size=(2, 3, 4))
    y = np.zeros_like(x)
    _run(bundle, "over_two", x=x, y=y)
    want = np.empty_like(x)
    for b in range(3):
        want[:, b, :] = np.roll(x[:, b, :].reshape(-1), -1).reshape(2, 4)
    np.testing.assert_allclose(y, want, rtol=1e-14)


@pytest.mark.gpu
def test_an_output_beside_a_group_is_written_for_every_lane_as_outside_a_group(bundle):
    x = RNG.normal(size=19)
    y, z = np.zeros(19), np.zeros(19)
    _run(bundle, "beside", x=x, y=y, z=z)
    np.testing.assert_allclose(z, x + 1.0, rtol=1e-14)
    np.testing.assert_allclose(y, np.concatenate([_moved(g, 1, "wrap") for g in _groups(x, 8)]), rtol=1e-14)


@pytest.mark.gpu
def test_a_group_with_no_scratch_runs_its_lanes_by_rank(bundle):
    x = RNG.normal(size=19)
    y = np.zeros(19)
    _run(bundle, "rank_only", x=x, y=y)
    np.testing.assert_allclose(y, x + np.arange(19) % 8, rtol=1e-14)


@pytest.mark.gpu
def test_a_fill_and_a_read_in_two_phases_gives_x(bundle):
    x = np.abs(RNG.normal(size=100))
    y = np.zeros(100)
    _run(bundle, "fill", x=x, y=y)
    np.testing.assert_allclose(y, np.sqrt(x) * np.sqrt(x), rtol=1e-14)


# ---- a group whose scratch does not fit its block's shared memory holds it in a device plane ----

#: Doubles of scratch per group at which a block stops holding it in its shared memory: 49,152 bytes.
SHARED_LIMIT = 6144
PLANED_SIZES = (SHARED_LIMIT, SHARED_LIMIT + 1, 80_000)


@hawk.kernel
def local_and_planed(x: Scalar, y: Mutable[Scalar]):
    with hawk.group(lanes=4000) as g:
        a = g.scratch("a", Scalar)
        b = g.scratch("b", Scalar)
        a[g.rank] = x
        b[g.rank] = 3.0 * x
        g.barrier()
        y = a.at(g.rank + 1, edge="wrap") + b.at(g.rank + 2, edge="wrap")


@hawk.kernel
def crossed_scratch(v: Vector[6], x: Scalar, y: Mutable[Scalar]):
    """60,000 bytes of scratch and then 10,000: the host holds the first in its text and the second in a plane, a block the other way round."""
    with hawk.group(lanes=1250) as g:
        a = g.scratch("a", Vector[6])
        b = g.scratch("b", Scalar)
        a[g.rank] = v + x
        b[g.rank] = 3.0 * x
        g.barrier()
        moved = a.at(g.rank + 1, edge="wrap")
        y = moved[0] + moved[5] + b.at(g.rank + 2, edge="wrap")


def _run_host(bundle, name, **planes):
    """The kernel ``name`` run on the host over the NumPy ``planes``."""
    hawk.plan(hawk.load(bundle.directory, name), hawk.HostTeam).bind(**planes).launch()


@pytest.fixture(scope="module")
def planed_bundle(tmp_path_factory, cache_dir):
    """The scratch ring below, above and far above a block's shared memory, and a group with one scratch of each kind."""
    return build_bundle(
        [_scratch_ring(lanes) for lanes in PLANED_SIZES] + [local_and_planed, crossed_scratch],
        tmp_path_factory.mktemp("group_device_planed"),
        targets=("cuda", "host"),
        cache_dir=cache_dir,
        options={"host.profile": "native"},
    )


def test_a_group_keeps_its_scratch_in_shared_memory_up_to_the_limit_and_reads_a_device_plane_above_it():
    below = _device_text(_scratch_ring(SHARED_LIMIT))
    above = _device_text(_scratch_ring(SHARED_LIMIT + 1))
    assert "hawk_scratch" in below and "__restrict scr_t" not in below
    assert "__restrict scr_t = " in above and "__shared__" not in above
    mixed = _device_text(local_and_planed)
    assert "__shared__" in mixed and "__restrict scr_b = " in mixed and "__restrict scr_a" not in mixed
    crossed = _device_text(crossed_scratch)
    assert "__shared__" in crossed and "__restrict scr_a_0 = " in crossed and "__restrict scr_b" not in crossed
    on_host = emit_source(crossed_scratch, targets=("host",)).sources["host"].text
    assert "__restrict scr_b = " in on_host and "__restrict scr_a" not in on_host


@pytest.mark.gpu
@pytest.mark.parametrize("lanes", PLANED_SIZES)
def test_a_group_below_and_above_the_shared_memory_limit_gives_the_numpy_values_with_a_short_last_group(planed_bundle, lanes):
    """Oracle: ``_scratch_ring_oracle``: the same two operations on the same entries wherever each target holds the scratch."""
    x = RNG.normal(size=3 * lanes + 5)
    for run in (_run, _run_host):
        y = np.zeros(x.size)
        run(planed_bundle, f"scratch_ring_{lanes}", x=x, y=y)
        np.testing.assert_array_equal(y, _scratch_ring_oracle(x, lanes))


@pytest.mark.gpu
def test_two_scratches_the_host_and_a_block_hold_the_other_way_round_give_the_numpy_values_on_both(planed_bundle):
    """Oracle: NumPy over each group's slice: the first and last component of ``v + x`` one lane on plus ``3 x`` two lanes on,
    both wrapping in the group."""
    n = 2 * 1250 + 7
    v, x = RNG.normal(size=(6, n)), RNG.normal(size=n)
    w = v + x
    want = np.concatenate(
        [np.roll(f, -1) + np.roll(s, -2) for f, s in zip(_groups(w[0] + w[5], 1250), _groups(3.0 * x, 1250))]
    )
    for run in (_run, _run_host):
        y = np.zeros(n)
        run(planed_bundle, "crossed_scratch", v=v, x=x, y=y)
        np.testing.assert_allclose(y, want, rtol=1e-14, atol=1e-14)


@pytest.mark.gpu
def test_a_group_with_one_scratch_in_shared_memory_and_one_in_a_plane_reads_both(planed_bundle):
    """Oracle: NumPy over each group's slice: its next entry plus three times the one after that, both wrapping in the group."""
    x = RNG.normal(size=3 * 4000 + 7)
    y = np.zeros(x.size)
    _run(planed_bundle, "local_and_planed", x=x, y=y)
    want = np.concatenate([np.roll(g, -1) + np.roll(3.0 * g, -2) for g in _groups(x, 4000)])
    np.testing.assert_array_equal(y, want)
