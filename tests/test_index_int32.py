# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""An ``Index`` plane binds ``int32``: the sidecar records ``int32``, a gather by it
(``Table.at``, a ``Table[Index]``, a read at another lane) reads the right rows with and
without an index-set launch, an ``int64`` column is narrowed
by a run and refused by a kept bind, and ``Index[int64]`` is the plane bound at 64 bits, never widened to."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import sidecar_of

import hawk
from hawk import HawkError, Index, Mutable, Scalar, Table
from hawk import runtime as rt
from hawk.artifact import build_bundle
from hawk.ext import IndexSet, Kind

SET = Kind("lane_set", samples=IndexSet())
N = 24
LIVE = np.array([19, 3, 8, 0, 14], dtype=np.int32)


def _gather(x: Table[Scalar], idx: Index, y: Mutable[Scalar]):
    y = x.at(idx) * 2.0


def _gather64(x: Table[Scalar], idx: Index[np.int64], y: Mutable[Scalar]):
    y = x.at(idx) * 2.0


def _chain(x: Table[Scalar], perm: Table[Index], idx: Index, y: Mutable[Scalar]):
    y = x.at(perm.at(idx)) + idx.at(0) * 0.5


def _wide_math(idx: Index, y: Mutable[Scalar]):
    # a literal past the 32-bit range makes the expression 64-bit, so this product does not wrap
    y = hawk.math.real(idx * 3_000_000_000 // 3_000_000_000)


KERNELS = {
    "gather": hawk.kernel(_gather),
    "gather64": hawk.kernel(_gather64),
    "chain": hawk.kernel(_chain),
    "wide": hawk.kernel(_wide_math),
    "gather_set": SET(_gather),
}


@pytest.fixture(scope="module")
def built(tmp_path_factory, cache_dir):
    out = {}
    for name, k in KERNELS.items():
        out[name] = build_bundle(
            [k],
            tmp_path_factory.mktemp(name),
            targets=("cuda", "host"),
            cache_dir=cache_dir,
            options={"host.profile": "native"},
        )
    return out


def _load(built, name):
    bundle, k = built[name], KERNELS[name]
    return rt.load(bundle.directory, k.name, sidecar_of(bundle, k.name))


def _data(dtype=np.int32):
    rng = np.random.default_rng(3)
    return (rng.uniform(1.0, 5.0, N), rng.permutation(N).astype(dtype))


def test_the_sidecar_records_int32_for_an_index_plane_and_int64_for_index_int64(built):
    assert sidecar_of(built["gather"], "_gather")["index_planes"] == ["idx"]
    assert sidecar_of(built["chain"], "_chain")["index_planes"] == ["idx", "perm"]
    assert "index_planes" not in sidecar_of(built["gather64"], "_gather64")
    assert sidecar_of(built["gather"], "_gather")["arg_dtypes"]["idx"] == "int32"
    assert sidecar_of(built["chain"], "_chain")["arg_dtypes"]["perm"] == "int32"
    assert sidecar_of(built["gather64"], "_gather64")["arg_dtypes"]["idx"] == "int64"


def test_a_gather_by_an_int32_index_reads_the_right_rows_on_the_host(built):
    x, idx = _data()
    y = np.zeros(N)
    rt.run(_load(built, "gather"), x=x, idx=idx, y=y, n_samples=N)
    np.testing.assert_array_equal(y, x[idx] * 2.0)


def test_a_gather_by_an_int32_index_under_an_index_set_reads_the_right_rows_on_the_host(
    built,
):
    x, idx = _data()
    y = np.zeros(N)
    rt.run(
        _load(built, "gather_set"),
        x=x,
        idx=idx,
        y=y,
        n_samples=N,
        active_map=LIVE,
        active_count=np.array([len(LIVE)], np.uint32),
    )
    want = np.zeros(N)
    want[LIVE] = x[idx[LIVE]] * 2.0
    np.testing.assert_array_equal(y, want)


def test_a_table_of_index_and_a_read_at_another_lane_take_int32_on_the_host(built):
    x, idx = _data()
    perm = np.random.default_rng(5).permutation(N).astype(np.int32)
    y = np.zeros(N)
    rt.run(_load(built, "chain"), x=x, perm=perm, idx=idx, y=y, n_samples=N)
    np.testing.assert_array_equal(y, x[perm[idx]] + idx[0] * 0.5)


def test_index_arithmetic_with_a_literal_past_2_31_is_computed_in_64_bits(built):
    y = np.zeros(4)
    rt.run(
        _load(built, "wide"),
        idx=np.array([1, 7, 2**31 - 1, 5], np.int32),
        y=y,
        n_samples=4,
    )
    np.testing.assert_array_equal(y, [1.0, 7.0, 2.0**31 - 1, 5.0])


def test_index_int64_binds_int64_and_refuses_an_int32_column_by_name_on_the_host(built):
    x, idx = _data(np.int64)
    y = np.zeros(N)
    rt.run(_load(built, "gather64"), x=x, idx=idx, y=y, n_samples=N)
    np.testing.assert_array_equal(y, x[idx] * 2.0)
    with pytest.raises(HawkError, match=r"'idx'.*expected dtype int64, got int32"):
        rt.run(
            _load(built, "gather64"),
            x=x,
            idx=idx.astype(np.int32),
            y=np.zeros(N),
            n_samples=N,
        )


def test_an_int64_column_that_fits_is_converted_to_int32_on_the_host(built):
    x, idx = _data(np.int64)
    y = np.zeros(N)
    rt.run(_load(built, "gather"), x=x, idx=idx, y=y, n_samples=N)
    np.testing.assert_array_equal(y, x[idx] * 2.0)


def test_an_int64_column_with_a_value_past_int32_is_refused_by_name(built):
    x, idx = _data(np.int64)
    idx[3] = 2**31
    with pytest.raises(
        HawkError, match=r"'idx': values exceed int32; declare Index\[int64\]"
    ):
        rt.run(_load(built, "gather"), x=x, idx=idx, y=np.zeros(N), n_samples=N)


def test_a_plan_bind_refuses_an_index_column_of_the_wrong_width_and_run_converts_it(
    built,
):
    """``Plan.bind`` keeps the planes it is given, so a column of another width is refused by name
    (a copy would go stale); ``run`` binds per call and converts."""
    x, idx = _data(np.int64)
    kernel = _load(built, "gather")
    with pytest.raises(HawkError, match=r"'idx'.*expected dtype int32, got int64"):
        hawk.plan(kernel).bind(x=x, idx=idx, y=np.zeros(N), n_samples=N)
    wide = _load(built, "gather64")
    with pytest.raises(HawkError, match=r"'idx'.*expected dtype int64, got int32"):
        hawk.plan(wide).bind(x=x, idx=idx.astype(np.int32), y=np.zeros(N), n_samples=N)
    y = np.zeros(N)
    rt.run(kernel, x=x, idx=idx, y=y, n_samples=N)
    np.testing.assert_array_equal(y, x[idx] * 2.0)


def test_an_int32_column_binds_without_a_copy(built):
    from hawk._bind_checks import narrow_index

    _, idx = _data()
    assert narrow_index(["idx"], {"idx": idx})["idx"] is idx


def test_a_float_column_is_still_refused_by_name(built):
    x, idx = _data()
    with pytest.raises(HawkError, match=r"'idx'.*expected dtype int32, got float64"):
        rt.run(
            _load(built, "gather"),
            x=x,
            idx=idx.astype(np.float64),
            y=np.zeros(N),
            n_samples=N,
        )


def _device(built, name, tag_set=False, **planes):
    import cupy as cp

    dev = {k: cp.asarray(v) for k, v in planes.items()}
    hawk.plan(
        hawk.load(built[name].directory, KERNELS[name].name), hawk.DeviceKernel
    ).bind(**dev).launch()
    cp.cuda.Device().synchronize()
    return dev["y"].get()


@pytest.mark.gpu
def test_a_gather_by_an_int32_index_reads_the_right_rows_on_the_device(built):
    x, idx = _data()
    np.testing.assert_array_equal(
        _device(built, "gather", x=x, idx=idx, y=np.zeros(N)), x[idx] * 2.0
    )


@pytest.mark.gpu
def test_a_gather_by_an_int32_index_under_an_index_set_reads_the_right_rows_on_the_device(
    built,
):
    x, idx = _data()
    got = _device(
        built,
        "gather_set",
        x=x,
        idx=idx,
        y=np.zeros(N),
        active_map=LIVE,
        active_count=np.array([len(LIVE)], np.uint32),
    )
    want = np.zeros(N)
    want[LIVE] = x[idx[LIVE]] * 2.0
    np.testing.assert_array_equal(got, want)


@pytest.mark.gpu
def test_an_index_int64_plane_reads_the_right_rows_on_the_device(built):
    x, idx = _data(np.int64)
    np.testing.assert_array_equal(
        _device(built, "gather64", x=x, idx=idx, y=np.zeros(N)), x[idx] * 2.0
    )
