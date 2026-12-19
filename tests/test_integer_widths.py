# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""An index is a 32-bit integer on every writer, and 64 bits only where a stated fact needs it.

Index arithmetic wraps at 2**31 the same way on the host, in embedded C and on a device; a literal past the 32-bit range
makes its expression 64-bit; a kernel states ``index_width=64`` to run past the 32-bit sample index, and a run past it of
a kernel that does not is refused by name; an ``Index`` plane binds an ``int32`` column as it is. NumPy's ``int32``
arithmetic is the independent reference for wrapping, shifts and the division edges (the rule integer planes follow).
"""

from __future__ import annotations

import _embedded as E
import numpy as np
import pytest
from conftest import sidecar_of

import hawk
from hawk import HawkError, Index, Mutable, Scalar, Table, _integers, _ir
from hawk import math as m
from hawk import runtime as rt
from hawk.artifact import build_bundle
from hawk.embedded import export
from hawk.trace.value import literal_int

#: The ends of the range, zero, minus one, the shift widths and the factors whose product passes 2**31.
EDGES = [0, 1, -1, 2, 7, 31, 32, 33, 46341, 65536, 2**31 - 1, -(2**31)]
OUTPUTS = ("mul", "shl", "shr", "div", "mod")


@hawk.kernel
def index_ops(
    a: Index,
    b: Index,
    mul: Mutable[Scalar],
    shl: Mutable[Scalar],
    shr: Mutable[Scalar],
    div: Mutable[Scalar],
    mod: Mutable[Scalar],
):
    mul = m.real(a * b)
    shl = m.real(a << b)
    shr = m.real(a >> b)
    div = m.real(a // b)
    mod = m.real(a % b)


@hawk.kernel
def wide_literal(idx: Index, y: Mutable[Scalar]):
    y = m.real(idx * 3_000_000_000 // 3_000_000_000)


@hawk.kernel
def run_total(total: Mutable[Scalar]):
    total = hawk.sum(m.real(m.sample_index()))


@hawk.kernel
def gather(x: Table[Scalar], idx: Index, y: Mutable[Scalar]):
    y = x.at(idx) * 2.0


@hawk.kernel
def tripled(idx: Index, out: Mutable[Index]):
    out = idx * 3


def _pairs():
    """Every pair of edge values, as two ``int32`` columns."""
    a, b = np.meshgrid(np.array(EDGES, np.int32), np.array(EDGES, np.int32))
    return a.ravel(), b.ravel()


def _reference(a, b) -> dict:
    """What NumPy's ``int32`` gives for each output, as the float64 the kernel writes."""
    with np.errstate(all="ignore"):
        want = {"mul": a * b, "shl": a << b, "shr": a >> b, "div": a // b, "mod": a % b}
    return {name: value.astype(np.float64) for name, value in want.items()}


def _loaded(kernel, tmp_path, cache_dir):
    bundle = build_bundle(
        [kernel], tmp_path / kernel.name, targets=("host",), cache_dir=cache_dir
    )
    return rt.load(bundle.directory, kernel.name, sidecar_of(bundle, kernel.name))


def _on_host(tmp_path, cache_dir, a, b) -> dict:
    out = {name: np.zeros(a.size) for name in OUTPUTS}
    rt.run(_loaded(index_ops, tmp_path, cache_dir), a=a, b=b, **out, n_samples=a.size)
    return out


def _in_c(tmp_path, cache_dir, a, b) -> dict:
    art = export(index_ops, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, a.size, psc_a=a, psc_b=b)
    assert status == 0
    return {name: held[f"mut_{name}"] for name in OUTPUTS}


def _writers(tmp_path, cache_dir, a, b) -> dict:
    return {
        "host": _on_host(tmp_path, cache_dir, a, b),
        "embedded C": _in_c(tmp_path, cache_dir, a, b),
    }


def _mismatches(got: dict, want: dict, name: str, a, b) -> list:
    """``(writer, a, b, got, want)`` for each pair where a writer's ``name`` differs from NumPy's."""
    return [
        (writer, int(a[k]), int(b[k]), float(planes[name][k]), float(want[name][k]))
        for writer, planes in got.items()
        for k in np.flatnonzero(planes[name] != want[name])
    ]


def test_the_integer_table_states_each_dtype_and_its_range():
    # oracle: the IR contract's integer rows, written by hand
    assert _integers.BITS == {
        "i32": 32,
        "i64": 64,
        "int32": 32,
        "uint32": 32,
        "uint64": 64,
    }
    assert _integers.range_of("i32") == (-(2**31), 2**31 - 1)
    assert _integers.range_of("uint32") == (0, 2**32 - 1)
    assert _integers.range_of("uint64") == (0, 2**64 - 1)
    assert [
        _integers.wire_dtype(d) for d in ("i32", "i64", "int32", "uint32", "uint64")
    ] == ["int32", "int64", "int32", "uint32", "uint64"]
    with pytest.raises(HawkError, match=r"'f64' is not an integer dtype"):
        _integers.range_of("f64")


@pytest.mark.parametrize(
    ("value", "dtype"),
    [
        (2**31 - 1, "i32"),
        (-(2**31), "i32"),
        (2**31, "i64"),
        (-(2**31) - 1, "i64"),
        (2**63 - 1, "i64"),
    ],
)
def test_a_literal_is_the_narrowest_index_dtype_holding_it(value, dtype):
    assert _integers.index_dtype_for(value) == dtype


def test_a_literal_past_the_64_bit_range_is_refused_by_name():
    with pytest.raises(
        HawkError,
        match=r"the integer 9223372036854775808 is outside the 64-bit index range",
    ):
        _integers.index_dtype_for(2**63)


def test_an_index_product_past_2_31_wraps_the_same_way_on_the_host_and_in_embedded_c(
    tmp_path, cache_dir
):
    a, b = _pairs()
    want = _reference(a, b)
    assert not _mismatches(_writers(tmp_path, cache_dir, a, b), want, "mul", a, b)


def _ops_dtypes(kernel) -> dict:
    """``{op kind: dtype}`` of the arithmetic ops of ``kernel``'s body."""
    return {
        n.field_text("kind"): _ir.type_of(n).dtype
        for n in _ir.walk_order(kernel.walk)
        if _ir.is_a(n, "op") and n.field_text("kind") in ("mul", "floordiv")
    }


def test_a_literal_past_2_31_makes_the_expression_64_bit(tmp_path, cache_dir):
    assert _ops_dtypes(wide_literal) == {"mul": "i64", "floordiv": "i64"}
    idx = np.array([1, 7, 2**31 - 1, -(2**31), 5], np.int32)
    y = np.zeros(idx.size)
    rt.run(_loaded(wide_literal, tmp_path, cache_dir), idx=idx, y=y, n_samples=idx.size)
    np.testing.assert_array_equal(y, idx.astype(np.float64))


def test_a_literal_inside_the_32_bit_range_keeps_the_expression_32_bit():
    @hawk.kernel
    def narrow(idx: Index, y: Mutable[Scalar]):
        y = m.real(idx * 3 // 2)

    assert _ops_dtypes(narrow) == {"mul": "i32", "floordiv": "i32"}


def test_a_kernel_stating_index_width_64_has_a_64_bit_sample_index_and_literals():
    @hawk.kernel(index_width=64)
    def wide(idx: Index, y: Mutable[Scalar]):
        y = m.real(m.sample_index() * 3 + idx * 2)

    nodes = _ir.walk_order(wide.walk)
    assert {_ir.type_of(n).dtype for n in nodes if n.cls == "SampleIndex"} == {"i64"}
    assert {_ir.type_of(n).dtype for n in nodes if literal_int(n) in (2, 3)} == {"i64"}


@pytest.mark.parametrize("width, dtype", [(None, "i32"), (64, "i64")])
def test_n_samples_has_the_dtype_of_the_sample_index(width, dtype):
    @hawk.kernel(index_width=width)
    def mean_share(x: Scalar, y: Mutable[Scalar]):
        y = x * m.real(m.sample_index()) / m.real(m.n_samples())

    nodes = _ir.walk_order(mean_share.walk)
    counts = {
        _ir.type_of(n).dtype
        for n in nodes
        if _ir.is_a(n, "leaf") and n.field_text("role") == "nsamples"
    }
    assert counts == {dtype}


@pytest.mark.parametrize("width, dtype", [(None, "i32"), (64, "i64")])
def test_pair_index_gives_both_members_in_the_dtype_of_the_sample_index(width, dtype):
    members = {}

    @hawk.kernel(index_width=width)
    def pair_gap(x: Scalar, y: Mutable[Scalar]):
        i, j = m.pair_index()
        members["i"], members["j"] = i, j
        y = x * m.real(j - i)

    assert {name: _ir.type_of(v.node).dtype for name, v in members.items()} == {
        "i": dtype,
        "j": dtype,
    }


def test_a_shift_of_a_32_bit_index_by_its_width_gives_the_plane_rule_s_result_on_every_writer(
    tmp_path, cache_dir
):
    a, b = _pairs()
    want, got = _reference(a, b), _writers(tmp_path, cache_dir, a, b)
    assert not _mismatches(got, want, "shl", a, b) + _mismatches(got, want, "shr", a, b)


def test_signed_division_of_the_32_bit_minimum_by_minus_one_gives_the_stated_result_on_every_writer(
    tmp_path, cache_dir
):
    a, b = _pairs()
    want, got = _reference(a, b), _writers(tmp_path, cache_dir, a, b)
    edge = (a == -(2**31)) & (b == -1)
    assert want["div"][edge].tolist() == [-(2.0**31)] and want["mod"][
        edge
    ].tolist() == [0.0]
    assert not _mismatches(got, want, "div", a, b) + _mismatches(got, want, "mod", a, b)


def test_a_run_past_2_31_minus_1_samples_of_a_32_bit_kernel_is_refused_by_name(
    tmp_path, cache_dir
):
    loaded = _loaded(run_total, tmp_path, cache_dir)
    with pytest.raises(
        HawkError,
        match=r"kernel 'run_total': a run of 2147483648 samples is more than its sample index "
        r"holds \(2147483647\); .*@hawk.kernel\(index_width=64\)",
    ):
        rt.run(loaded, total=np.zeros(1), n_samples=2**31)


def test_an_int32_column_binds_an_index_plane_without_a_copy(tmp_path, cache_dir):
    """A kept bind reads the caller's column itself: a change made to it after the bind is what the next launch reads."""
    x = np.arange(8, dtype=np.float64) * 1.5
    idx, y = np.arange(8, dtype=np.int32), np.zeros(8)
    bound = hawk.plan(_loaded(gather, tmp_path, cache_dir)).bind(
        x=x, idx=idx, y=y, n_samples=8
    )
    idx[:] = idx[::-1].copy()
    bound.launch()
    np.testing.assert_array_equal(y, x[::-1] * 2.0)


def test_an_index_output_reads_back_as_an_int32_array(tmp_path, cache_dir):
    loaded = _loaded(tripled, tmp_path, cache_dir)
    assert loaded.declared["arg_dtypes"]["out"] == "int32"
    idx = np.array([1, -4, 2**30, 715827883], np.int32)
    got = np.asarray(hawk.plan(loaded).run(idx=idx))
    with np.errstate(over="ignore"):
        want = idx * np.int32(3)
    assert got.dtype == np.int32 and np.array_equal(got, want)


@pytest.mark.gpu
def test_index_wrap_shift_and_division_give_the_plane_rule_s_results_on_the_device(
    tmp_path, cache_dir
):
    import cupy as cp

    a, b = _pairs()
    bundle = build_bundle(
        [index_ops], tmp_path / "device", targets=("cuda",), cache_dir=cache_dir
    )
    planes = {
        "a": cp.asarray(a),
        "b": cp.asarray(b),
        **{name: cp.zeros(a.size) for name in OUTPUTS},
    }
    hawk.plan(hawk.load(bundle.directory, "index_ops"), hawk.DeviceKernel).bind(
        **planes
    ).launch()
    cp.cuda.Device().synchronize()
    got = {"device": {name: planes[name].get() for name in OUTPUTS}}
    want = _reference(a, b)
    assert not [miss for name in OUTPUTS for miss in _mismatches(got, want, name, a, b)]
