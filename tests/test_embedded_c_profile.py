# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The profile's caps and policies, and the sites and budgets the report states, read off real traced kernels.

A cap the unit exceeds is refused by name before anything is published; a policy that is only recorded shows in the report.
"""

from __future__ import annotations

import _embedded as E
import _kernels as K
import numpy as np
import pytest

import hawk
import hawk.math as hm
from hawk import Index, Mutable, Param, Scalar, Terminated, Vector
from hawk.embedded import EmbeddedProfile, export
from hawk.errors import HawkError


@hawk.kernel
def long_loop(x: Scalar, y: Mutable[Scalar]):
    s = x
    for _k in range(100000):
        s = s * 0.5 + 1.0
    y = s


@hawk.kernel
def nested_loops(x: Scalar, y: Mutable[Scalar]):
    s = x
    for _i in range(4):
        t = s
        for _j in range(3):
            t = t * 0.5 + 1.0
        s = t + s
    y = s


@hawk.kernel
def twenty_ops(x: Scalar, a: Param, b: Param, y: Mutable[Scalar]):
    s = x * a + b
    s = s * a + b
    s = s * a + b
    s = s * a + b
    s = s * a + b
    s = s * a + b
    s = s * a + b
    s = s * a + b
    s = s * a + b
    y = s * a + b


@hawk.kernel
def root_of(x: Scalar, y: Mutable[Scalar]):
    y = hm.sqrt(x)


@hawk.kernel
def speed_of(v: Vector[3], y: Mutable[Scalar]):
    y = hm.sqrt(hm.dot(v, v))


@hawk.kernel
def lorentzian(x: Scalar, y: Mutable[Scalar]):
    y = 1.0 / (1.0 + x * x)


@hawk.kernel
def recip_exp(x: Scalar, y: Mutable[Scalar]):
    y = 1.0 / hm.exp(x)


@hawk.kernel
def float_equal(x: Scalar, z: Scalar, y: Mutable[Scalar]):
    y = hm.where(x == z, x, z)


@hawk.kernel
def accumulate_in_place(x: Scalar, y: Mutable[Scalar]):
    y = y + x


@hawk.kernel
def guarded_vector(v: Vector[3], terminated: Terminated, y: Mutable[Vector[3]]):
    y = v * 2.0


@hawk.kernel
def switched(k: Index, b0: Scalar, b1: Scalar, y: Mutable[Scalar]):
    y = hm.dispatch(k, [b0, b1], strategy="switch")


def _report(kernel, directory, cache_dir, **kw):
    return export(kernel, directory, cache_dir=cache_dir, **kw).report


@pytest.mark.parametrize("field, bad, allowed", [("fp_domain", "warn", "record"), ("index_policy", "wrap", "clamp"), ("c_std", "c89", "c99")])
def test_the_profile_refuses_an_unknown_policy_naming_the_field(field, bad, allowed):
    with pytest.raises(HawkError, match=rf"{field}.*{bad!r}.*{allowed!r}"):
        EmbeddedProfile(**{field: bad})


@pytest.mark.parametrize("field", ["max_trips", "max_ops", "max_stack_bytes"])
@pytest.mark.parametrize("bad", [-1, 2.5, "10", True])
def test_the_profile_refuses_a_cap_that_is_not_a_non_negative_int(field, bad):
    with pytest.raises(HawkError, match=rf"{field}.*non-negative int"):
        EmbeddedProfile(**{field: bad})


def test_a_zero_cap_is_a_cap_and_the_repr_is_deterministic():
    assert EmbeddedProfile(max_trips=0, max_ops=0, max_stack_bytes=0).max_trips == 0
    assert repr(EmbeddedProfile(max_trips=8)) == repr(EmbeddedProfile(max_trips=8))
    assert repr(EmbeddedProfile()) != repr(EmbeddedProfile(c_std="c11"))


def test_a_loop_of_a_hundred_thousand_trips_is_a_cap_refusal_and_its_own_cap_admits_it(tmp_path, cache_dir):
    report = _report(long_loop, tmp_path / "ok", cache_dir, profile=EmbeddedProfile(max_trips=100000))
    assert report["budgets"]["max_trips"] == 100000 and report["budgets"]["loops"] == [{"node": "loop0", "trips": 100000}]
    with pytest.raises(HawkError, match=r"long_loop: budget\.trips.*100000.*max_trips=1000"):
        export(long_loop, tmp_path / "no", profile=EmbeddedProfile(max_trips=1000), cache_dir=cache_dir)


def test_the_trips_of_nested_loops_multiply(tmp_path, cache_dir):
    assert _report(nested_loops, tmp_path, cache_dir)["budgets"]["max_trips"] == 4 * (1 + 3)


def test_a_loop_free_kernel_has_no_trips_and_passes_a_zero_trip_cap(tmp_path, cache_dir):
    report = _report(K.drag, tmp_path, cache_dir, profile=EmbeddedProfile(max_trips=0))
    assert report["budgets"]["max_trips"] == 0 and report["budgets"]["loops"] == []


def test_the_ops_cap_counts_the_kernels_operations(tmp_path, cache_dir):
    report = _report(twenty_ops, tmp_path / "ok", cache_dir, profile=EmbeddedProfile(max_ops=50))
    assert report["budgets"]["ops"]["arith64"] == 20 and report["budgets"]["fp64_ops"] >= 20
    with pytest.raises(HawkError, match=r"twenty_ops: budget\.ops.*max_ops=5"):
        export(twenty_ops, tmp_path / "no", profile=EmbeddedProfile(max_ops=5), cache_dir=cache_dir)


def test_the_stack_cap_is_held_against_the_bytes_of_the_locals(tmp_path, cache_dir):
    report = _report(K.drag, tmp_path / "ok", cache_dir)
    bytes_held = report["budgets"]["static_bytes"]["temporaries"]
    assert bytes_held > 0
    _report(K.drag, tmp_path / "fits", cache_dir, profile=EmbeddedProfile(max_stack_bytes=bytes_held))
    with pytest.raises(HawkError, match=r"drag: budget\.stack.*max_stack_bytes="):
        export(K.drag, tmp_path / "no", profile=EmbeddedProfile(max_stack_bytes=bytes_held - 1), cache_dir=cache_dir)


def test_an_operand_not_proven_in_its_domain_is_recorded_and_refused_on_request(tmp_path, cache_dir):
    (site,) = _report(root_of, tmp_path / "rec", cache_dir)["fp_domain"]
    assert (site["op"], site["status"]) == ("sqrt", "unknown")
    with pytest.raises(HawkError, match=rf"root_of: fp\.domain: node {site['node']} \(sqrt\)"):
        export(root_of, tmp_path / "ref", profile=EmbeddedProfile(fp_domain="refuse"), cache_dir=cache_dir)


def test_a_divisor_that_may_underflow_to_zero_is_not_proven(tmp_path, cache_dir):
    """``exp`` underflows to zero for a large negative operand, so ``1 / exp(x)`` is not in its domain."""
    (site,) = _report(recip_exp, tmp_path, cache_dir)["fp_domain"]
    assert (site["op"], site["status"]) == ("div", "unknown")


@pytest.mark.parametrize("kernel", [speed_of, lorentzian])
def test_a_sum_of_squares_form_is_proven_in_its_domain_and_passes_the_refusing_policy(tmp_path, cache_dir, kernel):
    report = _report(kernel, tmp_path, cache_dir, profile=EmbeddedProfile(fp_domain="refuse"))
    assert [site["status"] for site in report["fp_domain"]] == ["safe"]


def test_a_comparison_of_reals_for_equality_is_listed_as_a_site(tmp_path, cache_dir):
    art = export(float_equal, tmp_path / "eq", cache_dir=cache_dir)
    (site,) = art.report["fp_equality_sites"]
    assert isinstance(site, int) and " == " in art.c_path.read_text()
    assert _report(K.drag, tmp_path / "none", cache_dir)["fp_equality_sites"] == []


def test_a_table_read_is_a_clamped_site_the_refusing_policy_turns_away(tmp_path, cache_dir):
    (site,) = _report(K.gather, tmp_path / "rec", cache_dir)["indices"]
    assert (site["kind"], site["status"]) == ("table_read", "clamped")
    with pytest.raises(HawkError, match="index.unproven"):
        export(K.gather, tmp_path / "ref", profile=EmbeddedProfile(index_policy="refuse"), cache_dir=cache_dir)


def _rows(kernel, directory, cache_dir, **kw):
    return {row["field"]: row for row in _report(kernel, directory, cache_dir, **kw)["interface"]}


def test_the_interface_states_the_direction_of_every_field(tmp_path, cache_dir):
    rows = _rows(K.drag, tmp_path / "drag", cache_dir)
    assert {k: (r["role"], r["dir"], r["shape"]) for k, r in rows.items()} == {
        "mut_out": ("mutable", "out", [3]), "vin_state": ("plane_in", "in", [3]), "uni_rho": ("uniform", "in", [])}
    assert _rows(accumulate_in_place, tmp_path / "acc", cache_dir)["mut_y"]["dir"] == "inout"


def test_a_store_under_the_default_guard_is_inout_and_a_mask_is_an_input(tmp_path, cache_dir):
    rows = _rows(guarded_vector, tmp_path, cache_dir)
    assert (rows["mut_y"]["dir"], rows["trm_terminated"]["dir"]) == ("inout", "in")


def test_a_dispatch_selector_is_an_input_plane_the_unit_reads_whole(tmp_path, cache_dir):
    status, held = E.run_c(
        export(switched, tmp_path, cache_dir=cache_dir), tmp_path, 4, psc_k=np.array([0, 1, 5, -3]),
        psc_b0=np.array([1.0, 2.0, 3.0, 4.0]), psc_b1=np.array([10.0, 20.0, 30.0, 40.0]))
    assert status == 0 and held["mut_y"].tolist() == [1.0, 20.0, 30.0, 4.0]


def test_a_compiler_that_is_not_there_is_refused_naming_it(tmp_path, cache_dir, monkeypatch):
    monkeypatch.setenv("HAWK_CC", "/no/such/compiler-xyz")
    with pytest.raises(HawkError, match=r"HAWK_CC=.*/no/such/compiler-xyz.*not found"):
        export(K.drag, tmp_path, cache_dir=cache_dir)
