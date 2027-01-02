# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A value stored once per key: an expression around ``hawk.sum(x, over=...)`` into a plane with the kept axes.

The library cuts the store into a stage whose range is the keys of the keyed sum it reads, so each key is stored once and no sample
stores it. Oracle: NumPy over the same values, ``x.reshape(...).sum(axis)`` per key. A key's sum adds ``SAMPLES`` terms in (0, 1), so
the stored value (a sum plus a constant, all positive) is within ``(SAMPLES + 2) * eps`` of NumPy's relative to itself; a count is
exact. The C target runs the same stage as a loop over the keys, called as ``<name>_c(args, 0, K, K)`` after the caller folded the
keyed plane, and every unit builds under ``-std=c11 -Wall -Wextra -Werror -pedantic``.
"""

from __future__ import annotations

import _embedded as E
from conftest import gamma, host_storage, sidecar_of
import numpy as np
import pytest

import hawk
import hawk.math as m
from hawk import Grid, HawkError, Mutable, Scalar, UInt32, Vector
from hawk.embedded import export

KEYS = 5
SAMPLES = 4
BOUND = (SAMPLES + 2) * np.finfo(np.float64).eps


@hawk.kernel
def shifted(sample: Grid["a", "b":4], x: Scalar, v: Mutable[Scalar, "a"]):  # noqa: F821  axis labels are strings the declaration resolves
    v = hawk.sum(x, over="b") + 1.0


@hawk.kernel
def ratio(sample: Grid["a", "b":4], x: Scalar, y: Scalar, v: Mutable[Scalar, "a"]):  # noqa: F821
    v = hawk.sum(x, over="b") / hawk.sum(y, over="b")


@hawk.kernel
def over_run(sample: Grid["a", "b":4], x: Scalar, v: Mutable[Scalar, "a"]):  # noqa: F821
    v = hawk.sum(x, over="b") / hawk.sum(x)


@hawk.kernel
def counted(sample: Grid["a", "b":4], r: Scalar, tol: Scalar, v: Mutable[UInt32, "a"]):  # noqa: F821
    v = m.uint32(hawk.sum(m.abs(r) > 0.5, over="b"))


@hawk.kernel
def masked(sample: Grid["a", "b":4], x: Scalar, live: Scalar, v: Mutable[Scalar, "a"]):  # noqa: F821
    v = hawk.sum(x, over="b", where=live > 0.5) + 1.0


@hawk.kernel
def per_sample(sample: Grid["a", "b":4], x: Scalar, v: Mutable[Scalar]):  # noqa: F821
    v = hawk.sum(x, over="b") + 1.0


@hawk.kernel
def two_kept(sample: Grid["a", "b":3, "c":4], x: Scalar, v: Mutable[Scalar, "a", "c":4]):  # noqa: F821
    v = hawk.sum(x, over="b") * 2.0


@hawk.kernel
def static_keys(sample: Grid["a":5, "b":4], x: Scalar, v: Mutable[Scalar, "a":5]):  # noqa: F821
    v = hawk.sum(x, over="b") + 1.0


def _x(keys=KEYS, samples=SAMPLES, seed=1):
    return np.random.default_rng(seed).uniform(0.0, 1.0, keys * samples)


def _host(kernel, out, **planes):
    hawk.deploy(kernel)(**planes, v=out)
    return out


def test_a_value_around_a_keyed_sum_is_stored_once_per_key_and_is_numpys():
    x = _x()
    got = _host(shifted, np.zeros(KEYS), x=x)
    assert ("plane_out", "v") in shifted.arg_spec
    np.testing.assert_allclose(got, x.reshape(KEYS, SAMPLES).sum(axis=1) + 1.0, rtol=BOUND, atol=0.0)


def test_a_ratio_of_two_keyed_sums_is_stored_once_per_key():
    x, y = _x(seed=1), _x(seed=2) + 1.0
    got = _host(ratio, np.zeros(KEYS), x=x, y=y)
    want = x.reshape(KEYS, SAMPLES).sum(axis=1) / y.reshape(KEYS, SAMPLES).sum(axis=1)
    np.testing.assert_allclose(got, want, rtol=2 * BOUND, atol=0.0)


def test_a_keyed_sum_over_a_whole_run_sum_is_stored_once_per_key():
    x = _x()
    got = _host(over_run, np.zeros(KEYS), x=x)
    np.testing.assert_allclose(got, x.reshape(KEYS, SAMPLES).sum(axis=1) / x.sum(), rtol=2 * BOUND, atol=0.0)


def test_a_count_around_a_keyed_sum_is_an_exact_integer_per_key():
    r = np.random.default_rng(3).uniform(0.0, 1.0, KEYS * SAMPLES)
    got = _host(counted, np.zeros(KEYS, np.uint32), r=r, tol=0.5)
    assert got.dtype == np.uint32
    assert np.array_equal(got, (np.abs(r) > 0.5).reshape(KEYS, SAMPLES).sum(axis=1))


def test_a_key_that_receives_no_live_sample_stores_the_value_of_the_identity():
    x = _x()
    live = np.ones(KEYS * SAMPLES)
    live.reshape(KEYS, SAMPLES)[2] = 0.0
    got = _host(masked, np.full(KEYS, -1.0), x=x, live=live)
    want = np.where(live.reshape(KEYS, SAMPLES) > 0.5, x.reshape(KEYS, SAMPLES), 0.0).sum(axis=1) + 1.0
    assert got[2] == 1.0
    np.testing.assert_allclose(got, want, rtol=BOUND, atol=0.0)


def test_one_key_is_stored():
    x = _x(keys=1)
    got = _host(shifted, np.zeros(1), x=x)
    np.testing.assert_allclose(got, [x.sum() + 1.0], rtol=BOUND, atol=0.0)


def test_a_run_of_no_sample_stores_no_key():
    got = _host(shifted, np.full(0, -1.0), x=np.zeros(0))
    assert got.shape == (0,)


def test_two_kept_axes_that_are_not_adjacent_are_stored_at_their_own_coordinates():
    """The kept axes ``a`` and ``c`` leave ``b`` between them; the oracle sums ``b`` out of the ``(a, b, c)`` array."""
    x = np.random.default_rng(4).uniform(0.0, 1.0, 5 * 3 * 4)
    got = _host(two_kept, np.zeros((5, 4)), x=x)
    np.testing.assert_allclose(got, 2.0 * x.reshape(5, 3, 4).sum(axis=1), rtol=BOUND, atol=0.0)


def test_the_form_that_stores_per_sample_keeps_its_bits():
    """A plane with no axes still takes the value in every sample: the read of the key, as before the per-key store."""
    x = _x()
    got = np.zeros(KEYS * SAMPLES)
    hawk.deploy(per_sample)(x=x, v=got)
    assert ("mutable", "v") in per_sample.arg_spec
    np.testing.assert_allclose(got, np.repeat(x.reshape(KEYS, SAMPLES).sum(axis=1) + 1.0, SAMPLES), rtol=BOUND, atol=0.0)


def test_a_value_that_reads_a_per_sample_leaf_beside_a_keyed_sum_is_refused_where_it_is_assigned():
    with pytest.raises(HawkError, match="is written by key"):

        @hawk.kernel
        def mixed(sample: Grid["a", "b":4], x: Scalar, v: Mutable[Scalar, "a"]):  # noqa: F821
            v = hawk.sum(x, over="b") * x


def test_a_plane_with_other_axes_than_the_sum_keeps_is_refused_by_name():
    with pytest.raises(HawkError, match=r"is declared with the axes \['b'\].*one per key over \[\"a\"\]"):

        @hawk.kernel
        def other(sample: Grid["a", "b":4], x: Scalar, v: Mutable[Scalar, "b":4]):  # noqa: F821
            v = hawk.sum(x, over="b") + 1.0


def test_a_per_key_vector_is_refused_by_name():
    with pytest.raises(HawkError, match="a value of rank above zero that is one per key is not stored"):

        @hawk.kernel
        def vectors(sample: Grid["a", "b":4], u: Vector[3], v: Mutable[Vector[3], "a"]):  # noqa: F821
            v = hawk.sum(u, over="b") * 2.0


def test_the_author_text_has_no_spelling_for_the_store_and_refuses_by_name():
    with pytest.raises(HawkError, match="has no author spelling"):
        hawk.write_kernel(shifted)


# -- matrix products held once per key ---------------------------------------------------------------------------------------------


def _key_products(n):
    """Per key, ``S = c A0 + d B0`` from two keyed sums, then three products ``P = S S``, ``Q = P S``, ``Q P``; the value
    stored is the sum of the entries of ``Q P``."""
    rng = np.random.default_rng(n)
    a0, b0 = rng.uniform(-1.0, 1.0, (2, n, n)) / n

    def blend(c, d):
        return m.mat([[c * float(a0[i, j]) + d * float(b0[i, j]) for j in range(n)] for i in range(n)])

    @hawk.kernel
    def key_products(sample: Grid["a", "b":4], x: Scalar, y: Scalar, v: Mutable[Scalar, "a"]):  # noqa: F821
        s = blend(hawk.sum(x, over="b"), hawk.sum(y, over="b"))
        p = s @ s
        q = p @ s
        v = m.sum(q @ p)

    return key_products, a0, b0


@pytest.mark.parametrize(("n", "keys", "arrays", "holds"), [(9, 1024, 4, False), (20, 1024, 4, False), (70, 16, 3, True)])
def test_matrix_products_made_once_per_key_match_numpy_and_need_a_plane_only_above_the_backend_budget(
        tmp_path, cache_dir, n, keys, arrays, holds):
    """The four matrices of a key live in the stage's own arrays on the host backend, and its description states them as
    ``local_arrays`` with no held plane; four 70 x 70 values (157 kB) pass the per-stage budget (131072 bytes): three are
    local arrays and one is held in a plane. Oracle: NumPy
    on the same sums; the bound is twice ``gamma(4 n + n^2 + 25)`` of the same value on ``|c| |A0| + |d| |B0|`` (each
    entry of ``S`` within ``gamma(5)``, four products of ``n`` terms, the sum of ``n^2`` entries), for both sides."""
    kernel, a0, b0 = _key_products(n)
    bundle = hawk.build([kernel], tmp_path, targets=("host",), cache_dir=cache_dir, options={"host.profile": "native"})
    held, values, size = host_storage(bundle, kernel.name)
    assert (values, size, bool(held)) == (arrays, arrays * n * n * 8, holds)
    rng = np.random.default_rng(keys)
    x, y = rng.uniform(0.0, 1.0, (2, keys * SAMPLES))
    got = np.zeros(keys)
    hawk.run(hawk.load(bundle.directory, kernel.name, sidecar_of(bundle, kernel.name)), x=x, y=y, v=got)
    c, d = x.reshape(keys, SAMPLES).sum(axis=1), y.reshape(keys, SAMPLES).sum(axis=1)
    s = c[:, None, None] * a0 + d[:, None, None] * b0
    size = c[:, None, None] * np.abs(a0) + d[:, None, None] * np.abs(b0)
    want = (s @ s @ s @ (s @ s)).sum(axis=(1, 2))
    bound = 2 * gamma(4 * n + n * n + 25, "float64") * np.linalg.matrix_power(size, 5).sum(axis=(1, 2))
    assert (np.abs(got - want) <= bound).all()


# -- the plain C target: the unit that stores the value runs over the keys after the caller folded the keyed plane --------------


def _run_staged(kernel, directory, cache_dir, x):
    """The plane ``v`` of ``kernel`` run as the caller runs it: the first unit over the samples writes the keyed plane, the unit that
    stores the value takes it as a lookup and ranges over the keys."""
    artifact = export(kernel, directory / "c", cache_dir=cache_dir)
    first, second = artifact, artifact.later[0]
    status, held = E.run_c(first, directory, x.size, strict=True, psc_x=x)
    assert status == 0
    keyed = {"lut_cut0": held["wout_cut0"]}
    status, out = E.run_c(second, directory, KEYS, strict=True, **keyed)
    assert status == 0
    return out["wout_v"]


def test_a_per_key_value_on_the_c_target_is_numpys_and_the_host_builds_to_the_bound(tmp_path, cache_dir):
    x = _x()
    got = _run_staged(static_keys, tmp_path, cache_dir, x)
    np.testing.assert_allclose(got, x.reshape(KEYS, SAMPLES).sum(axis=1) + 1.0, rtol=BOUND, atol=0.0)
    np.testing.assert_allclose(got, _host(static_keys, np.zeros(KEYS), x=x), rtol=BOUND, atol=0.0)


def test_every_unit_of_a_kernel_with_a_per_key_value_builds_strictly_as_c11(tmp_path, cache_dir):
    artifact = export(static_keys, tmp_path / "c", cache_dir=cache_dir)
    for unit in (artifact, *artifact.later):
        assert E.cc_shared(unit, tmp_path, strict=True).is_file()
