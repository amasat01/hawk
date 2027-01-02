# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``hawk.runtime`` validates every bound argument against the kernel's OWN
declaration before any address is taken (``hawk/_bind_checks.py``'s
``_check_bind``, wired into ``LoadedKernel.arguments``, which ``run`` and ``Plan.bind`` call).

Two REAL defects motivate this row, each one a wrong binding that used to
run silently and return garbage or segfault (an out-of-bounds read) rather
than refuse:

1. an Index plane (``Table[...].at()``'s index, a scatter ``sample``) bound as a
   type other than ``int32`` — an ``Index`` is a 4-byte plane, widened where the body reads
   it; an ``int64`` column is converted when it fits and refused by name when it does not;
2. a ``Terminated`` mask bound as ``int32`` — it must be ``bool``.

Every row below runs the real, compiled, HAWK-emitted artifact (the
``built`` fixture, shared with the rest of the suite) through
``hawk.runtime`` directly — no subprocess: a BAD binding must be refused
before the C call is ever reached, which only a same-process assertion can
show."""

from __future__ import annotations

import _deployable as D
import _oracle as O
import numpy as np
import pytest
from conftest import sidecar_of

import hawk
from hawk.errors import HawkError

N = 8


def _gather(built):
    bundle = built["gather"]
    return O.load(bundle.directory, "gather", sidecar_of(bundle, "gather"))


def _energy(built):
    bundle = built["energy"]
    return O.load(bundle.directory, "energy", sidecar_of(bundle, "energy"))


def _scatter(built):
    bundle = built["scatter"]
    return O.load(bundle.directory, "scatter", sidecar_of(bundle, "scatter"))


def _diagnostic(built):
    bundle = built["diag_guarded"]
    return O.load(bundle.directory, "diagnostic", sidecar_of(bundle, "diagnostic"))


# --------------------------------------------------------------------------- #
# 1. the Index plane: Table[...].at()'s index, and a scatter `sample`.
# --------------------------------------------------------------------------- #
def test_table_at_index_bound_as_float_is_refused(built):
    """``gather``'s ``where`` (the ``Table.at()`` index) must be an integer
    column; a float one is refused naming the kernel, the argument, the expected
    and the actual dtype, and the fix — never reaches the binding."""
    kernel = _gather(built)
    table = np.arange(N, dtype=float) * 3.0
    where = ((np.arange(N) * 7 + 3) % N).astype(np.float32)
    y = np.zeros(N)
    with pytest.raises(HawkError, match=r"'where'.*int32.*float32"):
        hawk.run(kernel, table=table, where=where, y=y, n_samples=N)


def test_table_at_index_bound_as_int32_matches_the_reference(built):
    """An int32 index column binds as it is: the answer is the numpy reference."""
    kernel = _gather(built)
    table = np.arange(N, dtype=float) * 3.0
    where = ((np.arange(N) * 7 + 3) % N).astype(np.int32)
    y = np.zeros(N)
    hawk.run(kernel, table=table, where=where, y=y, n_samples=N)
    np.testing.assert_allclose(y, D.ref_gather(table, where))


def test_table_at_index_bound_as_int64_is_converted_when_it_fits(built):
    kernel = _gather(built)
    table = np.arange(N, dtype=float) * 3.0
    where = ((np.arange(N) * 7 + 3) % N).astype(np.int64)
    y = np.zeros(N)
    hawk.run(kernel, table=table, where=where, y=y, n_samples=N)
    np.testing.assert_allclose(y, D.ref_gather(table, where))
    where[2] = -(2**31) - 1
    with pytest.raises(HawkError, match=r"'where': values exceed int32"):
        hawk.run(kernel, table=table, where=where, y=y, n_samples=N)


def test_scatter_sample_bound_as_int32_matches_the_reference(built):
    """``scatter``'s ``sample`` (the ``hawk.scatter(acc)[sample]`` index) takes an
    int32 column — the same Index rule, a different kernel."""
    kernel = _scatter(built)
    x = np.arange(N, dtype=float) + 1.0
    sample = ((np.arange(N) * 7 + 3) % N).astype(np.int32)
    acc = np.zeros(N)
    hawk.run(kernel, x=x, sample=sample, acc=acc, n_samples=N)
    np.testing.assert_allclose(acc, D.ref_scatter(x, sample, N))


def test_scatter_sample_bound_as_int64_is_converted_when_it_fits(built):
    kernel = _scatter(built)
    x = np.arange(N, dtype=float) + 1.0
    sample = ((np.arange(N) * 7 + 3) % N).astype(np.int64)
    acc = np.zeros(N)
    hawk.run(kernel, x=x, sample=sample, acc=acc, n_samples=N)
    np.testing.assert_allclose(acc, D.ref_scatter(x, sample, N))


# --------------------------------------------------------------------------- #
# 2. the Terminated mask: must be bool, never an int mask.
# --------------------------------------------------------------------------- #
def test_terminated_mask_bound_as_int32_is_refused(built):
    """``diagnostic``'s ``terminated`` must be ``bool``; an int32 mask is
    refused naming the dtype mismatch."""
    kernel = _diagnostic(built)
    x = np.arange(N, dtype=float)
    terminated = np.zeros(N, dtype=np.int32)
    y = np.zeros(N)
    with pytest.raises(HawkError, match=r"'terminated'.*bool.*int32"):
        hawk.run(kernel, x=x, terminated=terminated, y=y, n_samples=N)


def test_terminated_mask_bound_as_bool_passes(built):
    """Bound bool, ``diagnostic`` writes every sample (the default guard with
    no terminated sample keeps every one live)."""
    kernel = _diagnostic(built)
    x = np.arange(N, dtype=float)
    terminated = np.zeros(N, dtype=bool)
    y = np.zeros(N)
    hawk.run(kernel, x=x, terminated=terminated, y=y, n_samples=N)
    np.testing.assert_allclose(y, x + 1.0)


# --------------------------------------------------------------------------- #
# 3. a sum over samples: one row per 32 samples, plus its compensation plane.
# --------------------------------------------------------------------------- #
def test_a_sum_over_samples_binds_one_row_per_32_samples(built):
    """``energy``'s ``total`` holds ``ceil(n/32)`` rows; the library owns the compensation plane
    ``total_comp`` and folds it into ``total``, so the rows alone sum to the reference total."""
    kernel = _energy(built)
    v = np.arange(3 * N, dtype=float).reshape(3, N) * 0.25 + 1.0
    rows = -(-N // 32)
    total = np.zeros(rows)
    hawk.run(kernel, v=v, total=total, n_samples=N)
    np.testing.assert_allclose(total.sum(), D.ref_energy(v).sum())


def test_a_compensation_plane_the_caller_binds_is_refused_by_the_library(built):
    """The compensation plane of a sum is the library's: a caller that binds one is refused, naming the slot."""
    kernel = _energy(built)
    v = np.arange(3 * N, dtype=float).reshape(3, N) * 0.25 + 1.0
    rows = -(-N // 32)
    with pytest.raises(HawkError, match=r"'total_comp'.*companion or compensation plane"):
        hawk.run(kernel, v=v, total=np.zeros(rows), total_comp=np.zeros(rows), n_samples=N)


def test_a_scattered_zeroed_plane_is_not_shape_checked(built):
    """A by-key store target (``scatter``'s ``acc``) is NOT forced to
    ``n_samples``. ``scatter``'s fixture happens to use ``N`` samples too, so
    this row sizes ``acc`` to HALF that on purpose, to prove the validator
    does not assume an own-column length for every ``zeroed plane_out`` plane."""
    kernel = _scatter(built)
    x = np.arange(N, dtype=float) + 1.0
    sample = (np.arange(N) % (N // 2)).astype(np.int32)
    acc = np.zeros(N // 2)
    hawk.run(kernel, x=x, sample=sample, acc=acc, n_samples=N)
    np.testing.assert_allclose(acc, D.ref_scatter(x, sample, N // 2))


# --------------------------------------------------------------------------- #
# Structural checks: contiguity, writability, multi-argument reporting.
# --------------------------------------------------------------------------- #
def test_a_non_contiguous_array_is_refused(built):
    """A strided (non-C-contiguous) plane is refused before any address is
    taken."""
    kernel = _diagnostic(built)
    x = np.arange(2 * N, dtype=float)[::2]  # a real stride, not a copy
    terminated = np.zeros(N, dtype=bool)
    y = np.zeros(N)
    with pytest.raises(HawkError, match=r"'x'.*[Cc]ontiguous"):
        hawk.run(kernel, x=x, terminated=terminated, y=y, n_samples=N)


def test_a_read_only_array_for_a_writable_role_is_refused(built):
    """``diagnostic``'s ``y`` is a ``mutable`` (written) role; a read-only
    array is refused rather than silently dropping the kernel's write."""
    kernel = _diagnostic(built)
    x = np.arange(N, dtype=float)
    terminated = np.zeros(N, dtype=bool)
    y = np.zeros(N)
    y.flags.writeable = False
    with pytest.raises(HawkError, match=r"'y'.*writable"):
        hawk.run(kernel, x=x, terminated=terminated, y=y, n_samples=N)


def test_a_read_only_array_for_an_input_role_is_accepted(built):
    """A read-only INPUT (``x``, a ``plane_in`` leaf) binds: the kernel never writes it, so nothing is lost.
    The written plane next to it still gets the kernel's result, and ``x`` is left read-only."""
    kernel = _diagnostic(built)
    x = np.arange(N, dtype=float)
    x.flags.writeable = False
    terminated = np.zeros(N, dtype=bool)
    y = np.zeros(N)
    hawk.run(kernel, x=x, terminated=terminated, y=y, n_samples=N)
    np.testing.assert_allclose(y, x + 1.0)
    assert not x.flags.writeable


def test_multiple_bad_arguments_are_reported_together(built):
    """Two independent defects in ONE call are both named in ONE refusal,
    not just the first one found."""
    kernel = _diagnostic(built)
    x = np.arange(N, dtype=float)
    terminated = np.zeros(N, dtype=np.int32)  # defect 1: wrong dtype
    y = np.zeros(N)
    y.flags.writeable = False  # defect 2: read-only mutable
    with pytest.raises(HawkError, match=r"(?s)(?=.*'terminated')(?=.*'y')"):
        hawk.run(kernel, x=x, terminated=terminated, y=y, n_samples=N)


def test_an_explicitly_shorter_n_samples_over_slices_of_longer_planes_passes(built):
    """Non-vacuity for the exact-length shape rule: a caller who allocated more than it launches passes
    slices of ``n_samples`` samples, and ``run`` writes into them."""
    kernel = _diagnostic(built)
    x = np.arange(2 * N, dtype=float)
    terminated = np.zeros(2 * N, dtype=bool)
    y = np.zeros(2 * N)
    hawk.run(kernel, x=x[:N], terminated=terminated[:N], y=y[:N], base=0, count=N, n_samples=N)
    np.testing.assert_allclose(y[:N], x[:N] + 1.0)
    assert not y[N:].any()


def test_a_longer_plane_than_n_samples_is_refused_with_the_slice_to_pass(built):
    """A per-sample plane holds exactly ``n_samples`` samples: a longer one would run on its prefix, so it is
    refused by name, with its declared width, the shape it must have and the way out."""
    kernel = _diagnostic(built)
    x = np.arange(2 * N, dtype=float)
    terminated = np.zeros(2 * N, dtype=bool)
    y = np.zeros(2 * N)
    with pytest.raises(HawkError, match=rf"array 'x' is declared 1 component\(s\) wide, so at n={N} its array is "
                                        rf"\({N},\); got \({2 * N},\); pass a slice of {N} samples"):
        hawk.run(kernel, x=x, terminated=terminated, y=y, n_samples=N)
    assert not y.any()


def test_a_shorter_plane_than_n_samples_is_refused_with_the_slice_to_pass(built):
    """The same rule from below: a plane shorter than ``n_samples`` is refused before the library reads past it."""
    kernel = _diagnostic(built)
    x = np.arange(N - 1, dtype=float)
    terminated = np.zeros(N, dtype=bool)
    y = np.zeros(N)
    with pytest.raises(HawkError, match=rf"array 'x'.*got \({N - 1},\); pass a slice of {N} samples"):
        hawk.run(kernel, x=x, terminated=terminated, y=y, n_samples=N)


class _DlpackOnly:
    """An array that exports DLPack and nothing else: no buffer protocol, no shape or dtype attributes."""

    def __init__(self, array):
        self._array = array

    def __dlpack__(self, **kwargs):
        return self._array.__dlpack__(**kwargs)

    def __dlpack_device__(self):
        return self._array.__dlpack_device__()


def test_an_array_that_exports_dlpack_without_the_buffer_protocol_runs_a_kernel(built):
    """hawk reads the shape and dtype of such an array from the library and hands it over as it is: the values are
    exact, a read-only input is accepted and a read-only output is refused, as for NumPy."""
    kernel = _diagnostic(built)
    x = np.arange(N, dtype=float)
    x.flags.writeable = False
    y = np.zeros(N)
    hawk.run(kernel, x=_DlpackOnly(x), terminated=_DlpackOnly(np.zeros(N, dtype=bool)), y=_DlpackOnly(y), n_samples=N)
    np.testing.assert_array_equal(y, x + 1.0)
    frozen = np.zeros(N)
    frozen.flags.writeable = False
    with pytest.raises(HawkError, match=r"'y'.*writable"):
        hawk.run(kernel, x=_DlpackOnly(x), terminated=_DlpackOnly(np.zeros(N, dtype=bool)), y=_DlpackOnly(frozen),
               n_samples=N)


@pytest.mark.parametrize("returned", [None, 5, "capsule"])
def test_an_exporter_whose_dlpack_is_not_a_capsule_is_refused_naming_the_argument_and_what_it_returned(built, returned):
    class NotACapsule(_DlpackOnly):
        def __dlpack__(self, **kwargs):
            return returned

    kernel = _diagnostic(built)
    with pytest.raises(HawkError, match=rf"argument 'x': NotACapsule.__dlpack__ returned a {type(returned).__name__}, not a DLPack capsule"):
        hawk.run(kernel, x=NotACapsule(np.arange(N, dtype=float)), terminated=np.zeros(N, dtype=bool), y=np.zeros(N), n_samples=N)


def test_an_array_that_exports_dlpack_without_a_buffer_and_needs_a_view_is_refused_by_name(built):
    """No array library to transpose it with: a sample-major plane that needs its transpose is refused, naming the
    argument, the shape to pass and numpy.asarray as the way out."""
    bundle = built["vec3"]
    kernel = O.load(bundle.directory, "vec3_scale", sidecar_of(bundle, "vec3_scale"))
    x = np.arange(3 * N, dtype=float).reshape(3, N)
    y = np.zeros((3, N))
    with pytest.raises(HawkError, match=r"'x' exports DLPack and is not a NumPy array.*pass it as \(3, 'N'\).*numpy.asarray\(x\)"):
        hawk.run(kernel, x=_DlpackOnly(np.asfortranarray(x.T)), a=2.0, y=y)
    hawk.run(kernel, x=_DlpackOnly(x), a=2.0, y=_DlpackOnly(y))
    np.testing.assert_array_equal(y, 2.0 * x)


def test_an_array_of_another_library_with_no_element_is_contiguous_whatever_strides_it_states():
    """An array library may state any strides for an array that holds nothing; NumPy calls such an array contiguous in both
    orders, and so does the description hawk's bind checks read."""
    from hawk._plane_layout import _Described

    empty = _Described({"shape": (0,), "dtype": (2, 64, 1), "read_only": False, "strides": (0,)})
    assert empty.c_contiguous and np.zeros(0).flags.c_contiguous
    strided = _Described({"shape": (4,), "dtype": (2, 64, 1), "read_only": False, "strides": (2,)})
    assert not strided.c_contiguous
