# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``hawk.import_buffer`` and ``hawk.Requirements``: a DLPack buffer taken with no copy, or refused with one clause per failed
check. Layouts are held against NumPy's own description of the same array."""

from __future__ import annotations

import numpy as np
import pytest

import hawk
from hawk import HawkError, Requirements, import_buffer
from hawk.errors import BufferRequirementError


class _Exporter:
    """An array of another library: it exports DLPack and nothing else."""

    def __init__(self, array):
        self._array = array

    def __dlpack__(self, *, stream=None, max_version=None, dl_device=None, copy=None):
        return self._array.__dlpack__(max_version=max_version)

    def __dlpack_device__(self):
        return self._array.__dlpack_device__()


def test_a_buffer_that_meets_every_requirement_is_taken_with_no_copy():
    a = np.arange(12.0).reshape(3, 4)
    want = Requirements(
        dtype="float64",
        count=12,
        shape=(3, 4),
        contiguous=True,
        alignment=8,
        device="host",
        writable=True,
    )
    got = import_buffer(a, want)
    assert got is a or np.shares_memory(got, a)


def test_a_foreign_exporter_comes_back_as_numpy_over_the_same_memory():
    a = np.arange(6, dtype=np.int32)
    got = import_buffer(_Exporter(a), Requirements(dtype="int32"))
    assert isinstance(got, np.ndarray) and np.shares_memory(got, a)


def test_no_requirements_accept_any_buffer():
    assert import_buffer(np.zeros(3, dtype=np.uint8)).shape == (3,)


def test_every_failed_check_is_named_in_one_refusal():
    a = np.zeros((3, 4), dtype=np.float32)[:, ::2]
    a.flags.writeable = False
    want = Requirements(
        dtype="float64",
        count=7,
        shape=(4, 3),
        contiguous=True,
        alignment=1 << 20,
        writable=True,
    )
    with pytest.raises(BufferRequirementError) as refused:
        import_buffer(a, want)
    text = str(refused.value)
    for clause in (
        "dtype: required float64, got DLPack type 2 of 32 bits",
        "count: required 7, got 6",
        "shape: required (4, 3), got (3, 2)",
        "contiguous: required a row-major contiguous buffer, got strides (4, 2) for shape (3, 2)",
        "writable: required writable memory, got read-only",
    ):
        assert clause in text
    assert text.count("alignment: required 1048576 bytes") == (
        a.ctypes.data % (1 << 20) != 0
    )


def test_a_contiguity_check_agrees_with_numpy():
    base = np.zeros((4, 6))
    for view in (base, base.T, base[:, ::2], base[::2], base[:1], base[:, :1]):
        wants = view.flags.c_contiguous
        try:
            import_buffer(view, Requirements(contiguous=True))
            took = True
        except BufferRequirementError:
            took = False
        assert took == wants


def test_an_address_is_refused_when_it_is_not_a_multiple_of_the_alignment():
    raw = np.zeros(64, dtype=np.uint8)
    odd = raw[1:33]
    assert import_buffer(odd, Requirements(alignment=1)) is not None
    with pytest.raises(
        BufferRequirementError, match=r"alignment: required 64 bytes, got address"
    ):
        import_buffer(
            raw[(-raw.ctypes.data) % 64 + 1 :][:8], Requirements(alignment=64)
        )


def test_a_host_buffer_is_refused_where_a_device_is_required():
    with pytest.raises(
        BufferRequirementError, match=r"device: required cuda:0, got the DLPack device \(1, 0\)"
    ):
        import_buffer(np.zeros(2), Requirements(device="cuda:0"))


def test_an_object_that_exports_no_dlpack_is_refused_by_name():
    with pytest.raises(BufferRequirementError, match=r"list exports no DLPack"):
        import_buffer([1.0, 2.0])


def test_the_refusal_is_a_hawk_error():
    assert issubclass(BufferRequirementError, HawkError)


def test_a_requirement_that_names_no_dtype_or_device_is_refused_when_made():
    with pytest.raises(HawkError, match=r"the dtype 'complex128' has no DLPack form"):
        Requirements(dtype="complex128")
    with pytest.raises(HawkError, match=r"hawk.Requirements: serving: target 'nowhere' is served by no backend"):
        Requirements(device="nowhere")


def test_the_names_are_the_ones_hawk_exports():
    assert hawk.import_buffer is import_buffer and hawk.Requirements is Requirements


def test_an_object_that_exports_dlpack_but_states_no_device_is_refused_by_name():
    class NoDevice:
        def __dlpack__(self, **_):
            raise AssertionError("the memory is not read once its place is unknown")

    with pytest.raises(BufferRequirementError, match=r"NoDevice exports DLPack but states no __dlpack_device__.*pass an array"):
        import_buffer(NoDevice())
