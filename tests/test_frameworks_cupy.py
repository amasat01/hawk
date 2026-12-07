# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The CuPy helpers. The host rows stand a recording stand-in for CuPy in place of the library and check what hawk asks
of it; the device rows (``gpu``) run against the installed CuPy."""

from __future__ import annotations

import importlib
import sys
import types

import numpy as np
import pytest

import hawk
from hawk import HawkError


class RecordedStream:
    """Stands in for ``cupy.cuda.ExternalStream``: records the scopes opened on it."""

    made: list = []

    def __init__(self, handle):
        self.handle, self.scopes = handle, 0
        RecordedStream.made.append(self)

    def __enter__(self):
        self.scopes += 1
        return self

    def __exit__(self, *exc):
        return None


@pytest.fixture
def helpers(monkeypatch):
    """``hawk.frameworks.cupy`` imported over the stand-in library, forgotten afterwards."""
    RecordedStream.made = []
    stand_in = types.SimpleNamespace(
        cuda=types.SimpleNamespace(ExternalStream=RecordedStream),
        from_dlpack=lambda x: ("from_dlpack", x),
    )
    monkeypatch.setitem(sys.modules, "cupy", stand_in)
    monkeypatch.delitem(sys.modules, "hawk.frameworks.cupy", raising=False)
    yield importlib.import_module("hawk.frameworks.cupy")
    sys.modules.pop("hawk.frameworks.cupy", None)


def test_importing_the_helpers_without_cupy_is_refused_by_name(monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", None)
    monkeypatch.delitem(sys.modules, "hawk.frameworks.cupy", raising=False)
    with pytest.raises(HawkError, match="CuPy is not installed"):
        importlib.import_module("hawk.frameworks.cupy")


def test_a_host_array_without_a_device_is_refused_by_name(helpers):
    with pytest.raises(HawkError, match=r"to_cupy: ndarray is in host memory; pass device="):
        helpers.to_cupy(np.zeros(3))


def test_a_stream_that_is_neither_a_handle_nor_a_stream_object_is_refused_by_name(helpers):
    with pytest.raises(HawkError, match=r"hawk.Stream: str is neither a raw stream handle"):
        with helpers.user_stream("not a stream"):
            pass


def test_a_handle_used_twice_is_wrapped_once_and_counted(helpers):
    """Oracle: two blocks on one handle make one wrapper (one miss, one hit); a second handle is a second miss."""
    before = helpers.external_stream_stats()
    with helpers.user_stream(7) as first:
        pass
    with helpers.user_stream(7) as again:
        pass
    with helpers.user_stream(9):
        pass
    after = helpers.external_stream_stats()
    assert again is first and first.handle == 7 and first.scopes == 2
    assert after["misses"] - before["misses"] == 2
    assert after["hits"] - before["hits"] == 1


def test_an_object_with_a_stream_attribute_is_read_by_its_handle(helpers):
    class Theirs:
        def __cuda_stream__(self):
            return (0, 4242)

    with helpers.user_stream(Theirs()) as wrapper:
        assert wrapper.handle == 4242


@pytest.mark.gpu
def test_to_cupy_of_a_device_array_shares_its_memory():
    cupy = pytest.importorskip("cupy")
    hc = importlib.import_module("hawk.frameworks.cupy")

    device = hawk.asarray(np.arange(6.0), device="cuda:0")
    shared = hc.to_cupy(device)
    assert shared.data.ptr == cupy.from_dlpack(device).data.ptr
    np.testing.assert_array_equal(shared.get(), np.arange(6.0))


@pytest.mark.gpu
def test_to_cupy_of_a_host_array_uploads_it_to_the_named_device():
    pytest.importorskip("cupy")
    hc = importlib.import_module("hawk.frameworks.cupy")

    np.testing.assert_array_equal(hc.to_cupy(np.arange(4.0), device="cuda:0").get(), np.arange(4.0))


@pytest.mark.gpu
def test_a_user_stream_is_cupys_current_stream_inside_the_block_and_warning_free():
    """Oracle: CuPy's own ``get_current_stream`` reports the handle given."""
    cupy = pytest.importorskip("cupy")
    hc = importlib.import_module("hawk.frameworks.cupy")

    mine = cupy.cuda.Stream(non_blocking=True)
    with hc.user_stream(mine.ptr):
        assert cupy.cuda.get_current_stream().ptr == mine.ptr
    assert cupy.cuda.get_current_stream().ptr != mine.ptr
