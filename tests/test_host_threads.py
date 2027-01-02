# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``hawk.host_threads`` and ``hawk.set_host_threads``: the thread count of a host launch, read back as the library states it."""

from __future__ import annotations

import pytest

import hawk
from hawk import HawkError


@pytest.fixture
def restored():
    """The thread count in force before the test, put back after it."""
    wanted = hawk.host_threads()
    yield wanted
    hawk.set_host_threads(wanted)


@pytest.mark.parametrize("count", [1, 3])
def test_a_count_set_is_the_count_read_back(restored, count):
    hawk.set_host_threads(count)
    assert hawk.host_threads() == count


def test_none_gives_back_the_librarys_default(restored):
    hawk.set_host_threads(None)
    default = hawk.host_threads()
    hawk.set_host_threads(2)
    hawk.set_host_threads(None)
    assert hawk.host_threads() == default >= 1


@pytest.mark.parametrize("bad", [2.0, "4", True])
def test_a_count_that_is_not_a_whole_number_is_refused_by_name(bad):
    with pytest.raises(HawkError, match="hawk.set_host_threads takes a whole number of threads or None"):
        hawk.set_host_threads(bad)


def test_a_negative_count_is_refused_and_leaves_the_count_as_it_was(restored):
    with pytest.raises(HawkError):
        hawk.set_host_threads(-1)
    assert hawk.host_threads() == restored
