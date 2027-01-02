# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A bind describes each of the caller's arrays once: it asks one array of the bind its device (the place that picks the
door), the door's one call exports each array once and checks that they sit on one place, and a rebind asks only the
arrays it is given, nothing but their export. The count is kept by the arrays themselves, a NumPy array type of this test
that counts every ``__dlpack_device__`` and ``__dlpack__`` asked of it. The values are held against the same arithmetic in
NumPy."""

from __future__ import annotations

import collections

import numpy as np
import pytest

import hawk
from hawk import HawkError, Mutable, Scalar, kernel
from hawk.targets import runs_here

N = 64


@kernel(steps=1)
def six(
    a: Scalar,
    b: Scalar,
    c: Scalar,
    x: Mutable[Scalar],
    y: Mutable[Scalar],
    z: Mutable[Scalar],
):
    x = a + b
    y = b * c
    z = a - c


#: ``{(array name, question): times asked}`` of the arrays of the running row.
ASKED: collections.Counter = collections.Counter()


class Counted(np.ndarray):
    """A NumPy array that counts the questions a bind asks it; a view of it (a transpose, a reshape) counts as it."""

    def __array_finalize__(self, made):
        self.label = getattr(made, "label", None)

    def __dlpack_device__(self):
        ASKED[self.label, "device"] += 1
        return super().__dlpack_device__()

    def __dlpack__(self, **kwargs):
        ASKED[self.label, "export"] += 1
        return super().__dlpack__(**kwargs)


def counted(label: str, values) -> Counted:
    array = np.array(values, dtype=np.float64).view(Counted)
    array.label = label
    return array


@pytest.fixture
def plan(tmp_path, cache_dir):
    bundle = hawk.build([six], tmp_path, targets=("host",), cache_dir=cache_dir)
    return hawk.plan(hawk.load(bundle.directory, "six"), hawk.HostSerial)


def arrays() -> dict:
    planes = {k: counted(k, np.linspace(0.0, 1.0, N) + i) for i, k in enumerate("abc")}
    return planes | {k: counted(k, np.zeros(N)) for k in "xyz"}


def test_a_bind_asks_one_array_its_device_and_exports_each_array_once(plan):
    planes = arrays()
    ASKED.clear()
    bound = plan.bind(**planes)
    exports = {key: times for key, times in ASKED.items() if key[1] == "export"}
    devices = [times for (_, question), times in ASKED.items() if question == "device"]
    assert exports == {(k, "export"): 1 for k in planes}
    assert devices == [1]
    bound.launch()
    np.testing.assert_array_equal(planes["x"], planes["a"] + planes["b"])
    np.testing.assert_array_equal(planes["z"], planes["a"] - planes["c"])


def test_a_rebind_of_one_array_of_six_exports_only_that_one(plan):
    planes = arrays()
    bound = plan.bind(**planes)
    fresh = counted("a2", np.linspace(5.0, 6.0, N))
    ASKED.clear()
    bound.rebind(a=fresh)
    assert dict(ASKED) == {("a2", "export"): 1}
    bound.launch()
    np.testing.assert_array_equal(planes["x"], fresh + planes["b"])


@pytest.mark.skipif(not runs_here("cuda")[0], reason="no device runs here")
def test_arrays_of_one_bind_in_two_places_are_refused_with_the_sentence_naming_both(
    plan,
):
    """The door's call finds the two places; the general checks word the refusal, as for any bind in two places."""
    device = (2, 0)
    planes = arrays() | {"y": hawk._place.Maker.at(device).zeros((N,), "float64")}
    with pytest.raises(
        HawkError, match=r"live in one place; .* put a hawk.copy before the launch"
    ):
        plan.bind(**planes)
