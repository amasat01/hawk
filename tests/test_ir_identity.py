# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""What a kernel's identity keeps apart because the library builds different code from it.

Two kernels that differ in what they write (an accumulate performed twice), in how a sum is formed (the plain or the automatic
summation of an update) or in what a key plane promises (``Sorted[Index]``) take two ``body_digest`` values, which the raise
match and the round-trip judge read. Each row also runs the kernels on the host and compares them with NumPy."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest
from _dags import IDX, V3
from conftest import sidecar_of

import hawk
from hawk import Index, Mutable, Scalar, Sorted, _ir
from hawk import runtime as rt
from _unit_sidecar import build_key
from hawk.artifact import build_bundle

SEGMENTS = 5


def _repeated(times: int):
    """A kernel that adds ``x`` into ``acc`` at ``key``, as many times as ``times`` says, one statement each."""

    @hawk.kernel
    def repeated(key: Index, x: Scalar, acc: Mutable["segment":SEGMENTS]):  # noqa: F821
        for _ in range(times):
            hawk.scatter(acc)[key] += x

    return repeated


@hawk.kernel
def by_sorted(x: Scalar, seg: Sorted[Index], acc: Mutable["segment":SEGMENTS]):  # noqa: F821
    hawk.scatter(acc)[seg] += x


@hawk.kernel
def by_unsorted(x: Scalar, seg: Index, acc: Mutable["segment":SEGMENTS]):  # noqa: F821
    hawk.scatter(acc)[seg] += x


def _run(kernel, root: pathlib.Path, cache_dir, **planes):
    """One launch of ``kernel`` on the host over ``planes``; the plane ``acc`` as it is afterwards."""
    bundle = build_bundle([kernel], root / kernel.name, targets=("host",), cache_dir=cache_dir,
                          options={"host.profile": "native"})
    loaded = rt.load(bundle.directory, kernel.name, sidecar_of(bundle, kernel.name))
    rt.run(loaded, **planes)
    return planes["acc"]


def _data(n=40):
    rng = np.random.default_rng(7)
    seg = np.sort(rng.integers(0, SEGMENTS, n)).astype(np.int32)
    return seg, rng.random(n)


@pytest.mark.parametrize("times", [1, 2, 3])
def test_each_statement_of_an_accumulate_is_a_write_in_the_values_and_in_the_digest(times, tmp_path, cache_dir):
    kernel = _repeated(times)
    seg, x = _data()
    got = _run(kernel, tmp_path, cache_dir, key=seg, x=x, acc=np.zeros(SEGMENTS))
    np.testing.assert_allclose(got, times * np.bincount(seg, weights=x, minlength=SEGMENTS), rtol=1e-13)
    assert kernel.body_digest != _repeated(times + 1).body_digest


def test_a_plain_and_an_automatic_summation_of_an_update_are_two_bodies():
    """The front end states ``auto`` through the library's own door (a program raised from source states it); the same value
    added by the two summations is built as a slot add and as the scatter, so the two identities differ."""
    ctx = _ir.new_context()
    x = _ir.leaf(ctx, "vocab_read", "plane_in", "x", V3)
    at = _ir.const(ctx, 1, IDX)
    digests = {
        summation: _ir.digest(_ir.canonical((_ir.update("acc", x, indices=(at,), summation=summation),)))
        for summation in ("plain", "auto")
    }
    assert digests["plain"] != digests["auto"]


def test_a_sorted_key_plane_is_another_body_another_build_and_the_same_values(tmp_path, cache_dir):
    assert by_sorted.body_digest != by_unsorted.body_digest
    keys = {k.name: build_key([k], targets=("host",)) for k in (by_sorted, by_unsorted)}
    assert keys["by_sorted"] != keys["by_unsorted"]
    seg, x = _data()
    want = np.bincount(seg, weights=x, minlength=SEGMENTS)
    for kernel in (by_sorted, by_unsorted):
        got = _run(kernel, tmp_path, cache_dir, x=x, seg=seg, acc=np.zeros(SEGMENTS))
        np.testing.assert_allclose(got, want, rtol=1e-13)
