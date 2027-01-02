# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0


"""A HAWK artifact loads through the backend library and RUNS, on both targets.

The whole path a consumer walks, per fixture: ``hawk.load`` (the library's manifest gates and the
driver module load), the self-check read out of the artifact's OWN
exports, then ``hawk.plan`` under ``DeviceKernel`` on GPU-0 and under
``HostTeam`` — compared against a numpy reference.

Fixture set (this is the FULL set, not the scalar-handle
subset scoped it to until then): a ``Vector[3]`` output plane, a
``plane_in``, a ``plane_in``, a ``float32`` arm, a MULTI-output kernel, a
``lookup`` gather (``cross_sample_read``), a mapreduce partial, a scatter
(``cross_sample_write``), the ``nsamples`` role, a compound quantity, the
two-wire compound read and the plain scalar-handle shape. The table itself is
``_deployable.cases`` — one home, because oracle and
partition-soundness rows sweep the SAME set and must not be able to
disagree with this one about what it contains.

This test previously failed. ``manifest_doc`` planted to stamp ``schema_version``
1 beside the v2 keys -- the LOAD itself is refused, which is this row's
subject::

    ValueError: 'manifest.json': schema v1 requires aether_abi='aether-abi/1'
    when present; got 'aether-abi/2'

and the device entry's int64 TRIPLE narrowed to ``int`` --
``assert ' long long base,\n long long count,\n long long nSamples)'
in "// HAWK-emitted cuda translation unit ..."``. Worth recording WHY the
second plant needs a text assertion: at N=16 the narrowed triple still COMPUTES
the right answer (the low words of base/count/nSamples are the values), which
is precisely the silent 2^31 cap -- an executed arm alone would have
certified it green. Both plants were then removed.
"""

from __future__ import annotations

import _deployable as D
import numpy as np
import pytest
from conftest import refuse_device_row, sidecar_of

import hawk

N = 16


def _cases():
    """``(bundle, kernel, kwargs, reference)`` — the shared fixture table."""
    return D.cases(N)


def _compare(got, want, dtype):
    # Plan.run returns a dict keyed by plane name for several
    # outputs; dict insertion order follows arg_spec's own order, the same
    # positional order `want` (the hand-written reference tuple) is built
    # in, so unwrapping it to a tuple of values lines the two up correctly.
    if isinstance(got, dict):
        got = tuple(got.values())
    else:
        got = got if isinstance(got, tuple) else (got,)
    want = want if isinstance(want, tuple) else (want,)
    assert len(got) == len(want), f"{len(got)} output plane(s), expected {len(want)}"
    band = 2 * N * (np.finfo(dtype).eps)
    for g, w in zip(got, want):
        np.testing.assert_allclose(
            np.asarray(g), np.asarray(w), rtol=64 * band, atol=64 * band
        )


@pytest.mark.parametrize(
    "bundle_name,kernel,kw,want", _cases(), ids=[c[0] for c in _cases()]
)
def test_the_artifact_runs_on_the_host_through_a_plan(
    built, bundle_name, kernel, kw, want
):
    bundle = built[bundle_name]
    sc = sidecar_of(bundle, kernel)
    got = hawk.plan(hawk.load(bundle.directory, kernel))(**kw)
    _compare(got, want, np.float32 if sc["precision"] == "float32" else np.float64)


@pytest.mark.parametrize(
    "bundle_name,kernel,kw,want", _cases(), ids=[c[0] for c in _cases()]
)
@pytest.mark.gpu
def test_the_artifact_runs_on_the_device_through_a_plan(
    built, bundle_name, kernel, kw, want
):
    import cupy as cp

    bundle = built[bundle_name]
    sc = sidecar_of(bundle, kernel)
    on_card = {
        k: cp.asarray(v) if isinstance(v, np.ndarray) else v for k, v in kw.items()
    }
    got = hawk.to_numpy(
        hawk.plan(hawk.load(bundle.directory, kernel), hawk.DeviceKernel)(**on_card)
    )
    _compare(got, want, np.float32 if sc["precision"] == "float32" else np.float64)


def test_the_host_entry_of_an_artifact_is_serial_and_takes_the_triple_and_the_scratch_of_its_thread(
    built,
):
    """The host half of the rows below, on the loaded artifact's host text: the entry takes the parameters, the triple and the
    scratch the calling thread holds for the unit, and the text opens no parallel region of its own."""
    cpp = (built["fraction"].place / "fraction.cpp").read_text()
    # the ABI tag of the image is pinned in aether's writer and the backend's tests
    assert (
        "void fraction_host(void* const* params,\n    std::int64_t base,\n"
        "    std::int64_t count,\n    std::int64_t nSamples,\n    void* __restrict hawk_scratch)"
    ) in cpp
    assert "#pragma omp" not in cpp


def test_every_gap_row_of_h51_is_closed(built):
    """The device rows, on ONE loaded artifact: the device entry's TRIPLE, the declared access class, and the index width (the
    triple int64, the ``nsamples`` ROLE its own); the host entry's rows are the test above."""
    refuse_device_row()
    bundle = built["fraction"]
    sc = sidecar_of(bundle, "fraction")
    cu = (bundle.place / "fraction.cu").read_text()

    assert "#pragma omp" not in cu
    assert ("    long long base,\n    long long count,\n    long long nSamples)") in cu
    assert sc["exec_access"] in (
        "sample_local",
        "cross_sample_read",
        "cross_sample_write",
        "mapreduce",
    )
    assert "EAGLE_ABI_INDEX_T p_nsm_n_samples" in cu


def test_the_artifact_is_partition_invariant_on_the_host(built):
    """The partition-invariance ruling, for a ``sample_local`` body: whole vs two partitions must be
    BIT-identical — the property that says the emitted body reads its own
    column through the triple and nothing else."""
    loaded = hawk.load(built["vec3"].directory, "vec3_scale")
    x = D.plane(N)
    whole = hawk.plan(loaded)(x=x, a=-1.25)
    split = hawk.plan(
        loaded, partitions=[hawk.Partition(0, 6, N), hawk.Partition(6, N - 6, N)]
    )(x=x, a=-1.25)
    np.testing.assert_array_equal(whole, split)
