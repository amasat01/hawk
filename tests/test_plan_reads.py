# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""What a bound plan states back of how it was made: its partitions, and where a plan may run."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

import hawk
from hawk import HawkError, Mutable, Scalar

N = 37


def _axpb(x: Scalar, y: Mutable[Scalar]):
    y = 2.0 * x + 1.0


@pytest.fixture(scope="module")
def loaded(tmp_path_factory, cache_dir):
    kernel = hawk.kernel(_axpb)
    bundle = hawk.build(
        [kernel],
        tmp_path_factory.mktemp("reads"),
        targets=("host",),
        cache_dir=cache_dir,
        options={"host.profile": "native"},
    )
    return hawk.load(bundle.directory, kernel.name)


def _planes():
    return {"x": np.arange(N, dtype=np.float64), "y": np.zeros(N)}


def test_a_plan_with_no_partitioning_reads_back_the_whole_range(loaded):
    assert hawk.plan(loaded).bind(**_planes()).partitions == (hawk.Partition.whole(N),)


def test_explicit_partitions_read_back_as_stated(loaded):
    cut = [hawk.Partition(0, 10, N), hawk.Partition(10, N - 10, N)]
    assert hawk.plan(loaded, partitions=cut).bind(**_planes()).partitions == tuple(cut)


def test_the_partitions_of_a_split_the_library_cuts_are_refused_by_name(loaded):
    bound = hawk.plan(loaded, npartitions=3).bind(**_planes())
    with pytest.raises(
        HawkError,
        match=r"made with npartitions=3, so the library cuts the range and does not report where",
    ):
        bound.partitions


def test_a_bound_plan_states_the_backend_it_runs_on_by_the_name_backends_lists(loaded):
    backend = hawk.plan(loaded).bind(**_planes()).backend
    assert backend == hawk.backends.host().name
    assert backend in hawk.backends.found()


@hawk.kernel
def _scaled(x: Scalar, a: hawk.Param, y: Mutable[Scalar]):
    y = a * x


@hawk.kernel
def _share(x: Scalar, y: Mutable[Scalar]):
    y = x / hawk.sum(x)


def test_a_forced_deployed_plan_keeps_its_call_signature_and_the_structure():
    forced = hawk.deploy(_scaled).on(hawk.HostSerial)
    assert forced.structure is hawk.HostSerial
    np.testing.assert_array_equal(forced(np.arange(4.0), a=3.0), 3.0 * np.arange(4.0))
    assert forced.bind(x=np.arange(4.0), a=3.0, y=np.zeros(4)).launch() == 1


def test_forcing_the_device_structure_over_host_arrays_is_refused_by_the_library():
    forced = hawk.deploy(_scaled).on(hawk.DeviceKernel)
    with pytest.raises(HawkError, match=r"structure DEVICE"):
        forced.bind(x=np.arange(4.0), a=3.0, y=np.zeros(4))


@pytest.mark.gpu
def test_a_deployed_plan_forced_onto_the_device_runs_forward_over_card_arrays():
    """Oracle: NumPy's ``3 x`` for the call, the run and the bound launch; the forced plan keeps its structure and, run over
    card arrays, leaves the host-array refusal behind."""
    cupy = pytest.importorskip("cupy")
    forced = hawk.deploy(_scaled).on(hawk.DeviceKernel)
    assert forced.structure is hawk.DeviceKernel
    x = cupy.arange(1, N + 1, dtype=cupy.float64)
    want = 3.0 * x.get()
    np.testing.assert_array_equal(cupy.asnumpy(forced(x, a=3.0)), want)
    y = cupy.zeros(N)
    forced(x=x, a=3.0, y=y)
    hawk.synchronize()
    np.testing.assert_array_equal(y.get(), want)
    z = cupy.zeros(N)
    forced.bind(x=x, a=3.0, y=z).launch()
    hawk.synchronize()
    np.testing.assert_array_equal(z.get(), want)
    assert want.any()


def test_a_structure_that_is_none_is_refused_by_name():
    with pytest.raises(
        HawkError,
        match=r"structure='host' is none of hawk.HostTeam, hawk.HostSerial, hawk.DeviceKernel",
    ):
        hawk.deploy(_scaled).on("host")


def test_load_and_plan_attach_the_stages_of_a_split_kernel_themselves(
    tmp_path, cache_dir
):
    """A kernel that reads a sum over the samples is split in two units; the caller loads the one name and plans it, and the
    result equals NumPy's (the stage units are loaded by the plan, the device loader is the library's own choice)."""
    bundle = hawk.build(
        [_share],
        tmp_path,
        targets=("host",),
        cache_dir=cache_dir,
        options={"host.profile": "native"},
    )
    assert len(bundle.artifacts) == 2
    x = np.arange(1.0, 8.0)
    y = np.zeros(7)
    hawk.plan(hawk.load(bundle.directory, "_share")).bind(x=x, y=y).launch()
    np.testing.assert_allclose(y, x / x.sum(), rtol=1e-14)


def test_the_tile_count_read_before_a_launch_is_what_the_launch_then_runs(loaded):
    n = 1 << 20
    planes = {"x": np.arange(n, dtype=np.float64), "y": np.zeros(n)}
    for structure in (hawk.HostTeam, hawk.HostSerial):
        bound = hawk.plan(loaded, structure).bind(**planes)
        assert bound.tile_count() == bound.launch()
    assert hawk.plan(loaded, hawk.HostSerial).bind(**_planes()).tile_count() == 1


def test_a_serial_plan_counts_one_tile_for_each_stated_partition_and_the_read_runs_nothing(
    loaded,
):
    """Oracle: the stated cut itself; a serial plan runs each partition whole, so three partitions are three tiles."""
    cut = [
        hawk.Partition(0, 10, N),
        hawk.Partition(10, 10, N),
        hawk.Partition(20, N - 20, N),
    ]
    planes = _planes()
    bound = hawk.plan(loaded, hawk.HostSerial, partitions=cut).bind(**planes)
    assert bound.tile_count() == len(cut)
    np.testing.assert_array_equal(planes["y"], np.zeros(N))
    assert bound.launch() == len(cut)
    np.testing.assert_array_equal(planes["y"], 2.0 * planes["x"] + 1.0)


def test_a_plan_whose_tiles_are_known_only_when_it_runs_refuses_the_count_by_name(
    tmp_path, cache_dir
):
    bundle = hawk.build(
        [_share],
        tmp_path,
        targets=("host",),
        cache_dir=cache_dir,
        options={"host.profile": "native"},
    )
    bound = hawk.plan(hawk.load(bundle.directory, "_share")).bind(
        x=np.arange(1.0, 8.0), y=np.zeros(7)
    )
    with pytest.raises(HawkError, match=r"known only when it runs"):
        bound.tile_count()


def test_a_host_plan_has_no_device_capacity(loaded):
    bound = hawk.plan(loaded).bind(**_planes())
    with pytest.raises(HawkError) as refusal:
        bound.device_capacity()
    assert str(refusal.value) == (
        "a host plan has no device capacity, which is a read of a device plan; a host plan is sized by the samples it was "
        "bound over, its partitions and the tiles one launch runs"
    )
    assert bound.n == N and len(bound.partitions) == 1 and bound.tile_count() >= 1


@pytest.mark.gpu
def test_a_device_plan_reports_the_samples_the_card_keeps_resident_and_launches_at_once():
    """``resident`` is held against the card's own properties: ``multiProcessorCount * blocks_per_sm * block``, where ``block`` is
    the most threads per block the plan reports and ``blocks_per_sm`` is the smaller of ``maxThreadsPerMultiProcessor // block``
    and ``regsPerMultiprocessor // (regs * block)`` at the plan's register count. A wave is whole blocks, no wider than what is
    resident, and does not depend on how many samples the plan is bound over. The card's launch width is no property the driver
    states, so the wave is bounded and not pinned to a figure."""
    cupy = pytest.importorskip("cupy")
    props = cupy.cuda.runtime.getDeviceProperties(cupy.cuda.Device().id)
    waves = set()
    for n in (100, 1 << 16):
        x = cupy.arange(1, n + 1, dtype=cupy.float64)
        y = cupy.zeros(n)
        bound = hawk.deploy(_scaled).bind(x=x, a=3.0, y=y)
        reports = bound.entry_reports()
        block = reports["max_threads"]
        per_sm = min(
            props["maxThreadsPerMultiProcessor"] // block,
            props["regsPerMultiprocessor"] // (reports["regs"] * block),
        )
        resident, wave = bound.device_capacity()
        assert resident == props["multiProcessorCount"] * per_sm * block
        assert 0 < wave <= resident and wave % block == 0
        waves.add(wave)
        bound.launch()
        bound.wait()
        np.testing.assert_array_equal(y.get(), 3.0 * x.get())
    assert len(waves) == 1


@pytest.mark.gpu
def test_a_device_plan_has_blocks_and_no_tile_count():
    """A device launch is blocks, not tiles, so the library refuses the read by its reason where a host plan states the tiles its
    launch then runs; the launch itself returns and leaves the closed-form values."""
    cupy = pytest.importorskip("cupy")
    x = cupy.arange(1, N + 1, dtype=cupy.float64)
    y = cupy.zeros(N)
    bound = hawk.deploy(_scaled).bind(x=x, a=3.0, y=y)
    with pytest.raises(HawkError, match=r"a device launch has blocks, not tiles"):
        bound.tile_count()
    bound.launch()
    bound.wait()
    np.testing.assert_array_equal(y.get(), 3.0 * x.get())


def test_a_host_launch_has_no_block_and_the_refusal_says_what_to_do(loaded):
    bound = hawk.plan(loaded).bind(**_planes())
    with pytest.raises(HawkError) as refusal:
        bound.launch(block=64)
    assert str(refusal.value) == (
        "launch of unit '_axpb' with a block of its own: a host launch has no block: it runs in tiles the library sizes, so there "
        "is nothing to set; the partitions it runs over are stated when the plan is made"
    )
    assert bound.launch() >= 1


@pytest.mark.parametrize("block", [0, -1, 2.5, True, "64"])
def test_a_block_that_is_no_positive_integer_is_refused_before_the_library(
    loaded, block
):
    bound = hawk.plan(loaded).bind(**_planes())
    with pytest.raises(HawkError, match=r"block must be a positive integer"):
        bound.launch(block=block)


@pytest.mark.gpu
def test_a_device_launch_with_a_block_of_its_own_writes_the_values_of_the_default_launch():
    """Oracle: the closed form ``3 x`` the default launch also gives; ``block`` is half the most threads the plan reports, so it
    differs from the plan's own. The library refuses a block of 0 or above that most."""
    cupy = pytest.importorskip("cupy")
    x = cupy.arange(1, N + 1, dtype=cupy.float64)
    default, own = cupy.zeros(N), cupy.zeros(N)
    bound = hawk.deploy(_scaled).bind(x=x, a=3.0, y=default)
    most = bound.entry_reports()["max_threads"]
    bound.launch()
    bound.wait()
    other = hawk.deploy(_scaled).bind(x=x, a=3.0, y=own)
    other.launch(block=max(1, most // 2))
    other.wait()
    np.testing.assert_array_equal(own.get(), default.get())
    np.testing.assert_array_equal(own.get(), 3.0 * x.get())
    with pytest.raises(HawkError, match=r"most threads"):
        other.launch(block=most + 1)


def test_a_closed_plan_refuses_the_reads(loaded):
    bound = hawk.plan(loaded).bind(**_planes())
    bound.close()
    for read in (bound.tile_count, bound.device_capacity):
        with pytest.raises(HawkError, match=r"this plan is closed"):
            read()


def test_deploy_runs_both_stages_of_a_split_kernel_without_the_caller_wiring_them():
    """Oracle: NumPy's ``x / x.sum()``; the sum over samples is read back in the body, so the kernel is built as two units."""
    x = np.arange(1.0, 8.0)
    deployed = hawk.deploy(_share)
    np.testing.assert_allclose(deployed(x), x / x.sum(), rtol=1e-14)
    np.testing.assert_allclose(deployed.on(hawk.HostSerial)(x), x / x.sum(), rtol=1e-14)
    y = np.zeros(7)
    deployed(x=x, y=y)
    np.testing.assert_allclose(y, x / x.sum(), rtol=1e-14)


def test_a_second_thread_on_a_busy_plan_waits_and_both_results_are_right(loaded):
    """Eight threads launch one bound plan together: none is refused, and each launch leaves the closed-form values."""
    bound = hawk.plan(loaded).bind(**_planes())
    want = 2.0 * np.arange(N) + 1.0
    results, errors = [], []
    barrier = threading.Barrier(8)

    def launch_many():
        barrier.wait()
        try:
            for _ in range(20):
                bound.launch()
                results.append(bound.arrays["y"].copy())
        except Exception as error:  # noqa: BLE001 - any refusal is the failure under test
            errors.append(error)

    threads = [threading.Thread(target=launch_many) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == [] and len(results) == 160
    for seen in results:
        np.testing.assert_array_equal(seen, want)


def test_a_thread_that_reads_a_plans_arrays_while_another_makes_them_waits_for_them(loaded, monkeypatch):
    """A bound plan makes the state its reads need when first read. A second thread that reads while the first is still
    making it gets the arrays, not a missing attribute. The first thread is held inside the making until the second asked."""
    from hawk import runtime

    bound = hawk.plan(loaded).bind(**_planes())
    inside, asked = threading.Event(), threading.Event()
    made = runtime._Arguments

    def held(*args, **kwargs):
        inside.set()
        asked.wait(5)
        return made(*args, **kwargs)

    monkeypatch.setattr(runtime, "_Arguments", held)
    seen, errors = [], []

    def read():
        try:
            seen.append(sorted(bound.arrays))
        except Exception as error:  # noqa: BLE001 - any refusal is the failure under test
            errors.append(error)

    first = threading.Thread(target=read)
    first.start()
    assert inside.wait(5)
    second = threading.Thread(target=read)
    second.start()
    time.sleep(0.2)  # the second thread reaches the read while the first is inside the making
    asked.set()
    first.join()
    second.join()
    assert errors == [] and seen == [sorted(_planes())] * 2


def test_two_threads_run_one_plan_over_their_own_arrays_and_each_result_is_right(
    loaded,
):
    """Oracle: NumPy's ``2 x + 1`` of each thread's own input; the one plan is called by both at once, the second thread
    waiting for the first inside the library rather than being refused."""
    plan = hawk.plan(loaded)
    barrier = threading.Barrier(2)
    outputs, errors = {}, []

    def call(label, scale):
        x = scale * np.arange(N, dtype=np.float64)
        y = np.zeros(N)
        barrier.wait()
        try:
            for _ in range(50):
                plan(x=x, y=y)
                np.testing.assert_array_equal(y, 2.0 * x + 1.0)
            outputs[label] = y
        except Exception as error:  # noqa: BLE001 - any refusal or wrong value is the failure under test
            errors.append(error)

    threads = [
        threading.Thread(target=call, args=(label, scale))
        for label, scale in (("one", 1.0), ("three", 3.0))
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == [] and set(outputs) == {"one", "three"}


@pytest.mark.gpu
def test_a_split_kernel_over_card_arrays_attaches_its_stages_and_loads_for_the_device():
    """Oracle: NumPy's ``x / x.sum()``; the deployed plan, the plan forced onto the device and a bound run each load the stage
    units for the card the arrays live on, with nothing wired by the caller."""
    cupy = pytest.importorskip("cupy")
    x = cupy.arange(1.0, 8.0)
    want = x.get() / x.get().sum()
    deployed = hawk.deploy(_share)
    np.testing.assert_allclose(cupy.asnumpy(deployed(x)), want, rtol=1e-14)
    np.testing.assert_allclose(
        cupy.asnumpy(deployed.on(hawk.DeviceKernel)(x)), want, rtol=1e-14
    )
    y = cupy.zeros(7)
    deployed(x=x, y=y)
    hawk.synchronize()
    np.testing.assert_allclose(y.get(), want, rtol=1e-14)


#: how many launches the second thread makes looking for one that overlaps the first's before the test gives up
MOST_LAUNCHES_TO_REACH_AN_OVERLAP = 100_000


def test_a_launch_that_enters_while_another_thread_is_inside_the_plan_waits_and_both_are_whole(
    loaded,
):
    """Two threads on one bound plan: ``first`` launches until ``second`` has finished, ``second`` starts once ``first`` has
    begun and launches until one of its launches has overlapped one of ``first``'s. Oracle: the closed form ``2x + 1`` after
    every launch, and the launches' own entry and exit times (one clock): an overlap shows the second thread entered while the
    first was inside the plan. How soon the scheduler gives one is not promised, so ``second`` keeps launching until it sees
    one, up to a bound; reaching the bound with none is the test failing to reach its condition, and it says so."""
    bound = hawk.plan(loaded).bind(**_planes())
    want = 2.0 * np.arange(N) + 1.0
    begun, second_done = threading.Event(), threading.Event()
    spans = {"first": [], "second": []}
    seen, errors = [], []

    def overlapped() -> bool:
        """Whether the latest launch of ``second`` overlapped a launch of ``first`` (``first`` appends after each launch, so
        its spans read here are whole). ``first``'s spans are in time order, so the scan stops at the first one that ended
        before this launch began."""
        b_start, b_end = spans["second"][-1]
        for a_start, a_end in reversed(list(spans["first"])):
            if a_end <= b_start:
                return False
            if a_start < b_end:
                return True
        return False

    def launches(name, stop):
        try:
            while True:
                entered = time.perf_counter()
                bound.launch()
                spans[name].append((entered, time.perf_counter()))
                seen.append(bound.arrays["y"].copy())
                begun.set()
                if stop():
                    return
        except Exception as error:  # noqa: BLE001 - any refusal is the failure under test
            errors.append(error)
            begun.set()

    def first_stop():
        return second_done.is_set()

    def second_stop():
        return overlapped() or len(spans["second"]) == MOST_LAUNCHES_TO_REACH_AN_OVERLAP

    first = threading.Thread(target=launches, args=("first", first_stop))

    def second_runs():
        begun.wait()
        launches("second", second_stop)
        second_done.set()

    second = threading.Thread(target=second_runs)
    first.start()
    second.start()
    second.join()
    first.join()
    assert errors == []
    for image in seen:
        np.testing.assert_array_equal(image, want)
    assert overlapped(), (
        f"the test did not reach its condition: no launch of the second thread overlapped one of the first in "
        f"{MOST_LAUNCHES_TO_REACH_AN_OVERLAP} launches"
    )
