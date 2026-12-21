# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A plane the step reads before it writes is never made for the caller, by any run verb."""

from __future__ import annotations

import contextlib
import threading

import numpy as np
import pytest

import hawk
from hawk import HawkError, Mutable, Param, Scalar, Terminated, _broadcast
from hawk import backends
from hawk import plans as plans_module

N = 16


def _ramp_step(rate: Scalar, goal: Param, terminated: Terminated, x: Mutable[Scalar]):
    xn = x + rate
    x = xn
    terminated = xn >= goal


def test_a_runner_refuses_an_omitted_read_first_plane(place):
    ramp = hawk.steps(hawk.kernel(_ramp_step), 1)
    with pytest.raises(
        HawkError,
        match=r"_ramp_step\(\): 'x' is updated from its previous value, so it needs an initial value: pass x=\.\.\.",
    ):
        hawk.until_done(ramp, max_steps=5, rate=place.array(np.ones(N)), goal=3.0)


def _axpb(x: Scalar, y: Mutable[Scalar]):
    y = 2.0 * x + 1.0


@pytest.fixture
def twin_builds(monkeypatch):
    """A deployed plan whose twin build is a counting double: ``(plan, builds)``, ``builds`` the patterns built so far."""
    plan = hawk.deploy(hawk.kernel(_axpb))
    builds = []
    monkeypatch.setattr(_broadcast, "twin", lambda kernel, patterns: patterns)
    return plan, builds


def test_two_threads_binding_two_different_twins_do_not_wait_on_each_other(
    twin_builds, monkeypatch
):
    plan, builds = twin_builds
    meeting = threading.Barrier(2, timeout=30)

    def build(patterns, **settings):
        builds.append(patterns)
        meeting.wait()  # returns only when both builds are inside deploy at once
        return object()

    monkeypatch.setattr(plans_module, "deploy", build)
    found = []
    threads = [
        threading.Thread(target=lambda p=p: found.append(plan._twin(p)))
        for p in ({"x": (1,)}, {"x": (2,)})
    ]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(builds) == 2 and len(found) == 2


def test_two_threads_binding_the_same_twin_build_it_once(twin_builds, monkeypatch):
    plan, builds = twin_builds
    second_build = threading.Barrier(2, timeout=1.0)

    def build(patterns, **settings):
        builds.append(patterns)
        with contextlib.suppress(threading.BrokenBarrierError):
            second_build.wait()  # a second build could only meet this one inside deploy if nothing excluded it
        return object()

    monkeypatch.setattr(plans_module, "deploy", build)
    gate, found = threading.Barrier(2, timeout=30), []

    def work():
        gate.wait()
        found.append(plan._twin({"x": (1,)}))

    threads = [threading.Thread(target=work) for _ in range(2)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(builds) == 1 and found[0] is found[1]


def test_a_bind_makes_no_manifest_call(monkeypatch):
    plan = hawk.deploy(hawk.kernel(_axpb))
    planes = {"x": np.arange(N, dtype=np.float64), "y": np.zeros(N)}
    plan.bind(**planes).close()  # the first bind may ask the manifest what it needs
    calls, real = [], backends._ask
    monkeypatch.setattr(
        backends, "_ask", lambda call, *args: calls.append(call) or real(call, *args)
    )
    plan.bind(**planes).close()
    assert calls == []


def test_forget_empties_the_memos_of_the_serving_backend_and_of_the_target_id():
    plan = hawk.deploy(hawk.kernel(_axpb))
    plan.bind(x=np.arange(N, dtype=np.float64), y=np.zeros(N)).close()
    assert (
        backends._served.cache_info().currsize
        and backends._target_id.cache_info().currsize
    )
    backends.forget()
    assert (
        backends._served.cache_info().currsize == 0
        and backends._target_id.cache_info().currsize == 0
    )


def _write_first(x: Scalar, terminated: Terminated, y: Mutable[Scalar]):
    y = 2.0 * x
    terminated = y >= 1.0


def _read_first(x: Scalar, terminated: Terminated, y: Mutable[Scalar]):
    y = y + x
    terminated = y >= 1.0


@pytest.mark.parametrize("steps", [1, 4, "auto"])
def test_reads_first_is_empty_for_a_write_first_step_and_names_the_plane_for_a_read_first_one(
    steps,
):
    assert hawk.steps(hawk.kernel(_write_first), steps).reads_first == frozenset()
    assert hawk.steps(hawk.kernel(_read_first), steps).reads_first == frozenset({"y"})


def _scaled_until(x: Scalar, terminated: Terminated, y: Mutable[Scalar]):
    y = 2.0 * x + 1.0
    terminated = y >= 0.0


def test_a_fused_write_first_kernel_runs_without_its_plane_under_run_a_call_and_until_done():
    x = np.linspace(-1.0, 1.0, N)
    want = 2.0 * x + 1.0
    fused = hawk.steps(hawk.kernel(_scaled_until), 4)
    assert fused.reads_first == frozenset()
    plan = hawk.deploy(fused)
    assert plan.run(x=x, terminated=np.zeros(N, dtype=bool)).tobytes() == want.tobytes()
    assert plan(x=x, terminated=np.zeros(N, dtype=bool)).tobytes() == want.tobytes()
    stopped = hawk.until_done(plan, max_steps=8, x=x)
    stopped.run()
    assert stopped.planes["y"].tobytes() == want.tobytes()


def _make_z(
    rate: Scalar,
    goal: Param,
    terminated: Terminated,
    x: Mutable[Scalar],
    z: Mutable[Scalar],
):
    xn = x + rate
    x = xn
    z = rate
    terminated = xn >= goal


def _add_to_z(x: Scalar, z: Mutable[Scalar]):
    z = z + x


def test_a_model_whose_first_plan_makes_a_plane_the_second_reads_first_runs_without_it():
    rate = np.linspace(0.5, 1.5, N)
    first = hawk.steps(hawk.kernel(_make_z), 1)
    second = hawk.kernel(_add_to_z)
    assert second.reads_first == frozenset({"z"})
    done = hawk.simulate(
        [hawk.deploy(first), hawk.deploy(second)],
        rate=rate,
        goal=100.0,
        x=np.zeros(N),
        max_steps=1,
    )
    assert done.z.tobytes() == (rate + rate).tobytes()
