# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A host kernel with wide working rows runs from any thread that launches it, and its description states the scratch it holds.

The forward derivative of a stepping kernel over 8 fused steps keeps one row of each wide value per lane of its tile. The host
backend keeps those rows in scratch each host thread holds for the unit, not on the thread's stack, so neither a width nor the
thread that launches decides whether the kernel runs; ``host_scratch_bytes`` in the description is the figure each thread holds.
Each launch runs in its own Python process, so a thread that fails is a return code, never the end of the test session. Oracle:
the serial plan of the same kernel launched on the process's main thread; the same compiled function runs every sample, so the
values are equal bit for bit.
"""

from __future__ import annotations

import ctypes
import subprocess
import sys

import numpy as np
import pytest

import hawk
from hawk import Mutable, Scalar, Terminated, Vector
from hawk.artifact import emit_source
from hawk.diff import step_jvp

SAMPLES = 2000  # enough that a team plan of 8 threads shares the samples among its workers; equal to no width
SMALL_STACK = 512 * 1024  # a thread's stack as a platform gives it by default


def _tangent(width):
    """The forward derivative of a step on one state of ``width`` doubles, 8 steps fused in one launch."""

    def step(
        a: Scalar,
        g0: Vector[width],
        terminated: Terminated,
        c: Mutable[Scalar],
        s0: Mutable[Vector[width]],
    ):
        s0 = s0 * 0.5 + a * g0
        cn = c + 1.0
        c = cn
        terminated = cn >= 8.0

    return hawk.steps(step_jvp(hawk.kernel(step, steps=1), wrt=("a",)), 8)


def _coupled_tangent(width):
    """The same on four states of ``width`` doubles, each reading the next."""

    def step(
        a: Scalar,
        g0: Vector[width],
        g1: Vector[width],
        g2: Vector[width],
        g3: Vector[width],
        terminated: Terminated,
        c: Mutable[Scalar],
        s0: Mutable[Vector[width]],
        s1: Mutable[Vector[width]],
        s2: Mutable[Vector[width]],
        s3: Mutable[Vector[width]],
    ):
        s0 = s0 * 0.5 + a * g0 + s1 * 0.25
        s1 = s1 * 0.5 + a * g1 + s2 * 0.25
        s2 = s2 * 0.5 + a * g2 + s3 * 0.25
        s3 = s3 * 0.5 + a * g3 + s0 * 0.25
        cn = c + 1.0
        c = cn
        terminated = cn >= 8.0

    return hawk.steps(step_jvp(hawk.kernel(step, steps=1), wrt=("a",)), 8)


def _build(kernel, folder, cache_dir):
    return hawk.build([kernel], folder, targets=("host",), cache_dir=cache_dir)


#: The child process: it loads the built kernel, launches it as the case says and saves the state and its tangent.
CHILD = """
import sys, threading
import numpy as np
import hawk

directory, name, case, out, small = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
width, states, samples = int(sys.argv[6]), int(sys.argv[7]), int(sys.argv[8])
rng = np.random.default_rng(3)
planes = dict(
    a=rng.uniform(0.0, 1.0, samples), dot_a=np.ones(samples),
    c=np.zeros(samples), dot_c=np.zeros(samples), terminated=np.zeros(samples, bool),
)
for k in range(states):
    planes[f"g{k}"] = rng.uniform(0.0, 1.0, (width, samples))
    planes[f"s{k}"] = np.zeros((width, samples))
    planes[f"dot_s{k}"] = np.zeros((width, samples))
loaded = hawk.load(directory, name)
hawk.set_host_threads(8)
structure = hawk.HostSerial if case.endswith("serial") else hawk.HostTeam
failed = []

def launch():
    try:
        hawk.plan(loaded, structure).bind(**planes).launch()
        hawk.synchronize()
    except BaseException as error:
        failed.append(error)

if case.startswith("small_thread"):
    threading.stack_size(small)
    thread = threading.Thread(target=launch)
    thread.start()
    thread.join()
else:
    launch()
if failed:
    raise failed[0]
np.savez(out, **{key: value for key, value in planes.items() if key.startswith(("s", "dot_s"))})
"""


def _launched(bundle, width, states, case, folder):
    """The states and their tangents after a launch of ``case`` in a process of its own; the process must end with 0."""
    out = folder / f"{case}.npz"
    name = bundle.artifacts[0].name
    ran = subprocess.run(
        [
            sys.executable,
            "-c",
            CHILD,
            str(bundle.directory),
            name,
            case,
            str(out),
            str(SMALL_STACK),
            str(width),
            str(states),
            str(SAMPLES),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert ran.returncode == 0, (
        f"{case}: return code {ran.returncode}\n{ran.stderr[-2000:]}"
    )
    with np.load(out) as saved:
        return {key: saved[key] for key in saved.files}


def _assert_equal_to_serial(bundle, width, states, case, folder):
    """``case`` launched in its own process gives the values of the serial plan launched on the main thread."""
    want = _launched(bundle, width, states, "main_serial", folder)
    got = _launched(bundle, width, states, case, folder)
    for key, value in want.items():
        assert np.array_equal(got[key], value), (
            f"{case}: {key} differs from the serial run on the main thread"
        )


@pytest.fixture(scope="module")
def built(tmp_path_factory, cache_dir):
    """A state of 768 doubles: its rows take more than a small thread's whole stack would leave a body."""
    return _build(_tangent(768), tmp_path_factory.mktemp("host_scratch"), cache_dir)


@pytest.mark.parametrize(
    "case",
    ["main_team", "small_thread_team", "small_thread_serial"],
    ids=[
        "a team plan from the main thread",
        "a team plan from a small thread",
        "a serial plan from a small thread",
    ],
)
def test_a_kernel_with_wide_rows_runs_from_any_thread_and_equals_the_serial_run(
    built, case, tmp_path
):
    _assert_equal_to_serial(built, 768, 1, case, tmp_path)


@pytest.mark.parametrize("width", [1024, 2048, 4096])
def test_a_team_plan_of_a_kernel_with_wide_rows_runs_on_the_workers_and_equals_the_serial_run(
    width, tmp_path, cache_dir
):
    """Rows of about 0.5, 1 and 2.6 MB for each host thread at this host's tile."""
    _assert_equal_to_serial(
        _build(_tangent(width), tmp_path / "bundle", cache_dir),
        width,
        1,
        "main_team",
        tmp_path,
    )


@pytest.mark.parametrize(
    "case",
    ["main_team", "small_thread_team"],
    ids=["from the main thread", "from a small thread"],
)
def test_four_coupled_states_of_512_run_on_a_team_and_equal_the_serial_run(
    case, tmp_path, cache_dir
):
    """Four states that read each other keep their rows for a whole chunk of samples: 2.6 MB for each host thread here."""
    _assert_equal_to_serial(
        _build(_coupled_tangent(512), tmp_path / "bundle", cache_dir),
        512,
        4,
        case,
        tmp_path,
    )


def test_a_host_unit_states_the_scratch_its_compiled_function_needs_and_a_device_unit_states_none(
    built,
):
    """The figure is the one the compiled library exports for the entry (``<entry>_scratch_bytes``), read here from the library
    itself; a device target of the same kind of kernel states no host scratch."""
    description = built.artifacts[0].description
    host = description["targets"]["host"]
    exported = ctypes.c_uint64.in_dll(
        ctypes.CDLL(str(built.library)), f"{host['entry']}_scratch_bytes"
    ).value
    assert (
        description["host_scratch_bytes"]
        == host["facts"]["host_scratch_bytes"]
        == exported
        > 0
    )

    @hawk.kernel
    def doubled(x: Scalar, y: Mutable[Scalar]):
        y = x * 2.0

    emitted = emit_source(doubled, targets=("cuda", "host")).description
    assert "host_scratch_bytes" not in emitted["targets"]["cuda"]["facts"]
