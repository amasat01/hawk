# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A host kernel whose function keeps large stack arrays runs on any thread that launches it.

The forward derivative of a stepping kernel over 8 fused steps keeps one row of each wide value per lane of its tile on the
function's stack: at a state of 768 doubles that is 384 kB, most of a small thread's stack. The host backend starts its workers
with a stack it states, and a launch from a thread short of stack hands its tiles to them. Each case runs in its own Python process,
so a thread that runs out of stack is a return code, never the end of the test session. Oracle: the serial plan of the same
kernel launched on the process's main thread; the same compiled function runs every sample, so the values are equal bit for bit.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys

import numpy as np
import pytest

import hawk
from hawk import Mutable, Scalar, Terminated, Vector
from hawk.backends import found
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
    """The same on two states of ``width`` doubles that read each other."""

    def step(
        a: Scalar,
        g0: Vector[width],
        g1: Vector[width],
        terminated: Terminated,
        c: Mutable[Scalar],
        s0: Mutable[Vector[width]],
        s1: Mutable[Vector[width]],
    ):
        s0 = s0 * 0.5 + a * g0 + s1 * 0.25
        s1 = s1 * 0.5 + a * g1 + s0 * 0.25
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
    """A state of 768 doubles: about 384 kB of stack arrays, most of a small thread's stack."""
    return _build(_tangent(768), tmp_path_factory.mktemp("host_stack"), cache_dir)


@pytest.mark.parametrize(
    "case",
    ["main_team", "small_thread_team", "small_thread_serial"],
    ids=[
        "a team plan from the main thread",
        "a team plan from a small thread",
        "a serial plan from a small thread",
    ],
)
def test_a_kernel_with_large_stack_arrays_runs_from_any_thread_and_equals_the_serial_run(
    built, case, tmp_path
):
    _assert_equal_to_serial(built, 768, 1, case, tmp_path)


@pytest.mark.parametrize("width", [1024, 2048])
def test_a_team_plan_whose_rows_pass_a_default_thread_stack_runs_on_the_workers_and_equals_the_serial_run(
    width, tmp_path, cache_dir
):
    """Rows of 0.75 and 1.5 MB per function at the host's own tile: past a platform's default thread stack, within the one the
    backend starts its workers with."""
    _assert_equal_to_serial(
        _build(_tangent(width), tmp_path / "bundle", cache_dir),
        width,
        1,
        "main_team",
        tmp_path,
    )


def test_a_kernel_whose_rows_pass_the_stack_at_the_tile_it_would_choose_runs_at_a_lower_tile_and_equals_the_serial_run(
    tmp_path, cache_dir
):
    """Two coupled states of 256 doubles take about 18 kB per sample of the tile, so the tile the build would choose for them
    passes the stack figure the backend states; the build lowers it and the run gives the serial values."""
    _assert_equal_to_serial(
        _build(_coupled_tangent(256), tmp_path / "bundle", cache_dir),
        256,
        2,
        "main_team",
        tmp_path,
    )


def test_a_kernel_too_wide_for_the_stack_even_at_the_smallest_tile_is_refused_naming_its_largest_arrays_and_the_way_out(
    tmp_path, cache_dir
):
    """4096 doubles is the narrowest power of two whose rows pass the stack figure at the smallest tile the build may run
    (2048 builds); the refusal names that tile, the bytes it would take, the largest arrays and what to change."""
    stated = _stated_stack_bytes()
    with pytest.raises(hawk.HawkError) as refused:
        _build(_tangent(4096), tmp_path / "bundle", cache_dir)
    sentence = str(refused.value)
    assert re.search(
        r"take \d+ bytes at the smallest (interchange )?tile of \d+ samples", sentence
    ), sentence
    assert f"past the {stated} bytes one thread's stack allows a body" in sentence, (
        sentence
    )
    assert "(largest: " in sentence, sentence
    assert (
        "fewer or narrower state vectors, fewer steps fused per launch, or a narrower element type bring it under"
        in (sentence)
    ), sentence


def _stated_stack_bytes():
    """The stack figure the host backend states in its build facts."""
    backend = next(b for b in found().values() if "host" in b.targets)
    return json.loads((backend.folder / "facts" / "build.json").read_text())["form"][
        "host_stack_bytes"
    ]


def test_every_host_unit_states_the_stack_figure_of_the_backend_that_built_it(built):
    description = built.artifacts[0].description
    assert (
        description["targets"]["host"]["facts"]["host_stack_bytes"]
        == _stated_stack_bytes()
    )
