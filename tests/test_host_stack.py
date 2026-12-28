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
import subprocess
import sys

import numpy as np
import pytest

import hawk
from hawk import Mutable, Scalar, Terminated, Vector
from hawk.backends import found
from hawk.diff import step_jvp

WIDTH = 768  # the widest state the backend builds into one host function within its stack figure
SAMPLES = (
    2048  # enough that a team plan of 8 threads shares the samples among its workers
)
SMALL_STACK = 512 * 1024  # a thread's stack as a platform gives it by default


def step(
    a: Scalar,
    g: Vector[WIDTH],
    terminated: Terminated,
    c: Mutable[Scalar],
    s: Mutable[Vector[WIDTH]],
):
    s = s * 0.5 + a * g
    cn = c + 1.0
    c = cn
    terminated = cn >= 8.0


TANGENT = hawk.steps(step_jvp(hawk.kernel(step, steps=1), wrt=("a",)), 8)

#: The child process: it loads the built kernel, launches it as the case says and saves the state and its tangent.
CHILD = """
import sys, threading
import numpy as np
import hawk

directory, name, case, out, small = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
width, samples = int(sys.argv[6]), int(sys.argv[7])
rng = np.random.default_rng(3)
planes = dict(
    a=rng.uniform(0.0, 1.0, samples), g=rng.uniform(0.0, 1.0, (width, samples)), dot_a=np.ones(samples),
    c=np.zeros(samples), dot_c=np.zeros(samples), terminated=np.zeros(samples, bool),
    s=np.zeros((width, samples)), dot_s=np.zeros((width, samples)),
)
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
np.savez(out, s=planes["s"], dot_s=planes["dot_s"])
"""


@pytest.fixture(scope="module")
def built(tmp_path_factory, cache_dir):
    """The derivative built for the host once."""
    return hawk.build(
        [TANGENT],
        tmp_path_factory.mktemp("host_stack"),
        targets=("host",),
        cache_dir=cache_dir,
    )


def _launched(built, case, folder):
    """The state and its tangent after a launch of ``case`` in a process of its own; the process must end with 0."""
    out = folder / f"{case}.npz"
    ran = subprocess.run(
        [
            sys.executable,
            "-c",
            CHILD,
            str(built.directory),
            TANGENT.name,
            case,
            str(out),
            str(SMALL_STACK),
            str(WIDTH),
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
        return {name: saved[name] for name in saved.files}


@pytest.fixture(scope="module")
def serial(built, tmp_path_factory):
    """The oracle: the serial plan launched on the main thread."""
    return _launched(built, "main_serial", tmp_path_factory.mktemp("serial"))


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
    built, serial, case, tmp_path
):
    got = _launched(built, case, tmp_path)
    for name, want in serial.items():
        assert np.array_equal(got[name], want), (
            f"{case}: {name} differs from the serial run on the main thread"
        )


def test_every_host_unit_states_the_stack_figure_of_the_backend_that_built_it(built):
    backend = next(b for b in found().values() if "host" in b.targets)
    stated = json.loads((backend.folder / "facts" / "build.json").read_text())["form"][
        "host_stack_bytes"
    ]
    description = next(a.description for a in built.artifacts if a.name == TANGENT.name)
    assert description["targets"]["host"]["facts"]["host_stack_bytes"] == stated
