# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A host step needs the interpreter lock to run, so a thread waiting on the graph must not hold it.

The graph replays from one thread while another waits in ``Graph.synchronize``; the step, a Python function, runs while that
thread waits. A wait that kept the lock would never let the step start, so the wait is bounded and a deadlock is a failure.
"""

from __future__ import annotations

import threading
import time

import numpy as np

import hawk
from hawk import Mutable

N = 8
WAIT_S = 10.0


def test_a_thread_waiting_on_a_graph_does_not_keep_a_host_step_from_running():
    hits = []

    @hawk.host_step
    def slow_double(x, y: Mutable):
        time.sleep(0.3)                      # still running when the waiting thread reaches its wait
        hits.append(1)
        y[...] = 2.0 * x

    x, y = np.arange(float(N)), np.zeros(N)
    graph = hawk.Graph().add(slow_double(x=x, y=y)).build()
    waiter = threading.Thread(target=graph.synchronize, daemon=True)
    graph.launch()
    waiter.start()
    waiter.join(WAIT_S)
    assert not waiter.is_alive(), f"deadlock: Graph.synchronize held the interpreter lock for {WAIT_S} s"
    assert hits == [1]
    np.testing.assert_array_equal(y, 2.0 * x)
    graph.close()
