# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A loop that changes a parameter every iteration with ``Graph.update``: each replay reads the value just set.

The oracle is the closed form ``y = a * x + b`` at that iteration's ``a``, held for 100 iterations of one built graph.
"""

from __future__ import annotations

import numpy as np

import hawk
from hawk import Mutable, Param, Scalar

N = 256
ITERATIONS = 100


@hawk.kernel
def axpb(x: Scalar, a: Param, b: Param, y: Mutable[Scalar]):
    y = a * x + b


def test_one_built_graph_follows_a_parameter_updated_every_iteration(place):
    x_host = np.linspace(-1.2, 1.2, N)
    x, y = place.array(x_host), place.zeros(N)
    graph = hawk.Graph().add(hawk.deploy(axpb).bind(x=x, a=0.0, b=0.25, y=y)).build()
    for i in range(ITERATIONS):
        a = 0.3 + 0.01 * i
        graph.update(a=a).launch()
        graph.synchronize()
        np.testing.assert_allclose(place.host(y), a * x_host + 0.25, rtol=1e-14, atol=1e-15)  # atol: a few ulp of the terms, where the sum cancels
    graph.close()
