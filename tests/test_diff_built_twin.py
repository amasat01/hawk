# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Every derivative row that only interprets its kernels runs again with the kernels built.

For each file of ``FILES`` a class holds its rows as they are, with ``_eval.evaluate`` replaced by
:func:`_built.twinned`: every sink set a row evaluates is also built and called the way a user calls it, and the built
value must equal the interpreter's (see ``_built`` for the bound). The rows, their inputs and their fixtures are the
files' own; nothing is copied.
"""

from __future__ import annotations

import functools
import importlib
import inspect

import _built
import numpy as np
import pytest
from test_diff_element_fills import nested_index

from hawk.diff import jvp

FILES = (
    "test_diff_cross_sample", "test_diff_dispatch_table_vjp", "test_diff_element_fills", "test_diff_finite_differences",
    "test_diff_linalg", "test_diff_loop_dispatch_gather", "test_diff_nested_early_exit", "test_diff_nested_loops",
    "test_diff_rays", "test_diff_second_order_loops", "test_diff_terminated",
)
#: ``{file::row id: what the built kernel does instead}`` of the rows that find a defect. Each is a finding, not a tolerance.
FINDINGS: dict[str, str] = {}


def _twin_class(file: str) -> type:
    """A class holding the rows of ``file``, each run with the interpreter of that file twinned by a build."""
    source = importlib.import_module(file)

    @pytest.fixture(autouse=True)
    def twin(self, request, monkeypatch):
        if finding := FINDINGS.get(f"{file}::{request.node.name}"):
            request.applymarker(pytest.mark.xfail(strict=True, reason=finding))
        monkeypatch.setattr(source, "evaluate", _built.twinned(source.evaluate))

    #: the fixtures the file defines for itself; a row that takes one builds its kernels through it already
    fixtures = {n for n, v in vars(source).items() if type(v).__name__ == "FixtureFunctionDefinition"}
    rows = {"twin": twin}
    for name, row in inspect.getmembers(source, inspect.isfunction):
        if name.startswith("test_") and row.__module__ == source.__name__ and not set(inspect.signature(row).parameters) & fixtures:
            copy = functools.wraps(row)(lambda *a, _row=row, **k: _row(*a, **k))
            rows[name] = staticmethod(copy)
    return type("Test" + file.removeprefix("test_").title().replace("_", ""), (), rows)


for _file in FILES:
    globals()["Test" + _file.removeprefix("test_").title().replace("_", "")] = _twin_class(_file)


def test_the_built_forward_derivative_of_a_nested_index_fill_matches_central_differences():
    """The tangent of a plane filled at an index of two loop indices, built and called, against central differences of the
    built primal in the same direction. The kernel is bilinear in ``(x, g)``, so the second-order term cancels and the
    difference is exact up to rounding: each of the two primal values is off by at most four roundings of the largest
    magnitude met, and the quotient divides the pair's gap by ``2 h``."""
    step = 1e-6
    env = {"x": np.linspace(-0.3, 0.5, 6), "g": 1.1, "terminated": False}
    direction = {"x": np.full(6, 0.3), "g": 0.3}

    def primal(shift: float) -> np.ndarray:
        moved = {name: np.asarray(env[name], dtype=float) + shift * direction[name] for name in direction}
        return np.ravel(_built.run(_built.kernel_of(nested_index.sinks), {**env, **moved}, {"out": np.zeros(6)})["out"])

    tangent = jvp(nested_index, wrt=("x", "g"))
    given = {"dot_x": direction["x"], "dot_g": direction["g"]}
    built = _built.run(_built.kernel_of(tangent), {**env, **given}, {"dot_out": np.zeros(6), "out": np.zeros(6)})
    low, high = primal(-step), primal(step)
    largest = max(np.max(np.abs(low)), np.max(np.abs(high)), np.max(np.abs(env["x"])), env["g"])
    bound = 4 * _built.EPS * largest / step
    np.testing.assert_allclose(np.ravel(built["dot_out"]), (high - low) / (2 * step), rtol=0, atol=bound)
