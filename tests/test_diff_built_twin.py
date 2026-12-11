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
import pytest

FILES = (
    "test_diff_cross_sample", "test_diff_dispatch_table_vjp", "test_diff_element_fills", "test_diff_finite_differences",
    "test_diff_linalg", "test_diff_loop_dispatch_gather", "test_diff_nested_early_exit", "test_diff_nested_loops",
    "test_diff_rays", "test_diff_second_order_loops", "test_diff_terminated",
)
#: ``{file::row id: what the built kernel does instead}`` of the rows that find a defect. Each is a finding, not a tolerance.
FINDINGS: dict[str, str] = {
    "test_diff_element_fills::test_a_nested_index_fill": (
        "the built forward derivative is 0 in every element where the interpreter gives 0.24 ... 0.48 (the reverse derivative "
        "and the primal match): with a plane read at an index of both loop indices of two nested loops, "
        "`out[3 * i + d] = x[3 * i + d] * g`, the written text stores the tangent but the host build with the lane interchange "
        "(HAWK_HOST_INTERCHANGE=1, rs/writers/src/lanes/host_interchange.rs) returns 0 at -O3 with loop unrolling; "
        "the same text is right at -O0 and -O1, at -O3 with -fno-unroll-loops, and without the interchange"
    ),
}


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
