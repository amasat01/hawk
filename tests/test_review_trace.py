# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Tracing states what the author wrote, once: an edited definition is never answered from an old trace, a helper's effects
happen once, and a division stays a division.

References are NumPy and the arithmetic the source states."""

from __future__ import annotations

import gc

import numpy as np
import pytest

import hawk
import hawk.math as m
from hawk import Mutable, Scalar, _ir, kernel
from hawk.trace import flow
from hawk.trace.sample_axes import trace_context


def _deployed(source: str, name: str, cache_dir, filename: str = "model.py", **names):
    """The plan of the kernel ``name`` that ``source`` defines under ``filename``, built with ``names`` in scope."""
    scope = flow.exec_source(source, {"Scalar": Scalar, "Mutable": Mutable, "hm": m, **names}, name=filename)
    return hawk.deploy(kernel(scope[name]), targets=("host",), cache_dir=cache_dir)


def _apply(plan, x):
    y = np.zeros_like(x)
    plan(x=x, y=y)
    return y


# --- an edited definition is traced again: every part of the source that the trace reads --------------------------------

X = np.array([4.0, 9.0])


def test_an_edited_constant_under_one_file_name_is_traced_again(cache_dir):
    """The memo of the rewrite was keyed by the code object's id and checked by the byte code, which holds no constant: a
    reloaded definition kept computing the old literal. The definitions are freed between runs so that an id is reused."""
    for constant in ("2.0", "3.0", "5.0", "7.0"):
        plan = _deployed(f"def body(x: Scalar, y: Mutable[Scalar]):\n    y = x * {constant}\n", "body", cache_dir)
        np.testing.assert_array_equal(_apply(plan, X), X * float(constant))
        del plan
        gc.collect()


def test_an_edited_name_under_one_file_name_is_traced_again(cache_dir):
    for call, want in (("hm.sqrt(x)", np.sqrt(X)), ("hm.abs(x)", np.abs(X)), ("hm.sqrt(x)", np.sqrt(X))):
        plan = _deployed(f"def body(x: Scalar, y: Mutable[Scalar]):\n    y = {call}\n", "body", cache_dir)
        np.testing.assert_array_equal(_apply(plan, X), want)
        del plan
        gc.collect()


def test_an_edited_loop_bound_and_branch_are_traced_again(cache_dir):
    template = ("def body(x: Scalar, y: Mutable[Scalar]):\n    t = x\n    for _ in range({n}):\n        t = t + 1.0\n"
                "    if t > {cut}:\n        y = t\n    else:\n        y = -t\n")
    for n, cut in ((2, 5.0), (3, 5.0), (3, 8.0)):
        plan = _deployed(template.format(n=n, cut=cut), "body", cache_dir)
        t = X + n
        np.testing.assert_array_equal(_apply(plan, X), np.where(t > cut, t, -t))
        del plan
        gc.collect()


def test_the_cells_a_definition_closes_over_are_read_when_it_is_traced(cache_dir):
    """The rewrite is a function of the source alone: the same text under two closures keeps two results."""
    source = "def body(x: Scalar, y: Mutable[Scalar]):\n    y = x * scale\n"
    for scale in (2.0, 3.0, 2.0):
        plan = _deployed(source, "body", cache_dir, scale=scale)
        np.testing.assert_array_equal(_apply(plan, X), X * scale)


# --- a helper's effect happens once ------------------------------------------------------------------------------------

SAMPLES = np.array([-2.0, 3.0, 0.5, -0.25])


def _run(traced, cache_dir):
    plan = hawk.deploy(traced, targets=("host",), cache_dir=cache_dir)
    return _apply(plan, SAMPLES)


def test_a_helper_that_appends_before_a_traced_branch_appends_once(cache_dir):
    runs = []

    def helper(v, terms):
        runs.append(1)
        terms.append(v)
        r = -v
        if v > 0.0:
            r = v
        return r

    @kernel
    def accumulates(x: Scalar, y: Mutable[Scalar]):
        terms = []
        a = helper(x, terms)
        y = a + sum(terms)

    np.testing.assert_array_equal(_run(accumulates, cache_dir), np.abs(SAMPLES) + SAMPLES)
    assert len(runs) == 1


def test_a_helper_that_stores_into_a_caller_dict_before_a_traced_branch_stores_once(cache_dir):
    writes = []

    class Tally(dict):
        def update(self, **values):
            writes.extend(values)
            super().update(values)

    def helper(v, out):
        out.update(seen=v)
        r = -v
        if v > 0.0:
            r = v
        return r

    @kernel
    def stores(x: Scalar, y: Mutable[Scalar]):
        out = Tally()
        a = helper(x, out)
        y = a + out["seen"]

    np.testing.assert_array_equal(_run(stores, cache_dir), np.abs(SAMPLES) + SAMPLES)
    assert writes == ["seen"]


def test_a_nested_helper_with_traced_flow_runs_each_level_once(cache_dir):
    runs = []

    def inner(v, terms):
        runs.append("inner")
        terms.append(v)
        r = -v
        if v > 0.0:
            r = v
        return r

    def outer(v, terms):
        runs.append("outer")
        terms.append(v)
        a = inner(v, terms)
        r = a + 1.0
        if a > 1.0:
            r = a
        return r

    @kernel
    def nests(x: Scalar, y: Mutable[Scalar]):
        terms = []
        a = outer(x, terms)
        y = a + sum(terms)

    a = np.abs(SAMPLES)
    np.testing.assert_array_equal(_run(nests, cache_dir), np.where(a > 1.0, a, a + 1.0) + 2.0 * SAMPLES)
    assert sorted(runs) == ["inner", "outer"]


# --- a division by a constant is a division -----------------------------------------------------------------------------

CONSTANTS = (10.0, 0.1, 3.0, 7.0, -0.3, 1e-3)


def _divisions() -> str:
    """One kernel that divides ``x`` by each constant into its own output."""
    outputs = ", ".join(f"y{i}: Mutable[Scalar]" for i in range(len(CONSTANTS)))
    body = "".join(f"    y{i} = x / {c!r}\n" for i, c in enumerate(CONSTANTS))
    return f"def divides(x: Scalar, {outputs}):\n{body}"


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_a_quotient_by_a_constant_equals_numpy_bit_for_bit(cache_dir, dtype):
    scope = flow.exec_source(_divisions(), {"Scalar": Scalar, "Mutable": Mutable}, name="divisions.py")
    plan = hawk.deploy(kernel(scope["divides"]), targets=("host",), cache_dir=cache_dir,
                       precision=np.dtype(dtype).name)
    x = np.random.default_rng(0).uniform(-1e3, 1e3, 4096).astype(dtype)
    got = [np.zeros_like(x) for _ in CONSTANTS]
    plan(x, *got)
    for c, y in zip(CONSTANTS, got):
        np.testing.assert_array_equal(y.view(np.uint8), (x / dtype(c)).view(np.uint8), err_msg=f"x / {c}")


def test_a_real_over_a_constant_is_traced_as_a_division():
    context = _ir.new_context()
    with trace_context(context):
        leaf = hawk.Value(_ir.leaf(context, "vocab_read", "plane_in", "a", _ir.TensorType((), "f64")))
        assert (leaf / 0.4).node.field_text("kind") == "div"
        assert (leaf / 4).node.field_text("kind") == "div"
