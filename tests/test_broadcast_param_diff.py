# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The derivative of a BROADCAST parameter (``Param[Vector[W]]``, ``Param[Matrix[R,C]]``):
its cells are one ``lookup`` plane read at constant cell indices (a ``Table`` read), so
the reverse pass scatter-adds the gradient of every sample into ``bar_<name>`` and the forward pass reads ONE tangent plane
shared by all samples."""

from __future__ import annotations

import numpy as np
from _eval import evaluate

from hawk.diff import jvp, vjp
from hawk import _ir

F64 = _ir.TensorType((), "f64")
I32 = _ir.TensorType((), "i32")
SAMPLES = 5
H = 1e-6


def _primal():
    """``y = w[0] * x + w[1] * x * x`` over per-sample ``x`` and ONE two-cell ``w``."""
    context = _ir.new_context()
    x = _ir.leaf(context, "vocab_read", "plane_in", "x", F64)
    w = _ir.leaf(context, "table_read", "lookup", "w", F64)
    w0, w1 = (_ir.make_node("At", F64, [w, _ir.const(context, k, I32)]) for k in (0, 1))
    y = _ir.make(
        "add",
        (_ir.make("mul", (w0, x)), _ir.make("mul", (w1, _ir.make("mul", (x, x))))),
    )
    return (_ir.make_node("Assign", F64, [y], name="y"),)


def test_the_reverse_pass_sums_a_broadcast_parameter_over_the_samples():
    sinks = _primal()
    x = np.linspace(0.5, 2.0, SAMPLES)
    w = np.array([1.5, -0.7])
    cot = np.linspace(1.0, 2.0, SAMPLES)
    derived = vjp(sinks)
    # one sample at a time, each scatter-adding into the ONE shared plane
    got = sum(
        evaluate(derived, {"x": x[i], "w": w, "bar_y": cot[i]}, samples=2)["bar_w"]
        for i in range(SAMPLES)
    )

    def y(wv):
        return wv[0] * x + wv[1] * x * x

    expect = np.zeros(2)
    for k in range(2):
        up, dn = w.copy(), w.copy()
        up[k] += H
        dn[k] -= H
        expect[k] = np.sum(cot * (y(up) - y(dn)) / (2 * H))
    assert np.allclose(got[:2], expect, rtol=1e-6, atol=1e-8), f"{got} vs {expect}"
    assert np.allclose(got[:2], [np.sum(cot * x), np.sum(cot * x * x)])


def test_the_forward_pass_reads_one_tangent_plane_for_all_samples():
    sinks = _primal()
    x = np.linspace(0.5, 2.0, SAMPLES)
    w = np.array([1.5, -0.7])
    tangent = np.array([0.3, 1.1])
    derived = jvp(sinks)
    got = np.array(
        [
            evaluate(
                derived, {"x": x[i], "w": w, "dot_w": tangent, "dot_x": 0.0}, samples=2
            )["dot_y"]
            for i in range(SAMPLES)
        ]
    )
    expect = tangent[0] * x + tangent[1] * x * x
    assert np.allclose(got, expect, rtol=1e-12)
