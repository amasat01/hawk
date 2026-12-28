# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
"""Three mechanisms that must not depend on history or on another target: the unit key (import order), least squares inside a loop body, and each target's own least-squares method."""
import pathlib

import numpy as np
import pytest

import hawk
import hawk.math as m
from hawk import Matrix, Mutable, Vector, _ir, kernel

HERE = pathlib.Path(__file__).resolve().parent
SAMPLES = 8





def _run(bundle, name, **planes):
    art = next(a for a in bundle.artifacts if a.name == name)
    hawk.run(hawk.load(bundle.directory, name, art.description), **planes)


@kernel
def gn_loop(J: Matrix[4, 3], r: Vector[4], x: Mutable[Vector[3]]):
    acc = 0.0 * m.lstsq(J, r)[0]
    for _k in range(3):
        dx, _ = m.lstsq(J, r - J @ acc)
        acc = acc + 0.5 * dx
    x = acc




def test_lstsq_above_32_unknowns_in_a_loop_body_is_refused_naming_the_kernel_the_size_the_limit_and_the_way_out(
        tmp_path, cache_dir):
    """A least-squares solve a loop reads is factored by one sample up to 32 in each direction; above that the refusal names
    the kernel, the matrix's size, the limit and what to do instead."""
    from hawk.errors import HawkError

    @kernel
    def wide(J: Matrix[36, 34], r: Vector[36], x: Mutable[Vector[34]]):
        acc = 0.0 * m.lstsq(J, r)[0]
        for _k in range(2):
            dx, _ = m.lstsq(J, r - J @ acc)
            acc = acc + 0.5 * dx
        x = acc

    with pytest.raises(HawkError, match=r"refuses 'wide': a least-squares solve or QR over a 36 x 34 matrix") as refused:
        hawk.build([wide], tmp_path / "wide", targets=("host",), cache_dir=cache_dir)
    sentence = str(refused.value)
    assert "more than the 32 a step factors" in sentence, sentence
    assert "solve it before the steps, or use a smaller matrix" in sentence, sentence


@pytest.mark.parametrize("k,rows,cols,trips", [(gn_loop, 4, 3, 3)])
def test_lstsq_in_a_loop_body_runs_against_numpy(tmp_path, cache_dir, k, rows, cols, trips):

    assert cols <= 32          # the normal equations: one sample factors it
    assert any(n.field_text("kind") == "lstsq" for n in _ir.walk_order(k.walk))                      # one lstsq node in the traced IR
    rng = np.random.default_rng(5)
    J = rng.standard_normal((SAMPLES, rows, cols)) + 3 * np.eye(rows, cols)
    r = rng.standard_normal((SAMPLES, rows))
    pl = lambda a: np.ascontiguousarray(a.reshape(SAMPLES, -1).T)
    x = np.zeros((cols, SAMPLES))
    bundle = hawk.build([k], tmp_path / k.name, targets=("host",), cache_dir=cache_dir)
    _run(bundle, k.name, J=pl(J), r=pl(r), x=x)
    for sample in range(SAMPLES):
        acc = np.zeros(cols)
        for _ in range(trips):
            acc = acc + 0.5 * np.linalg.lstsq(J[sample], r[sample] - J[sample] @ acc, rcond=None)[0]
        np.testing.assert_allclose(x[:, sample], acc, rtol=1e-9, atol=1e-11)
