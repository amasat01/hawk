# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Random draws on the C target are the host build's bits: the same counter-based generator, written as C functions.

The unit is compared with hawk's host build byte for byte; the uniform is also held to its range and mean, which a wrong generator
cannot meet.
"""

from __future__ import annotations

import _embedded as E
import _oracle as O
import numpy as np

import hawk
from hawk import Index, Mutable
from hawk import math as hm
from hawk.embedded import export

N = 257


@hawk.kernel
def draws(seed: Index, counter: Index, u: Mutable[hawk.Scalar], g: Mutable[hawk.Scalar]):
    u = hm.random.uniform(seed, counter)
    g = hm.random.normal(seed, counter)


def test_uniform_and_normal_draws_are_the_host_builds_bytes(tmp_path, cache_dir):
    mode = "float64"  # the integer planes of the seed and counter are held as reals, exact to 2^53 only in this mode
    rng = np.random.default_rng(41)
    seed, counter = rng.integers(0, 2**31 - 1, size=N).astype(np.int32), rng.integers(0, 50, size=N).astype(np.int32)
    art = export(draws, tmp_path / "c", precision=mode, cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, psc_seed=seed, psc_counter=counter)
    hawk.build([draws], tmp_path / "h", targets=("host",), precision=mode, options={"host.profile": "native"}, cache_dir=cache_dir)
    g, u = O.run(tmp_path / "h", "draws", N, seed=seed, counter=counter)
    assert status == 0
    assert held["mut_u"].tobytes() == np.asarray(u).tobytes() and held["mut_g"].tobytes() == np.asarray(g).tobytes()
    assert 0.0 < held["mut_u"].min() and held["mut_u"].max() < 1.0 and abs(held["mut_u"].mean() - 0.5) < 0.1


@hawk.kernel
def uniform_only(seed: Index, u: Mutable[hawk.Scalar]):
    u = hm.random.uniform(seed, 3)


def test_a_unit_drawing_only_uniforms_writes_only_the_uniform_function(tmp_path, cache_dir):
    export(uniform_only, tmp_path / "c", cache_dir=cache_dir)
    text = "".join(p.read_text() for p in (tmp_path / "c").rglob("*.c"))
    assert "hawk_uniform01" in text and "hawk_standard_normal" not in text
