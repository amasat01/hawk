# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A module lowered in one process runs in another after :func:`hawk.frameworks.jax.preload`.

The first process exports the lowered function; the second loads the exported module, finds that it cannot run, preloads the
build folder and then runs it. The oracle is the closed form of the kernel.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("jax")
pytest.importorskip("flatbuffers", reason="jax.export serialization needs flatbuffers")

CHILD = textwrap.dedent(
    """
    import sys
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import numpy as np
    import hawk
    from hawk import Mutable, Param, Terminated, Vector
    from hawk.math import dot, sqrt
    from hawk.frameworks import jax as hj

    @hawk.kernel
    def drag(v: Vector[3], cd: Param, terminated: Terminated, a: Mutable[Vector[3]]):
        a = -cd * sqrt(dot(v, v)) * v

    builds, what, blob = sys.argv[1:4]
    v, cd, t = jnp.ones((3, 4)), jnp.asarray([0.5]), jnp.zeros(4, bool)
    want = -0.5 * np.sqrt(3.0)
    if what == "export":
        K = hj.function(drag, cache_dir=builds)
        f = jax.jit(lambda v, cd, t: K(v, cd, t))
        checks = [jax.export.DisabledSafetyCheck.custom_call(hj.TARGET)]
        open(blob, "wb").write(jax.export.export(f, disabled_checks=checks)(v, cd, t).serialize())
    else:
        exported = jax.export.deserialize(bytearray(open(blob, "rb").read()))
        try:
            exported.call(v, cd, t).block_until_ready()
        except Exception:
            pass
        else:
            raise SystemExit("ran before preload")
        assert hj.preload(builds)
        assert np.allclose(exported.call(v, cd, t), want)
    print("OK")
    """
)


def child(tmp_path, *args):
    script = tmp_path / "child.py"
    script.write_text(CHILD)
    run = subprocess.run(
        [sys.executable, str(script), *map(str, args)],
        capture_output=True,
        text=True,
        env=dict(os.environ, JAX_PLATFORMS="cpu"),
        timeout=600,
    )
    assert run.returncode == 0 and "OK" in run.stdout, run.stdout + run.stderr


def test_an_exported_module_runs_after_preload(tmp_path):
    builds, blob = tmp_path / "build", tmp_path / "drag.exported"
    child(tmp_path, builds, "export", blob)
    child(tmp_path, builds, "load", blob)
