# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A JAX lowering names a recipe with one member for every device JAX lists, and hawk chooses no device.

Each row runs in a child process whose JAX lists two host devices (``--xla_force_host_platform_device_count=2``), so the
rows run on a machine without a card. The value oracle is NumPy's ``x / sum(x)``.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("jax")

CHILD_HEAD = textwrap.dedent(
    """
    import json, sys
    from pathlib import Path
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import numpy as np
    import hawk
    from hawk import Mutable, Scalar
    from hawk.frameworks import jax as hj

    @hawk.kernel
    def share(x: Scalar, y: Mutable[Scalar]):
        y = x / hawk.sum(x)

    builds = Path(sys.argv[1])
    first, second = jax.devices("cpu")
    rng = np.random.default_rng(7)

    def check(y, x, device):
        assert y.devices() == {device}, (y.devices(), device)
        np.testing.assert_allclose(np.asarray(y), x / x.sum(), rtol=1e-12)
    """
)


def child(tmp_path, body: str, *args) -> None:
    """Run ``body`` after the common head in a child process with two host devices; it prints OK when every check held."""
    script = tmp_path / "child.py"
    script.write_text(CHILD_HEAD + textwrap.dedent(body) + '\nprint("OK")\n')
    run = subprocess.run(
        [sys.executable, str(script), str(tmp_path / "build"), *map(str, args)],
        capture_output=True,
        text=True,
        env=dict(
            os.environ,
            JAX_PLATFORMS="cpu",
            XLA_FLAGS="--xla_force_host_platform_device_count=2",
        ),
        timeout=600,
    )
    assert run.returncode == 0 and "OK" in run.stdout, run.stdout + run.stderr


def test_a_recipe_key_names_no_card(tmp_path):
    """Calls on the two devices leave one recipe, whose manifest states the device type and no device."""
    child(
        tmp_path,
        """
        K = hj.function(share, cache_dir=builds)
        for device in (first, second):
            x = rng.uniform(0.5, 3.0, 17)
            check(K(jax.device_put(jnp.asarray(x), device)), x, device)
        assert len(K.level.slots["recipes"]._numbers) == 1
        manifests = list(builds.rglob("*.jax_recipe.json"))
        assert len(manifests) == 1, manifests
        spec = json.loads(manifests[0].read_text())
        assert "device" not in spec and spec["device_type"] == 1, sorted(spec)
        """,
    )


def test_one_jit_function_called_on_host_devices_0_1_0_gives_the_oracle(tmp_path):
    child(
        tmp_path,
        """
        K = hj.function(share, cache_dir=builds)
        f = jax.jit(lambda v: K(v))
        for device in (first, second, first):
            x = rng.uniform(0.5, 3.0, 33)
            check(f(jax.device_put(jnp.asarray(x), device)), x, device)
        """,
    )


def test_a_call_runs_where_its_arrays_are_whatever_jaxs_default_device(tmp_path):
    """JAX's default device is the second while the arrays are on the first."""
    child(
        tmp_path,
        """
        K = hj.function(share, cache_dir=builds)
        x = rng.uniform(0.5, 3.0, 21)
        xs = jax.device_put(jnp.asarray(x), first)
        with jax.default_device(second):
            check(jax.jit(lambda v: K(v))(xs), x, first)
        """,
    )


def test_preload_registers_a_member_for_every_listed_device(tmp_path):
    """A process that never traced the function registers the recipe another process lowered, one member per place of the
    listed devices: the host devices share one place, so one member serves both."""
    child(
        tmp_path,
        """
        K = hj.function(share, cache_dir=builds)
        x = rng.uniform(0.5, 3.0, 9)
        check(K(jax.device_put(jnp.asarray(x), first)), x, first)
        """,
    )
    child(
        tmp_path,
        """
        keys = hj.preload(builds)
        places = {jax.device_put(1.0, d).__dlpack_device__() for d in (first, second)}
        assert len(keys) == 1 and len(places) == 1, (keys, places)
        assert set(hj._LIVE) == {(key, place) for key in keys for place in places}, hj._LIVE
        """,
    )


def test_a_recipe_of_an_earlier_release_is_refused_naming_its_file(tmp_path):
    """A manifest naming one device is the earlier release's: the module is exported again."""
    old = tmp_path / "build" / "k" / f"{1:016x}.jax_recipe.json"
    old.parent.mkdir(parents=True)
    old.write_text('{"device": [1, 0], "key": 1, "kernel": "k"}')
    child(
        tmp_path,
        """
        try:
            hj.preload(builds)
        except hawk.HawkError as refused:
            assert "an earlier release" in str(refused) and "export the module again" in str(refused)
        else:
            raise SystemExit("an earlier release's recipe was registered")
        """,
    )


def test_the_jax_bridge_chooses_no_device():
    """The names that chose one device are gone from the bridge's source."""
    import hawk.frameworks

    source = (Path(hawk.frameworks.__file__).parent / "jax.py").read_text()
    assert re.findall(r'_lowering_device|jax_default_device|\["device"\]', source) == []
