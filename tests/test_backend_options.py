# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Backend options: ``options={"<target id>.<key>": value}`` is checked before anything is built, and the old keywords are a
deprecation window onto the same options."""

from __future__ import annotations

import pytest

import hawk
from hawk import HawkError, Mutable, Param, Scalar
from hawk.artifact import build, build_bundle, emit_source


@hawk.kernel
def op_affine(x: Scalar, a: Param, b: Param, y: Mutable[Scalar]):
    y = a * x + b


@hawk.kernel
def op_literals(x: Scalar, a: Param, y: Mutable[Scalar]):
    y = a * x + 0.7071 * x + 1.2345


BAD_OPTIONS = [
    ({"nope.x": 1}, "nope"),
    ({"host.zzz": 1}, r"option \"zzz\" is declared by the target host"),
    ({"bare": 1}, "must be spelled"),
    ({"host.profile": object()}, "not plain data"),
    ({"host.profile": {1, 2}}, "not plain data"),
]


@pytest.mark.parametrize(("options", "why"), BAD_OPTIONS)
def test_a_bad_option_is_refused_by_name_on_every_entry_and_nothing_is_written(
    options, why, tmp_path
):
    """An unknown target, an unknown key, a name without its target and a value that is not plain data are each refused."""
    cache = tmp_path / "cache"
    entries = (
        lambda: build_bundle(
            [op_affine],
            tmp_path / "bundle",
            targets=("host",),
            options=options,
            cache_dir=cache,
        ),
        lambda: build(
            op_affine,
            tmp_path / "single",
            targets=("host",),
            options=options,
            cache_dir=cache,
        ),
        lambda: emit_source(op_affine, targets=("host",), options=options),
        lambda: hawk.deploy(
            op_affine, targets=("host",), options=options, cache_dir=cache
        ),
    )
    for entry in entries:
        with pytest.raises(HawkError, match=why):
            entry()
    assert (
        not cache.exists()
        and not (tmp_path / "bundle").exists()
        and not (tmp_path / "single").exists()
    )


@pytest.mark.parametrize("keyword", ["device_arch", "literal_table", "host_profile", "embedded_profile"])
@pytest.mark.parametrize("entry", [emit_source, build, build_bundle])
def test_a_removed_keyword_is_refused_as_an_unknown_one(entry, keyword, tmp_path):
    """The old spellings of the target options are gone: each is the ordinary unknown-keyword refusal, naming the keyword."""
    args = (op_affine,) if entry is emit_source else (op_affine, tmp_path)
    with pytest.raises(TypeError, match=keyword):
        entry(*args, targets=("host",), **{keyword: "x"})


def test_a_deploy_with_options_is_another_build_and_runs_to_the_same_values(tmp_path):
    """Options given to a deploy reach the build: the build made with a stated profile is not the one made with none, a
    repeat with the same options is the same build, and both run to the NumPy value of the kernel."""
    import numpy as np

    cache = tmp_path / "cache"
    plain = hawk.deploy(op_affine, targets=("host",), cache_dir=cache)
    stated = hawk.deploy(
        op_affine, targets=("host",), cache_dir=cache, options={"host.profile": "native"}
    )
    again = hawk.deploy(
        op_affine, targets=("host",), cache_dir=cache, options={"host.profile": "native"}
    )
    assert stated.kernel.path != plain.kernel.path
    assert again.kernel.path == stated.kernel.path

    x = np.linspace(-1.0, 1.0, 8)
    for plan in (plain, stated):
        np.testing.assert_allclose(np.asarray(plan(x=x, a=2.0, b=0.5)), 2.0 * x + 0.5, rtol=4e-16)
