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


def test_an_old_keyword_gives_the_text_of_its_option_and_warns_naming_the_option():
    """``device_arch=`` and ``literal_table=`` state ``cuda.arch`` and ``cuda.literal_table``; the emitted text is the same,
    and differs from a build without the table."""
    with pytest.warns(DeprecationWarning) as seen:
        old = emit_source(
            op_literals, targets=("cuda",), device_arch="sm_90", literal_table=True
        )
    said = " ".join(str(w.message) for w in seen)
    assert (
        "options={'cuda.arch': ...}" in said
        and "options={'cuda.literal_table': ...}" in said
    )
    new = emit_source(
        op_literals,
        targets=("cuda",),
        options={"cuda.arch": "sm_90", "cuda.literal_table": True},
    )
    plain = emit_source(op_literals, targets=("cuda",), options={"cuda.arch": "sm_90"})
    assert (
        old.sources["cuda"].text
        == new.sources["cuda"].text
        != plain.sources["cuda"].text
    )


def test_an_option_given_both_by_keyword_and_in_options_is_refused_naming_the_option():
    """Two statements of one option cannot both win: the refusal says to use ``options`` only."""
    with pytest.raises(HawkError, match=r"both given: use options\['cuda\.arch'\]"):
        emit_source(
            op_affine,
            targets=("cuda",),
            device_arch="sm_90",
            options={"cuda.arch": "sm_80"},
        )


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
