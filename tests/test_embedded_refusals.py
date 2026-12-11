# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""What the C target does not write is refused by name, and a machine with no c backend says so at every door."""

from __future__ import annotations


import _kernels as K
import pytest

import hawk
import hawk.artifact
from hawk.embedded import export
from hawk.errors import HawkError


@hawk.kernel
def _segmented(k: hawk.Index, b0: hawk.Scalar, b1: hawk.Scalar, y: hawk.Mutable[hawk.Scalar]):
    y = hawk.math.dispatch(k, [b0, b1], strategy="segmented")


def test_a_segmented_dispatch_is_refused_naming_the_bundle_it_needs(tmp_path, cache_dir):
    with pytest.raises(HawkError, match="carries a segmented dispatch"):
        export(_segmented, tmp_path, cache_dir=cache_dir)


def test_a_refused_kernel_leaves_no_file_behind(tmp_path, cache_dir):
    with pytest.raises(HawkError):
        export(_segmented, tmp_path / "out", cache_dir=cache_dir)
    assert not (tmp_path / "out").exists()


def test_the_old_embedded_profile_keyword_is_refused_naming_the_new_call(tmp_path, cache_dir):
    from hawk.embedded import EmbeddedProfile

    with pytest.raises(HawkError, match=r"embedded_profile= is not a keyword.*profile=EmbeddedProfile"):
        hawk.build([K.drag], tmp_path, targets=("embedded-c",), cache_dir=cache_dir, embedded_profile=EmbeddedProfile(max_ops=1))


def test_a_level_the_backend_does_not_list_is_refused_by_name(tmp_path, cache_dir):
    with pytest.raises(HawkError, match="O9"):
        export(K.drag, tmp_path, opt_level="O9", cache_dir=cache_dir)


@pytest.fixture
def without_the_c_backend(monkeypatch):
    """The search list with the c backend's folder taken out, whether a distribution or the variable declared it."""
    declared = hawk.backends._declared_folders()
    kept = [folder for folder in declared if folder.name != "aerie_embedded_c"]
    assert len(kept) < len(declared), "the c backend is in the search list before it is taken out"
    monkeypatch.setattr(hawk.backends, "_declared_folders", lambda: kept)
    hawk.backends.forget()
    yield
    monkeypatch.undo()
    hawk.backends.forget()


@pytest.mark.parametrize("door", ["export", "build", "build_bundle"])
def test_every_door_says_no_backend_serves_c_when_the_library_is_absent(door, without_the_c_backend, tmp_path, cache_dir):
    calls = {
        "export": lambda: export(K.drag, tmp_path / "e", cache_dir=cache_dir),
        "build": lambda: hawk.artifact.build(K.drag, tmp_path / "b", targets=("host", "embedded-c"), cache_dir=cache_dir),
        "build_bundle": lambda: hawk.build([K.drag], tmp_path / "u", targets=("embedded-c",), cache_dir=cache_dir),
    }
    with pytest.raises(HawkError, match="embedded"):
        calls[door]()


def test_the_old_word_c_is_refused_naming_the_new_one(tmp_path, cache_dir):
    with pytest.raises(HawkError, match='write targets=\\("embedded-c",\\)'):
        hawk.build([K.drag], tmp_path, targets=("c",), cache_dir=cache_dir)
    with pytest.raises(HawkError, match='"embedded-c.<key>"'):
        export(K.drag, tmp_path, options={"c.profile": None}, cache_dir=cache_dir)


def test_an_option_the_c_backend_does_not_declare_is_refused_by_name(tmp_path, cache_dir):
    with pytest.raises(HawkError, match=r'the option "opt_level" .*its options are \["profile"\]'):
        export(K.drag, tmp_path, options={"embedded-c.opt_level": "x"}, cache_dir=cache_dir)


@hawk.kernel
def _once(x: hawk.Scalar, f: hawk.Mutable[hawk.Scalar]):
    f = hawk.sum(x) + 1.0


def test_a_value_stored_once_per_run_is_refused_naming_what_to_do_instead(tmp_path, cache_dir):
    with pytest.raises(HawkError, match=r"stores a per-run value once.*commit the value in the caller after the fold"):
        export(_once, tmp_path, cache_dir=cache_dir)
