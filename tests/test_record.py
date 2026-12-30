# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A work folder holds many builds. Each build lands at its own place under the folder the user passes, a kernel name loads
the build that last published it, and a build asked again is answered from the folder without lowering, building or linking.
Every row builds for the host only; each value is held against the same arithmetic written in NumPy."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

import hawk
from hawk import HawkError, Mutable, Scalar, backends, kernel
from hawk.artifact.build import _bundle_of
from conftest import device_image

HOST = ("host",)
N = 8


@kernel
def doubled(x: Scalar, y: Mutable[Scalar]):
    y = 2.0 * x


@kernel
def shifted(x: Scalar, y: Mutable[Scalar]):
    y = x + 3.0


def run_loaded(folder, name: str) -> np.ndarray:
    """The output plane of the kernel ``name`` loaded from ``folder`` and run on ``0, 1, ..., N-1``."""
    x, y = np.arange(N, dtype=np.float64), np.zeros(N)
    hawk.plan(hawk.load(folder, name), hawk.HostSerial).bind(x=x, y=y).launch()
    return y


def test_a_second_kernel_built_into_one_work_folder_leaves_both_loadable_by_name(
    tmp_path, cache_dir
):
    first = hawk.build(doubled, tmp_path, targets=HOST, cache_dir=cache_dir).artifacts[0]
    second = hawk.build(shifted, tmp_path, targets=HOST, cache_dir=cache_dir).artifacts[0]
    x = np.arange(N, dtype=np.float64)
    np.testing.assert_array_equal(run_loaded(tmp_path, "doubled"), 2.0 * x)
    np.testing.assert_array_equal(run_loaded(tmp_path, "shifted"), x + 3.0)
    assert first.directory == second.directory == tmp_path
    assert first.place != second.place
    assert first.library.parent == first.place


def test_a_kernel_rebuilt_under_its_name_with_a_changed_body_loads_the_new_body(
    tmp_path, cache_dir
):
    older = hawk.build(
        doubled, tmp_path, name="scaled", targets=HOST, cache_dir=cache_dir
    ).artifacts[0]
    newer = hawk.build(
        shifted, tmp_path, name="scaled", targets=HOST, cache_dir=cache_dir
    ).artifacts[0]
    x = np.arange(N, dtype=np.float64)
    np.testing.assert_array_equal(run_loaded(tmp_path, "scaled"), x + 3.0)
    # the older build stays, read at its own place
    np.testing.assert_array_equal(run_loaded(older.place, "scaled"), 2.0 * x)
    assert older.place != newer.place


def test_a_repeat_build_into_a_work_folder_makes_no_lower_build_or_link_call(
    tmp_path, cache_dir, monkeypatch
):
    first = hawk.build(doubled, tmp_path, targets=HOST, cache_dir=cache_dir).artifacts[0]
    hawk.build(shifted, tmp_path, targets=HOST, cache_dir=cache_dir)

    def refused(self, *args, **kwargs):
        raise AssertionError(
            f"the {self.name} backend was asked to compile a build the work folder holds"
        )

    for call in ("lower", "merge", "build", "link", "publish"):
        monkeypatch.setattr(backends.Backend, call, refused)
    again = hawk.build(doubled, tmp_path, targets=HOST, cache_dir=cache_dir).artifacts[0]
    assert (again.place, again.library) == (first.place, first.library)


def test_hawk_composes_no_path_under_a_folder():
    """The places under a folder are the backend's: hawk passes the folder and receives each build's place."""
    package = Path(hawk.__file__).parent
    composed = [
        f"{source.relative_to(package)}:{number}"
        for source in sorted(package.rglob("*.py"))
        for number, line in enumerate(source.read_text().splitlines(), 1)
        if re.search(r"/\s*\"(builds|names)\"", line)
    ]
    assert composed == []


@kernel
def offset_scaled(x: Scalar, y: Mutable[Scalar]):
    y = 0.5 * x - 7.0


def test_a_build_states_whether_the_store_answered_it_and_a_repeat_runs_no_compiler(
    tmp_path, monkeypatch
):
    """The reference is what the call did: a kernel this store never held is compiled, its repeat is not."""
    cache = str(tmp_path / "store")
    first = hawk.build(
        [offset_scaled], tmp_path / "out", targets=HOST, cache_dir=cache
    )
    assert first.hit is False and first.artifacts[0].hit is False
    seconds = first.artifacts[0].seconds
    assert list(seconds) == ["host"] and seconds["host"] > 0
    assert first.seconds == {"offset_scaled": seconds}
    # the compiler said nothing of this plain kernel: the text is empty, not absent
    assert first.artifacts[0].complaint == {"host": ""}
    assert first.complaint == {"offset_scaled": {"host": ""}}

    def compiled(self, *args, **kwargs):
        raise AssertionError(
            f"the {self.name} backend ran a compiler for a stored build"
        )

    monkeypatch.setattr(backends.Backend, "build", compiled)
    again = hawk.build(
        [offset_scaled], tmp_path / "out", targets=HOST, cache_dir=cache
    )
    assert again.hit is True and again.artifacts[0].hit is True
    # a repeat states the facts of the build that made the place
    assert again.seconds == first.seconds and again.complaint == first.complaint
    assert hawk.artifact.read_published(tmp_path / "out", key=first.key).hit is True


#: The refusal of a unit whose build record states no device image, whatever the reason.
NO_IMAGE = (
    r"kernel '{name}': its stored build states no device image file: none of its targets makes one, or the build was "
    r"stored before builds stated their images and must be built again: empty the store with "
    r"hawk\.artifact\.reset\(cache_dir\) and build again"
)


def test_a_host_unit_states_no_device_image_and_asking_for_one_is_refused_by_name(tmp_path, cache_dir):
    """A host target makes a library and no device image, so its build record names no image file for the unit."""
    bundle = hawk.build(doubled, tmp_path, targets=HOST, cache_dir=cache_dir)
    assert bundle.artifacts[0].image is None
    with pytest.raises(AssertionError, match=NO_IMAGE.format(name="doubled")):
        device_image(bundle, "doubled")


def _record(tmp_path, units) -> dict:
    """A published record of a build in ``tmp_path`` with ``units`` (name, the targets it was built for, its image file or
    ``None``), as the store writes one: a unit with an image states its file, any other states none."""
    return {
        "place": str(tmp_path),
        "library": "units",
        "key": "0" * 64,
        "units": [
            {"name": name, "description": {"targets": {target: {} for target in targets}}}
            | ({"image_file": image} if image else {})
            for name, targets, image in units
        ],
    }


def test_each_unit_of_a_build_states_its_own_device_image(tmp_path):
    record = _record(
        tmp_path,
        [("a", ("cuda",), "a.cubin"), ("b", ("cuda",), "b.cubin"), ("c", ("host",), None)],
    )
    bundle = _bundle_of(tmp_path, record)
    assert [art.image for art in bundle.artifacts] == [tmp_path / "a.cubin", tmp_path / "b.cubin", None]


def test_a_device_unit_whose_record_states_no_image_is_refused_naming_the_kernel_and_the_way_out(tmp_path):
    bundle = _bundle_of(tmp_path, _record(tmp_path, [("stale", ("cuda",), None)]))
    with pytest.raises(AssertionError, match=NO_IMAGE.format(name="stale")):
        device_image(bundle, "stale")


def test_the_entries_of_an_artifact_and_the_entry_record_are_refused_naming_where_their_facts_are(
    tmp_path, cache_dir
):
    built = hawk.build(doubled, tmp_path, targets=HOST, cache_dir=cache_dir).artifacts[0]
    with pytest.raises(
        HawkError,
        match=r"Artifact\.entries is gone: .*Artifact\.hit.*Artifact\.seconds.*Artifact\.complaint",
    ):
        built.entries
    with pytest.raises(
        HawkError,
        match=r"hawk\.artifact\.Entry is gone: .*Artifact\.hit.*Artifact\.seconds.*Artifact\.complaint",
    ):
        hawk.artifact.Entry
    with pytest.raises(HawkError, match=r"hawk\.artifact\.Entry is gone"):
        # what `from hawk.artifact import Entry` runs, written as a call: the scan of the tests' imports reads statements
        __import__("hawk.artifact", fromlist=["Entry"])


def test_a_compiler_warning_comes_back_as_the_complaint_of_its_target(tmp_path):
    """Redefining the builtin macro ``__DATE__`` is a warning every C++ compiler gives, so the compile of any kernel
    complains, deterministically, naming the macro."""
    built = hawk.build(
        doubled,
        tmp_path,
        targets=HOST,
        cache_dir=str(tmp_path / "store"),
        defines=("__DATE__=0",),
    ).artifacts[0]
    assert "__DATE__" in built.complaint["host"]
    assert len(built.complaint["host"]) <= 4000
