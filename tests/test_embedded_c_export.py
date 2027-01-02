# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``hawk.embedded.export``: the three files, their shape, and the same bytes for the same kernel."""

from __future__ import annotations

import hashlib
import json
import shutil

import _kernels as K
import pytest

import hawk
from hawk.embedded import export, render

SYSTEM_INCLUDES = {"<math.h>", "<stddef.h>", "<stdint.h>", "<stdbool.h>", "<float.h>"}


def test_export_writes_the_source_the_header_and_the_report(tmp_path, cache_dir):
    art = export(K.drag, tmp_path, cache_dir=cache_dir)
    assert sorted(p.name for p in tmp_path.iterdir() if not p.name.startswith(".")) == ["drag.c", "drag.embedded.json", "drag.h"]
    assert (art.c_path, art.h_path, art.report_path) == (tmp_path / "drag.c", tmp_path / "drag.h", tmp_path / "drag.embedded.json")
    assert json.loads(art.report_path.read_text()) == art.report


def test_the_report_states_the_interface_the_header_declares(tmp_path, cache_dir):
    art = export(K.drag, tmp_path, cache_dir=cache_dir)
    rows = {row["field"]: row for row in art.report["interface"]}
    assert rows["mut_out"]["dir"] == "out" and rows["vin_state"]["shape"] == [3] and rows["uni_rho"]["shape"] == []
    header = art.h_path.read_text()
    for field in rows:
        assert field in header
    assert "drag_c(" in header and "HAWK_E_RANGE" in header


def test_the_report_names_the_audit_and_the_check_the_build_ran(tmp_path, cache_dir):
    art = export(K.drag, tmp_path, cache_dir=cache_dir)
    report = art.report
    written = {"c": art.c_path, "h": art.h_path}
    assert report["audit"]["hits"] == []
    assert report["audit"]["sha256"] == {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in written.items()}
    assert report["checks"]["cc"][0]["std"] == "c99" and report["checks"]["cc"][0]["diagnostics"] == 0
    assert report["libm"] == ["sqrt"] and report["budgets"]["ops"]["stores"] == 3


def test_the_source_includes_only_freestanding_headers_and_its_own(tmp_path, cache_dir):
    art = export(K.drag, tmp_path, cache_dir=cache_dir)
    for path in (art.c_path, art.h_path):
        shown = {line.split(None, 1)[1].strip() for line in path.read_text().splitlines() if line.startswith("#include")}
        assert shown <= SYSTEM_INCLUDES | {'"drag.h"'}, shown


def test_a_second_export_of_the_same_kernel_writes_the_same_bytes(tmp_path, cache_dir):
    first = export(K.drag, tmp_path / "a", cache_dir=cache_dir)
    second = export(K.drag, tmp_path / "b", cache_dir=cache_dir)
    for one, other in ((first.c_path, second.c_path), (first.h_path, second.h_path), (first.report_path, second.report_path)):
        assert one.read_bytes() == other.read_bytes()


def test_render_gives_the_texts_export_writes(tmp_path, cache_dir):
    art = export(K.scale, tmp_path, cache_dir=cache_dir)
    text = render(K.scale, cache_dir=cache_dir)
    assert (text.c, text.h, text.report) == (art.c_path.read_text(), art.h_path.read_text(), art.report)


def test_a_c_unit_is_not_among_the_targets_a_default_build_makes():
    assert "embedded-c" in hawk.targets.TARGETS and "embedded-c" not in hawk.targets.DEFAULT_TARGETS
    assert hawk.backends._plan(("embedded-c",))["stored"] is False


def test_emit_source_and_describe_answer_for_the_c_target_without_a_compiler_run():
    emitted = hawk.artifact.emit_source(K.drag, targets=("embedded-c",))
    assert list(emitted.sources) == ["embedded-c"] and emitted.sources["embedded-c"].entry == "drag"
    assert list(hawk.artifact.describe([K.drag], targets=("embedded-c",))) == ["drag"]


def test_the_report_carries_the_old_keys_in_the_old_order(tmp_path, cache_dir):
    from hawk.embedded import export

    report = export(K.drag, tmp_path, cache_dir=cache_dir).report
    keys = ["kernel", "generator", "hawk_version", "walk_digest", "source_digest", "scalar_mode", "profile", "interface", "budgets",
            "indices", "fp_domain", "fp_equality_sites", "int_division_sites", "int_ub_sites", "literal_specials", "libm", "helpers",
            "core", "core_version", "deviations", "unsupported_checked", "audit", "checks"]
    assert list(report) == keys
    assert set(report["budgets"]["ops"]) >= {"arith64", "special64", "loads", "stores", "gathers"}
    assert [c["std"] for c in report["checks"]["cc"]] == ["c99", "c11"]
    assert {d["rule"] for d in report["deviations"]} >= {"misra-c2012-8.7", "misra-c2012-9.3", "misra-c2012-2.3"}


@hawk.kernel
def _rooted(x: hawk.Scalar, y: hawk.Mutable[hawk.Scalar]):
    y = hawk.math.sqrt(x)


def test_a_profile_cap_the_unit_exceeds_is_refused_by_name(tmp_path, cache_dir):
    import pytest

    from hawk.embedded import EmbeddedProfile, export
    from hawk.errors import HawkError

    ok = export(K.drag, tmp_path / "ok", profile=EmbeddedProfile(max_ops=1000, max_stack_bytes=10000), cache_dir=cache_dir)
    assert "max_ops=1000" in ok.report["profile"]
    with pytest.raises(HawkError, match="budget.ops.*max_ops=2"):
        export(K.drag, tmp_path / "ops", profile=EmbeddedProfile(max_ops=2), cache_dir=cache_dir)
    with pytest.raises(HawkError, match="budget.stack"):
        export(K.drag, tmp_path / "stack", profile=EmbeddedProfile(max_stack_bytes=8), cache_dir=cache_dir)
    with pytest.raises(HawkError, match="fp.domain.*sqrt"):
        export(_rooted, tmp_path / "fp", profile=EmbeddedProfile(fp_domain="refuse"), cache_dir=cache_dir)
    with pytest.raises(HawkError, match="max_ops"):
        EmbeddedProfile(max_ops=-1)


def test_require_cppcheck_is_refused_naming_whether_cppcheck_is_on_the_path(tmp_path, cache_dir):
    """The library never runs the MISRA pass, so it refuses ``require_cppcheck``; the reason it gives depends on whether the
    ``PATH`` holds a cppcheck, which ``shutil.which`` answers independently."""
    from hawk.embedded import EmbeddedProfile
    from hawk.errors import HawkError

    said = "the MISRA pass is not wired into this library" if shutil.which("cppcheck") else "cppcheck is not on this machine"
    with pytest.raises(HawkError, match=f"require_cppcheck: {said}"):
        export(K.drag, tmp_path / "cpp", profile=EmbeddedProfile(require_cppcheck=True), cache_dir=cache_dir)


def test_stats_count_the_export_and_a_reset_leaves_the_counts(tmp_path, cache_dir):
    """A reset empties the stored files; the counters count since the process started, so they read as before it."""
    import hawk.artifact as A

    export(K.drag, tmp_path, cache_dir=cache_dir)
    stats = A.cache_stats(cache_dir)["embedded-c"]
    assert stats["misses"] >= 1
    A.reset(cache_dir)
    assert A.cache_stats(cache_dir)["embedded-c"] == stats