# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
# Offline checks of the Kaggle driver and kernel: the quota answer is the documented `kaggle quota --csv` shape, not a recorded call;
# the release is a canned GitHub document. Nothing here reaches Kaggle or the network.
import json
import pathlib
import subprocess
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import drive  # noqa: E402
import kernel  # noqa: E402
import quota  # noqa: E402

CSV = "resource,used,remaining,total,refreshAt\nGPU,28.50h,1.50h,30.00h,2026-11-09T00:00:00+00:00\nTPU,0.00h,20.00h,20.00h,2026-11-09T00:00:00+00:00\n"


def fake(out, rc=0):
    return lambda *a, **k: subprocess.CompletedProcess(a, rc, out, "")


def test_parse():
    assert quota.parse(CSV) == {"remaining": 1.5, "total": 30.0, "refresh": "2026-11-09T00:00:00+00:00"}
    assert quota.parse("No quota information available") is None
    assert quota.parse("resource,used\nGPU,x\n") is None


def test_check():
    ok, msg = quota.check(3.0, fake(CSV))
    assert not ok and "quota exhausted" in msg and "1.5 h left" in msg
    assert quota.check(1.0, fake(CSV))[0]
    assert quota.check(3.0, fake("", 2))[0]  # old client: no pre-check, launch
    assert quota.check(3.0, fake("garbage"))[0]


def asset(name):
    return {"name": name, "browser_download_url": f"https://example.invalid/{name}"}


def test_wheel_assets_keep_only_this_machines_wheels():
    release = {"tag_name": "v0.8.0.dev3", "assets": [
        asset("raptor_backend-0.8.0.dev3-cp312-abi3-manylinux_2_28_x86_64.whl"),
        asset("raptor_backend-0.8.0.dev3-cp312-abi3-manylinux_2_28_aarch64.whl"),
        asset("raptor_backend-0.8.0.dev3-cp312-abi3-macosx_15_0_arm64.whl"),
        asset("raptor_backend_cuda-0.8.0.dev3-py3-none-manylinux_2_28_x86_64.whl"),
        asset("SHA256SUMS")]}
    assert [n for n, _ in kernel.wheel_assets(release)] == [
        "raptor_backend-0.8.0.dev3-cp312-abi3-manylinux_2_28_x86_64.whl",
        "raptor_backend_cuda-0.8.0.dev3-py3-none-manylinux_2_28_x86_64.whl"]
    with pytest.raises(SystemExit, match="no manylinux/x86_64 wheel"):
        kernel.wheel_assets({"tag_name": "v1", "assets": [asset("SHA256SUMS")]})


@pytest.mark.parametrize("release,message", [
    ({"tag_name": "v0.8.0", "prerelease": False, "draft": False}, "not a pre-release"),
    ({"tag_name": "v0.8.1.dev1", "prerelease": True, "draft": True}, "not a pre-release")])
def test_a_release_is_not_a_prerelease_source(monkeypatch, release, message):
    monkeypatch.setattr(kernel, "read_url", lambda url: json.dumps(release))
    with pytest.raises(SystemExit, match=message):
        kernel.backend_release("v0.8.0")


def test_newest_prerelease_is_the_first_published_one(monkeypatch):
    listing = [{"tag_name": "v0.8.1", "prerelease": False, "draft": False},
               {"tag_name": "v0.8.0.dev5", "prerelease": True, "draft": True},
               {"tag_name": "v0.8.0.dev4", "prerelease": True, "draft": False}]
    monkeypatch.setattr(kernel, "read_url", lambda url: json.dumps(listing))
    assert kernel.backend_release("")["tag_name"] == "v0.8.0.dev4"


def test_companions_read_name_and_ref(monkeypatch):
    monkeypatch.setattr(kernel, "read_url", lambda url: "# pins\naether derisk/ir-shape\n\neagle v0.8.0\n")
    assert kernel.companions("v0.8.0.dev4") == {"aether": "derisk/ir-shape", "eagle": "v0.8.0"}


def test_junit_summary(tmp_path):
    xml = tmp_path / "j.xml"
    xml.write_text('<testsuites><testsuite tests="3" failures="1" errors="0" skipped="1">'
                   '<testcase classname="t.A" name="ok"/><testcase classname="t.A" name="bad"><failure/></testcase>'
                   '<testcase classname="t.A" name="skip"><skipped/></testcase></testsuite></testsuites>')
    assert kernel.junit_summary(xml) == {"tests": 3, "failures": 1, "errors": 0, "skipped": 1, "failed": ["t.A::bad"]}
    assert kernel.junit_summary(tmp_path / "none.xml") is None


def test_cards_stop_by_name_before_any_network_call(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["drive.py", "--cuda", "12", "--mode", "cards"])
    with pytest.raises(SystemExit, match="card script not ported"):
        drive.main()


def test_the_payload_is_the_kernel_with_its_settings_and_its_metadata(tmp_path):
    args = drive.argparse.Namespace(mode="tests", cuda="13", source="prerelease", version="", nb_timeout=900, hawk_ref="main",
                                    aerie_ref="", site_ref="main", run_id="t")
    drive.build(args, "USER", tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["kernel-metadata.json", "kernel.py"]
    assert "EMBEDDED_CONFIG = {'mode': 'tests'" in (tmp_path / "kernel.py").read_text()
