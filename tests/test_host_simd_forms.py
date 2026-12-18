# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The host entry of a sample-local kernel is the vectorised form, read from its source text and its compiled object.

``test_host_simd.py`` pins the values of the vectorised build. These rows pin what the build looks like: the written loop is the
form a vectoriser accepts (a no-dependence pragma, an offset-typed index, a lane-wide guard), the compiled entry holds packed
float64 arithmetic, and that holds for the loop an active-set map takes too.

The disassembler is the independent reference: a count of packed float64 instructions in the entry's own symbol, in the
spelling of the ISA the object was built for (a scalar entry has none). Whether the build is promised a vector loop is the
unit's own choice (its ``HAWK_HOST_LANE_GUARDS`` macro: the lane-guarded loop is the form every compiler vectorises, the plain
guarded loop is left to the compiler), so the count is asked for exactly when the compiler, on the command line that built the
unit, resolves that macro to 1.
"""

from __future__ import annotations

import json
import platform
import re
import subprocess
import sys
from pathlib import Path

import pytest
from test_host_simd import ACTIVE, osc_step

import hawk
from hawk import Mutable, Scalar, Terminated
from hawk.artifact import build_bundle

ENTRY = "osc_step_host"
#: Mach-O spells every C symbol with a leading underscore, ELF does not.
SYMBOL_PREFIX = "_" if sys.platform == "darwin" else ""
#: Packed float64 arithmetic: the x86 ``*pd`` forms, and the NEON two-lane forms in LLVM's and GNU's spellings.
PACKED_SINGLE = {
    True: r"\bf(?:add|sub|mul|div|sqrt|mla|mls)(?:\.4s\b|\s+v\d+\.4s\b)",
    False: r"\bv?(?:add|sub|mul|div|sqrt)ps\b",
}
PACKED_DOUBLE = {
    True: r"\bf(?:add|sub|mul|div|sqrt|mla|mls)(?:\.2d\b|\s+v\d+\.2d\b)",
    False: r"\bv?(?:add|sub|mul|div|sqrt)pd\b",
}
IS_ARM = platform.machine().lower() in ("arm64", "aarch64")


def _entry_body(so, entry=ENTRY):
    """The disassembly of the symbol ``entry`` in the object ``so``."""
    text = subprocess.run(["objdump", "-d", "--no-show-raw-insn", str(so)], capture_output=True, text=True, check=True).stdout
    found = re.search(rf"<{re.escape(SYMBOL_PREFIX + entry)}>:\n(.*?)(?:\n\n|\Z)", text, re.S)
    assert found, f"{entry} not found in {so}"
    return found.group(1)


def _packed_double_ops(so):
    return len(re.findall(PACKED_DOUBLE[IS_ARM], _entry_body(so)))


def _packed_single_ops(so, entry):
    return len(re.findall(PACKED_SINGLE[IS_ARM], _entry_body(so, entry)))


def _lane_guards_taken(cache_dir, source):
    """Whether the unit ``source`` took its lane-guarded loop: the compiler's own answer, on the command line the build recorded."""
    records = (json.loads(path.read_text()) for path in Path(cache_dir).glob("units/*/*/record.json"))
    argv = next(r["meta"]["argv"] for r in records if source.name in r["files"])
    macros = subprocess.run([*argv[: argv.index("-MD")], "-dM", "-E", str(source)], capture_output=True, text=True, check=True)
    found = re.search(r"^#define HAWK_HOST_LANE_GUARDS (\d)$", macros.stdout, re.M)
    assert found, f"{source.name} defines no HAWK_HOST_LANE_GUARDS"
    return found.group(1) == "1"


def _stack_frame(so):
    """Bytes the entry reserves below its frame pointer on entry (the first stack-pointer subtraction)."""
    body = _entry_body(so)
    spelling = r"\bsub\s+sp,\s*sp,\s*#(0x[0-9a-f]+|\d+)" if IS_ARM else r"\bsub\s+\$(0x[0-9a-f]+),%rsp"
    found = re.search(spelling, body)
    return int(found.group(1), 0) if found else 0


@pytest.fixture(scope="module")
def native_cache(tmp_path_factory):
    return tmp_path_factory.mktemp("simd_forms_cache")


@pytest.fixture(scope="module")
def native(tmp_path_factory, native_cache):
    return build_bundle([osc_step], tmp_path_factory.mktemp("simd_forms"), targets=("host",), cache_dir=str(native_cache),
                        options={"host.profile": "native"})


@pytest.fixture(scope="module")
def mapped_cache(tmp_path_factory):
    return tmp_path_factory.mktemp("simd_forms_map_cache")


@pytest.fixture(scope="module")
def mapped(tmp_path_factory, mapped_cache):
    return build_bundle([osc_step], tmp_path_factory.mktemp("simd_forms_map"), targets=("host",), cache_dir=str(mapped_cache),
                        options={"host.profile": "native"}, kind=ACTIVE)


def test_the_native_build_is_simd(native, native_cache):
    cpp = (native.directory / "osc_step.cpp").read_text()
    assert "#pragma GCC ivdep" in cpp
    assert "for (aether::offset_t hawk_j" in cpp
    assert "hawk_abi::HostMask trm_terminated" in cpp
    if _lane_guards_taken(native_cache, native.directory / "osc_step.cpp"):
        assert _packed_double_ops(native.library) > 0


def test_the_guard_is_lane_wide_and_nothing_spills(native):
    cpp = (native.directory / "osc_step.cpp").read_text()
    assert "#if HAWK_HOST_LANE_GUARDS" in cpp
    assert "const hawk_abi::HostLaneMask trm_terminated = hawk_lane0;" in cpp
    # a byte guard widens the vector to 64 samples and spills thousands of bytes; a lane-wide guard keeps the frame small
    assert _stack_frame(native.library) < 1024


def test_the_identity_map_takes_the_vector_loop(mapped, mapped_cache):
    cpp = (mapped.directory / "osc_step.cpp").read_text()
    assert "auto hawk_sample = [&]" in cpp and "hawk_strays |=" in cpp
    if _lane_guards_taken(mapped_cache, mapped.directory / "osc_step.cpp"):
        assert _packed_double_ops(mapped.library) > 0


@hawk.kernel
def short_loop(x: Mutable[Scalar], t: Mutable[Scalar], terminated: Terminated):
    a = x
    for _i in range(16):
        a = a * 0.9999 + 0.01
    x = a
    t = t + 1.0
    terminated = t >= 3.0


def test_a_float32_host_loop_vectorises_with_packed_arithmetic(tmp_path):
    """A guarded, finishing float32 kernel: the lane guards are as wide as the state, so the sample loop is not left scalar."""
    # the cache is a folder of its own: a build publishes into a folder that holds nothing else
    bundle = build_bundle([short_loop], tmp_path / "built", mode="float32", targets=("host",), cache_dir=str(tmp_path / "c"),
                          options={"host.profile": "native"}, defines=("HAWK_HOST_INTERCHANGE=0",))
    if _lane_guards_taken(tmp_path / "c", bundle.directory / "short_loop.cpp"):
        assert _packed_single_ops(bundle.library, "short_loop_host") > 0
