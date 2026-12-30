# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The RKF7(8) card kernel's device code is held to its register and instruction budget.

The persistent entry of an automatic kernel is its large-batch entry, and its residency is set by its register count (per
sub-partition, in 256-register units: 168 registers hold 12 warps per SM, 40 hold 48). The entry keeps its own bookkeeping lean
so it lands on those steps without a register cap and without spilling. Compile-only (no card): the kernel's CUDA unit is
built for every arch below the toolkit supports; the figures the build states from ``ptxas -v`` need only the device
compiler, and the rows that count instructions also read the SASS back with ``cuobjdump``:

* ``rkf78_attempt_persist`` uses at most its pinned per-arch register count (per CUDA release);
* its source holds ONE ``atomicAdd(hawk_next`` (the chunk head's warp-wide claim), and its unrolled step loop no atomic and no
  warp collective;
* no entry spills, keeps a stack frame or touches local memory;
* every entry's floating-point arithmetic (DFMA, DMUL, DADD, MUFU) is the pinned count: the bookkeeping changes, the maths never
  does;
* the fused entries stay within 2 registers of their pinned counts (no cap reaches them spill-free).

The pins are keyed by the release of the compiler the build uses (``hawk.targets.machine``), which need not be the ``nvcc`` on
``PATH``; a release without pins is skipped.

The kernel mirrors the card's attempt (``eagle/benchmarks/perf_card``), which this suite cannot import: the same
scheme with the card's signature, ``Param`` ``t_final`` and ``UInt32`` step counters (integer adds, no DADD). The signature
matters: with a per-sample ``Scalar`` ``t_final`` the persistent entry takes 168 registers on sm_61 under CUDA 12.9, not the
pinned 166. The two copies can drift; they close into one when the card kernel has a home this suite can read.

The pins of CUDA 12.9 are measured here. Those of 12.6 and 13.4 are CARRIED from the card's earlier gate, not measured by
this suite: a red on those releases is first a question about the pin.
"""

from __future__ import annotations

import collections
import pathlib
import re
import shutil
import subprocess

import hawk
import pytest
from conftest import cuda_target, device_image
from test_host_interchange import (
    _error_ratio,
    _stages,
    EXP_ACCEPT,
    EXP_REJECT,
    MAX_SCALE,
    MIN_SCALE,
    SAFETY,
)

from hawk import Mutable, Param, Scalar, Terminated, UInt32, Vector
from hawk import math as m
from hawk.artifact import emit_source
from hawk.build_settings import BuildSettings
from hawk.errors import ToolchainAbsentError

ARCHS = ("sm_61", "sm_80", "sm_89", "sm_90")
ARITH = ("DFMA", "DMUL", "DADD", "MUFU")

#: The most registers each persistent entry may use, by CUDA release (12.9 measured; 12.6 and 13.4 carried), then arch. An arch missing under a release has no pin there.
PERSIST_REGS = {
    "12.6": {"sm_61": 162, "sm_80": 164, "sm_89": 164, "sm_90": 164},
    "12.9": {"sm_61": 166, "sm_80": 164, "sm_89": 164, "sm_90": 164},
    "13.4": {"sm_80": 164, "sm_89": 164, "sm_90": 164},
}

#: The registers of the fused entries (within 2), by CUDA release, then entry, then arch.
FUSED_REGS = {
    "12.6": {
        "rkf78_attempt_device": {
            "sm_61": 184,
            "sm_80": 184,
            "sm_89": 184,
            "sm_90": 186,
        },
        "rkf78_attempt_range": {"sm_61": 186, "sm_80": 186, "sm_89": 186, "sm_90": 186},
    },
    "12.9": {
        "rkf78_attempt_device": {
            "sm_61": 188,
            "sm_80": 182,
            "sm_89": 182,
            "sm_90": 184,
        },
        "rkf78_attempt_range": {"sm_61": 186, "sm_80": 184, "sm_89": 184, "sm_90": 186},
    },
    "13.4": {
        "rkf78_attempt_device": {"sm_80": 182, "sm_89": 182, "sm_90": 184},
        "rkf78_attempt_range": {"sm_80": 184, "sm_89": 184, "sm_90": 186},
    },
}

#: The (DFMA, DMUL, DADD, MUFU) counts of each entry by CUDA release, the same on every arch. The toolkits differ in how many
#: DADDs they emit; the range entry unrolls six copies of the fused step.
ARITH_COUNTS = {
    "12.6": {
        "rkf78_attempt_device": (1247, 400, 80, 69),
        "rkf78_attempt_range": (1247, 400, 80, 69),
        "rkf78_attempt_persist": (659, 210, 56, 37),
    },
    "12.9": {
        "rkf78_attempt_device": (1247, 400, 79, 69),
        "rkf78_attempt_range": (1247, 400, 79, 69),
        "rkf78_attempt_persist": (659, 210, 56, 37),
    },
    "13.4": {
        "rkf78_attempt_device": (1247, 400, 81, 69),
        "rkf78_attempt_range": (1247, 400, 81, 69),
        "rkf78_attempt_persist": (659, 210, 57, 37),
    },
}


@hawk.kernel
def rkf78_attempt(
    t_final: Param,
    terminated: Terminated,
    s: Mutable[Vector[6]],
    t: Mutable[Scalar],
    h: Mutable[Scalar],
    n_acc: Mutable[UInt32],
    n_rej: Mutable[UInt32],
):
    """One adaptive RKF7(8) attempt with the card's integer step counters; finishes at its own final time."""
    s0 = s
    t0 = t
    last = h >= t_final - t0
    step = m.where(last, t_final - t0, h)
    s8, err = _stages(s0, step)
    ratio = _error_ratio(s0, s8, err)
    accept = ratio < 1.0
    expo = m.where(accept, EXP_ACCEPT, EXP_REJECT)
    h = step * m.fmin(MAX_SCALE, m.fmax(MIN_SCALE, SAFETY * ratio**expo))
    s = m.where(accept, m.vec(s8), s0)
    t1 = m.where(accept, m.where(last, t_final, t0 + step), t0)
    t = t1
    n_acc = n_acc + m.uint32(m.where(accept, 1.0, 0.0))
    n_rej = n_rej + m.uint32(m.where(accept, 0.0, 1.0))
    terminated = t1 >= t_final


def _compiler() -> dict:
    """The CUDA compiler the build states: ``path``, ``release`` and ``archs``; a missing one is the build's own refusal."""
    return hawk.targets.machine("cuda")["tools"]["compiler"]


def _cuobjdump() -> str:
    """The SASS reader that sits beside the build's compiler, else the one on ``PATH``."""
    beside = pathlib.Path(_compiler()["path"]).with_name("cuobjdump")
    found = str(beside) if beside.is_file() else shutil.which("cuobjdump")
    if found is None:
        raise ToolchainAbsentError(
            "cuobjdump is on neither the compiler's folder nor PATH",
            toolchain="cuobjdump",
        )
    return found


def _build(arch, tmp):
    """The build of the kernel for ``arch``, with the fast entries the card's attempt compiles."""
    return hawk.build(
        [rkf78_attempt],
        tmp / arch,
        targets=("cuda",),
        settings=BuildSettings(fast_entries=True),
        options={"cuda.arch": arch},
    )


def _figures(bundle) -> dict:
    """``{entry: {regs, stack, spill, local}}`` of the kernel's device entries, as the build's description states them: no
    tool beyond the device compiler reads them."""
    art = next(a for a in bundle.artifacts if a.name == rkf78_attempt.name)
    target = cuda_target(art.description)
    return {
        name: {
            "regs": figures["regs"],
            "stack": figures["stack_B"],
            "spill": figures["spill_store_B"] + figures["spill_load_B"],
            "local": target["measured"]["local_bytes"],
        }
        for name, figures in target["figures"].items()
    }


#: The image forms the SASS reader disassembles: a PTX image is text the driver compiles at load and holds no SASS.
_MACHINE_FORMS = ("cubin", "fatbin")


def _opcodes(bundle) -> dict:
    """``{entry: Counter of opcodes}`` of the kernel's device entries, read from the SASS of the unit's device image."""
    art = next(a for a in bundle.artifacts if a.name == rkf78_attempt.name)
    form = cuda_target(art.description)["format"]
    if form not in _MACHINE_FORMS:
        raise AssertionError(
            f"the build made a {form} image, which holds no SASS to count: these rows need a machine image "
            f"({' or '.join(_MACHINE_FORMS)})"
        )
    sass = subprocess.run(
        [_cuobjdump(), "-sass", str(device_image(bundle, art.name))],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    entries = collections.defaultdict(collections.Counter)
    current = None
    for line in sass.splitlines():
        head = re.match(r"\s*Function : (\S+)", line)
        if head:
            current = entries[head.group(1)]
            continue
        op = re.match(
            r"^\s*/\*[0-9a-f]{4,6}\*/\s+(?:@!?U?P[T0-9]+\s+)?([A-Z][A-Z0-9_]*)", line
        )
        if op and current is not None:
            current[op.group(1)] += 1
    return dict(entries)


@pytest.fixture(scope="module")
def release() -> str:
    """The compiler release, whose pins hold; a release without pins is skipped."""
    found = _compiler()["release"]
    if found not in PERSIST_REGS:
        pytest.skip(f"no register pins for CUDA {found}")
    return found


@pytest.fixture(scope="module")
def builds(tmp_path_factory, release) -> dict:
    """``{arch: bundle}`` for every arch the compiler supports among the pinned ones."""
    supported = _compiler()["archs"]
    tmp = tmp_path_factory.mktemp("card_budget")
    return {arch: _build(arch, tmp) for arch in ARCHS if int(arch[3:]) in supported}


def _by_entry(rows_of_arch: dict) -> dict:
    """``{arch: {entry: row}}`` turned to ``{entry: {arch: row}}``."""
    out = {}
    for arch, rows in rows_of_arch.items():
        for entry, row in rows.items():
            out.setdefault(entry, {})[arch] = row
    return out


@pytest.fixture(scope="module")
def compiled(builds) -> dict:
    """``{entry: {arch: figures}}`` of every build, from its description."""
    return _by_entry({arch: _figures(bundle) for arch, bundle in builds.items()})


@pytest.fixture(scope="module")
def disassembled(builds) -> dict:
    """``{entry: {arch: opcode counts}}`` of every build, from the SASS its library holds."""
    return _by_entry({arch: _opcodes(bundle) for arch, bundle in builds.items()})


def test_every_card_entry_was_compiled(compiled, release):
    assert set(compiled) == set(ARITH_COUNTS[release])


def test_the_persist_entry_sits_on_its_residency_step(compiled, release):
    pins = PERSIST_REGS[release]
    for arch, row in compiled["rkf78_attempt_persist"].items():
        if arch in pins:
            assert row["regs"] <= pins[arch], (arch, row["regs"])


def test_the_persist_entry_claims_once_per_chunk_head():
    source = emit_source(rkf78_attempt, targets=("cuda",)).sources["cuda"].text
    entry = source.split("_persist(", 1)[1].split("\n}\n", 1)[0]
    head, rest = entry.split("        do {", 1)
    step = rest.split("        } while (", 1)[0]
    assert entry.count("atomicAdd(hawk_next") == head.count("atomicAdd(hawk_next") == 1
    for token in (
        "atomic",
        "__syncwarp",
        "__ballot",
        "__shfl",
        "__any_sync",
        "__all_sync",
    ):
        assert token not in step, token


def test_no_entry_spills_or_states_stack_or_local_bytes(compiled):
    for entry, rows in compiled.items():
        for arch, row in rows.items():
            assert (row["spill"], row["stack"], row["local"]) == (0, 0, 0), (
                entry,
                arch,
            )


def test_no_entry_loads_or_stores_local_memory_in_its_sass(disassembled):
    for entry, rows in disassembled.items():
        for arch, ops in rows.items():
            assert ops["LDL"] + ops["STL"] == 0, (entry, arch)


def test_the_arithmetic_of_every_entry_is_unchanged(disassembled, release):
    for entry, rows in disassembled.items():
        for arch, ops in rows.items():
            got = tuple(ops[op] for op in ARITH)
            assert got == ARITH_COUNTS[release][entry], (
                entry,
                arch,
                dict(zip(ARITH, got, strict=True)),
            )


def test_the_fused_entries_keep_their_registers(compiled, release):
    for entry, pinned in FUSED_REGS[release].items():
        for arch, row in compiled[entry].items():
            if arch in pinned:
                assert abs(row["regs"] - pinned[arch]) <= 2, (entry, arch, row["regs"])
