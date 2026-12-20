# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The RKF7(8) card kernel's device code is held to its register and instruction budget.

The persistent entry of an automatic kernel is its large-batch entry, and its residency is set by its register count (per
sub-partition, in 256-register units: 168 registers hold 12 warps per SM, 40 hold 48). The entry keeps its own bookkeeping lean
so it lands on those steps without a register cap and without spilling. Compile-only (no card): the kernel's CUDA unit is
built for every arch below the toolkit supports, and ``ptxas -v`` plus the SASS are read back:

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
from conftest import cuda_target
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
from hawk.artifact import build_bundle, emit_source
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
    h = step * m.min(MAX_SCALE, m.max(MIN_SCALE, SAFETY * ratio**expo))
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


def _compile(arch, tmp) -> dict:
    """``{entry: {regs, stack, spill, local, ops}}`` of the kernel's cubin on ``arch``: the registers, stack and spills from the
    figures the build states, the instruction counts from the SASS."""
    bundle = build_bundle(
        [rkf78_attempt],
        tmp / arch,
        targets=("cuda",),
        settings=BuildSettings(fast_entries=True),
        options={"cuda.arch": arch},
    )
    art = next(a for a in bundle.artifacts if a.name == rkf78_attempt.name)
    entries = {}
    for name, figures in cuda_target(art.description)["figures"].items():
        entries[name] = {
            "ops": collections.Counter(),
            "regs": figures["regs"],
            "stack": figures["stack_B"],
            "spill": figures["spill_store_B"] + figures["spill_load_B"],
            "local": cuda_target(art.description)["measured"]["local_bytes"],
        }
    sass = subprocess.run(
        [_cuobjdump(), "-sass", str(bundle.library)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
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
            current["ops"][op.group(1)] += 1
    return entries


@pytest.fixture(scope="module")
def release() -> str:
    """The compiler release, whose pins hold; a release without pins is skipped."""
    found = _compiler()["release"]
    if found not in PERSIST_REGS:
        pytest.skip(f"no register pins for CUDA {found}")
    return found


@pytest.fixture(scope="module")
def compiled(tmp_path_factory, release) -> dict:
    """``{entry: {arch: row}}`` for every arch the compiler supports among the pinned ones."""
    supported = _compiler()["archs"]
    out = {}
    tmp = tmp_path_factory.mktemp("card_budget")
    for arch in (a for a in ARCHS if int(a[3:]) in supported):
        for entry, row in _compile(arch, tmp).items():
            out.setdefault(entry, {})[arch] = row
    return out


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


def test_no_entry_spills_or_touches_local_memory(compiled):
    for entry, rows in compiled.items():
        for arch, row in rows.items():
            assert (row["spill"], row["stack"], row["local"]) == (0, 0, 0), (
                entry,
                arch,
            )
            assert row["ops"]["LDL"] + row["ops"]["STL"] == 0, (entry, arch)


def test_the_arithmetic_of_every_entry_is_unchanged(compiled, release):
    for entry, rows in compiled.items():
        for arch, row in rows.items():
            got = tuple(row["ops"][op] for op in ARITH)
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
