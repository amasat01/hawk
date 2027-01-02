# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""What every C unit the target writes promises, read off the emitted text and run against the host build.

Rows: the corpus compiles strictly under C99 and C11 with an empty audit in both scalar modes (a kernel the target does not
write yet is refused by name, see ``test_embedded_c_waits``); the text is freestanding, heapless, free of recursion and of
unbounded loops; float literals survive the spelling; the header holds the args struct the interface states, in both modes;
a guarded store keeps the prior value of a masked sample.
"""

from __future__ import annotations

import hashlib
import re

import _embedded as E
import _kernels as K
import _oracle as O
import numpy as np
import pytest
from _deployable import TWO_MASKS, diagnostic, diagnostic_two

import hawk
from hawk import Mutable, Scalar
from hawk.embedded import export
from hawk.math import sign

MODES = ("float64", "float32")
NOT_YET = {"as_body"}
CORPUS = [(name, mode) for name in K.CORPUS if name not in NOT_YET for mode in MODES]
FORBIDDEN_NAMES = ("malloc", "calloc", "realloc", "free", "printf", "fprintf", "puts", "memcpy", "memset", "abort", "exit")
N = 13


@pytest.mark.parametrize("name, mode", CORPUS)
def test_a_corpus_unit_compiles_strictly_under_c99_and_c11_and_passes_the_audit(tmp_path, cache_dir, name, mode):
    art = export(K.CORPUS[name], tmp_path, precision=mode, cache_dir=cache_dir)
    report = art.report
    written = {"c": art.c_path, "h": art.h_path}
    assert [run["std"] for run in report["checks"]["cc"]] == ["c99", "c11"]
    assert [run["diagnostics"] for run in report["checks"]["cc"]] == [0, 0]
    assert report["audit"]["hits"] == []
    assert report["audit"]["sha256"] == {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in written.items()}
    assert report["scalar_mode"] == mode


@pytest.mark.parametrize("name, mode", CORPUS)
def test_a_corpus_unit_is_freestanding_heapless_and_has_only_bounded_loops(tmp_path, cache_dir, name, mode):
    art = export(K.CORPUS[name], tmp_path, precision=mode, cache_dir=cache_dir)
    for path in (art.c_path, art.h_path):
        assert "//" not in path.read_text(), "the text has block comments only"
    text = re.sub(r"/\*.*?\*/", "", art.c_path.read_text(), flags=re.S)
    for word in FORBIDDEN_NAMES:
        assert not re.search(rf"\b{word}\b", text), word
    assert not re.search(r"\b(while|do|goto)\b", text)
    for loop in re.findall(r"\bfor \((.*?)\) \{", text):
        init, test, step = (part.strip() for part in loop.split(";"))
        # bounded by its text: a counted loop over an index, or a halving of a literal start down to a literal floor
        counted = (re.fullmatch(r"\w+ = [\w+*()\- ]+", init) and re.fullmatch(r"\w+ < [\w+*()\- ]+", test)
                   and re.fullmatch(r"\w+\+\+", step))
        halving = re.fullmatch(r"\w+ = \d+", init) and re.fullmatch(r"\w+ >= \d+", test) and re.fullmatch(r"\w+ >>= 1", step)
        assert counted or halving, loop
    definitions = list(re.finditer(r"^[a-z][\w \*]*? (\w+)\([^;{]*\)\n\{\n(.*?)^\}$", text, re.M | re.S))
    assert f"{name}_c" in [d.group(1) for d in definitions]
    for definition in definitions:
        assert f"{definition.group(1)}(" not in definition.group(2), f"{definition.group(1)} calls itself"


@pytest.mark.parametrize("mode", MODES)
def test_the_header_holds_the_args_struct_the_interface_states(tmp_path, cache_dir, mode):
    art = export(K.drag, tmp_path, precision=mode, cache_dir=cache_dir)
    real = "float" if mode == "float32" else "double"
    header = art.h_path.read_text()
    assert f"typedef {real} hawk_real_t;" in header
    comment = re.compile(r"[ ]*/\*[^\n]*?\*/(?=\n)")
    fields = re.search(r"typedef struct \{\n(.*?)\} drag_args_t;", header, re.S).group(1)
    declared = [" ".join(line.split()) for line in comment.sub("", fields).splitlines()]
    assert declared == ["hawk_real_t* mut_out;", "const hawk_real_t* vin_state;", "hawk_real_t uni_rho;"]
    assert [row["field"] for row in art.report["interface"]] == [d.rstrip(";").split()[-1] for d in declared]
    assert re.search(r"hawk_status_t drag_c\(const drag_args_t\* args, int64_t base, int64_t count, int64_t n_samples\);", header)


@hawk.kernel
def constants(x: Scalar, y: Mutable[Scalar]):
    y = (x * 0.1 + 1.0 / 3.0) * 123456789.12345679 - 2.2250738585072014e-308 + 1.7976931348623157e308 * 0.0 + 4.9e-324


EXPECTED_CONSTANTS = [0.1, 1.0 / 3.0, 123456789.12345679, 2.2250738585072014e-308, 4.9e-324]


def _literal_values(text):
    """The values of the real literals the unit spells, decimal or hexadecimal."""
    tokens = re.findall(r"\(hawk_real_t\)(-?[0-9][0-9a-fA-FxXpP.+\-eE]*)", text)
    return {float.fromhex(t) if "x" in t.lower() else float(t) for t in tokens}


@pytest.mark.parametrize("mode", MODES)
def test_every_real_literal_is_a_cast_double_literal_that_round_trips(tmp_path, cache_dir, mode):
    art = export(constants, tmp_path, precision=mode, cache_dir=cache_dir)
    assert set(EXPECTED_CONSTANTS) <= _literal_values(art.c_path.read_text())


def test_the_literals_leave_the_unit_as_the_host_build_reads_them(tmp_path, cache_dir):
    x = np.random.default_rng(3).normal(size=N)
    art = export(constants, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, psc_x=x)
    hawk.build([constants], tmp_path / "h", targets=("host",), options={"host.profile": "native"}, cache_dir=cache_dir)
    assert status == 0 and held["mut_y"].tobytes() == np.asarray(O.run(tmp_path / "h", "constants", N, x=x)).tobytes()


@hawk.kernel
def signs(x: Scalar, y: Mutable[Scalar]):
    y = sign(x)


def _sign_of(x, tmp_path, cache_dir):
    """``(C unit's bytes, host build's bytes)`` of ``sign(x)``."""
    art = export(signs, tmp_path / "c", cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, len(x), psc_x=x)
    hawk.build([signs], tmp_path / "h", targets=("host",), options={"host.profile": "native"}, cache_dir=cache_dir)
    assert status == 0
    return held["mut_y"].tobytes(), np.asarray(O.run(tmp_path / "h", "signs", len(x), x=x)).tobytes()


def test_the_sign_of_a_zero_an_infinity_and_a_denormal_is_the_host_builds(tmp_path, cache_dir):
    x = np.array([0.0, -0.0, 1.5, -1.5, np.inf, -np.inf, 5e-324, -5e-324])
    unit, host = _sign_of(x, tmp_path, cache_dir)
    assert unit == host and np.frombuffer(unit, np.float64).tolist() == [0.0, 0.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0]


def test_the_sign_of_a_nan_is_the_host_builds(tmp_path, cache_dir):
    unit, host = _sign_of(np.array([np.nan, -np.nan]), tmp_path, cache_dir)
    assert unit == host


@pytest.mark.parametrize("masks, kind, kernel", [(("terminated",), None, diagnostic), (("terminated", "rejected"), TWO_MASKS, diagnostic_two)])
def test_a_masked_sample_keeps_its_prior_value(tmp_path, cache_dir, masks, kind, kernel):
    rng = np.random.default_rng(5)
    x, prior = rng.normal(size=N), rng.normal(size=N)
    flags = {f"trm_{name}": (rng.uniform(size=N) < 0.4).astype(np.uint8) for name in masks}
    art = export(kernel, tmp_path, kind=kind, cache_dir=cache_dir)
    status, held = E.run_c(art, tmp_path, N, psc_x=x, mut_y=prior, **flags)
    skipped = np.any([flag.astype(bool) for flag in flags.values()], axis=0)
    assert status == 0 and skipped.any() and not skipped.all()
    assert np.array_equal(held["mut_y"], np.where(skipped, prior, x + 1.0))
    rows = {row["field"]: row["dir"] for row in art.report["interface"]}
    assert rows["mut_y"] == "inout" and all(rows[f"trm_{name}"] == "in" for name in masks)

