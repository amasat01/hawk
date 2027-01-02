# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""What crosses the runtime door and how: a uniform as the caller's number, converted by the backend; a plane as the caller
gives it; one binding call per launch; the door of a place asked of the libraries, never of a target row."""

from __future__ import annotations

import ast
import re
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import hawk
from hawk import HawkError, Int32, Mutable, Param, Scalar, _place, backends

N = 8


@hawk.kernel
def axpb(x: Scalar, a: Param, b: Param, y: Mutable[Scalar]):
    y = a * x + b


@hawk.kernel
def shift(x: Scalar, s: Param[Int32], y: Mutable[Scalar]):
    y = x + hawk.math.floating(s)


class _Counting:
    """A door that hands every call on to the binding's door and records each by its name and arguments."""

    def __init__(self, door) -> None:
        self._door = door
        self.calls: list = []

    def __getattr__(self, name):
        member = getattr(self._door, name)
        if not callable(member):
            return member

        def call(*args, **keywords):
            self.calls.append((name, args))
            return member(*args, **keywords)

        return call


def _counted(bound) -> _Counting:
    """Put a counting door in front of the binding's door of ``bound`` and return it."""
    counting = _Counting(bound._door)
    bound._door = counting
    return counting


@pytest.fixture(scope="module")
def plans(cache_dir):
    return {
        k.name: hawk.deploy(k, targets=("host",), cache_dir=cache_dir)
        for k in (axpb, shift)
    }


def _uniforms(counting: _Counting) -> list:
    """The uniform values of the one bind ``counting`` saw, each with its type: a bind of planes or of the caller's
    arrays, whose uniform values are both the fifth argument."""
    (values,) = [
        args[4] for name, args in counting.calls if name in ("bind", "bind_arrays")
    ]
    return [(type(value), value) for value in values]


def test_a_uniform_crosses_as_the_callers_number(plans):
    x, y = np.arange(N, dtype=np.float64), np.zeros(N)
    bound = plans["axpb"].bind(x=x, a=1.0, b=0.0, y=y)
    counting = _counted(bound)
    bound.rebind(a=2, b=0.5)
    assert sorted(_uniforms(counting), key=repr) == sorted(
        [(int, 2), (float, 0.5)], key=repr
    )
    bound.launch()
    # exact: 2 * k + 0.5 is a float64 for every k < N
    np.testing.assert_array_equal(y, 2.0 * x + 0.5)
    counting.calls.clear()
    bound.rebind(a=np.float32(0.25), b=np.int64(3))
    assert sorted(_uniforms(counting), key=repr) == sorted(
        [(float, 0.25), (int, 3)], key=repr
    )


def test_a_whole_real_for_an_integer_uniform_crosses_and_a_fraction_is_refused_by_the_backend(
    plans,
):
    x, y = np.arange(N, dtype=np.float64), np.zeros(N)
    bound = plans["shift"].bind(x=x, s=2.0, y=y)
    bound.launch()
    np.testing.assert_array_equal(y, x + 2.0)
    with pytest.raises(HawkError, match=r"2\.5.*is not a whole number"):
        bound.rebind(s=2.5)
    with pytest.raises(HawkError, match=r"'s'.*does not fit"):
        bound.rebind(s=2.0**70)


def test_a_launch_makes_one_binding_call(plans, monkeypatch):
    """Also with a device array library loaded that has a capture open: a launch on the host queues no device work, so nothing is
    asked about captures."""
    capturing = types.SimpleNamespace(
        is_initialized=lambda: True, is_current_stream_capturing=lambda: True
    )
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=capturing))
    bound = plans["axpb"].bind(
        x=np.arange(N, dtype=np.float64), a=2.0, b=1.0, y=np.zeros(N)
    )
    counting = _counted(bound)
    bound.launch()
    assert [name for name, _ in counting.calls] == ["launch"]


#: The forms in which hawk once decided how a value crosses the door from the dtype the kernel's description states for its
#: slot. The backend states that dtype and converts or refuses; hawk hands numbers and arrays as the caller gave them.
_WIRE_DECISIONS = {
    r"\bwiden_index\b": "an integer plane copied wider to fit its slot",
    r"\b_uniform_number\b": "a uniform converted by its slot's dtype",
    r"_UNIFORM_FORMAT|_uniform_bytes|struct\.pack": "a uniform packed into its slot's bytes",
    r"\.(scalar_type|precision)\b[^\n]*\belse\b": "a made plane's element type chosen from the kernel's float type",
    r"arg_dtypes[^\n]*[!=]=\s*[\"']": "a crossing chosen by comparing a slot's dtype word",
}


def test_no_module_of_hawk_names_a_wire_dtype():
    package = Path(hawk.__file__).parent
    found = [
        f"{path.relative_to(package)}:{number}: {why}"
        for path in sorted(package.rglob("*.py"))
        for number, line in enumerate(path.read_text().splitlines(), 1)
        for pattern, why in _WIRE_DECISIONS.items()
        if re.search(pattern, line)
    ]
    assert found == []


class _NoRows:
    """A backend's target rows that fail the test when anything reads them."""

    def __getattr__(self, name):
        raise AssertionError(f"a target row was read ({name})")

    def __iter__(self):
        raise AssertionError("a target row was read")


def test_a_build_finds_its_backends_by_the_word_the_answers_state_whatever_the_machine_name(
    tmp_path, monkeypatch
):
    """Every answer a build reads states the backend by the word a user reads, so a build never looks a backend up by its
    machine name, here one the roster spells differently. Oracle: NumPy's ``a * x + b``."""
    text, roster = backends._roster()
    rows = [{**row, "name": f"{row['name']}-machine"} for row in roster["aeries"]]
    monkeypatch.setattr(backends, "_roster", lambda: (text, {**roster, "aeries": rows}))
    built = hawk.build(
        axpb, tmp_path, targets=("host",), cache_dir=str(tmp_path / "store")
    ).artifacts[0]
    x, y = np.arange(N, dtype=np.float64), np.zeros(N)
    hawk.run(hawk.load(tmp_path, built.name), x=x, a=2.0, b=1.0, y=y)
    np.testing.assert_array_equal(y, 2.0 * x + 1.0)


def test_a_bound_plan_names_its_backend_by_the_word_its_door_states_whatever_the_machine_name(
    plans, monkeypatch
):
    """The door states the word a user reads; the plan passes it on and never looks the backend up by its machine name, here
    one the roster spells differently."""
    bound = plans["axpb"].bind(
        x=np.arange(N, dtype=np.float64), a=2.0, b=1.0, y=np.zeros(N)
    )
    text, roster = backends._roster()
    rows = [{**row, "name": f"{row['name']}-machine"} for row in roster["aeries"]]
    monkeypatch.setattr(backends, "_roster", lambda: (text, {**roster, "aeries": rows}))
    assert bound.backend == bound._door.backend == roster["host_backend"]
    assert bound.backend in backends.found()


def test_the_door_of_a_place_and_its_backend_are_asked_of_the_libraries_and_read_no_target_row(
    plans, monkeypatch
):
    bound = plans["axpb"].bind(
        x=np.arange(N, dtype=np.float64), a=2.0, b=1.0, y=np.zeros(N)
    )
    host = (
        backends.host()
    )  # which backend serves host memory is the roster's answer, asked here once
    monkeypatch.setattr(backends, "host", lambda: host)
    for backend in backends.found().values():
        monkeypatch.setattr(backend, "targets", _NoRows())
    assert _place.door_of(_place.HOST) is bound._door
    assert bound.backend == backends.host().name
    assert bound.backend in backends.found()
    # DLPack device type 7 is one no library serves: each library states its own reason, led by its name or position
    with pytest.raises(
        HawkError,
        match=r"no library serves the DLPack device \(7, 0\): (library \d+|\w+): .",
    ):
        _place.door_of((7, 0))


def _restates_retired(node) -> bool:
    """Whether ``node`` reads an entry of the table of retired forms (``RETIRED[...]``)."""
    return any(
        isinstance(sub, ast.Subscript)
        and isinstance(sub.value, ast.Name)
        and sub.value.id == "RETIRED"
        for sub in ast.walk(node)
    )


def test_every_keyword_refusal_reads_the_one_table_of_retired_forms():
    package = Path(hawk.__file__).parent
    found = [
        f"{path.relative_to(package)}:{statement.lineno}"
        for path in sorted(package.rglob("*.py"))
        for statement in ast.parse(path.read_text()).body
        if isinstance(statement, (ast.Assign, ast.AnnAssign))
        and _restates_retired(statement)
    ]
    assert found == []
