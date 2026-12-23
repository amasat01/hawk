# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""One spelling for each thing a user can do, and the few second spellings that are approved, each stated once here.

The public surface is the ``__all__`` of ``hawk`` and of each of its public submodules (no part of the module path starts
with an underscore), with the members of a namespace listed there (``hawk.math.random``). Every object reachable by two
public paths must be a row of :data:`_APPROVED_SECOND_WAYS`; a second path that is not fails here by name. The approved
pairs that are two different objects (a method beside a function, a keyword beside a marker) cannot be found by identity:
they are stated in :data:`_APPROVED_SECOND_WAYS` too, so that the list is the one place a reader looks."""

from __future__ import annotations

from collections import defaultdict
import importlib
import pkgutil
import re
from types import ModuleType, SimpleNamespace

import pytest

import hawk
from hawk import HawkError

#: thing -> the public spellings of it that are approved side by side. A row whose spellings are one object is checked by
#: identity below; the others are two objects that do different jobs or follow an established pair.
_APPROVED_SECOND_WAYS = {
    "the base exception in an except clause": ("hawk.HawkError", "hawk.errors.HawkError"),
    "the exception of a missing toolchain": ("hawk.ToolchainAbsentError", "hawk.errors.ToolchainAbsentError"),
    "the two-value larger": ("hawk.math.max", "hawk.math.maximum"),
    "the two-value smaller": ("hawk.math.min", "hawk.math.minimum"),
    "sum or mean of a value's own axes": ("v.sum()", "hawk.math.sum(v)"),
    "reading a table at an index": ("table.at(i)", "hawk.math.take(table, i)"),
    "a callable plan from a kernel": ("hawk.deploy(k)", "hawk.plan(hawk.load(directory, name))"),
    "running a sequence of steps": ("hawk.run(steps, **arrays)", "plan(*arrays)"),
    "running a model until every sample is done": ("hawk.simulate(model, ...)", "hawk.until_done(model, ...).run()"),
    "which axis of an array holds the samples": ("layout= on a call", "hawk.samples_first(x), hawk.samples_last(x)"),
    "the cache folder and host team size": ("HAWK_CACHE_DIR, HAWK_HOST_THREADS", "cache_dir=, hawk.set_host_threads"),
    "logic and two-value max inside a kernel body": ("and, or, not, max(a, b)", "hawk.math.logical_and, ..., maximum"),
    "a target class or an exact target": ("'cpu', 'gpu'", "an exact target id"),
    "a precision": ("'float64', 'float32', 'emulated'", "any NumPy spelling of float64 or float32"),
}

#: Public submodules whose import needs a framework this machine may not have; each is a bridge to that framework, read
#: only when it imports.
_NEEDS_A_FRAMEWORK = {
    "hawk.frameworks.cupy": "cupy",
    "hawk.frameworks.jax": "jax",
    "hawk.frameworks.torch": "torch",
    "hawk.frameworks.warp": "warp",
}


def _public_modules() -> dict[str, ModuleType]:
    """``{dotted name: module}`` of hawk and each public submodule that imports here."""
    modules = {"hawk": hawk}
    for info in pkgutil.walk_packages(hawk.__path__, "hawk."):
        if any(part.startswith("_") for part in info.name.split(".")):
            continue
        try:
            modules[info.name] = importlib.import_module(info.name)
        except (ImportError, HawkError):
            if info.name not in _NEEDS_A_FRAMEWORK:
                raise
    return modules


def _public_paths() -> dict[int, set[str]]:
    """``{id(object): its public paths}`` over every public ``__all__`` and the members of a namespace listed there."""
    paths: dict[int, set[str]] = defaultdict(set)
    keep = []
    for module_name, module in _public_modules().items():
        for name in getattr(module, "__all__", ()):
            value = getattr(module, name)
            if isinstance(value, ModuleType) or (isinstance(value, (str, int, float)) and not isinstance(value, bool)):
                continue  # a submodule is its own surface; a constant may equal another by value only
            keep.append(value)
            paths[id(value)].add(f"{module_name}.{name}")
            if isinstance(value, SimpleNamespace):
                for member, inner in vars(value).items():
                    keep.append(inner)
                    paths[id(inner)].add(f"{module_name}.{name}.{member}")
    return paths


def test_every_object_with_two_public_paths_is_an_approved_second_way():
    approved = {frozenset(ways) for ways in _APPROVED_SECOND_WAYS.values()}
    unapproved = sorted(sorted(ways) for ways in _public_paths().values() if len(ways) > 1 and frozenset(ways) not in approved)
    assert not unapproved, f"these objects answer to more than one public path and are not approved: {unapproved}"


@pytest.mark.parametrize(
    "thing",
    sorted(thing for thing, ways in _APPROVED_SECOND_WAYS.items() if all(way.startswith("hawk.") and "(" not in way
                                                                         for way in ways)),
)
def test_an_approved_pair_of_paths_is_one_object(thing):
    first, second = _APPROVED_SECOND_WAYS[thing]

    def resolve(path: str):
        module_name, name = path.rsplit(".", 1)
        return getattr(importlib.import_module(module_name), name)

    assert resolve(first) is resolve(second)


@pytest.mark.parametrize(
    ("spelling", "remaining"),
    [
        (lambda: hawk.empty, "hawk.zeros"),
        (lambda: hawk.BufferRequirementError, "hawk.errors.BufferRequirementError"),
        (lambda: importlib.import_module("hawk.artifact").build_bundle, "hawk.build"),
        (lambda: importlib.import_module("hawk.artifact").build, "hawk.build(kernel, directory)"),
        (lambda: importlib.import_module("hawk.artifact").build_one, "hawk.build(kernel, directory)"),
        (lambda: importlib.import_module("hawk.backends").reset_store, "hawk.artifact.reset"),
        (lambda: importlib.import_module("hawk.graph_builder").make_builder, "@hawk.Graph.builder"),
        (lambda: importlib.import_module("hawk.plans").Plan(None, hawk.HostTeam, None, None).run, "plan(...)"),
        (lambda: object.__new__(importlib.import_module("hawk.runtime").BoundPlan).planes, "BoundPlan.arrays"),
        (lambda: hawk.reorder(planes=[], order=[]), "hawk.reorder(arrays, order)"),
        (lambda: object.__new__(hawk.Kernel).planes, "Kernel.arrays"),
        (lambda: hawk.Kernel("k", (), planes={}), "Kernel(name, sinks, arrays)"),
        (lambda: importlib.import_module("hawk.geometry").PLANES, "hawk.geometry.ARRAYS"),
        (lambda: importlib.import_module("hawk.graph").Edge(0, 1, None, "ORDER").plane, "Edge.array"),
        (lambda: importlib.import_module("hawk.trace.decl").correction_name(plane="x"), "correction_name(array)"),
    ],
    ids=["hawk.empty", "hawk.BufferRequirementError", "hawk.artifact.build_bundle", "hawk.artifact.build", "hawk.artifact.build_one", "hawk.backends.reset_store",
         "hawk.graph_builder.make_builder", "plan.run", "BoundPlan.planes", "hawk.reorder planes=",
         "Kernel.planes", "Kernel planes=", "hawk.geometry.PLANES", "Edge.plane", "correction_name plane="],
)
def test_a_removed_second_way_is_refused_naming_the_one_remaining_spelling(spelling, remaining):
    with pytest.raises(HawkError, match=re.escape(remaining)):
        spelling()


def test_a_staged_read_by_the_old_axis_label_is_refused_naming_the_array_label():
    with pytest.raises(HawkError, match=re.escape("feat.at(array=p, sample=s)")):

        @hawk.kernel
        def staged(feat: hawk.Staged[hawk.Vector[4], 8], s: hawk.Index, y: hawk.Mutable[hawk.Scalar]):
            y = feat.at(plane=1, sample=s)


def test_a_recorded_build_takes_record_true_and_its_window_and_refuses_a_window_given_as_record():
    with pytest.raises(HawkError, match=r"record=True, window=16"):
        hawk.build([], record=16)
