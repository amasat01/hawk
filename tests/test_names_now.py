# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The names and sentences a user reads: the dispatch selector, the error classes' one home, and wording without internal ids."""

from __future__ import annotations

import ast
import importlib
import re
from pathlib import Path

import numpy as np
import pytest

import hawk
import hawk.errors as errors
import hawk.math as m
from hawk import HawkError, _ir
from hawk.trace.value import node_of

_PACKAGE = Path(hawk.__file__).parent
_ID = re.compile(r"\bHW\d|\bS\d+-O\d+")
_INTERNAL_WORDS = re.compile(r"\b(aether|wing|wings)\b", re.IGNORECASE)
_SENTENCE_FILES = ("trace/value.py", "trace/astpass.py", "trace/decl.py", "diff/rules.py", "diff/transform.py",
                   "artifact/derivative.py", "math.py", "build_settings.py")
_DOCSTRING_MODULES = ("hawk.trace.value", "hawk.trace.rays", "hawk.trace.linalg", "hawk.diff.ordered",
                      "hawk.artifact.derivative", "hawk.math", "hawk.build_settings", "hawk")


def _strings(path: str):
    """Every string literal in a module, with its line."""
    tree = ast.parse((_PACKAGE / path).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield node.lineno, node.value


def _public_docstrings(module_name: str):
    """The docstrings of a module and of its public functions and classes (and their public methods)."""
    module = importlib.import_module(module_name)
    tree = ast.parse(Path(module.__file__).read_text())
    yield module_name, ast.get_docstring(tree)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and not node.name.startswith("_"):
            yield f"{module_name}.{node.name}", ast.get_docstring(node)


def _selector_and_branches():
    context = _ir.new_context()
    leaf = lambda name, dtype: hawk.Value(_ir.leaf(context, "vocab_read", "plane_in", name, _ir.TensorType((), dtype)))  # noqa: E731
    return leaf("k", "i32"), [leaf("b0", "f64"), leaf("b1", "f64")]


def test_dispatch_refuses_the_old_selector_keyword_naming_index():
    selector, branches = _selector_and_branches()
    with pytest.raises(HawkError, match=r"kind= is not taken.*index"):
        m.dispatch(kind=selector, branches=branches)


def test_dispatch_takes_the_selector_as_index():
    selector, branches = _selector_and_branches()
    assert node_of(m.dispatch(index=selector, branches=branches)).field_text("kind") == "dispatch"


def test_dispatch_still_refuses_another_unknown_keyword_as_a_type_error():
    selector, branches = _selector_and_branches()
    with pytest.raises(TypeError, match="unexpected keyword argument 'selector'"):
        m.dispatch(selector, branches, selector=1)


@pytest.mark.parametrize(("name", "old_path"), [
    ("SettingError", "hawk.build_settings"),
    ("ShapeError", "hawk.frameworks._layout"),
    ("LayoutWarning", "hawk.frameworks._layout"),
    ("LayoutWarning", "hawk.frameworks"),
    ("FloatModeError", "hawk.frameworks._kernel_planes"),
    ("BufferRequirementError", "hawk.plans"),
])
def test_an_error_class_is_one_object_at_its_old_path_and_in_errors(name, old_path):
    assert getattr(importlib.import_module(old_path), name) is getattr(errors, name)
    assert name in errors.__all__


def test_the_errors_module_needs_only_the_standard_library():
    tree = ast.parse(Path(errors.__file__).read_text())
    imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    imported |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert imported <= {"collections.abc", "__future__"}


@pytest.mark.parametrize("path", _SENTENCE_FILES)
def test_no_sentence_names_an_internal_id(path):
    found = [(line, text) for line, text in _strings(path) if _ID.search(text)]
    assert not found


@pytest.mark.parametrize("module_name", _DOCSTRING_MODULES)
def test_a_public_docstring_names_no_other_library_word(module_name):
    found = [name for name, doc in _public_docstrings(module_name) if doc and _INTERNAL_WORDS.search(doc)]
    assert not found


@pytest.mark.parametrize(("path", "stale"), [
    ("trace/value.py", "is not a HAWK form"),
    ("trace/decl.py", "is not a HAWK declaration"),
    ("artifact/derivative.py", "so HAWK has no kind/wrt"),
    ("trace/reduce.py", "HAWK form"),
    ("diff/loops.py", "HAWK carries"),
])
def test_a_refusal_calls_the_product_hawk(path, stale):
    assert not [text for _, text in _strings(path) if stale in text]


_OLD_EXT_NAMES = {"SinkPolicy": "SinkContract", "sink_policy": "sink_contract", "SINK_POLICIES": "SINK_CONTRACTS"}


@pytest.mark.parametrize(("old", "new"), _OLD_EXT_NAMES.items())
def test_an_old_ext_name_is_refused_naming_the_new_one(old, new):
    import hawk.ext as ext

    with pytest.raises(HawkError, match=new):
        getattr(ext, old)
    with pytest.raises(HawkError, match=new):
        exec(f"from hawk.ext import {old}")  # noqa: S102


def test_ext_lists_only_the_new_names_and_does_not_answer_the_old_ones():
    import hawk.ext as ext

    listed = set(ext.__all__) | set(dir(ext))
    assert {"SinkContract", "sink_contract"} <= listed
    assert not listed & set(_OLD_EXT_NAMES)
    assert all(name not in vars(ext) for name in _OLD_EXT_NAMES)
    with pytest.raises(AttributeError):
        ext.no_such_name


def test_the_old_sink_spelling_banded_is_refused_naming_emulated():
    from hawk.ext import sink_contract

    with pytest.raises(HawkError, match="emulated"):
        sink_contract("banded")


def test_the_refusal_of_an_unbuilt_sink_contract_names_no_other_library_path():
    from hawk.ext import sink_contract

    with pytest.raises(HawkError) as refusal:
        sink_contract("emulated")
    assert "aether" not in str(refusal.value) and "/" not in str(refusal.value)


def test_the_package_lists_fields_and_not_its_old_name():
    assert "Fields" in hawk.__all__ and "Record" not in hawk.__all__


def test_no_sentence_of_hawk_says_lane_set():
    said = [
        f"{path.relative_to(_PACKAGE)}:{line}"
        for path in sorted(_PACKAGE.rglob("*.py"))
        for line, text in enumerate(path.read_text().splitlines(), 1)
        if "lane set" in text.lower()
    ]
    assert said == []


@pytest.mark.parametrize("path", ["frameworks/cupy.py", "frameworks/torch.py", "_place.py", "plans.py", "runtime.py"])
def test_a_sentence_names_a_gpu_a_device_not_a_card(path):
    assert not [line for line, text in _strings(path) if re.search(r"\bcards?\b", text)]


def test_a_sentence_calls_the_document_of_a_build_its_description_not_a_sidecar():
    said = [
        f"{path}:{line}"
        for path in sorted(str(p.relative_to(_PACKAGE)) for p in _PACKAGE.rglob("*.py"))
        for line, text in _strings(path)
        if " " in text and re.search(r"(?<!``)(?<![\w.])sidecars?\b(?!``)(?![(\[=])", text)
    ]
    assert said == []


def _precision_entries():
    """``{who: a call of the entry with the keywords given}`` of every entry that takes ``precision=``."""
    from hawk import embedded
    from hawk.artifact import build_one, build_source, describe, emit_source

    return {
        "hawk.build": lambda **kw: hawk.build([], **kw),
        "hawk.artifact.build_one": lambda **kw: build_one(None, None, name="k", **kw),
        "hawk.artifact.build_source": lambda **kw: build_source(None, None, targets=(), **kw),
        "hawk.artifact.describe": lambda **kw: describe([], **kw),
        "hawk.artifact.emit_source": lambda **kw: emit_source(None, **kw),
        "hawk.embedded.export": lambda **kw: embedded.export(None, None, **kw),
        "hawk.deploy": lambda **kw: hawk.deploy([], **kw),
    }


@pytest.mark.parametrize("who", sorted(_precision_entries()))
def test_the_old_precision_keyword_of_an_entry_is_refused_by_name_naming_precision(who):
    old = "scalar_type" if who == "hawk.deploy" else "mode"
    with pytest.raises(HawkError, match=rf"{re.escape(who)}: {old}= is not taken; the precision is precision="):
        _precision_entries()[who](**{old: "float32"})


@pytest.mark.parametrize("who", sorted(_precision_entries()))
@pytest.mark.parametrize("value", ["banded", "float16", "int32", None, "", "emulated_partial", 3])
def test_a_value_that_is_no_precision_is_refused_by_name(who, value):
    said = "is now precision='emulated'" if value == "banded" else "is no precision: write 'float64', 'float32' or 'emulated'"
    with pytest.raises(HawkError, match=rf"{re.escape(who)}: precision={re.escape(repr(value))} {re.escape(said)}"):
        _precision_entries()[who](precision=value)


@pytest.mark.parametrize(
    ("spelling", "word"),
    [(np.float32, "float32"), ("f4", "float32"), ("single", "float32"), (np.dtype("float32"), "float32"),
     (float, "float64"), ("d", "float64"), ("double", "float64"), ("float64", "float64"), ("emulated", "emulated")],
)
def test_a_numpy_spelling_of_a_float_type_is_its_precision(spelling, word):
    from hawk.artifact.build import precision_word

    assert precision_word(spelling, "hawk.deploy") == word


def test_a_class_word_names_the_one_served_target_of_its_class():
    from hawk import backends

    assert backends.exact_id("cpu") == "host"
    assert backends.exact_id("CPU") == "host"
    assert backends.exact_id("host") == "host"
    assert backends.exact_id("gpu") == "cuda"
    assert backends.device("gpu:1")[1:] == ("cuda", 1)
    assert hawk.targets.TARGETS["cpu"].id == "host"


def test_a_build_named_by_a_class_word_states_the_exact_id():
    from hawk.artifact.build import _target_ids

    assert _target_ids(("cpu", "gpu")) == ("host", "cuda")



def test_the_emulated_cells_take_their_type_from_the_runtimes_layout():
    from hawk import backends

    cell_bytes, _partial_bytes = backends.host()._runtime_door().emulated_layout()
    cells = hawk.emulated_pack([[1.0, 2.5], [-3.0, 0.0]])
    assert cells.dtype == np.dtype(f"u{cell_bytes}") and cells.shape == (2, 2)
    assert hawk.emulated_unpack(cells).tolist() == [[1.0, 2.5], [-3.0, 0.0]]


def test_hawk_writes_no_width_of_an_emulated_cell():
    import inspect

    from hawk import plans

    for function in (plans._emulated_cell, plans.emulated_pack, plans.emulated_unpack):
        assert not re.search(r"uint\d|\bu\d|\b(8|16)\b", inspect.getsource(function)), function.__name__


def test_an_option_named_by_a_class_word_reaches_the_target_of_that_class():
    from hawk import options

    given = {"cpu.profile": "native", "Host.cut": 1, "gpu.arch": "sm_61"}
    assert options.of_target(given, "host") == {"profile": "native", "cut": 1}
    assert options.of_target(given, "cuda") == {"arch": "sm_61"}


@pytest.mark.parametrize(("module", "old"), [("hawk.runtime", "through_door"), ("hawk.streams", "door_in_scope")])
def test_no_public_name_of_hawk_says_door(module, old):
    surface = importlib.import_module(module)
    assert not [name for name in surface.__all__ if "door" in name]
    with pytest.raises(HawkError, match=rf"{module}\.{old} is gone"):
        getattr(surface, old)


def test_a_returned_plan_backend_or_store_has_no_door_attribute():
    from hawk import backends, runtime

    for owner in (backends.Backend, runtime.BoundPlan, runtime.PlaneStore):
        assert not [name for name in dir(owner) if "door" in name and not name.startswith("_")], owner


def test_no_sentence_of_hawk_says_door():
    said = [
        f"{path}:{line}"
        for path in sorted(str(p.relative_to(_PACKAGE)) for p in _PACKAGE.rglob("*.py"))
        for line, text in _strings(path)
        if " " in text and re.search(r"\bdoors?\b", re.sub(r"``[^`]*``|:[a-z]+:`[^`]*`", "", text), re.IGNORECASE)
    ]
    assert said == []


#: The spellings that have one public path elsewhere now; a sentence of hawk that names one sends a user to a refusal. The
#: rows of ``retired.py`` name them on purpose: they are the refusals.
_RETIRED_SPELLINGS = re.compile(
    r"\bhawk\.runtime\.(run|load)\b|\bbuild_bundle\b|\bhawk\.empty\b|\bhawk\.BufferRequirementError\b|\breset_store\b"
    r"|\bmake_builder\b|\b(hawk\.math|m)\.random_"
)


def test_no_sentence_of_hawk_names_a_retired_spelling():
    said = [
        f"{path}:{line}"
        for path in sorted(str(p.relative_to(_PACKAGE)) for p in _PACKAGE.rglob("*.py"))
        if path != "retired.py"
        for line, text in _strings(path)
        if " " in text and _RETIRED_SPELLINGS.search(text)
    ]
    assert said == []


def test_the_sink_contracts_name_no_library_symbol():
    assert "hawk_abi" not in (hawk.ext.__doc__ or "")

