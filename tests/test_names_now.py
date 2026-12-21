# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The names and sentences a user reads: the dispatch selector, the error classes' one home, and wording without internal ids."""

from __future__ import annotations

import ast
import importlib
import re
from pathlib import Path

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
