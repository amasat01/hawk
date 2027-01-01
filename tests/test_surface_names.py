# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The names a user types: the lazy doors, ``dir``, the spellings that are one object, the table of retired forms and the
submodule that shares its name with the decorator.

Rows that depend on a fresh import run in a child interpreter with this test's own environment."""

from __future__ import annotations

import importlib
import inspect
import os
from pathlib import Path
import subprocess
import sys

import pytest

import hawk
import hawk.ext
from hawk import HawkError, Index, Mutable, Scalar, Vector, kernel
from hawk import math as hm


def retired_table():
    return importlib.import_module("hawk.retired")


def fresh(code: str) -> str:
    """The output of ``code`` in a new interpreter that has imported nothing else of hawk."""
    done = subprocess.run(
        [sys.executable, "-c", code],
        env=dict(os.environ),
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def test_math_resolves_after_import_hawk_in_a_fresh_interpreter():
    assert fresh("import hawk; print(hawk.math.sin.__name__)") == "sin"


def test_dir_of_hawk_lists_each_name_once():
    assert fresh("import hawk; d = dir(hawk); print(len(d) - len(set(d)))") == "0"


def test_math_is_listed_among_the_names_of_hawk():
    assert "math" in dir(hawk) and "math" in hawk.__all__


@pytest.mark.parametrize(
    "alias, target",
    [
        ("max", "maximum"),
        ("min", "minimum"),
    ],
)
def test_each_math_alias_is_its_target(alias, target):
    assert getattr(hm, alias) is getattr(hm, target)


def test_the_kernel_door_of_hawk_is_still_the_decorator_and_the_trace_submodule_is_a_module():
    assert (
        fresh(
            "import hawk, hawk.trace as t, types; print(isinstance(t.kernel, types.ModuleType), "
            "callable(hawk.kernel), hawk.kernel is t.kernel.kernel)"
        )
        == "True True True"
    )


def _a_staged_read_by_plane():
    @kernel
    def staged(feat: hawk.Staged[Vector[4], 8], s: Index, y: Mutable[Scalar]):
        y = feat.at(plane=1, sample=s)

    return staged


def _a_kernel():
    @kernel
    def k(x: Scalar, y: Mutable[Scalar]):
        y = x

    return k


def _all_samples():
    return hawk.all_samples


def _accum():
    return hawk.Accum


def _reduce():
    return hawk.Reduce


def _store_through_the_view():
    @kernel
    def by_key(x: Scalar, sample: Index, y: Mutable[Scalar]):
        hawk.all_samples(y)[sample] += x


def _samples_axis():
    @kernel
    def k(v: Vector[3], t: Mutable[Scalar]):
        t = v.sum(axis="samples")


def _or_contract():
    @kernel
    def k(x: Scalar, sample: Index, bits: Mutable[Scalar]):
        hawk.scatter(bits, contract="or")[sample] |= x


def _ext_name(name: str):
    return lambda: getattr(hawk.ext, name)


def _math_name(name: str):
    return lambda: getattr(hm, name)


#: form -> (what triggers it, the names its sentence is filled with)
TRIGGERS = {
    "Accum": (_accum, {}),
    "Reduce": (_reduce, {}),
    "all_samples": (_all_samples, {}),
    "primitive": (lambda: hawk.primitive, {}),
    "lane_position": (lambda: hawk.lane_position, {}),
    "raw_device": (lambda: hawk.raw_device, {}),
    "RawBlock": (lambda: hawk.RawBlock, {}),
    "Kind lanes=": (
        lambda: hawk.ext.Kind("x", lanes=hawk.ext.IndexSet()),
        {"slug": "x"},
    ),
    "Kernel.lane_space": (lambda: _a_kernel().lane_space, {}),
    "Plan.run": (lambda: importlib.import_module("hawk.plans").Plan(None, hawk.HostTeam, None, None).run, {}),
    "planes attribute": (
        lambda: object.__new__(importlib.import_module("hawk.runtime").BoundPlan).planes,
        {"owner": "BoundPlan"},
    ),
    "reorder planes=": (lambda: hawk.reorder(planes=[], order=[]), {}),
    "Kernel.planes": (lambda: _a_kernel().planes, {}),
    "Kernel planes=": (lambda: hawk.Kernel("again", _a_kernel().sinks, planes={}), {}),
    "geometry.PLANES": (lambda: importlib.import_module("hawk.geometry").PLANES, {}),
    "Edge.plane": (lambda: importlib.import_module("hawk.graph").Edge(0, 1, None, "ORDER").plane, {}),
    "Staged plane axis": (lambda: _a_staged_read_by_plane(), {}),
    "correction_name plane=": (lambda: importlib.import_module("hawk.trace.decl").correction_name(plane="acc"), {}),
    "Artifact.entries": (
        lambda: (
            importlib.import_module("hawk.artifact")
            .Artifact("k", Path("out"), Path("out"), {}, Path("out/k"), True, None)
            .entries
        ),
        {},
    ),
    "hawk.artifact.Entry": (lambda: importlib.import_module("hawk.artifact").Entry, {}),
    "all_samples store": (_store_through_the_view, {"line": 0}),
    "axis='samples'": (_samples_axis, {"op": "sum"}),
    "contract='or'": (
        _or_contract,
        {"where": "hawk.scatter(bits)[key] |= v", "name": "bits"},
    ),
    "dispatch kind=": (lambda: hm.dispatch(kind=1, branches=[1.0, 2.0]), {}),
    "layout component": (
        lambda: _bridge_layout("component"),
        {"who": "hawk.frameworks.jax", "word": "component", "new": "samples_last"},
    ),
    "layout sample": (
        lambda: _bridge_layout("sample"),
        {"who": "hawk.frameworks.jax", "word": "sample", "new": "samples_first"},
    ),
    "sink banded": (lambda: hawk.ext.sink_contract("banded"), {}),
    "ext.SinkPolicy": (_ext_name("SinkPolicy"), {}),
    "ext.sink_policy": (_ext_name("sink_policy"), {}),
    "ext.SINK_POLICIES": (_ext_name("SINK_POLICIES"), {}),
    "ext.listed_lanes": (_ext_name("listed_lanes"), {}),
    "ext.check_lane_set": (_ext_name("check_lane_set"), {}),
    "Record": (lambda: hawk.Record, {}),
    "banded_pack": (lambda: hawk.banded_pack, {}),
    "banded_unpack": (lambda: hawk.banded_unpack, {}),
    "precision banded": (lambda: hawk.deploy([], precision="banded"), {"who": "hawk.deploy"}),
    "backends.place": (lambda: importlib.import_module("hawk.backends").place, {}),
    "runtime.through_door": (lambda: importlib.import_module("hawk.runtime").through_door, {}),
    "streams.door_in_scope": (lambda: importlib.import_module("hawk.streams").door_in_scope, {}),
    "hawk.artifact.build one kernel": (
        lambda: importlib.import_module("hawk.artifact").build_one,
        {"name": "hawk.artifact.build_one"},
    ),
    "build setting keyword": (
        lambda: hawk.build([], wide_form="thread"),
        {"key": "wide_form"},
    ),
    "reverse contract word": (
        lambda: importlib.import_module("hawk.runner").check_reverse_options(False, "auto", "hawk.reverse"),
        {"who": "hawk.reverse", "word": "auto"},
    ),
    "math.select": (_math_name("select"), {}),
    "math.vsum": (_math_name("vsum"), {}),
    "math.land": (_math_name("land"), {}),
    "math.lor": (_math_name("lor"), {}),
    "math.lnot": (_math_name("lnot"), {}),
    "math.arg": (_math_name("arg"), {}),
    "math.real": (_math_name("real"), {}),
    "math.lu": (_math_name("lu"), {}),
    "math.absolute": (_math_name("absolute"), {}),
    "math.power": (_math_name("power"), {}),
    "empty": (lambda: hawk.empty, {}),
    "BufferRequirementError": (lambda: hawk.BufferRequirementError, {}),
    "hawk.artifact.build_bundle": (lambda: importlib.import_module("hawk.artifact").build_bundle, {}),
    "build record window": (lambda: hawk.build([], record=16), {"who": "hawk.build", "window": 16}),
    "backends.reset_store": (lambda: importlib.import_module("hawk.backends").reset_store, {}),
    "graph_builder.make_builder": (lambda: importlib.import_module("hawk.graph_builder").make_builder, {}),
}


def _bridge_layout(word):
    from hawk.frameworks._layout import CallLayout

    return CallLayout("hawk.frameworks.jax", word)


def test_every_retired_form_has_a_row_and_every_row_a_form():
    readers = set(PINNED_MOVED) | {"sink contribute", "sink store"}
    assert set(retired_table().RETIRED) == set(TRIGGERS) | readers


@pytest.mark.parametrize("form", sorted(TRIGGERS))
def test_a_retired_form_is_refused_with_the_words_of_its_row(form):
    trigger, names = TRIGGERS[form]
    with pytest.raises(HawkError) as got:
        trigger()
    words = retired_table().RETIRED[form].format(**names)
    if form == "all_samples store":
        words = words.split(": ", 1)[1]
    assert words in str(got.value)


#: each retired hawk.math name and the spelling its sentence names.
MATH_REPLACEMENTS = {
    "select": "where",
    "vsum": "sum",
    "land": "logical_and",
    "lor": "logical_or",
    "lnot": "logical_not",
    "arg": "angle",
    "real": "floating",
    "lu": "lu_factor",
    "absolute": "abs",
    "power": "pow",
}


@pytest.mark.parametrize("old, new", sorted(MATH_REPLACEMENTS.items()))
def test_a_retired_math_name_is_not_exported_and_its_sentence_names_the_new_spelling(old, new):
    assert old not in hm.__all__ and new in dir(hm)
    assert f"hawk.math.{new}" in retired_table().RETIRED[f"math.{old}"]
    assert set(MATH_REPLACEMENTS) == set(retired_table().RETIRED_MATH_NAMES)


def test_the_store_refusal_names_the_line_of_the_store():
    with pytest.raises(HawkError) as got:
        _store_through_the_view()
    first = inspect.getsourcelines(_store_through_the_view)[1]
    assert f"line {first + 3}: hawk.all_samples is gone" in str(got.value)


def test_refuse_retired_raises_the_row_with_its_names_filled_in():
    with pytest.raises(
        HawkError,
        match=r"x\.max\(axis='samples'\) is gone: the max over every sample is hawk\.max\(x\)",
    ):
        retired_table().refuse_retired("axis='samples'", op="max")


def test_refuse_retired_names_an_unknown_form_instead_of_guessing():
    with pytest.raises(KeyError, match="nothing"):
        retired_table().refuse_retired("nothing")


# The words of the refusals that other modules raise are pinned here as they have always read; each reader takes its
# sentence from the table.
PINNED_MOVED = {
    "mode 'enabled'": "switch a launch between replays with Graph.set_member_enabled, or route with mode='conditional'",
    "mode 'rebuild'": "route with mode='conditional'; a changed routing never needs a new recording",
    "reduce policy=": 'choose how a sum is added with contract=: "compensated" for the old "compensated" and "auto", "fixed" for the old "ordered"',
    "reduce comp=": 'there is no companion array; contract="compensated" (the default) keeps the partial error inside the reduction',
    "reverse returns=": "gradients are NumPy arrays on the host: convert one with hawk.to_numpy(gradient)",
    "reverse policy=": 'choose how the sums over samples of a gradient are added with contract=: "compensated" for the old '
    '"compensated" and "auto"; the library adds them in one compensated order, so the old "ordered" has none',
    "precision keyword": "the precision is precision=: 'float64', 'float32' (or any NumPy spelling of them) or 'emulated'",
    "graph target options": "a graph runs where its arrays live: place them with hawk.asarray(device=), or choose targets and dispatch per kernel "
    "with hawk.deploy(targets=, dispatch=)",
}


def _moved_refusals() -> dict:
    """``{row of the retired table: the message of the refusal that reads it}`` for each moved keyword, raised by its reader."""
    from hawk import collectives, graph

    return {
        "reduce policy=": str(
            raised(lambda: collectives.reduce(None, "sum", policy="x"))
        ),
        "reduce comp=": str(raised(lambda: collectives.reduce(None, "sum", comp="x"))),
        "reverse returns=": str(raised(lambda: graph.reverse(None, {}, returns=True))),
        "reverse policy=": str(raised(lambda: graph.reverse(None, {}, policy="auto"))),
        "graph target options": str(raised(lambda: hawk.Graph().build(device=0))),
        "precision keyword": str(raised(lambda: hawk.deploy([], scalar_type="float32"))),
    }


def test_the_moved_keyword_and_mode_refusals_keep_their_words():
    from hawk import compose

    assert [
        str(raised(lambda m=m: compose.GraphComposer(mode=m)))
        for m in ("enabled", "rebuild")
    ] == [
        f"GraphComposer: mode {m!r} is not offered; {PINNED_MOVED[f'mode {m!r}']}"
        for m in ("enabled", "rebuild")
    ]
    for row, message in _moved_refusals().items():
        assert PINNED_MOVED[row] in message, (row, message)


def test_the_sink_method_refusals_keep_their_words():
    from hawk.trace.value import retired_sink_method

    assert (
        retired_sink_method("t", "contribute")
        == "'t': write t = hawk.sum(v) (or hawk.max/min/mean)"
    )
    expected = "'t': write hawk.scatter(t)[key] += v (accumulate by key) or hawk.scatter(t)[key] = v (store by key)"
    assert (
        retired_sink_method("t", "add") == retired_sink_method("t", "write") == expected
    )


def raised(call):
    with pytest.raises(HawkError) as got:
        call()
    return got.value


def test_the_readers_take_their_sentences_from_the_table():
    from hawk import compose

    rows = retired_table().RETIRED
    for mode in ("enabled", "rebuild"):
        assert rows[f"mode {mode!r}"] in str(
            raised(lambda m=mode: compose.GraphComposer(mode=m))
        )
    for row, message in _moved_refusals().items():
        assert rows[row] in message, (row, message)
    assert set(PINNED_MOVED) <= set(rows) and {"sink contribute", "sink store"} <= set(
        rows
    )


def test_unary_plus_traces_to_the_value_itself():
    from hawk.trace.value import Value

    @kernel
    def plus(x: Scalar, y: Mutable[Scalar]):
        y = +x

    @kernel
    def plain(x: Scalar, y: Mutable[Scalar]):
        y = x

    assert hawk._ir.digest(plus.walk) == hawk._ir.digest(plain.walk)
    assert "__pos__" in vars(Value)


def test_the_where_spelling_keeps_the_note_on_integer_branches():
    assert "integer" in hm.where.__doc__ and "refused" in hm.where.__doc__


# The sentences of the forms the table has always held, as they have always read: a changed word is a changed refusal.
PINNED_FIRST = {
    "Accum": 'Accum is gone: declare Mutable["bin":n] and write hawk.scatter(bins)[key] += term in the body',
    "Reduce": "Reduce is gone: write total = hawk.sum(term) (or return it)",
    "all_samples": 'hawk.all_samples is gone. all_samples(x).sum() is hawk.sum(x) (max/min/mean the same; over="<axis>" keeps the other sample axes); all_samples(x)[mask].sum() is hawk.sum(x, where=mask); all_samples(m).rows[0].sum() is hawk.sum(m.rows[0]); all_samples(y)[key] += v is hawk.scatter(y)[key] += v; all_samples(y)[mask] = v is y = m.where(mask, v, y); all_samples(u)[i] is u.at(i)',
    "all_samples store": "line {line}: hawk.all_samples is gone: a store by key is hawk.scatter(y)[key] += v (or = v), and a masked store keeps the old value where the mask is false: y = m.where(mask, v, y)",
    "axis='samples'": "x.{op}(axis='samples') is gone: the {op} over every sample is hawk.{op}(x), over some sample axes hawk.{op}(x, over=...)",
    "contract='or'": "{where}: contract='or' is gone: write hawk.scatter({name})[key] |= bits",
}


def test_the_first_six_sentences_read_as_they_always_have():
    rows = retired_table().RETIRED
    assert {form: rows[form] for form in PINNED_FIRST} == PINNED_FIRST


def test_the_samples_axis_refusal_names_the_fold_that_was_asked():
    with pytest.raises(
        HawkError,
        match=r"x\.max\(axis='samples'\) is gone: the max over every sample is hawk\.max\(x\)",
    ):

        @kernel
        def k(v: Vector[3], t: Mutable[Scalar]):
            t = v.max(axis="samples")


def test_the_package_has_no_attribute_named_after_a_row_that_is_not_a_name():
    assert not hasattr(hawk, "sink store") and not hasattr(hawk, "mode 'enabled'")
