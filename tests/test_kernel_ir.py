# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``kernel.ir``: the reading form a person prints, and the exact form a build hands the backend.

The reading form of 31 kernels (loops with and without a break, groups, reductions over samples, scatters, chains,
functions, derivatives, factorisations, random draws) is pinned against recorded texts in ``data/kernel_ir``; they are
written by the IR library from hawk's words table, so a change in either shows here. The exact form is compared with
the text the build itself hands the backend, an independent path through the build's job. hawk's words are resolved on
hawk's public surface, so a renamed public name turns a row red. A kernel per public function of ``hawk.math`` shows
that each prints in hawk's words, or under a key the IR library prints for an operation hawk has no call for.
"""

from __future__ import annotations

import importlib
import inspect
import json
import re
import statistics
import time
from pathlib import Path

import pytest

import hawk
import hawk.diff
import hawk.math as m
from hawk import (
    Grid,
    HawkError,
    Index,
    Matrix,
    Mutable,
    Param,
    Quat,
    Scalar,
    Table,
    Vector,
    _ir,
)
from hawk.build_settings import default_settings
from hawk.trace.ir_view import WORDS
from hawk.trace.kernel import Kernel

_build = importlib.import_module("hawk.artifact.build")
GroupScope = importlib.import_module("hawk.trace.group").GroupScope
LoadedKernel = importlib.import_module("hawk.runtime").LoadedKernel

DATA = Path(__file__).parent / "data" / "kernel_ir"
HEADER = "shapes per sample, types as traced (before a build's precision=)"

# ---- the 31 reference kernels ----


def k_elementwise():
    @hawk.kernel
    def square_plus(x: Scalar, y: Mutable[Scalar]):
        y = x * x + 1.0

    return square_plus


def k_param():
    @hawk.kernel
    def drag(v: Vector[3], cd: Param[Scalar], a: Mutable[Vector[3]]):
        speed = m.sqrt(m.dot(v, v))
        a = -cd * speed * v

    return drag


def k_where():
    @hawk.kernel
    def clip(x: Scalar, y: Mutable[Scalar]):
        y = m.where(x > 0.0, x, -x)

    return clip


def k_dispatch():
    @hawk.kernel
    def pick(x: Scalar, k: Index, y: Mutable[Scalar]):
        y = m.dispatch(k, [x, 2.0 * x, m.exp(x)])

    return pick


def k_loop():
    @hawk.kernel
    def power(x: Scalar, y: Mutable[Scalar]):
        acc = 1.0
        for i in range(4):
            acc = acc * x
        y = acc

    return power


def k_group():
    @hawk.kernel
    def lane_sum(x: Scalar, y: Mutable[Scalar]):
        with hawk.group(lanes=8) as g:
            y = g.sum(x)

    return lane_sum


def k_sum():
    @hawk.kernel
    def energy(v: Vector[3], total: Mutable[Scalar]):
        total = hawk.sum(m.dot(v, v))

    return energy


def k_scatter():
    @hawk.kernel
    def histogram(x: Scalar, sample: Index, acc: Mutable[Scalar]):
        hawk.scatter(acc)[sample] += x * x

    return histogram


def k_jvp():
    return Kernel("drag_jvp", hawk.diff.jvp(k_param()))


def k_chain():
    @hawk.kernel
    def double(x: Scalar, y: Mutable[Scalar]):
        y = 2.0 * x

    @hawk.kernel
    def shift(y: Scalar, z: Mutable[Scalar]):
        z = y + 1.0

    return hawk.chain(double, shift, name="two_stages")


def k_if():
    @hawk.kernel
    def relu(x: Scalar, y: Mutable[Scalar]):
        y = 0.0
        if x > 0.0:
            y = x

    return relu


def k_break():
    @hawk.kernel
    def first_cross(x: Scalar, lim: Param, y: Mutable[Scalar]):
        s = x
        for _k in range(8):
            s = s * 1.2
            if s > lim:
                break
        y = s

    return first_cross


def k_table():
    @hawk.kernel
    def gather(
        table: Table[Scalar], where: Index, w: Matrix[2, 2], y: Mutable[Vector[2]]
    ):
        y = table.at(where) * (w @ m.vec([1.0, 2.0]))

    return gather


def k_sum_over():
    @hawk.kernel
    def row_sums(sample: Grid["a", "b":4], x: Scalar, t: Mutable[Scalar, "a":2]):  # noqa: F821
        t = hawk.sum(x, over="b") * 2.0

    return row_sums


def k_group_key():
    @hawk.kernel
    def keyed(cell: Index, x: Scalar, y: Mutable[Scalar]):
        with hawk.group(key=cell, keys=4, max_size=16) as g:
            y = g.sum(x)

    return keyed


def k_vjp():
    @hawk.kernel
    def drag(v: Vector[3], cd: Param[Scalar], a: Mutable[Vector[3]]):
        a = -cd * m.sqrt(m.dot(v, v)) * v

    return Kernel("drag_vjp", hawk.diff.vjp(drag))


def k_vjp_loop():
    @hawk.kernel
    def power(x: Scalar, y: Mutable[Scalar]):
        acc = 1.0
        for _i in range(4):
            acc = acc * x + m.sin(acc)
        y = acc

    return Kernel("power_vjp", hawk.diff.vjp(power))


def k_nested_break():
    @hawk.kernel
    def nest(x: Scalar, lim: Param, y: Mutable[Scalar]):
        s = x
        for i in range(3):
            for i in range(5):  # noqa: B007 - the inner loop reuses the outer name on purpose
                s = s * 1.1 + i
                if s > lim:
                    break
        y = s

    return nest


def k_shadow():
    @hawk.kernel
    def shadow(x: Scalar, y: Mutable[Scalar]):
        x0 = x
        for _k in range(3):
            x = x + x0
        y = x

    return shadow


def k_chol():
    @hawk.kernel
    def chol(a: Matrix[3, 3], b: Vector[3], y: Mutable[Vector[3]]):
        f, _info = m.cholesky(a)
        y = m.cho_solve(f, b)

    return chol


def k_random():
    @hawk.kernel
    def noisy(x: Scalar, seed: Index, ctr: Index, y: Mutable[Scalar]):
        y = x + m.random.normal(seed, ctr, 0.0, 0.1) * m.random.uniform(seed, ctr + 1)

    return noisy


def k_chain2():
    @hawk.kernel
    def first(x: Scalar, y: Mutable[Scalar]):
        y = 2.0 * x

    @hawk.kernel
    def second(x: Scalar, y: Scalar, z: Mutable[Scalar]):
        z = y - x

    return hawk.chain(first, second, name="two")


def k_nested_choice():
    @hawk.kernel
    def pick(x: Scalar, k: Index, y: Mutable[Scalar]):
        if x > 0.0:
            if x > 1.0:
                y = m.dispatch(k, [x, m.exp(x)])
            else:
                y = m.where(x < 0.5, -x, x * x)
        else:
            y = 0.0

    return pick


def k_negpow():
    @hawk.kernel
    def negpow(x: Scalar, y: Mutable[Scalar], z: Mutable[Scalar]):
        y = m.pow(-2.0, x)
        z = -m.pow(2.0, x)

    return negpow


def k_words():
    @hawk.kernel
    def words(x: Scalar, n: Index, y: Mutable[Scalar], r: Mutable[Index]):
        y = m.round(m.minimum(x, 1.0)) + m.min(x, 2.0)
        r = m.remainder(n, 3) + n // 2

    return words


def k_f32():
    @hawk.kernel
    def mixed(x: Scalar, y: Mutable[Scalar]):
        y = m.fma(x, x, 1.0)

    return mixed


def k_two_calls():
    @hawk.function
    def drag(v: Vector[3], rho: Scalar) -> Vector[3]:
        return v * (rho * m.norm(v))

    @hawk.kernel
    def two_calls(
        v: Vector[3], w: Vector[3], rho: Param[Scalar], a: Mutable[Vector[3]]
    ):
        a = drag(v, rho) + drag(w, rho)

    return two_calls


def k_two_calls_jvp():
    return Kernel("two_calls_jvp", hawk.diff.jvp(k_two_calls()))


def k_tail_break():
    @hawk.kernel
    def tail_break(x: Scalar, lim: Param, y: Mutable[Scalar]):
        s = x
        for _k in range(8):
            s = s * 1.2
            if s > lim:
                break
        y = s

    return tail_break


def k_head_break():
    @hawk.kernel
    def head_break(x: Scalar, lim: Param, y: Mutable[Scalar]):
        s = x
        for _k in range(8):
            if s * 1.2 > lim:
                break
            s = s * 1.2
        y = s

    return head_break


def k_middle_break():
    @hawk.kernel
    def middle_break(x: Scalar, lim: Param, tau: Mutable[Scalar], y: Mutable[Scalar]):
        s = x
        t = 0.0
        r = -1.0
        for _k in range(6):
            s = m.sin(s) + s * 1.2
            t = t + 0.1
            if s > lim:
                r = t + 0.25 * s
                break
        tau = r
        y = s

    return middle_break


REFERENCE = {
    name.removeprefix("k_"): make
    for name, make in dict(globals()).items()
    if name.startswith("k_")
}


def test_there_are_31_reference_kernels_each_with_a_recorded_reading():
    assert len(REFERENCE) == 31
    assert sorted(p.stem for p in DATA.glob("*.txt")) == sorted(REFERENCE)


@pytest.mark.parametrize("name", sorted(REFERENCE))
def test_the_reading_form_of_a_reference_kernel_is_its_recorded_text(name):
    recorded = (DATA / f"{name}.txt").read_text(encoding="utf-8").rstrip("\n")
    assert str(REFERENCE[name]().ir) == recorded


# ---- the view ----


def test_the_header_names_the_kernel_and_says_the_types_are_as_traced():
    kernel = k_param()
    assert str(kernel.ir).splitlines()[0] == f"kernel drag, {HEADER}"


def test_a_chain_shows_its_composed_body_and_names_its_stages_each_with_its_own_ir():
    chain = k_chain()
    first = str(chain.ir).splitlines()[0]
    assert (
        first
        == f"kernel two_stages, {HEADER}; runs as stages double, shift (each has its own .ir)"
    )
    assert [str(member.ir).splitlines()[0] for member in chain.members] == [
        f"kernel double, {HEADER}",
        f"kernel shift, {HEADER}",
    ]


def test_repr_is_the_reading_form_and_print_shows_it(capsys):
    view = k_loop().ir
    assert repr(view) == str(view)
    print(view)
    assert capsys.readouterr().out == str(view) + "\n"


def test_ir_is_read_only_and_as_text_takes_no_argument():
    kernel = k_elementwise()
    with pytest.raises(AttributeError):
        kernel.ir = None
    with pytest.raises(TypeError):
        kernel.ir.as_text("exact")


def test_each_access_is_a_new_view_holding_the_kernels_sinks():
    kernel = k_loop()
    assert kernel.ir is not kernel.ir
    assert kernel.ir._sinks is kernel.sinks


def test_the_view_offers_no_node_access_iteration_comparison_or_second_text():
    view = k_loop().ir
    public = {name for name in dir(view) if not name.startswith("_")}
    assert public == {"as_text"}
    with pytest.raises(TypeError):
        iter(view)
    assert view != k_loop().ir


def test_nothing_is_added_to_the_names_of_hawk():
    names = set(dir(hawk))
    assert (
        not {"ir", "KernelIR", "ir_view", "reading_text", "dump_ir", "show_ir"} & names
    )


def test_a_loaded_kernel_holds_no_ir():
    assert not hasattr(LoadedKernel, "ir") and not hasattr(LoadedKernel, "sinks")


def test_a_kernel_ir_is_one_reading_of_the_library():
    """The reading form is the IR library's text in hawk's words under hawk's header, nothing re-ordered or re-worded."""
    kernel = k_two_calls()
    body = _ir.reading_text(kernel.sinks, WORDS).rstrip()
    assert str(kernel.ir) == f"kernel two_calls, {HEADER}\n{body}"


# ---- the exact form is the build's text ----


def _build_text(kernel) -> str:
    """The text the build's job hands the backend for ``kernel`` (read from the job, with no lowering or compile)."""
    job = _build._job([kernel], [kernel.name], targets=("host",), precision="float64", kind=kernel.kind, options={}, opt_level="",
                      defines=(), cfg=default_settings(), recordings=[()], derivatives=[None], root=_build.default_cache_dir(),
                      exports_block=False, tools_needed=False)  # fmt: skip
    (text,) = _build.build_inputs(job)["dumps"]
    return text


@pytest.mark.parametrize(
    "name",
    ["param", "break", "group_key", "jvp", "two_calls", "scatter", "nested_break"],
)
def test_as_text_is_the_text_a_build_hands_the_backend(name):
    kernel = REFERENCE[name]()
    assert kernel.ir.as_text() == _build_text(kernel)


def test_as_text_names_its_ir_contract_on_its_first_line():
    assert k_elementwise().ir.as_text().startswith("raptor.ir.dump/")


# ---- the words table ----


def test_the_library_takes_hawks_words_table_for_every_category():
    table = json.loads(WORDS)
    assert set(table) == {"role", "tag", "dtype", "call", "keyword"}
    for name in ("param", "group", "words", "sum_over", "scatter", "two_calls"):
        kernel = REFERENCE[name]()
        assert _ir.reading_text(kernel.sinks, WORDS)


def test_index_integers_print_index32_and_index64():
    table = json.loads(WORDS)
    assert (table["dtype"]["i32"], table["dtype"]["i64"]) == ("index32", "index64")
    assert "astype(n, index32)" in str(k_words().ir)


def test_a_refused_table_arrives_as_a_hawk_error_with_the_librarys_code():
    kernel = k_words()
    planted = json.dumps({"dtype": {"i32": "int32", "int32": "int32"}})
    with pytest.raises(
        HawkError, match='"dtype" prints "int32" for "i32" and "int32"'
    ) as refused:
        _ir.reading_text(kernel.sinks, planted)
    library = refused.value.__cause__
    assert isinstance(library, ValueError) and refused.value.code == getattr(
        library, "code", None
    )
    with pytest.raises(HawkError, match="Op.sellect"):
        _ir.reading_text(kernel.sinks, json.dumps({"call": {"Op.sellect": "where"}}))


def _public(word: str):
    """What a call word names on hawk's surface: ``g.<m>`` on a group (a method, or the rank and size it reads),
    ``hawk.<f>`` on hawk, else hawk.math then hawk; ``None`` when there is no such name."""
    if word.startswith("g."):
        return getattr(GroupScope, word[2:], None)
    if word.startswith("hawk."):
        return getattr(hawk, word[5:], None)
    return getattr(m, word, None) or getattr(hawk, word, None)


def unresolved(table: dict) -> list:
    """The words of ``table`` that hawk's public surface does not have, each with why."""
    out = [
        f"call {key} -> {word!r}: no public name"
        for key, word in table["call"].items()
        if _public(word) is None
    ]
    for key, word in table["keyword"].items():
        call = _public(table["call"].get(key.split(".")[0], ""))
        if call is None or word not in inspect.signature(call).parameters:
            out.append(f"keyword {key} -> {word!r}: not a parameter of its call")
    for category in ("role", "tag"):
        out += [f"{category} {key} -> {word!r}: not a public name of hawk" for key, word in table[category].items()
                if word != "array" and word not in dir(hawk)]  # fmt: skip
    out += [
        f"dtype {key} -> {word!r}: not a dtype word"
        for key, word in table["dtype"].items()
        if not re.fullmatch(r"(float|index|u?int)(32|64)|bool", word)
    ]
    return out


def test_every_word_of_hawks_table_is_a_public_name_of_hawk():
    assert unresolved(json.loads(WORDS)) == []


def test_a_renamed_public_call_turns_the_words_check_red():
    table = json.loads(WORDS)
    table["call"]["Op.min"] = "minimum_renamed"
    table["keyword"]["Group.count"] = "lane_count"
    table["role"]["uniform"] = "Parameter"
    assert len(unresolved(table)) == 3


# ---- one kernel per public function of hawk.math ----

#: The classes the reading form prints in the generic form, having no form of their own.
GENERIC_CLASSES = {
    "RoleConst",
    "SampleIndex",
    "SamplePosition",
    "AxisExtent",
    "Sample",
    "TapeWrite",
    "Finish",
    "LoopCount",
    "Scratch",
}

#: The operations hawk has no public call for, printed under the IR's key: a draw's primitive (its public names are
#: being settled), a factorisation and its parts (the public call returns a pair) and a component of a matrix (written
#: ``a[i, j]``; the reading writes only a vector's component as an index).
NO_HAWK_CALL = {
    "Op.random_uniform", "Op.random_normal",
    "Op.chol", "Op.chol_factor", "Op.chol_from", "Op.chol_info", "Op.lu", "Op.lu_det", "Op.lu_info",
    "Op.eigh", "Op.eigh_w", "Op.eigh_v", "Op.eigh_info", "Op.lstsq", "Op.lstsq_info", "Op.qr", "Op.qr_info",
    "Op.component",
}  # fmt: skip

BY_FUNCTION = {}


def _calls(*names):
    """Register the decorated kernel as the one that calls each of ``names``."""

    def register(kernel):
        for name in names:
            BY_FUNCTION[name] = kernel
        return kernel

    return register


def _of_one(name: str, arity: int) -> Kernel:
    """A kernel that calls ``hawk.math.<name>`` once on ``arity`` scalars."""
    f = getattr(m, name)
    if arity == 1:

        @hawk.kernel
        def unary(x: Scalar, y: Mutable[Scalar]):
            y = f(x)

        return unary

    @hawk.kernel
    def binary(x: Scalar, z: Scalar, y: Mutable[Scalar]):
        y = f(x, z)

    return binary


for _name in (
    "abs acos acosh asin asinh atan atanh cbrt ceil cos cosh erf erfc exp exp2 expm1 floor log log10 log1p log2 "
    "rint round rsqrt sign sin sinh spacing sqrt tan tanh trunc"
).split():
    BY_FUNCTION[_name] = _of_one(_name, 1)
for _name in "atan2 copysign fdim fmax fmin fmod hypot max maximum min minimum pow remainder".split():
    BY_FUNCTION[_name] = _of_one(_name, 2)


@_calls("isfinite", "isinf", "isnan", "where")
@hawk.kernel
def checks_of_a_value(x: Scalar, y: Mutable[Scalar]):
    y = (
        m.where(m.isfinite(x), 1.0, x)
        + m.where(m.isinf(x), 2.0, x)
        + m.where(m.isnan(x), 3.0, x)
    )


@_calls("fma", "clip")
@hawk.kernel
def three_operands(x: Scalar, z: Scalar, y: Mutable[Scalar]):
    y = m.fma(x, z, 1.0) + m.clip(x, 0.0, 1.0)


@_calls("logical_and", "logical_or", "logical_not")
@hawk.kernel
def logic(x: Scalar, y: Mutable[Scalar]):
    y = m.where(
        m.logical_or(m.logical_and(x > 0.0, x < 1.0), m.logical_not(x < 2.0)), x, -x
    )


@_calls("floating", "int32", "uint32", "index")
@hawk.kernel
def casts(x: Scalar, k: Index, y: Mutable[Scalar]):
    y = m.floating(m.int32(x)) + m.floating(m.index(x, 4)) + m.floating(m.uint32(k))


@_calls("dot", "norm", "sum", "mean", "cross", "vec", "argmax")
@hawk.kernel
def vectors(v: Vector[3], w: Vector[3], y: Mutable[Vector[3]]):
    y = m.cross(v, w) * (m.dot(v, w) + m.norm(v) + m.sum(v) + m.mean(w)) + m.vec(
        1.0, 2.0, m.floating(m.argmax(v))
    )


@_calls("outer", "transpose", "trace", "diag", "diagonal", "tril", "eye", "mat", "det")
@hawk.kernel
def matrices(v: Vector[2], a: Matrix[2, 2], y: Mutable[Matrix[2, 2]]):
    y = (m.outer(v, v) + m.transpose(a) * m.trace(a) + m.diag(m.diagonal(a)) + m.tril(a) + m.eye(2) * m.det(a)
         + m.mat([[v[0], v[1]], [v[1], v[0]]]))  # fmt: skip


@_calls("inv")
@hawk.kernel
def inverse(a: Matrix[3, 3], y: Mutable[Matrix[3, 3]]):
    ainv, _info = m.inv(a)
    y = ainv


@_calls("solve")
@hawk.kernel
def solved(a: Matrix[3, 3], b: Vector[3], y: Mutable[Vector[3]]):
    x, _info = m.solve(a, b)
    y = x


@_calls("lu_factor", "lu_solve")
@hawk.kernel
def by_lu(a: Matrix[3, 3], b: Vector[3], y: Mutable[Vector[3]]):
    f, _info = m.lu_factor(a)
    y = m.lu_solve(f, b)


@_calls("cholesky", "cho_solve")
@hawk.kernel
def by_cholesky(a: Matrix[3, 3], b: Vector[3], y: Mutable[Vector[3]]):
    f, _info = m.cholesky(a)
    y = m.cho_solve(f, b)


@_calls("chol_from")
@hawk.kernel
def from_a_lower_factor(a: Matrix[3, 3], b: Vector[3], y: Mutable[Vector[3]]):
    f, _info = m.chol_from(m.tril(a))
    y = m.cho_solve(f, b)


@_calls("eigh")
@hawk.kernel
def eigenvalues(a: Matrix[3, 3], y: Mutable[Vector[3]]):
    w, _v, _info = m.eigh(a)
    y = w


@_calls("lstsq")
@hawk.kernel
def least_squares(j: Matrix[3, 2], r: Vector[3], y: Mutable[Vector[2]]):
    x, _info = m.lstsq(j, r)
    y = x


@_calls("lm_step")
@hawk.kernel
def damped_step(j: Matrix[3, 2], r: Vector[3], y: Mutable[Vector[2]]):
    y = m.lm_step(j, r, 0.1)


@_calls("abs2", "angle", "cmul", "conj")
@hawk.kernel
def complex_pair(z: Vector[2], y: Mutable[Vector[2]]):
    y = m.cmul(z, m.conj(z)) * (m.abs2(z) + m.angle(z))


@_calls("quat_mul", "quat_conj", "quat_recip", "quat_rotate", "as_pure", "as_vec3")
@hawk.kernel
def quaternions(q: Quat, v: Vector[3], y: Mutable[Vector[3]]):
    y = m.quat_rotate(m.quat_mul(q, m.quat_recip(m.quat_conj(q))), v) + m.as_vec3(
        m.as_pure(v)
    )


@_calls("ray_aabb", "ray_sphere", "ray_tri")
@hawk.kernel
def rays(o: Vector[3], d: Vector[3], y: Mutable[Vector[4]]):
    y = (
        m.ray_aabb(o, d, o - 1.0, o + 1.0)
        + m.ray_sphere(o, d, o, 1.0)
        + m.ray_tri(o, d, o, o + 1.0, d)
    )


@_calls("random.uniform", "random.normal", "random.bernoulli", "random.exponential", "random.lognormal", "random.poisson1",
        "random.uniform_int")  # fmt: skip
@hawk.kernel
def draws(seed: Index, ctr: Index, y: Mutable[Scalar]):
    y = (m.random.uniform(seed, ctr) + m.random.normal(seed, ctr) + m.random.bernoulli(seed, ctr) + m.random.exponential(seed, ctr)
         + m.random.lognormal(seed, ctr) + m.random.poisson1(seed, ctr) + m.floating(m.random.uniform_int(seed, ctr, 0, 4)))  # fmt: skip


@_calls("random.multivariate_normal", "mvn_sample")
@hawk.kernel
def correlated_draws(
    seed: Index, ctr: Index, mean: Vector[2], cov: Matrix[2, 2], y: Mutable[Vector[2]]
):
    y = m.random.multivariate_normal(seed, ctr, mean, m.tril(cov)) + m.mvn_sample(
        seed, ctr, mean, cov
    )


@_calls("dispatch")
@hawk.kernel
def chosen(x: Scalar, k: Index, y: Mutable[Scalar]):
    y = m.dispatch(k, [x, m.exp(x)])


@_calls("n_samples", "sample_index")
@hawk.kernel
def sample_counts(x: Scalar, y: Mutable[Scalar]):
    y = x * m.floating(m.n_samples()) + m.floating(m.sample_index())


@_calls("pair_index")
@hawk.kernel
def pairs(x: Scalar, y: Mutable[Scalar]):
    i, j = m.pair_index()
    y = x * m.floating(j - i)


@_calls("split_index")
@hawk.kernel
def split(x: Scalar, y: Mutable[Scalar]):
    j, s = m.split_index(4)
    y = x * m.floating(j + s)


@_calls("take")
@hawk.kernel
def taken(t: Table[Scalar], k: Index, y: Mutable[Scalar]):
    y = m.take(t, k)


#: the names of hawk.math that are values, not functions
CONSTANTS = {"inf", "nan"}

#: the public functions of hawk.math: its own, and the members of its ``random`` namespace as ``random.<name>``
PUBLIC_FUNCTIONS = sorted(
    (set(m.__all__) - CONSTANTS - {"random"})
    | {f"random.{name}" for name in vars(m.random)}
)


def key_callees(text: str) -> set:
    """The callees of ``text`` printed as an IR key (``Class`` or ``Class.kind``, capitalised as the IR's classes are)
    rather than as one of hawk's words (lower case, or ``hawk.`` and ``g.`` before one)."""
    return set(re.findall(r"(?<![\w.])([A-Z]\w*(?:\.\w+)?)\(", text))


def test_every_public_function_of_hawk_math_has_a_kernel():
    assert set(PUBLIC_FUNCTIONS) == set(BY_FUNCTION)


@pytest.mark.parametrize("name", PUBLIC_FUNCTIONS)
def test_a_public_function_prints_in_hawks_words_or_under_a_key_hawk_has_no_call_for(
    name,
):
    kernel = BY_FUNCTION[name]
    printed = key_callees(str(kernel.ir))
    assert printed - GENERIC_CLASSES - NO_HAWK_CALL == set()


def test_a_word_taken_out_of_the_table_turns_the_function_row_red():
    table = json.loads(WORDS)
    del table["call"]["Op.sqrt"]
    text = _ir.reading_text(BY_FUNCTION["sqrt"].sinks, json.dumps(table))
    assert key_callees(text) - GENERIC_CLASSES - NO_HAWK_CALL == {"Op.sqrt"}


# ---- cost and precision ----


def _long_body() -> Kernel:
    """A kernel of 3,502 nodes: 700 rounds of ``sin(s) * c + 0.5``."""
    coefficients = [1.0 + 1e-4 * j for j in range(700)]

    def deep(s):
        for c in coefficients:
            s = m.sin(s) * c + 0.5
        return s

    @hawk.kernel
    def long_body(x: Scalar, y: Mutable[Scalar]):
        y = deep(x)

    return long_body


@pytest.mark.wall_clock
def test_the_reading_form_of_a_3502_node_kernel_takes_under_50_ms():
    kernel = _long_body()
    assert (
        sum(line.startswith("n|") for line in kernel.ir.as_text().splitlines()) == 3502
    )
    times = []
    for _ in range(9):
        start = time.perf_counter()
        str(kernel.ir)
        times.append(time.perf_counter() - start)
    assert statistics.median(times) < 0.050, (
        f"median {1e3 * statistics.median(times):.2f} ms over 9"
    )


@pytest.mark.parametrize(
    ("precision", "target"), [("float32", "host"), ("emulated", "cuda")]
)
def test_a_build_at_another_precision_leaves_the_ir_as_traced_and_the_header_says_so(
    precision, target, tmp_path
):
    """The kernel is lowered at ``precision`` by the backend of a target that takes it (emulated runs on a device)."""
    kernel = k_param()
    before = str(kernel.ir)
    job = _build._job([kernel], [kernel.name], targets=(target,), precision=precision, kind=kernel.kind, options={}, opt_level="",
                      defines=(), cfg=default_settings(), recordings=[()], derivatives=[None], root=tmp_path, exports_block=False,
                      tools_needed=False)  # fmt: skip
    (answer,) = _build._lower_all(job)
    assert answer["units"]
    assert str(kernel.ir) == before
    assert before.splitlines()[0] == f"kernel drag, {HEADER}"
    assert "float64" in before and "float32" not in before
