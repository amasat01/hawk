# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""What a body may hold: each row of the kernel-body rule table is one parametrised case named by its construct.

An accepted construct builds a kernel whose value equals NumPy, the independent reference, at a spread of inputs; a
refused one raises a :class:`hawk.HawkError` carrying the words of its row."""

from __future__ import annotations

import itertools
import linecache

import numpy as np
import pytest
from _eval import evaluate

import hawk
import hawk.math as m
from hawk import HawkError, Matrix, Mutable, Param, Scalar, Terminated, Vector
from hawk.diff import vjp

_ids = itertools.count()
_PARAMS = "x: Scalar, v: Vector[3], y: Mutable[Scalar]"
_XS = np.array([-2.0, -0.5, 0.25, 0.75, 1.5, 3.0])


def _build(body: str, params: str = _PARAMS) -> hawk.Kernel:
    source = f"def f({params}):\n" + "".join(f"    {line}\n" for line in body.splitlines())
    name = f"<rule-{next(_ids)}>"
    linecache.cache[name] = (len(source), None, source.splitlines(True), name)
    scope = {"hawk": hawk, "m": m, "Scalar": Scalar, "Vector": Vector, "Matrix": Matrix, "Mutable": Mutable,
             "Param": Param, "Terminated": Terminated}
    exec(compile(source, name, "exec"), scope)  # test fixture
    return hawk.kernel(scope["f"])


def _returned_in_a_loop(x):
    """NumPy's value of the "return in an if inside a for" row: the first ``y > 2`` of four steps ends the kernel."""
    y, done = x.copy(), np.zeros(x.shape, bool)
    for _ in range(4):
        y = np.where(done, y, y + 1.0)
        done |= y > 2.0
    return np.where(done, y, 10.0 * y)


ACCEPTED = {
    "assignment": ("t = x * 2.0\ny = t", lambda x: 2.0 * x),
    "augmented assignment": ("t = x\nt += 1.0\ny = t", lambda x: x + 1.0),
    "annotated assignment": ("t: float = x\ny = t", lambda x: x),
    "expression and pass": ("pass\nx * 3.0\ny = x", lambda x: x),
    "if elif else": ("if x > 1.0:\n    t = x\nelif x > 0.0:\n    t = 2.0 * x\nelse:\n    t = 0.0 * x\ny = t",
                     lambda x: np.where(x > 1.0, x, np.where(x > 0.0, 2.0 * x, 0.0))),
    "conditional expression": ("y = x if x > 0.0 else -x", np.abs),
    "and or not": ("y = 1.0 if (x > 0.0 and not x > 2.0) or x < -1.0 else 0.0",
                   lambda x: np.where(((x > 0.0) & ~(x > 2.0)) | (x < -1.0), 1.0, 0.0)),
    "max and min": ("y = max(x, 0.5) + min(x, 2.0)", lambda x: np.maximum(x, 0.5) + np.minimum(x, 2.0)),
    "static for": ("t = x\nfor _ in range(3):\n    t = t * 0.5 + 1.0\ny = t", lambda x: ((x * 0.5 + 1) * 0.5 + 1) * 0.5 + 1),
    "break": ("t = x\nfor _ in range(4):\n    if t > 3.0:\n        break\n    t = t * 2.0\ny = t", None),
    "break with assignments": ("t = x\nfor _ in range(4):\n    if t > 3.0:\n        t = t - 1.0\n        break\n"
                               "    t = t * 2.0\ny = t", None),
    "tuple from two branches": ("p = (x, 2.0 * x)\nif x > 1.0:\n    p = (3.0 * x, x)\ny = p[0] + p[1]",
                                lambda x: np.where(x > 1.0, 4.0 * x, 3.0 * x)),
    "dict from two branches": ('p = {"a": x}\nif x > 1.0:\n    p = {"a": 5.0 * x}\ny = p["a"]',
                               lambda x: np.where(x > 1.0, 5.0 * x, x)),
    "store into a traced vector": ("w = m.vec(x, x, x)\nw[1] = 4.0 * x\ny = w[0] + w[1]", lambda x: 5.0 * x),
    "return in an if of a body that returns nothing": ("y = x\nif x > 1.0:\n    return\ny = 0.5 * x",
                                                       lambda x: np.where(x > 1.0, x, 0.5 * x)),
    "return in a nested if": ("y = x\nif x > 1.0:\n    if x > 2.0:\n        y = 2.0 * x\n        return\n"
                              "    y = 3.0 * x", lambda x: np.where(x > 2.0, 2.0 * x, np.where(x > 1.0, 3.0 * x, x))),
    "return in an if inside a for": ("y = x\nfor _ in range(4):\n    y = y + 1.0\n    if y > 2.0:\n        return\n"
                                     "y = 10.0 * y", lambda x: _returned_in_a_loop(x)),
    "two names carried to one value": ("a = x\nb = 2.0 * x\nfor _ in range(2):\n    a = a * 2.0\n    b = a\ny = a + b",
                                       lambda x: 8.0 * x),
    "two names carried from one value": ("a = x\nb = a\nfor _ in range(2):\n    a = a * 2.0\n    b = b + 1.0\ny = a + b",
                                         lambda x: 5.0 * x + 2.0),
    "a call of a helper by attribute": ("y = m.sqrt(x * x + 1.0)", lambda x: np.sqrt(x * x + 1.0)),
}


def _loop(x, exit_extra: float):
    t = x
    for _ in range(4):
        if t > 3.0:
            t = t - exit_extra
            break
        t = t * 2.0
    return t


REFERENCES = {"break": lambda x: np.vectorize(lambda a: _loop(a, 0.0))(x),
              "break with assignments": lambda x: np.vectorize(lambda a: _loop(a, 1.0))(x)}

_WITH_WORDS = "`With` is not a hawk body form; the surface is assignment, expression, if/elif/else and a bounded `for`"
REFUSED = {
    "for over a value": ("for q in v:\n    y = q", "a `for` must be bounded by a `range(...)`"),
    "while": ("t = x\nwhile t > 0.0:\n    t = t - 1.0\ny = t",
              "`while` is not a body form: a loop needs a compile-time trip count. Write `for _ in range(CAP):` "
              "with `if logical_not(cond): break` as its first statement"),
    "continue": ("t = x\nfor _ in range(3):\n    continue\ny = t", "`continue` is not a hawk body form"),
    "break outside a top-level if": ("t = x\nfor _ in range(3):\n    t = t + 1.0\n    break\ny = t",
                                     "a `break` is a hawk form only as `if cond: break`"),
    "for else": ("t = x\nfor _ in range(3):\n    t = t + 1.0\nelse:\n    t = 0.0\ny = t",
                 "a `for ... else` clause is not a hawk form"),
    "one-sided assignment": ("if x > 0.0:\n    q = x\ny = x",
                             "'q' is assigned in only one branch and is not bound before the `if`"),
    "tuples of two lengths at an if": ("p = (x, x)\nif x > 1.0:\n    p = (x, x, x)\ny = p[0]",
                                       "'p' holds a tuple of 3 on one path and a tuple of 2 on the other; both paths "
                                       "give the same layout"),
    "a scalar and a vector at an if": ("p = x\nif x > 1.0:\n    p = m.vec(x, x, x)\ny = x",
                                       "'p' holds a float64 vector of 3 on one path and a float64 scalar on the other"),
    "returns of a scalar and a vector": ("if x > 0.0:\n    return x\nreturn m.vec(x, x, x)",
                                         "'f' returns a float64 scalar at line 3 and a float64 vector of 3 at line 4"),
    "a value and a tuple at an if": ("p = x\nif x > 1.0:\n    p = (x, x)\ny = x",
                                     "'p' holds a tuple of 2 on one path and a float64 scalar on the other"),
    "a value return in a body that also ends without one": ("y = x\nif x > 1.0:\n    return x",
                                                             "'f': a body that returns a value returns one on every "
                                                             "path; this one can end without a `return` (line 3)"),
    "lambda": ("g = lambda a: a\ny = x", "a lambda is not a hawk body form"),
    "list comprehension": ("y = sum([q for q in range(3)])",
                           "a list comprehension is not a hawk body form — a kernel body is traced ONCE, so a "
                           "comprehension over a lowered loop's own index would build a single element"),
    "walrus": ("y = (t := x)", "the walrus operator is not a hawk body form"),
    "f-string": ('y = x\nq = f"{x}"', "an f-string is not a hawk body form"),
    "chained comparison": ("y = 1.0 if 0.0 < x < 1.0 else 0.0", "a chained comparison is not a hawk body form"),
    "membership": ("y = 1.0 if x in (1.0, 2.0) else 0.0", "identity / membership (`is`, `in`) is not a hawk body form"),
    "attribute store": ("v.q = 1.0\ny = x", "an attribute store is not a hawk body form"),
    "reserved prefix": ("__hawk_t = x\ny = x", "the name prefix '__hawk_' is reserved"),
    "try": ("try:\n    y = x\nexcept Exception:\n    y = x", "`Try` is not a hawk body form"),
    "import": ("import math\ny = x", "`Import` is not a hawk body form"),
    "del": ("t = x\ndel t\ny = x", "`Delete` is not a hawk body form"),
    "global": ("global t\ny = x", "`Global` is not a hawk body form"),
    "match": ("match 1:\n    case 1:\n        y = x", "`Match` is not a hawk body form"),
    "assert": ("assert x > 0.0\ny = x", "`Assert` is not a hawk body form"),
    "raise": ("raise ValueError(1)", "`Raise` is not a hawk body form"),
    "nested def": ("def g():\n    pass\ny = x", "`FunctionDef` is not a hawk body form"),
    "other with": ("with open('x') as fh:\n    y = x", _WITH_WORDS),
    "return of a value in a body that ends without one":
        ("if x > 0.0:\n    return x", "can end without a `return` (line 2)"),
    "bare return in a body that returns a value": ("if x > 0.0:\n    return\nreturn x",
                                                   "a bare `return` in a body that returns a value: every path returns one"),
    "returns of two layouts": ("if x > 0.0:\n    return x\nreturn x, x",
                               "'f' returns a float64 scalar at line 3 and a tuple of 2 at line 4; every `return` "
                               "gives the same layout"),
    "return inside a group": ("with hawk.group(1) as g:\n    y = x\n    return",
                              "a `return` may not leave a `with hawk.group(...)` scope: every lane of the group "
                              "reaches its barriers"),
    "return inside another with": ("with open('x') as fh:\n    return", _WITH_WORDS),
}


@pytest.mark.parametrize("name", ACCEPTED, ids=ACCEPTED.keys())
def test_an_accepted_construct_equals_numpy(name):
    body, reference = ACCEPTED[name]
    kernel = _build(body, "x: Scalar, y: Mutable[Scalar]")
    got = np.array([evaluate(kernel.sinks, {"x": x})["y"] for x in _XS])
    np.testing.assert_allclose(got, (reference or REFERENCES[name])(_XS), rtol=1e-14)


@pytest.mark.parametrize("body, words", REFUSED.values(), ids=REFUSED.keys())
def test_a_refused_construct_is_refused_with_the_words_of_its_row(body, words):
    with pytest.raises(HawkError) as refusal:
        _build(body)
    assert words in str(refusal.value)


def test_a_layout_refusal_names_no_internal_name():
    with pytest.raises(HawkError) as refusal:
        _build(REFUSED["returns of two layouts"][0])
    assert "__hawk" not in str(refusal.value) and "hawk_returned_value" not in str(refusal.value)


# --------------------------------------------------------------------------- #
# a store through a name that is the same value as others
# --------------------------------------------------------------------------- #
# Each body is also run by Python on NumPy arrays (the independent reference): NumPy's arrays are mutable, so a store
# through one name, or `v op= e` on an array, is seen by every name that is the same array.
_V = np.array([1.0, 2.0, 3.0])
_A = np.array([[1.0, -2.0], [0.5, 4.0]])
_ALIAS_PARAMS = "x: Scalar, v: Vector[3], a: Matrix[2, 2], y: Mutable[Scalar]"
_BUMP = "def f(t, b):\n    if b > 0.0:\n        t {op} b\n    t {op} 1.5\n"
_PUT = "def f(t, b):\n    if b > 0.0:\n        t[0] = b\n"
_BUMP_PLAIN = "def f(t):\n    t += 1.0\n    return t\n"


def _helpers(**sources) -> dict:
    """Each helper source's function ``f``, its text registered so the trace can read it; a helper sees ``m`` and
    the helpers listed before it."""
    out = {}
    for name, source in sources.items():
        file = f"<alias-helper-{next(_ids)}>"
        linecache.cache[file] = (len(source), None, source.splitlines(True), file)
        scope: dict = {"m": m, **out}
        exec(compile(source, file, "exec"), scope)  # test fixture
        out[name] = scope["f"]
    return out


def _alias_kernel(body: str, helpers: dict, params: str = _ALIAS_PARAMS) -> hawk.Kernel:
    source = f"def f({params}):\n" + "".join(f"    {line}\n" for line in body.splitlines())
    name = f"<alias-{next(_ids)}>"
    linecache.cache[name] = (len(source), None, source.splitlines(True), name)
    scope = {"hawk": hawk, "m": m, "Scalar": Scalar, "Vector": Vector, "Matrix": Matrix, "Mutable": Mutable,
             **helpers}
    exec(compile(source, name, "exec"), scope)  # test fixture
    return hawk.kernel(scope["f"])


def _python(body: str, helpers: dict, x: float, outputs: tuple = ("y",), **arrays) -> dict:
    """What Python gives running ``body`` on NumPy arrays (copies of ``arrays``) and the number ``x``."""
    names = ", ".join(["x", *arrays])
    source = f"def f({names}):\n" + "".join(f"    {line}\n" for line in body.splitlines()) + \
        f"    return {{{', '.join(f'{o!r}: {o}' for o in outputs)}}}\n"
    scope = {"m": m, **helpers}
    exec(source, scope)  # test fixture: the reference runs the body as Python
    return scope["f"](x, **{k: np.array(v, dtype=float) for k, v in arrays.items()})


def _traced_and_python(body: str, **helper_sources) -> tuple[np.ndarray, np.ndarray]:
    helpers = _helpers(**helper_sources)
    kernel = _alias_kernel(body, helpers)
    got = np.array([evaluate(kernel.sinks, {"x": x, "v": _V, "a": _A})["y"] for x in _XS])
    want = np.array([_python(body, helpers, x, v=_V, a=_A)["y"] for x in _XS])
    return got, want


ALIASED = {
    "a store through a second name": ("w = v\nw[0] = x\ny = v[0] + 10.0 * w[0]", {}),
    "an alias then a store under a traced if": ("w = v\nif x > 0.0:\n    w[0] = x\ny = v[0] + 10.0 * w[0]", {}),
    "a name rebound after the alias": ("u = v * 2.0\nw = v\nw = u\nw[0] = x\ny = v[0] + 10.0 * w[0] + 100.0 * u[0]",
                                       {}),
    "three names see one store": ("q = v\nw = q\nw[1] = x\ny = v[1] + 10.0 * q[1] + 100.0 * w[1]", {}),
    "an alias carried through a lowered for": ("w = v\nfor k in range(3):\n    v[k] = v[k] + x\n"
                                               "y = w[0] + 10.0 * w[1] + 100.0 * w[2]", {}),
    "a helper's write-back reaches an alias": ("w = v\nput(v, x)\ny = w[0] + 10.0 * v[0]", {"put": _PUT}),
    "an alias made in both arms of an if": ("w = v * 1.0\nif x > 0.0:\n    w = v\nelse:\n    w = v\n"
                                            "w[2] = x\ny = v[2]", {}),
    "two names one value on both paths of an if": ("if x > 0.0:\n    w = v * 2.0\n    q = w\nelse:\n    w = v * 3.0\n"
                                                    "    q = w\nq[0] = x\ny = w[0] + 10.0 * q[0]", {}),
    "a helper adding to a number leaves the caller's number": (
        "u = bump(x, x)\ny = x + 10.0 * u", {"bump": "def f(t, b):\n    if b > 0.0:\n        t += 1.0\n    return t\n"}),
    "a tuple of names made before the store": ("w, q = v, v\nq[0] = x\ny = w[0] + 10.0 * v[0]", {}),
    "a name rebound in a loop leaves its alias as it was": (
        "w = v\nacc = v * 0.0\nfor k in range(3):\n    v = v * 2.0\n    acc[k] = w[k] + v[k]\n"
        "y = acc[0] + 10.0 * acc[1] + 100.0 * acc[2] + 1000.0 * w[0]", {}),
    "names made one value in a loop are one value after it": (
        "w = v * 1.0\nfor _k in range(2):\n    v = v * 2.0\n    w = v\nw[0] = x\ny = v[0] + 10.0 * w[0]", {}),
    "v += e seen through a second name": ("w = v\nv += 1.0\ny = w[0]", {}),
    "a helper that adds in place": ("u = bump(v, x)\ny = v[0] + 10.0 * u[0]",
                                    {"bump": "def f(t, b):\n    if b > 0.0:\n        t += 1.0\n    return t\n"}),
    "a branchless helper adding in place": ("u = bump(v)\ny = v[0] + 10.0 * u[0]", {"bump": _BUMP_PLAIN}),
    "a branchless helper storing a component": ("put(v, x)\ny = v[0] + 10.0 * v[1]",
                                                {"put": "def f(t, b):\n    t[0] = b\n"}),
    "a branchless helper adding to a component": ("put(v, x)\ny = v[1] + 10.0 * v[0]",
                                                  {"put": "def f(t, b):\n    t[1] += b\n"}),
    "a branchless helper storing through its own alias": ("put(v, x)\ny = v[2]",
                                                          {"put": "def f(t, b):\n    u = t\n    u[2] = b\n"}),
    "nested branchless helpers": ("outer(v, x)\ny = v[0] + 10.0 * v[1]",
                                  {"put": "def f(t, b):\n    t[0] = b\n", "outer": "def f(t, b):\n    put(t, b)\n"}),
    "a branchless helper called on two names": ("q = v * 2.0\nput(v, x)\nput(q, 3.0 * x)\ny = v[0] + 10.0 * q[0]",
                                                {"put": "def f(t, b):\n    t[0] = b\n"}),
    "a branchless helper storing into a list it rebinds its parameter to": (
        "y = fill(v, x)", {"fill": "def f(t, b):\n    t = [t[0], t[1]]\n    t[0] = b\n    return t[0] + t[1]\n"}),
    "a branchless helper adding to a number leaves the caller's number": (
        "u = bump(x)\ny = x + 10.0 * u", {"bump": _BUMP_PLAIN}),
    "x += e on a number rebinds": ("z = x\nx += 1.0\ny = z + 10.0 * x", {}),
    "x += e on a number under an if": ("z = x\nif x > 0.0:\n    x *= 3.0\ny = z + 10.0 * x", {}),
    "a branchless helper taking keywords as **k": ("put(v, e=x)\ny = v[0] + 10.0 * v[1]",
                                                   {"put": "def f(t, **k):\n    t[0] = k['e']\n"}),
}


@pytest.mark.parametrize("name", ALIASED, ids=ALIASED.keys())
def test_a_store_through_one_name_is_seen_through_every_name_of_the_value_as_in_numpy(name):
    body, helper_sources = ALIASED[name]
    got, want = _traced_and_python(body, **helper_sources)
    np.testing.assert_allclose(got, want, rtol=1e-14)


_OPS = ("+=", "-=", "*=", "/=")
_HOLDERS = {"vector": ("v", "w[0] + 10.0 * w[2] + 100.0 * v[1]"),
            "matrix": ("a", "w[0, 1] + 10.0 * w[1, 0] + 100.0 * a[1, 1]")}
_PLACES = {
    "kernel body": "w = {t}\n{t} {op} x\ny = {read}",
    "traced if": "w = {t}\nif x > 0.0:\n    {t} {op} x\ny = {read}",
    "lowered for": "w = {t}\nfor _k in range(2):\n    {t} {op} x\ny = {read}",
    "inlined helper": "w = {t}\nbump({t}, x)\ny = {read}",
}


@pytest.mark.parametrize("op", _OPS)
@pytest.mark.parametrize("holder", _HOLDERS)
@pytest.mark.parametrize("place", _PLACES)
def test_v_op_e_on_a_vector_or_matrix_is_a_store_every_name_of_the_value_sees(op, holder, place):
    target, read = _HOLDERS[holder]
    body = _PLACES[place].format(t=target, op=op, read=read)
    got, want = _traced_and_python(body, bump=_BUMP.format(op=op))
    np.testing.assert_allclose(got, want, rtol=1e-14)


_MUTABLE_PARAMS = "x: Scalar, y: Mutable[Vector[3]], s: Mutable[Scalar]"


@pytest.mark.parametrize("op", _OPS)
@pytest.mark.parametrize("body", ["w = y\ny {op} x\ns = w[0] + 10.0 * w[2]", "w = y\nw {op} x\ns = y[1]"],
                         ids=["through-the-mutable", "through-an-alias"])
def test_v_op_e_on_a_mutable_vector_is_committed_and_seen_through_its_aliases(op, body):
    body = body.format(op=op)
    kernel = _alias_kernel(body, {}, _MUTABLE_PARAMS)
    for x in _XS:
        got = evaluate(kernel.sinks, {"x": x, "y": _V})
        want = _python(body, {}, x, ("y", "s"), y=_V)
        np.testing.assert_allclose(got["y"], want["y"], rtol=1e-14)
        np.testing.assert_allclose(got["s"], want["s"], rtol=1e-14)


ALIAS_REFUSED = {
    "an alias on one path of an if": (
        "w = v * 1.0\nif x > 0.0:\n    w = v\nw[0] = x\ny = v[0]",
        "'w' is the same value as 'v' on one path of the `if` at line 3 and not on the other; a store through it "
        "cannot follow both; assign a copy (`w = v * 1`) or rebind it on both paths"),
    "a store through the other name of a one-path alias": (
        "w = v * 1.0\nif x > 0.0:\n    w = v\nv[0] = x\ny = w[0]",
        "'v' is the same value as 'w' on one path of the `if` at line 3 and not on the other"),
    "one value before a for and not after an iteration": (
        "w = v\nfor _k in range(2):\n    w = w * 2.0\n    v[0] = x\ny = v[0] + w[0]",
        "'v' and 'w' are one value before the loop at line 3 and not after an iteration (or the reverse); assign a "
        "copy or alias them on both sides"),
    "one value after an iteration and not before the for": (
        "w = v * 1.0\nfor _k in range(2):\n    v[0] = x\n    w = v\ny = v[0] + w[0]",
        "'v' and 'w' are one value before the loop at line 3 and not after an iteration (or the reverse)"),
    "a name the store reaches only through the loop": (
        "w = v * 1.0\nacc = x\nfor _k in range(2):\n    q = w\n    q[1] = x\n    acc = acc + q[1]\ny = w[1] + acc",
        "'w' and 'q' are one value before the loop at line 4 and not after an iteration (or the reverse)"),
    "a list holding the value": (
        "pts = [v, v]\nv[0] = x\ny = pts[0][0]",
        "'pts' holds the value 'v' names; a store through 'v' cannot update it; store before building 'pts'"),
    "a dict holding the value": (
        'pts = {"p": v}\nw = v\nw[0] = x\ny = v[0]',
        "'pts' holds the value 'w' names; a store through 'w' cannot update it; store before building 'pts'"),
    "a list of lists holding the value": (
        "pts = [[v]]\nv[0] = x\ny = pts[0][0][0]",
        "'pts' holds the value 'v' names; a store through 'v' cannot update it; store before building 'pts'"),
    "a tuple in a tuple holding the value, then v += e": (
        "pts = ((v, 1.0), 2.0)\nv += x\ny = pts[0][0][0]",
        "'pts' holds the value 'v' names; a store through 'v' cannot update it; store before building 'pts'"),
    "a store through a second name in a nested loop": (
        "w = v * 1.0\nq = w\nfor i in range(2):\n    for j in range(3):\n        q[j] = q[j] + 1.0 * i + j\n"
        "y = w[0] + 10.0 * q[1]",
        "'w' and 'q' are one value before the loop at line 5 and not after an iteration (or the reverse); assign a "
        "copy or alias them on both sides"),
    "a store through a second name under an if in a loop": (
        "w = v * 1.0\nq = w\nfor i in range(3):\n    if x > 0.5 * i:\n        q[i] = 7.0\ny = w[0] + 10.0 * q[1]",
        "'w' and 'q' are one value before the loop at line 4 and not after an iteration (or the reverse); assign a "
        "copy or alias them on both sides"),
}


@pytest.mark.parametrize("body, words", ALIAS_REFUSED.values(), ids=ALIAS_REFUSED.keys())
def test_a_store_an_alias_cannot_follow_is_refused_with_its_words(body, words):
    with pytest.raises(HawkError) as refusal:
        _alias_kernel(body, {})
    assert words in str(refusal.value)


class _Box:
    """An instance holding a value: the body does not show what it holds."""

    def __init__(self, held):
        self.held = held


_KEPT = []


@pytest.mark.parametrize("body", ["box = _Box(v)\nv[0] = x\ny = box.held[0] + 10.0 * v[0]",
                                  "_KEPT.append(v)\nv[0] = x\ny = _KEPT[-1][0] + 10.0 * v[0]"],
                         ids=["an instance", "a module-level list"])
def test_a_value_held_where_the_body_does_not_show_it_keeps_the_old_value_a_stated_limit(body):
    kernel = _alias_kernel(body, {"_Box": _Box, "_KEPT": _KEPT})
    got = np.array([evaluate(kernel.sinks, {"x": x, "v": _V, "a": _A})["y"] for x in _XS])
    np.testing.assert_allclose(got, _V[0] + 10.0 * _XS, rtol=1e-14)


COMPILED_ALIASES = ("a store through a second name", "an alias then a store under a traced if",
                    "a name rebound after the alias", "three names see one store",
                    "an alias carried through a lowered for", "a helper's write-back reaches an alias",
                    "names made one value in a loop are one value after it", "a branchless helper adding in place",
                    "a branchless helper storing a component", "nested branchless helpers",
                    "a branchless helper called on two names", "v += e seen through a second name", "a helper that adds in place", "x += e on a number rebinds")


@pytest.mark.parametrize("name", COMPILED_ALIASES)
def test_the_compiled_kernel_of_an_alias_equals_numpy(name, tmp_path):
    body, helper_sources = ALIASED[name]
    helpers = _helpers(**helper_sources)
    plan = hawk.deploy(_alias_kernel(body, helpers), targets=("host",), cache_dir=str(tmp_path))
    out = np.zeros(len(_XS))
    plan.run(x=_XS, v=np.tile(_V[:, None], (1, len(_XS))), a=np.tile(_A[:, :, None], (1, 1, len(_XS))), y=out)
    want = [_python(body, helpers, x, v=_V, a=_A)["y"] for x in _XS]
    np.testing.assert_allclose(out, want, rtol=1e-12)


def test_a_branchless_helper_storing_into_a_mutable_argument_is_committed():
    helpers = _helpers(put="def f(t, b):\n    t[0] = b\n")
    body = "put(y, x)\ns = y[0] + 10.0 * y[1]"
    kernel = _alias_kernel(body, helpers, _MUTABLE_PARAMS)
    for x in _XS:
        got, want = evaluate(kernel.sinks, {"x": x, "y": _V}), _python(body, helpers, x, ("y", "s"), y=_V)
        np.testing.assert_allclose(got["y"], want["y"], rtol=1e-14)
        np.testing.assert_allclose(got["s"], want["s"], rtol=1e-14)


def test_one_name_passed_twice_to_a_branchless_helper_that_stores_is_refused():
    helpers = _helpers(put="def f(s, t):\n    s[0] = t[1]\n")
    with pytest.raises(HawkError) as refusal:
        _alias_kernel("put(v, v)\ny = v[0]", helpers)
    assert "'v' is passed to helper 'f' twice, as 's' and 't'; the stores cannot both reach it" in str(refusal.value)


class _Methods:
    """Methods are called as Python calls them: hawk does not rewrite them."""

    def put(self, t, b):
        t[0] = b

    def bump(self, t, b):
        t += b

    def scaled(self, t, b):
        return t * b


_RUN_AS_WRITTEN = ("a traced value is changed by `v[k] = …` only in a kernel body or in a helper hawk inlines (one with "
                   "an `if`, conditional expression, `and` / `or` / `not` or `break`); this store is in code that runs "
                   "as written: move it into the kernel body")


@pytest.mark.parametrize("body, scope", [
    ("t = fill(x)\ny = t[0]", {"fill": "def f(b):\n    t = m.vec(b, b, b)\n    t[0] = 2.0 * b\n    return t\n"}),
    ("operator.setitem(v, 0, x)\ny = v[0]", {}),
    ("u = fresh(v, x)\ny = v[0] + u[0]", {"fresh": "def f(t, b):\n    t = t * 1.0\n    t[0] = b\n    return t\n"}),
    ("pair(v)\ny = v[0]", {"pair": "def f(t):\n    t[0], t[1] = 1.0, 2.0\n"}),
], ids=["a local vector a branchless helper built", "a builtin", "a helper that rebinds its parameter, then stores",
        "a helper storing through a tuple target"])
def test_a_store_in_code_that_is_not_rewritten_is_refused_with_the_as_written_words(body, scope):
    import operator

    helpers = {**_helpers(**scope), "operator": operator}
    with pytest.raises(HawkError) as refusal:
        _alias_kernel(body, helpers)
    assert str(refusal.value) == _RUN_AS_WRITTEN


def test_a_helper_that_adds_in_place_then_rebinds_its_parameter_is_refused_with_the_stored_and_rebound_words():
    helpers = _helpers(bump="def f(t, b):\n    t += b\n    t = t * 2.0\n    return t\n")
    with pytest.raises(HawkError) as refusal:
        _alias_kernel("u = bump(v, x)\ny = v[0] + u[0]", helpers)
    assert str(refusal.value) == ("'t' is a parameter of helper 'f' that is stored into and rebound (line 3): whether "
                                  "the caller sees the store depends on the path; give the rebound value a new name")


@pytest.mark.parametrize("body, name, param", [
    ("h.bump(v, x)\ny = v[0]", "_Methods.bump", "t"),
    ("w = v\nh.bump(v, x)\ny = w[0]", "_Methods.bump", "t"),
    ("h.put(v, x)\ny = v[0]", "_Methods.put", "t"),
], ids=["a method adding in place", "a method adding in place to a value with two names", "a method storing"])
def test_a_method_that_changes_a_parameter_in_place_is_refused_naming_the_method_and_the_way_out(body, name, param):
    with pytest.raises(HawkError) as refusal:
        _alias_kernel(body, {"h": _Methods()})
    assert str(refusal.value) == (
        f"method {name!r} changes its parameter {param!r} in place, and a method runs as Python runs it, so the "
        "caller's value would not change: make it a plain function called by its name, or return the new value and "
        "assign it")


@pytest.mark.parametrize("body", ["w = h.scaled(v, x)\ny = w[0] + 10.0 * v[1]", "h.bump(x, x)\ny = x + v[0]"],
                         ids=["a method returning a new value", "a method adding to a number"])
def test_a_method_that_leaves_its_vector_and_matrix_parameters_unchanged_equals_numpy(body):
    helpers = {"h": _Methods()}
    kernel = _alias_kernel(body, helpers)
    got = np.array([evaluate(kernel.sinks, {"x": x, "v": _V, "a": _A})["y"] for x in _XS])
    want = np.array([_python(body, helpers, x, v=_V, a=_A)["y"] for x in _XS])
    np.testing.assert_allclose(got, want, rtol=1e-14)


GRADIENTS = {
    "an alias then a store": "w = v\nw[0] = x * x\ny = v[0] * x + w[1]",
    "v += e seen through a second name": "w = v\nv += x * x\ny = w[0] * x",
    "a helper's write-back": "w = v\nput(v, x * x)\ny = w[0] * x",
    "a branchless helper adding in place": "u = bump(v)\ny = (v[0] + 10.0 * u[0]) * x * x",
}


@pytest.mark.parametrize("name", GRADIENTS)
def test_the_gradient_through_an_alias_equals_central_differences(name):
    body = GRADIENTS[name]
    helpers = _helpers(put=_PUT, bump=_BUMP_PLAIN)
    reverse = vjp(_alias_kernel(body, helpers), wrt=("x",))
    h = 1e-6
    for x in _XS:
        central = (_python(body, helpers, x + h, v=_V, a=_A)["y"] - _python(body, helpers, x - h, v=_V, a=_A)["y"]) \
            / (2 * h)
        got = evaluate(reverse, {"x": x, "v": _V, "a": _A, "bar_y": 1.0})["bar_x"]
        assert abs(got - central) <= 1e-6 * max(1.0, abs(central)), (x, got, central)
