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

_WITH_WORDS = "`With` is not a HAWK body form; the surface is assignment, expression, if/elif/else and a bounded `for`"
REFUSED = {
    "for over a value": ("for q in v:\n    y = q", "a `for` must be bounded by a `range(...)`"),
    "while": ("t = x\nwhile t > 0.0:\n    t = t - 1.0\ny = t",
              "`while` is not a body form: a loop needs a compile-time trip count. Write `for _ in range(CAP):` "
              "with `if lnot(cond): break` as its first statement"),
    "continue": ("t = x\nfor _ in range(3):\n    continue\ny = t", "`continue` is not a HAWK body form"),
    "break outside a top-level if": ("t = x\nfor _ in range(3):\n    t = t + 1.0\n    break\ny = t",
                                     "a `break` is a HAWK form only as `if cond: break`"),
    "for else": ("t = x\nfor _ in range(3):\n    t = t + 1.0\nelse:\n    t = 0.0\ny = t",
                 "a `for ... else` clause is not a HAWK form"),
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
    "lambda": ("g = lambda a: a\ny = x", "a lambda is not a HAWK body form"),
    "list comprehension": ("y = sum([q for q in range(3)])",
                           "a list comprehension is not a HAWK body form — a kernel body is traced ONCE, so a "
                           "comprehension over a lowered loop's own index would build a single element"),
    "walrus": ("y = (t := x)", "the walrus operator is not a HAWK body form"),
    "f-string": ('y = x\nq = f"{x}"', "an f-string is not a HAWK body form"),
    "chained comparison": ("y = 1.0 if 0.0 < x < 1.0 else 0.0", "a chained comparison is not a HAWK body form"),
    "membership": ("y = 1.0 if x in (1.0, 2.0) else 0.0", "identity / membership (`is`, `in`) is not a HAWK body form"),
    "attribute store": ("v.q = 1.0\ny = x", "an attribute store is not a HAWK body form"),
    "reserved prefix": ("__hawk_t = x\ny = x", "the name prefix '__hawk_' is reserved"),
    "try": ("try:\n    y = x\nexcept Exception:\n    y = x", "`Try` is not a HAWK body form"),
    "import": ("import math\ny = x", "`Import` is not a HAWK body form"),
    "del": ("t = x\ndel t\ny = x", "`Delete` is not a HAWK body form"),
    "global": ("global t\ny = x", "`Global` is not a HAWK body form"),
    "match": ("match 1:\n    case 1:\n        y = x", "`Match` is not a HAWK body form"),
    "assert": ("assert x > 0.0\ny = x", "`Assert` is not a HAWK body form"),
    "raise": ("raise ValueError(1)", "`Raise` is not a HAWK body form"),
    "nested def": ("def g():\n    pass\ny = x", "`FunctionDef` is not a HAWK body form"),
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
