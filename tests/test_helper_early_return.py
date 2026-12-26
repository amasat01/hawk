# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A ``return`` outside loops, in a kernel or in a helper a kernel inlines; what plain helpers do; and the store
an inlined helper makes into a parameter, which reaches the caller.

A ``return`` may stand in any ``if`` at any depth; a path that ends without one is refused when the body returns a
value. A bare-name helper holding control flow is inlined; every other helper runs as Python runs it. Every value is
compared with NumPy, or with what Python gives running the helper, the independent references."""

from __future__ import annotations

import itertools
import linecache
import types

import numpy as np
import pytest
from _eval import evaluate

import hawk
import hawk.math
from hawk import HawkError, Mutable, Scalar

_ids = itertools.count()
_XS = (-2.0, -0.5, 0.25, 0.75, 1.5, 3.0)


def _load(source: str, **scope):
    """The function ``f`` of ``source``, its text registered so the trace can read it."""
    name = f"<early-return-{next(_ids)}>"
    linecache.cache[name] = (len(source), None, source.splitlines(True), name)
    scope = {"hawk": hawk, "Scalar": Scalar, "Mutable": Mutable, **scope}
    exec(compile(source, name, "exec"), scope)  # test fixture
    return scope["f"]


def _value(kernel, x):
    sink = "out" if kernel.returns == "out" else "y"
    return evaluate(kernel.sinks, {"x": x})[sink]


def _helper_kernel(helper_source: str, call: str = "helper(x)", **scope):
    helper = _load(helper_source)
    source = f"def f(x: Scalar, y: Mutable[Scalar]):\n    y = {call}\n"
    return hawk.kernel(_load(source, helper=helper, **scope))


ONE_IF = """
def f(x):
    if x > 1.0:
        return x * 2.0
    return x - 1.0
"""
SEVERAL_IFS = """
def f(x):
    if x < 0.0:
        return -x
    if x > 2.0:
        return x * 0.5
    y = x + 10.0
    return y * 2.0
"""
NESTED_IFS = """
def f(x):
    if x > 0.0:
        if x > 1.0:
            return x * 3.0
        z = x + 5.0
        if z > 5.5:
            return z
        return z * 2.0
    elif x > -1.0:
        return 0.0
    else:
        w = x * x
    return w + 1.0
"""


def _one_if(x):
    return np.where(x > 1.0, x * 2.0, x - 1.0)


def _several_ifs(x):
    return np.where(x < 0.0, -x, np.where(x > 2.0, x * 0.5, (x + 10.0) * 2.0))


def _nested_ifs(x):
    z = x + 5.0
    positive = np.where(x > 1.0, x * 3.0, np.where(z > 5.5, z, z * 2.0))
    return np.where(x > 0.0, positive, np.where(x > -1.0, 0.0, x * x + 1.0))


@pytest.mark.parametrize("source, reference", [(ONE_IF, _one_if), (SEVERAL_IFS, _several_ifs),
                                               (NESTED_IFS, _nested_ifs)],
                         ids=["one-if", "several-ifs", "nested-ifs"])
def test_a_helper_returning_from_ifs_equals_numpy(source, reference):
    kernel = _helper_kernel(source)
    got = np.array([_value(kernel, x) for x in _XS])
    np.testing.assert_allclose(got, reference(np.array(_XS)), rtol=1e-14)


def test_a_kernel_returning_a_value_from_a_nested_if_equals_numpy():
    kernel = hawk.kernel(_load(NESTED_IFS.replace("f(x)", "f(x: Scalar)")))
    got = np.array([_value(kernel, x) for x in _XS])
    np.testing.assert_allclose(got, _nested_ifs(np.array(_XS)), rtol=1e-14)


def test_a_kernel_returning_nothing_may_return_from_a_nested_if():
    source = """
def f(x: Scalar, y: Mutable[Scalar]):
    y = x
    if x > 0.0:
        y = x * 2.0
        if x > 1.0:
            y = x * 3.0
            return
        y = y + 1.0
    y = y - 0.5
"""
    kernel = hawk.kernel(_load(source))
    xs = np.array(_XS)
    want = np.where(xs > 1.0, xs * 3.0, np.where(xs > 0.0, xs * 2.0 + 0.5, xs - 0.5))
    got = np.array([evaluate(kernel.sinks, {"x": x})["y"] for x in _XS])
    np.testing.assert_allclose(got, want, rtol=1e-14)


def test_a_path_without_a_return_is_refused_naming_the_helper_and_the_line():
    source = "def f(x):\n    if x > 1.0:\n        return x\n    y = x\n"
    with pytest.raises(HawkError, match=r"helper 'f'.*'f': a body that returns a value returns one on every path;"
                                         r" this one can end without a `return` \(line 4\)"):
        _helper_kernel(source)


def test_a_bare_return_in_a_body_that_returns_a_value_is_refused():
    source = "def f(x):\n    if x > 1.0:\n        return\n    return x\n"
    with pytest.raises(HawkError, match="a bare `return` in a body that returns a value: every path returns one"):
        _helper_kernel(source)


def test_a_return_inside_a_group_scope_is_refused():
    source = """
def f(x: Scalar, y: Mutable[Scalar]):
    with hawk.group(1) as g:
        y = x
        return
"""
    with pytest.raises(HawkError, match=r"a `return` may not leave a `with hawk\.group\(\.\.\.\)` scope: every lane of "
                                         "the group reaches its barriers"):
        hawk.kernel(_load(source))


def test_a_comprehension_in_an_inlined_helper_is_refused_naming_the_helper():
    source = "def f(x):\n    if x > 1.0:\n        return x\n    return sum([x for _ in range(2)])\n"
    with pytest.raises(HawkError, match=r"helper 'f' reaches traced control flow, so it is inlined like a kernel body, "
                                         r"and a kernel body refuses it:.*a list comprehension is not a hawk body form"):
        _helper_kernel(source)


# --------------------------------------------------------------------------- #
# what each kind of plain helper does
# --------------------------------------------------------------------------- #
def _tail_if(y):
    if y > 0.0:
        y = y * 2.0
    return y


def _with_try(y):
    try:
        z = y * 2.0
    except ValueError:
        z = y
    if y > 0.0:
        z = z + 1.0
    return z


def _plain_try(y):
    try:
        return y * 2.0
    except ValueError:
        return y


def _fill(out, a):
    out[0] = a
    return out


def _comp(y):
    return sum([y * k for k in (1.0, 2.0)])


def _rec(y):
    return _rec(y)


def _rec_branch(y):
    if y > 0.0:
        return _rec_branch(y)
    return y


def _branching(x):
    if x > 1.0:
        return x * 2.0
    return x


@pytest.mark.parametrize("call, reference", [
    ("tail_if(x)", lambda xs: np.where(xs > 0.0, 2.0 * xs, xs)),
    ("plain_try(x)", lambda xs: 2.0 * xs),
    ("fill([0.0], x)[0]", lambda xs: xs),
    ("comp(x)", lambda xs: 3.0 * xs),
    ("tail_if(hawk.math.vec(x, x, x)[0])", lambda xs: np.where(xs > 0.0, 2.0 * xs, xs)),
], ids=["value-after-an-if", "try-without-a-branch", "list-filler", "comprehension", "vector-component"])
def test_a_plain_helper_gives_what_python_gives(call, reference):
    kernel = hawk.kernel(_load(f"def f(x: Scalar, y: Mutable[Scalar]):\n    y = {call}\n", tail_if=_tail_if,
                               plain_try=_plain_try, fill=_fill, comp=_comp))
    np.testing.assert_allclose([_value(kernel, x) for x in _XS], reference(np.array(_XS)), rtol=1e-14)


@pytest.mark.parametrize("call, scope, error, words", [
    ("owner.branching(x)", {"owner": types.SimpleNamespace(branching=_branching)}, HawkError,
     "a traced value has no truth value"),
    ("with_try(x)", {"with_try": _with_try}, HawkError,
     "helper '_with_try' reaches traced control flow, so it is inlined like a kernel body, and a kernel body refuses "
     "it: "),
    ("rec(x)", {"rec": _rec}, RecursionError, ""),
    ("rec_branch(x)", {"rec_branch": _rec_branch}, HawkError,
     "helper '_rec_branch' calls itself: a helper is inlined while the kernel is traced"),
], ids=["attribute-call-that-branches", "try-with-a-branch", "self-call", "self-call-with-a-branch"])
def test_a_plain_helper_is_refused_as_python_or_the_body_refuses_it(call, scope, error, words):
    with pytest.raises(error) as refusal:
        hawk.kernel(_load(f"def f(x: Scalar, y: Mutable[Scalar]):\n    y = {call}\n", **scope))
    assert words in str(refusal.value)


# --------------------------------------------------------------------------- #
# a store into a parameter of an inlined helper reaches the caller
# --------------------------------------------------------------------------- #
_PUT = "def f(v, a):\n    if a > 0.0:\n        v[0] = a\n"
_VEC = "    v = hawk.math.vec(x * 0.0, x * 0.0, x * 0.0)\n"


def _stored(body: str, **helpers) -> np.ndarray:
    kernel = hawk.kernel(_load("def f(x: Scalar, y: Mutable[Scalar]):\n" + _VEC + body,
                               **{name: _load(text, **{k: _load(t) for k, t in helpers.items() if k != name})
                                  for name, text in helpers.items()}))
    return np.array([_value(kernel, x) for x in _XS])


def test_a_store_into_a_plain_name_argument_reaches_the_caller():
    plain = "def f(v, a):\n    v[0] = 2.0 * a\n    b = a if a > 0.0 else a\n"
    np.testing.assert_allclose(_stored("    put(v, x)\n    y = v[0]\n", put=plain), 2.0 * np.array(_XS), rtol=1e-14)


def test_a_store_under_a_traced_if_in_the_helper_reaches_the_caller():
    np.testing.assert_allclose(_stored("    put(v, x)\n    y = v[0]\n", put=_PUT), np.maximum(_XS, 0.0), rtol=1e-14)


def test_a_store_through_two_nested_helpers_reaches_the_caller():
    got = _stored("    outer(v, x)\n    y = v[0]\n", put=_PUT, outer="def f(w, a):\n    put(w, a)\n")
    np.testing.assert_allclose(got, np.maximum(_XS, 0.0), rtol=1e-14)


def test_a_helper_that_stores_and_returns_a_value_gives_both():
    put = "def f(v, a):\n    if a > 0.0:\n        v[0] = a\n    return 2.0 * a\n"
    np.testing.assert_allclose(_stored("    r = put(v, x)\n    y = r + 10.0 * v[0]\n", put=put),
                               2.0 * np.array(_XS) + 10.0 * np.maximum(_XS, 0.0), rtol=1e-14)


def test_a_helper_returning_its_parameter_gives_the_stored_value_to_both_names():
    put = "def f(v, a):\n    if a > 0.0:\n        v[0] = a\n    return v\n"
    np.testing.assert_allclose(_stored("    w = put(v, x)\n    y = w[0] + 10.0 * v[0]\n", put=put),
                               11.0 * np.maximum(_XS, 0.0), rtol=1e-14)


def test_a_parameter_rebound_before_the_store_leaves_the_caller_unchanged():
    put = "def f(v, a):\n    v = v * 1.0\n    if a > 0.0:\n        v[0] = a\n"
    np.testing.assert_allclose(_stored("    put(v, x)\n    y = v[0] + 1.0\n", put=put), np.ones(len(_XS)), rtol=1e-14)


@pytest.mark.parametrize("body, helper, words", [
    ("    put(v + 0.0, x)\n    y = x\n", _PUT,
     "the argument 'v + 0.0' of helper 'f' is not a name, so the store into its parameter 'v' cannot reach the "
     "caller; bind it to a name first"),
    ("    vs = [v]\n    put(vs[0], x)\n    y = x\n", _PUT,
     "the argument 'vs[0]' of helper 'f' is not a name, so the store into its parameter 'v' cannot reach the caller"),
    ("    put(v, v)\n    y = x\n", "def f(a, b):\n    if b[1] > 0.0:\n        a[0] = 1.0\n",
     "'v' is passed to helper 'f' twice, as 'a' and 'b'; the stores cannot both reach it"),
    ("    w = put(v, x), put(v, x)\n    y = x\n", _PUT,
     "'v' is written back by two helper calls in one statement; call them in two statements"),
    ("    put(v, x)\n    y = x\n", "def f(v, a):\n    v[0] = a\n    if a > 0.0:\n        v = v * 2.0\n",
     "'v' is a parameter of helper 'f' that is stored into and rebound (line 4): whether the caller sees the store "
     "depends on the path; give the rebound value a new name"),
    ("    d = {'v': v, 'a': x}\n    put(**d)\n    y = x\n", _PUT,
     "an argument of helper 'f' is not assigned in this kernel, so the store into its parameter 'v' cannot reach it; "
     "assign it to a local name first"),
], ids=["expression", "subscript", "one-name-twice", "two-calls-in-one-statement", "stored-and-rebound-under-an-if",
        "unpacked-from-a-dict"])
def test_a_store_that_cannot_reach_the_caller_is_refused(body, helper, words):
    with pytest.raises(HawkError) as refusal:
        _stored(body, put=helper)
    assert words in str(refusal.value)


def test_a_refused_store_leaves_nothing_behind_for_the_next_kernel():
    with pytest.raises(HawkError):
        _stored("    w = put(v, x), put(v, x)\n    y = x\n", put=_PUT)
    np.testing.assert_allclose(_stored("    put(v, x)\n    y = v[0]\n", put=_PUT), np.maximum(_XS, 0.0), rtol=1e-14)


def test_a_body_that_fails_after_a_store_leaves_nothing_behind_for_the_next_kernel():
    with pytest.raises(NameError):
        _stored("    y = put(v, x) + missing\n", put=_PUT + "    return a\n")
    np.testing.assert_allclose(_stored("    put(v, x)\n    y = v[0]\n", put=_PUT), np.maximum(_XS, 0.0), rtol=1e-14)


def test_a_store_by_a_helper_called_in_an_if_test_reaches_the_branch():
    xs = np.array(_XS)
    got = _stored("    y = x\n    if put(v, x) > 0.5:\n        y = v[0] + 100.0\n", put=_PUT + "    return a\n")
    np.testing.assert_allclose(got, np.where(xs > 0.5, np.maximum(xs, 0.0) + 100.0, xs), rtol=1e-14)
