# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Plain ``def`` helpers called from a kernel.

A user function called with traced values gets the kernel body's own
control-flow rewrite (``if``/``elif``/``else``, ``for``, ``break``, nested
helpers), once per function, and is then inlined: derivatives go through its
body like any other traced code. Library functions (hawk, installed packages,
the standard library) are never rewritten, and neither is a call whose
arguments are all untraced.

Every call to a bare name in a kernel body reaches :func:`call` (the rewrite
puts it there); the check below decides whether the callee is rewritten."""

from __future__ import annotations

import ast
import builtins
import inspect
import sysconfig
import textwrap
import threading
import types
from typing import Any

from ..errors import HawkError
from .value import Value

#: The rewritten form of each helper, by code object and by whether it was asked for only when its source needs it.
_REWRITTEN: dict = {}
_REWRITTEN_LIMIT = 4096

#: The code objects of the helpers being traced right now, innermost last.
_ACTIVE = threading.local()

_LIBRARY_ROOTS = ("hawk",)
_LIBRARY_DIRS = tuple({sysconfig.get_paths()[k] for k in ("stdlib", "platstdlib", "purelib", "platlib")})
#: The name a rewritten helper is defined under, so a call by its own name reaches the original.
_BODY = "__hawk_helper__"
#: What a helper branches on: a Python branch, loop exit or boolean operator reaches the truth value of a traced value, which
#: only the rewrite can answer. A ``for`` is not here: over a static sequence it is plain Python.
_BRANCHING = (ast.If, ast.IfExp, ast.While, ast.Break, ast.BoolOp)


def call(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """``fn(*args, **kwargs)``. A user helper called with a traced value whose
    source holds control flow or a call to a bare name is rewritten like a kernel
    body (once per function) and inlined; the decision is made from its source
    BEFORE the helper runs, so its body runs once and an effect it states
    (an append, a store, a counter) happens once. A helper with no control flow, a
    library function and a call with no traced argument run as written."""
    if type(fn) is not types.FunctionType or not _traced(args, kwargs) \
            or not _user_function(fn):
        return fn(*args, **kwargs)
    rewritten = _rewrite(fn, only_if_needed=True)
    if rewritten is None:
        return fn(*args, **kwargs)
    if isinstance(rewritten, _Refused):
        rewritten(fn.__name__)
    code = fn.__code__
    stack = _active()
    if code in stack:
        raise HawkError(
            f"helper {fn.__name__!r} calls itself: a helper is inlined while the "
            "kernel is traced, so recursion has no end to unroll — write the "
            "repetition as a bounded `for`")
    stack.append(code)
    try:
        return rewritten(*args, **kwargs)
    finally:
        stack.pop()


def call_lowered(fn: Any, *args: Any) -> Any:
    """``fn(*args)`` with a user function inlined like a kernel body (a bounded ``for`` LOWERS to a loop instead of unrolling),
    whatever its source holds: its author wrote it as a kernel body. A lambda and a library function run as written."""
    if type(fn) is not types.FunctionType or not _traced(args, {}):
        return fn(*args)
    rewritten = _rewrite(fn)
    if rewritten is None:
        return fn(*args)
    if isinstance(rewritten, _Refused):
        rewritten(fn.__name__)
    return rewritten(*args)


class _Refused:
    """The rewrite's refusal, raised when the helper needs the rewrite."""

    def __init__(self, refusal: HawkError) -> None:
        self.refusal = refusal

    def __call__(self, name: str) -> None:
        raise HawkError(
            f"helper {name!r} reaches traced control flow, so it is inlined like a kernel "
            "body, and a kernel body refuses it: "
            f"{self.refusal} — rewrite the helper in the kernel-body form (one trailing "
            "`return`, no comprehension over a traced value), or use `m.where`/`m.select`; "
            "a helper with only static Python (a `for` over a list, arithmetic) runs as written"
        ) from None


def _active() -> list:
    try:
        return _ACTIVE.stack
    except AttributeError:
        _ACTIVE.stack = []
        return _ACTIVE.stack


def _traced(args: tuple, kwargs: dict) -> bool:
    return any(isinstance(v, Value) or (isinstance(v, (tuple, list))
                                        and any(isinstance(w, Value) for w in v))
               for v in (*args, *kwargs.values()))


def traced(fn: types.FunctionType) -> types.FunctionType:
    """Mark a function of this package whose body uses control flow on traced
    values, so :func:`call` rewrites it like a user helper."""
    fn.__hawk_traced__ = True
    return fn


def _user_function(fn: types.FunctionType) -> bool:
    code = fn.__code__
    if fn.__name__ == "<lambda>" or hasattr(fn, "__wrapped__"):
        return False
    if getattr(fn, "__hawk_traced__", False):
        return True                      # a hawk function written to be traced like a kernel body
    if (fn.__module__ or "").split(".")[0] in _LIBRARY_ROOTS:
        return False
    return not any(code.co_filename.startswith(d) for d in _LIBRARY_DIRS) \
        and "site-packages" not in code.co_filename


def _rewrite(fn: types.FunctionType, only_if_needed: bool = False) -> types.FunctionType | None:
    """The rewritten helper over ``fn``'s globals, closure and defaults, or
    ``None`` when it is left as it is: a library function, one whose source is not available, and with
    ``only_if_needed`` one whose source needs no rewrite (:func:`_needs_rewrite`)."""
    code = fn.__code__
    entry = _REWRITTEN.get((code, only_if_needed), False)
    if entry is False:
        entry = _compile(fn, only_if_needed) if _user_function(fn) else None
        if len(_REWRITTEN) >= _REWRITTEN_LIMIT:
            _REWRITTEN.clear()
        _REWRITTEN[code, only_if_needed] = entry
    if entry is None:
        return None
    if isinstance(entry, HawkError):
        return _Refused(entry)
    from .kernel import _scope

    scope = _scope(fn, {})
    install(scope)
    exec(entry, scope)  # the author's rewritten helper
    out = scope[_BODY]
    out.__name__ = out.__qualname__ = fn.__name__
    out.__defaults__, out.__kwdefaults__ = fn.__defaults__, fn.__kwdefaults__
    return out


def _compile(fn: types.FunctionType, only_if_needed: bool):
    """The compiled rewrite of ``fn``, a :class:`HawkError` when the kernel
    rewrite refuses it, ``None`` when its source is not available or (``only_if_needed``) needs none."""
    from . import astpass

    parsed = _parsed(fn)
    if parsed is None or (only_if_needed and not _needs_rewrite(fn, frozenset())):
        return None
    tree, first = parsed
    fn_def = tree.body[0]
    ast.increment_lineno(tree, first - 1)
    filename = inspect.getsourcefile(fn) or "<helper>"
    fn_def.decorator_list, fn_def.returns = [], None
    fn_def.name = _BODY               # the helper's own name still means the original
    args = fn_def.args
    for a in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg):
        if a is not None:
            a.annotation = None
    args.defaults, args.kw_defaults = [], [None] * len(args.kwonlyargs)
    try:
        last = fn_def.body[-1]
        rewritten = astpass.transform(fn_def, filename, frozenset(), frozenset(),
                                      isinstance(last, ast.Return) and last.value is not None)
    except HawkError as refusal:
        return refusal
    return compile(ast.Module(body=[rewritten], type_ignores=[]), filename, "exec")


def _parsed(fn: types.FunctionType) -> tuple[ast.Module, int] | None:
    """The parsed source of ``fn`` and its first line, ``None`` when there is no source or it is no plain ``def``."""
    try:
        source, first = inspect.getsourcelines(fn)
        tree = ast.parse(textwrap.dedent("".join(source)))
    except (OSError, TypeError, SyntaxError):
        return None
    return (tree, first) if isinstance(tree.body[0], ast.FunctionDef) else None


def _needs_rewrite(fn: types.FunctionType, visiting: frozenset) -> bool:
    """Whether ``fn`` must run rewritten: its source branches (:data:`_BRANCHING`, or ``not``), or it calls a user
    helper that must, since a helper run as written reaches its callees as plain calls. Decided from the source before
    the helper runs, so that it runs once. ``visiting`` holds the helpers on the way here (a recursive helper is
    refused when it is called, not here)."""
    parsed = _parsed(fn)
    if parsed is None or fn.__code__ in visiting:
        return False
    scope = None
    for node in (n for st in parsed[0].body[0].body for n in ast.walk(st)):
        if isinstance(node, _BRANCHING) or (isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not)):
            return True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not hasattr(builtins, node.func.id):
            from .kernel import _scope

            scope = _scope(fn, {}) if scope is None else scope
            callee = scope.get(node.func.id)
            if type(callee) is types.FunctionType and _user_function(callee) \
                    and _needs_rewrite(callee, visiting | {fn.__code__}):
                return True
    return False


def install(scope: dict) -> None:
    """Bind the names the rewritten code calls into ``scope``."""
    from . import astpass, reduce

    scope[astpass.SELECT_HELPER] = astpass.merge
    scope[astpass.LOOP_HELPER] = astpass.open_loop
    scope[astpass.SETITEM_HELPER] = astpass.set_component
    scope[astpass.MAXMIN_HELPER] = reduce.maxmin
    scope[astpass.LOGIC_HELPER] = reduce.logic
    scope[astpass.SCATTER_HELPER] = reduce.scatter_store
    scope[astpass.RANGE_HELPER] = astpass.static_range
    scope[astpass.CALL_HELPER] = call
