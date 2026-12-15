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
puts it there); the check below decides whether the callee is rewritten. A
store an inlined helper makes into a parameter reaches the caller, as in Python:
after the statement holding the call, the caller's argument name is rebound to
the parameter's final value (:func:`back`)."""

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


def call(fn: Any, names: tuple[str | None, ...] | None, *args: Any, **kwargs: Any) -> Any:
    """``fn(*args, **kwargs)``. A user helper called with a traced value whose
    source holds control flow or a call to a bare name is rewritten like a kernel
    body (once per function) and inlined; the decision is made from its source
    BEFORE the helper runs, so its body runs once and an effect it states
    (an append, a store, a counter) happens once. A helper with no control flow, a
    library function and a call with no traced argument run as written.

    ``names`` holds the caller's text of each argument, positional ones first, then
    keyword ones in call order (``None`` where the rewrite has none); ``names=None``
    is a call from Python code, which takes no write-back."""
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
        result, finals = rewritten(*args, **kwargs)
    finally:
        stack.pop()
    if names is not None:
        _write_back(fn, rewritten.__hawk_modes__, names, args, kwargs, finals)
    return result


def back(name: str, value: Any) -> Any:
    """``__hawk_back__``: the value a call of the statement just traced wrote back to ``name``, else ``value``."""
    held = _pending().pop(name, None)
    if held is None:
        return value
    final, written, inside = held
    if inside is not None:
        raise HawkError(
            f"{name!r} is written back by helper {written!r} inside the `for` at {inside}, which does not "
            f"assign {name!r} itself, so the loop cannot carry it; assign `{name} = {name}` in the loop body "
            "before the call")
    return final


def back_in_loop(name: str, value: Any, where: str) -> Any:
    """:func:`back` for a name a lowered ``for`` does not carry: a pending write-back is refused naming the loop."""
    held = _pending().get(name)
    if held is not None:
        _pending()[name] = (*held[:2], where)
    return back(name, value)


def _write_back(fn: types.FunctionType, modes: dict, names: tuple, args: tuple, kwargs: dict, finals: dict) -> None:
    """Record each parameter whose final value is not the object it received, for :func:`back` to give the
    caller's name; refuse a write-back that cannot reach one. ``modes`` is :func:`_write_back_mode` of each."""
    bound = inspect.signature(fn).bind(*args, **kwargs).arguments
    positional = list(bound)[:len(args)]
    keyword_order = list(kwargs)
    texts: dict[str, str | None] = {}
    for param in bound:
        at = positional.index(param) if param in positional else len(args) + keyword_order.index(param)
        texts[param] = names[at] if at < len(names) else None
    changed = [p for p in finals if p in bound and finals[p] is not bound[p]]
    pending = _pending()
    for param in changed:
        mode = modes.get(param, "back")
        if mode == "local":
            continue
        if isinstance(mode, int):
            raise HawkError(
                f"{param!r} is a parameter of helper {fn.__name__!r} that is stored into and rebound (line {mode}): "
                "whether the caller sees the store depends on the path; give the rebound value a new name")
        text = texts[param]
        if text is None:
            raise HawkError(
                f"an argument of helper {fn.__name__!r} is not assigned in this kernel, so the store into its "
                f"parameter {param!r} cannot reach it; assign it to a local name first")
        if not text.isidentifier():
            raise HawkError(
                f"the argument {text!r} of helper {fn.__name__!r} is not a name, so the store into its "
                f"parameter {param!r} cannot reach the caller; bind it to a name first")
        twice = [p for p in bound if p != param and texts[p] == text]
        if twice:
            raise HawkError(
                f"{text!r} is passed to helper {fn.__name__!r} twice, as {param!r} and {twice[0]!r}; the stores "
                "cannot both reach it")
        if text in pending:
            raise HawkError(
                f"{text!r} is written back by two helper calls in one statement; call them in two statements")
        pending[text] = (finals[param], fn.__name__, None)


def forget() -> None:
    """Drop every write-back not yet given to its name: a trace that failed mid-statement leaves none for the next."""
    _pending().clear()


def _pending() -> dict:
    try:
        return _ACTIVE.pending
    except AttributeError:
        _ACTIVE.pending = {}
        return _ACTIVE.pending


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
    return rewritten(*args)[0]


class _Refused:
    """The rewrite's refusal, raised when the helper needs the rewrite."""

    def __init__(self, refusal: HawkError) -> None:
        self.refusal = refusal

    def __call__(self, name: str) -> None:
        raise HawkError(
            f"helper {name!r} reaches traced control flow, so it is inlined like a kernel "
            "body, and a kernel body refuses it: "
            f"{self.refusal} — rewrite the helper in the kernel-body form (no comprehension "
            "over a traced value), or use `m.where`/`m.select`; "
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
    exec(entry[0], scope)  # the author's rewritten helper
    out = scope[_BODY]
    out.__name__ = out.__qualname__ = fn.__name__
    out.__defaults__, out.__kwdefaults__ = fn.__defaults__, fn.__kwdefaults__
    out.__hawk_modes__ = entry[1]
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
    args = fn_def.args
    for a in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg):
        if a is not None:
            a.annotation = None
    args.defaults, args.kw_defaults = [], [None] * len(args.kwonlyargs)
    params = [a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)]
    modes = {p: _write_back_mode(fn_def, p) for p in params}
    try:
        rewritten = astpass.transform(fn_def, filename, frozenset(), frozenset(),
                                      astpass.returns_a_value(fn_def))
    except HawkError as refusal:
        return refusal
    rewritten.name = _BODY            # the helper's own name still means the original
    _with_finals(rewritten, params)
    return compile(ast.Module(body=[rewritten], type_ignores=[]), filename, "exec"), modes


def _with_finals(fn_def: ast.FunctionDef, params: list[str]) -> None:
    """End the rewritten ``fn_def`` with ``return (result, {parameter: final value})``: the transform leaves at most
    one ``return``, its last statement."""
    last = fn_def.body[-1] if fn_def.body else None
    result = fn_def.body.pop().value if isinstance(last, ast.Return) else ast.Constant(value=None)
    finals = ast.Dict(keys=[ast.Constant(value=p) for p in params], values=[ast.Name(id=p, ctx=ast.Load()) for p in params])
    fn_def.body.append(ast.Return(value=ast.Tuple(elts=[result, finals], ctx=ast.Load())))
    ast.fix_missing_locations(fn_def)


def _write_back_mode(fn_def: ast.FunctionDef, param: str) -> str | int:
    """How a changed ``param`` reaches the caller: ``"back"`` (never rebound: written back), ``"local"`` (first
    rebound by a top-level statement before any store into it or pass of it: the caller's object is untouched), or
    the line of its first rebinding (stored into or passed on around a rebinding: refused when it changed)."""
    rebinds, uses = [], []
    for node in ast.walk(fn_def):
        if isinstance(node, ast.Name) and node.id == param and isinstance(node.ctx, ast.Store):
            rebinds.append(node.lineno)
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store) and _base(node) == param:
            uses.append(node.lineno)
        elif isinstance(node, ast.Call) and any(isinstance(a, ast.Name) and a.id == param
                                                for a in (*node.args, *(k.value for k in node.keywords))):
            uses.append(node.lineno)
    if not rebinds:
        return "back"
    first = min(rebinds)
    top = any(getattr(st, "lineno", None) == first and not isinstance(st, (ast.If, ast.For, ast.While, ast.With, ast.Try))
              for st in fn_def.body)
    if not uses or (top and all(line > first for line in uses)):
        return "local"
    return first


def _base(target: ast.expr) -> str | None:
    while isinstance(target, ast.Subscript):
        target = target.value
    return target.id if isinstance(target, ast.Name) else None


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
    scope[astpass.BACK_HELPER] = back
    scope[astpass.BACK_IN_LOOP_HELPER] = back_in_loop
    scope[astpass.RETURN_HELPER] = astpass.Returned
    scope[astpass.LATE_HELPER] = astpass.Late
