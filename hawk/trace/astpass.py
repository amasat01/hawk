# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The ``ast`` pass: a default-deny body surface, rewritten into ``select``.

Three ordered steps over the decorated function's own source. (1) RETURNS
(:func:`nest_returns`): a ``return`` in any ``if`` ends its path, and the
statements after an ``if`` that returns on some paths only move into each branch
that does not return, so every path ends in one assignment to the result name or
falls through; a ``return`` inside a ``for`` sets a done flag and a late value
(:func:`loop_returns`), the rest of its path is guarded, and the loop is followed by
``if done: return value``. (2) VALIDATION, default-deny: only assignment,
expression, ``if``/``elif``/``else`` and a bounded ``for`` over a literal
``range`` (holding at most one top-level ``if cond: break`` or ``if cond: <assignments>; break``) survive;
everything else — ``while``, ``continue``, any other ``break``, ``try``,
``with``, ``import``, comprehensions, lambdas, walrus, chained
or identity comparisons — is refused by a :class:`~hawk.HawkError` naming
the construct and its line. ``and``/``or``/``not`` and the builtin ``max`` /
``min`` are accepted and run as the logical and element-wise kinds. (3) The ``if`` and ``for`` REWRITES: each ``if``
branch runs under Python's own evaluator and the names it assigns are merged
afterwards by ``select``; a bounded ``for`` runs its body ONCE against a
symbolic index and the names it carries become a loop node. A
loop's ``if cond: break`` becomes the loop's EXIT (:meth:`_LoopBuilder.exit`),
lowered to a real per-sample ``break``; ``if cond: S; break`` is sugar for a snapshot of
``cond``, ``if snapshot: S`` and the bare form (:func:`_lower_break_blocks`). A store through a name (``v[k] = e``,
``v op= e`` on a value with components, a helper's write-back) reaches every name that is the same value, as in
Python (:func:`alias_store`); an ``if`` keeps names one value when both arms do (:func:`merges`), and names one value
when a ``for`` starts share its carry. A sink method call may not sit inside
a branch or a loop — it would commit unconditionally, or once instead of once
per iteration.

A ``for`` is lowered to a real C++/CUDA ``for`` rather than unrolled at trace
time: unrolling blew ptxas's memory past 25 GB on one spline-sized kernel, so the
loop stays intact and the compiler decides whether to unroll it.
"""

from __future__ import annotations

import ast
import builtins
import copy
import itertools
from types import MappingProxyType
from typing import Any

from .. import _integers, _ir
from ..errors import HawkError
from ..retired import refuse_retired
from .sample_axes import current_context
from .value import (
    Value,
    dispatch_node,
    element_indices,
    literal_int,
    node_of,
    own_column_rewrite_advice,
    where as _where,
)

#: The reserved prefix of every name this pass synthesises.
PREFIX = "__hawk_"
#: The name the rewritten body reaches :func:`merge` under.
SELECT_HELPER = "__hawk_select__"
#: The names a body that stores reaches :func:`merges` and :func:`alias_store` under.
MERGES_HELPER = "__hawk_merges__"
ALIAS_HELPER = "__hawk_alias__"
#: The name of a storing body's record of alias facts: the names one value on one path of an ``if`` only, and the
#: value each loop carry stood for at entry.
ALIASES_NAME = "__hawk_aliases"
#: The name the rewritten body reaches :func:`open_loop` under.
LOOP_HELPER = "__hawk_loop__"
#: The name the rewritten body reaches :func:`set_component` under.
SETITEM_HELPER = "__hawk_setitem__"
#: The name the rewritten body reaches :func:`hawk.trace.reduce.maxmin` under.
MAXMIN_HELPER = "__hawk_maxmin__"
#: Runs a body's `and` / `or` / `not`: the logical kinds on traced conditions, Python's own otherwise.
LOGIC_HELPER = "__hawk_logic__"
#: The name the rewritten body reaches :func:`hawk.trace.reduce.scatter_store`
#: under, and the name of the dict of the kernel's output refs it reads.
SCATTER_HELPER = "__hawk_scatter__"
#: The name a ``for`` unrolled while the body is traced reaches :func:`static_range` under.
RANGE_HELPER = "__hawk_range__"
#: Runs a bare-name call, rewriting a user helper called with traced values.
CALL_HELPER = "__hawk_call__"
#: Runs a call through an attribute, refusing a method that stores into a parameter (:func:`hawk.trace.helpers.method`).
METHOD_HELPER = "__hawk_method__"
#: The name the rewritten body reaches :class:`Returned` under.
RETURN_HELPER = "__hawk_return__"
#: The name the rewritten body reaches :class:`Late` under.
LATE_HELPER = "__hawk_late__"
#: The names, ending in the line of the outermost ``for``, a ``return`` inside that loop sets: the flag and the value.
LOOP_DONE = "hawk_loop_done_"
LOOP_VALUE = "hawk_loop_value_"
#: Rebinds a helper call's argument name to the value the helper wrote back (:func:`hawk.trace.helpers.back`).
BACK_HELPER = "__hawk_back__"
#: The same in a lowered ``for`` that does not carry the name: a write-back there is refused.
BACK_IN_LOOP_HELPER = "__hawk_back_in_loop__"
REFS = "__hawk_refs__"

_ALLOWED_STMTS = (
    ast.Assign,
    ast.AugAssign,
    ast.AnnAssign,
    ast.Expr,
    ast.If,
    ast.For,
    ast.Pass,
)
_BANNED_EXPR = {
    ast.Lambda: "a lambda",
    ast.ListComp: "a list comprehension",
    ast.SetComp: "a set comprehension",
    ast.DictComp: "a dict comprehension",
    ast.GeneratorExp: "a generator expression",
    ast.NamedExpr: "the walrus operator",
    ast.Yield: "`yield`",
    ast.YieldFrom: "`yield from`",
    ast.Await: "`await`",
    ast.Starred: "argument unpacking (`*`)",
    ast.JoinedStr: "an f-string",
}

#: The specific advice a comprehension refusal gives below.
_COMPREHENSION_ADVICE = (
    " — a kernel body is traced ONCE, so a comprehension over a lowered loop's "
    "own index would build a single element. To fill a rank-1 value component "
    "by component, write the component: bind `v` before a bounded `for` and "
    "assign `v[k] = …` inside it. A comprehension over a "
    "COMPILE-TIME sequence belongs in a plain-python helper, whose body the "
    "ast pass never sees"
)

#: The banned expressions whose message carries that advice.
_COMPREHENSION_NODES = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def _err(node: ast.AST, filename: str, msg: str) -> HawkError:
    return HawkError(f"{filename}:{getattr(node, 'lineno', '?')}: {msg}")


class _LoopLocal:
    """A name a ``for`` body assigned that was NOT bound before the loop.

    Reading it after the loop would silently lift one iteration's expression
    out of a loop that ran symbolically ONCE, so every use refuses by NAME
    instead. A name bound before the loop is loop-CARRIED and comes back from
    :meth:`_LoopBuilder.close` as an ordinary traced value."""

    __slots__ = ("_name", "_where", "_what")

    def __init__(self, name: str, where: str, what: str) -> None:
        self._name = name
        self._where = where
        self._what = what

    def _hawk_refuse(self, *_args: Any, **_kwargs: Any):
        raise HawkError(
            f"{self._where}: {self._name!r} is {self._what} of the `for` above and "
            "has no value after it. The body was traced ONCE against a symbolic "
            "index (lowers a bounded `for` to a real `for`; it is not unrolled "
            "by execution), so this name holds one iteration's expression, not the "
            "loop's result. Bind it BEFORE the loop to make it loop-carried, or "
            "read it only inside the body"
        )

    def __repr__(self) -> str:  # pragma: no cover - diagnostics only
        return f"<loop-local {self._name!r} at {self._where}>"


for _dunder in (
    "add",
    "radd",
    "sub",
    "rsub",
    "mul",
    "rmul",
    "truediv",
    "rtruediv",
    "pow",
    "rpow",
    "neg",
    "abs",
    "matmul",
    "rmatmul",
    "lt",
    "le",
    "gt",
    "ge",
    "eq",
    "ne",
    "getitem",
    "setitem",
    "getattr",
    "call",
    "bool",
    "float",
    "int",
    "index",
    "iter",
    "floordiv",
    "rfloordiv",
    "mod",
    "rmod",
    "and",
    "rand",
    "or",
    "ror",
    "xor",
    "rxor",
    "lshift",
    "rlshift",
    "rshift",
    "rrshift",
    "invert",
):
    setattr(_LoopLocal, f"__{_dunder}__", _LoopLocal._hawk_refuse)
_LoopLocal.__hash__ = object.__hash__
del _dunder


class _LoopBuilder:
    """The object the rewritten body drives ONE bounded ``for`` through.

    Three calls, in order: :attr:`index` binds the loop variable to a symbolic
    loop index, :meth:`carries` swaps each
    loop-carried name for its loop carry
    placeholder, and :meth:`close` reads the body's final values and mints the
    loop node. The body runs exactly once, under Python's own
    evaluator, like an ``if`` branch."""

    __slots__ = (
        "start",
        "stop",
        "step",
        "trip",
        "where",
        "names",
        "depth",
        "index",
        "_inits",
        "_originals",
        "_carries",
        "_exit",
        "_count",
        "_dynamic",
        "_slots",
        "_late",
        "_wrapped",
        "_aliases",
        "_facts",
        "_stored",
        "_follow",
        "_finals",
        "_results",
    )

    def __init__(
        self,
        bounds: tuple,
        where: str,
        names: tuple,
        index_name: str,
        depth: int,
        max: Any = None,
        aliases: int | None = None,
        facts: dict | None = None,
    ) -> None:
        self._count, self._dynamic = None, None
        #: the line of the ``for`` in a body that stores, else None; ``facts`` is the body's record of alias facts,
        #: where each carry placeholder is entered with the value it stands for at entry (:func:`alias_store`)
        self._aliases, self._facts = aliases, facts
        #: the entry values a store in the body reached through a carry (by id; the values are kept in ``_originals``)
        self._stored: set[int] = set()
        #: the entry value of each follower (a name bound before the loop that the body does not assign)
        self._follow: tuple = ()
        self._finals: tuple = ()
        self._results: tuple = ()
        if any(isinstance(b, Value) for b in bounds):
            bounds = self._runtime_bound(bounds, where, max)
        elif max is not None:
            raise HawkError(
                f"{where}: `max=` bounds a run-time trip count, and this `range` is "
                "already a compile-time one; drop `max=`"
            )
        resolved = []
        for bound in bounds:
            if isinstance(bound, bool) or not isinstance(bound, int):
                raise HawkError(
                    f"{where}: a `for` bound must resolve to a compile-time int — "
                    "the trip count is a compile-time extent, not a runtime value, "
                    "because the emitted `for` carries it as a literal the compiler "
                    f"can see (as amended by); got {bound!r}"
                )
            resolved.append(int(bound))
        if len(resolved) == 1:
            self.start, self.stop, self.step = 0, resolved[0], 1
        elif len(resolved) == 2:
            (self.start, self.stop), self.step = resolved, 1
        else:
            self.start, self.stop, self.step = resolved
        if self.step == 0:
            raise HawkError(f"{where}: `range` step of zero never terminates")
        self.trip = len(range(self.start, self.stop, self.step))
        self.where = where
        self.names = tuple(names)
        self.depth = int(depth)
        bounds = None
        if self.trip and isinstance(self.stop, int):
            first, last = self.start, self.start + (self.trip - 1) * self.step
            bounds = (first, last) if first <= last else (last, first)
        self.index = Value(
            _ir.make_node(
                "LoopIndex",
                _I32,
                context=current_context(),
                depth=depth,
                name=index_name,
                bounds=bounds,
            )
        )
        self._inits: tuple = ()
        self._originals: tuple = ()
        self._carries: tuple = ()
        self._exit: tuple | None = None
        #: the name position of each carry, in carry order (a late carry is appended when it is typed)
        self._slots: list[int] = []
        #: name position -> the :class:`Late` standing for a returned value not typed yet
        self._late: dict[int, Late] = {}
        #: name position -> the (line, body) of a returned value, which comes back from the loop as one
        self._wrapped: dict[int, tuple[int, str]] = {}

    def _runtime_bound(self, bounds: tuple, where: str, cap: Any) -> tuple:
        """The static ``(stop,)`` of ``range(n)`` with a traced ``n``, and the loop's
        clamped run-time count: ``n`` held to ``[0, cap]`` (``cap`` the author's
        ``max=``, else the int range, and then the loop has no tape size)."""
        if len(bounds) != 1:
            raise HawkError(
                f"{where}: a run-time `range` takes one bound, `range(n)` (or "
                "`range(n, max=K)`); a start and a step are compile-time ints"
            )
        node = node_of(bounds[0])
        ttype = _ir.type_of(node)
        if ttype.shape != () or ttype.dtype != "i32":
            raise HawkError(
                f"{where}: a run-time `for` bound is a rank-0 integer index "
                f"(i32), got {ttype!r}; build it with hawk.math.index(x, n) "
                "or declare the parameter `Index`"
            )
        if cap is not None and (
            isinstance(cap, bool) or not isinstance(cap, int) or cap < 1
        ):
            raise HawkError(f"{where}: `max=` is a compile-time int >= 1, got {cap!r}")
        self._dynamic = "open" if cap is None else "max"
        top = _integers.range_of("i32")[1] if cap is None else cap
        lowest = _ir.make("max", (node, _ir.const(node.ctx, 0, ttype)))
        self._count = (
            lowest
            if cap is None
            else _ir.make("min", (lowest, _ir.const(node.ctx, top, ttype)))
        )
        return (top,)

    def carries(self, *values: Any) -> tuple:
        """Swap each carried name for its placeholder, remembering its initial
        value. Returns a tuple even for one name, so the unpack shape is fixed.

        A returned value not typed yet (:class:`Late`) gets no carry here: it is minted where a ``return`` types it
        (:meth:`mint`), seeded with the enclosing loop's own carry."""
        if not self.names:
            raise HawkError(
                f"{self.where}: this `for` assigns no name that is bound before it "
                "and commits no sink, so it computes nothing observable. A hawk "
                "loop's whole output is its carried values: bind the "
                "accumulator before the loop"
            )
        self._originals = values
        placeholders = []
        for j, (name, value) in enumerate(zip(self.names, values)):
            value = _live(value)
            if isinstance(value, Late):
                late = Late(self, j, name)
                self._late[j] = late
                placeholders.append(late)
                continue
            if isinstance(value, Returned):
                self._wrapped[j] = (value.line, value.body)
                value = value.value
            init = node_of(value)
            carry = _ir.make_node(
                "LoopCarry",
                _ir.type_of(init),
                context=init.ctx,
                depth=self.depth,
                slot=len(self._carries),
                name=name,
            )
            self._slots.append(j)
            self._inits += (init,)
            self._carries += (carry,)
            placeholders.append(self._wrap(j, Value(carry)))
            if (
                self._facts is not None
                and holds_components(value)
                and holds_components(placeholders[-1])
            ):
                self._facts["entry", id(placeholders[-1])] = (
                    placeholders[-1],
                    value,
                    self,
                )
        return tuple(placeholders)

    def stored(self, entry: Any) -> None:
        """A store in the body reached the value a carry stood for at entry (:func:`alias_store`)."""
        self._stored.add(id(entry))

    def follow(self, *values: Any) -> tuple:
        """Keep the entry value of each name bound before the loop that the body does not assign: a store through a
        carry that was that value at entry rebinds it (:func:`alias_store`), and :meth:`followed` gives it back."""
        self._follow = values
        return values

    def followed(
        self, values: tuple, names: tuple, local_values: tuple, local_names: tuple
    ) -> tuple:
        """The followers after the loop: a follower no store reached keeps its entry value; one a store reached
        through a carry it was one value with at entry is that carry's result, when it is still one value with it at
        the body's end. Refused otherwise (the traced body cannot stand for every iteration)."""
        if self.trip == 0:
            return self._follow
        out = []
        for entry, final, name in zip(self._follow, values, names):
            final = _live(final)
            group = (
                [i for i, o in enumerate(self._originals) if _live(o) is entry]
                if holds_components(entry)
                else []
            )
            reached = bool(group) and id(entry) in self._stored
            if final is entry and not reached:
                out.append(entry)
                continue
            same = next((i for i in group if self._finals[i] is final), None)
            if same is not None and reached:
                out.append(self._results[same])
                continue
            partner = next(
                (
                    n
                    for n, v in zip(
                        (*self.names, *local_names), (*self._finals, *local_values)
                    )
                    if v is not None and _live(v) is final and n != name
                ),
                self.names[group[0]] if group else "a name of the loop body",
            )
            self._refuse_alias(name, partner)
        return tuple(out)

    def _check_aliases(self, finals: tuple) -> None:
        """Carried names one value at entry that a store in the body reached are one value at the body's end; names
        one value at the end and not at entry are refused when a store reached either, or when the loop may end
        before an iteration does (an exit, a run-time count)."""
        entries = [_live(o) for o in self._originals]
        for a, b in (
            (a, b) for a in range(len(finals)) for b in range(a + 1, len(finals))
        ):
            if not (holds_components(entries[a]) and holds_components(finals[a])):
                continue
            reached = id(entries[a]) in self._stored or id(entries[b]) in self._stored
            if entries[a] is entries[b] and finals[a] is not finals[b] and reached:
                self._refuse_alias(self.names[a], self.names[b])
            if (
                entries[a] is not entries[b]
                and finals[a] is finals[b]
                and (reached or self._exit is not None or self._count is not None)
            ):
                self._refuse_alias(self.names[a], self.names[b])

    def _refuse_alias(self, first: str, second: str) -> None:
        raise HawkError(
            f"{first!r} and {second!r} are one value before the loop at line {self._aliases} and not after an "
            "iteration (or the reverse); assign a copy or alias them on both sides"
        )

    def _wrap(self, position: int, value: Value) -> Any:
        """``value`` as the returned value it stands for, when the name at ``position`` carries one."""
        line = self._wrapped.get(position)
        return value if line is None else Returned(value, *line)

    def mint(self, late: Late, like: Returned) -> Returned:
        """The carry of a returned value, typed like ``like`` (the first ``return`` traced), seeded with a zero: a
        sample reads the carry only through ``done``, which is false until a ``return`` has set it, so the seed is
        never read (and an enclosing loop's own carry is typed from this loop's result when it closes)."""
        if isinstance(like.value, (tuple, list, dict)):
            raise HawkError(
                f"{like.body!r}: the `return` at line {like.line} inside a `for` gives {_layout(like.value)}; a "
                "`return` inside a `for` gives one number or one vector. Assign the parts to names bound before "
                "the loop and return them after it"
            )
        node = node_of(like.value)
        ttype = _ir.type_of(node)
        zero = (
            0.0
            if ttype.dtype in ("f32", "f64")
            else False
            if ttype.dtype == "bool"
            else 0
        )
        seed = _ir.const(node.ctx, zero, _ir.TensorType((), ttype.dtype))
        if (
            ttype.shape
        ):  # a rank >= 1 constant has no spelling in the lowering: it is splatted
            seed = _ir.make("splat", (seed,), ttype.shape)
        carry = _ir.make_node(
            "LoopCarry",
            ttype,
            context=seed.ctx,
            depth=self.depth,
            slot=len(self._carries),
            name=late.name,
        )
        self._slots.append(late.position)
        self._inits += (seed,)
        self._carries += (carry,)
        self._wrapped[late.position] = (like.line, like.body)
        late.placeholder = Returned(Value(carry), like.line, like.body)
        return late.placeholder

    def live(self, running: Any) -> Any:
        """The condition the body of a loop that returns runs under at its top: a loop that leaves when a
        ``return`` is reached never starts an iteration after it, so its condition is true; a loop bounded at
        run time or leaving by its own ``break`` runs its count, and a finished sample skips the rest."""
        return running if self._count is not None else True

    def finish(self, cond: Any, values: tuple) -> None:
        """The exit a ``return`` makes, where the loop can take one (see :meth:`live`)."""
        if self._count is None:
            self.exit(cond, values)

    def exit(self, cond: Any, values: tuple) -> None:
        """The loop's one ``if cond: break``: the per-sample condition and the
        carried values it leaves AT the break (Python's own semantics)."""
        if isinstance(cond, bool) or not isinstance(cond, Value):
            raise HawkError(
                f"{self.where}: this `break`'s condition is not a traced value "
                f"(got {cond!r}), so it is the same for every sample and every "
                "iteration — it is not a data-dependent exit. Shorten the `range` "
                "instead"
            )
        node = node_of(cond)
        ttype = _ir.type_of(node)
        if ttype.shape != () or ttype.dtype != "bool":
            raise HawkError(
                f"{self.where}: a `break` condition must be a rank-0 bool "
                f"(a comparison, logical_and / logical_or / logical_not), got {ttype!r}"
            )
        self._exit = (node, values)

    def close(self, values: tuple) -> tuple:
        """Mint the loop from the values the body left in the carried names."""
        if self._aliases is not None:
            self._finals = tuple(_live(v) for v in values)
            self._check_aliases(self._finals)
        if self.trip == 0:
            # trip == 0: minting a Loop would size a reverse-pass tape at
            # zero, which C++ can't declare. Collapse to the originals
            # instead — Python's own `for` gives the same answer.
            return self._originals
        for position, late in self._late.items():
            final = _live(values[position])
            if late.placeholder is None and isinstance(final, Returned):
                self.mint(late, final)  # returned at the end of the body, on every path
        nexts = tuple(node_of(_unwrapped(values[j])) for j in self._slots)
        extra: dict = {}
        if self._exit is not None:
            exit_values = tuple(
                node_of(_unwrapped(self._exit[1][j])) for j in self._slots
            )
            extra = {"exit_cond": self._exit[0], "exit_values": exit_values}
        if self._count is not None and self._exit is not None:
            raise HawkError(
                f"{self.where}: a `for` bounded by a run-time value cannot also "
                "`break`; fold the exit into the bound (the count is already per sample)"
            )
        if self._count is not None:
            extra.update(count=self._count, dynamic=self._dynamic)
        loop = _ir.loop(
            self.index.node,
            self._carries,
            self._inits,
            nexts,
            start=self.start,
            stop=self.stop,
            step=self.step,
            **extra,
        )
        results = list(self._originals)
        for slot, j in enumerate(self._slots):
            results[j] = self._wrap(j, Value(_ir.loop_value(loop, slot)))
        if (
            self._aliases is not None
        ):  # names one value at the body's end are one value after the loop
            for b in range(len(results)):
                first = next(
                    (a for a in range(b) if self._finals[a] is self._finals[b]), None
                )
                if first is not None and holds_components(self._finals[b]):
                    results[b] = results[first]
        self._results = tuple(results)
        return self._results

    def local(self, name: str, what: str = "a loop-local name") -> _LoopLocal:
        """The sentinel a loop-LOCAL name (and the loop variable) is left as."""
        return _LoopLocal(name, self.where, what)


def static_range(*bounds: Any, where: str) -> range:
    """The ``range`` of a ``for`` unrolled while the body is traced: its bounds
    are compile-time ints."""
    if any(isinstance(b, bool) or not isinstance(b, int) for b in bounds):
        raise HawkError(
            f"{where}: a `for` that scatters is unrolled while the body is "
            f"traced, so its bounds are compile-time ints; got {bounds!r}"
        )
    return range(*bounds)


def open_loop(
    *args: Any,
    where: str,
    names: tuple,
    index_name: str,
    depth: int,
    max: Any = None,
    aliases: int | None = None,
    facts: dict | None = None,
) -> _LoopBuilder:
    """The rewrite's entry point: resolve one ``for``'s bounds and open it."""
    return _LoopBuilder(args, where, names, index_name, depth, max, aliases, facts)


def set_component(vector: Any, index: Any, value: Any, name: str) -> Any:
    """``v[k] = e`` — one component of a rank>=1 value replaced.

    A hawk value is IMMUTABLE, so this becomes a REBINDING:
    ``v = __hawk_setitem__(v, k, e, "v")``. That makes ``v`` an ordinary name,
    so a ``for`` whose body writes its components carries it like a scalar
    accumulator.

    The index may be static or symbolic; folding a static one is the C++
    compiler's decision, not the tracer's."""
    from .decl import Plane
    from .group import ScratchPlane

    if isinstance(vector, ScratchPlane):
        vector[index] = value  # a group's scratch plane stores by place
        return vector
    if isinstance(vector, Plane):
        vector[index] = value  # a DECLARATION assigned to: its own refusal
    node = node_of(vector)
    if not _ir.type_of(node).shape:
        raise HawkError(
            f"{name!r}[key] indexes a component; a store by key is "
            f"hawk.scatter({name})[key] += t. {name!r} is a rank-0 value typed "
            f"{_ir.type_of(node)!r}, so it has no components to write; `v[k] = …` writes "
            "one component of a rank>=1 value (a Vector, a matrix row is not a hawk form)"
        )
    keys = index if isinstance(index, tuple) else (index,)
    shape = _ir.type_of(node).shape
    for key, extent in zip(keys, shape):
        if isinstance(key, int) and not isinstance(key, bool) and not 0 <= key < extent:
            raise HawkError(
                f"{name!r}[key] = e on a value of shape {tuple(shape)}: index {key} is outside "
                f"the extent {extent} of its axis"
            )
    return Value(
        _ir.make("set_component_at", (node, *element_indices(index), node_of(value)))
    )


def merge(
    cond: Any, on_true: Any, on_false: Any, name: str, shared: bool = False
) -> Any:
    """Merge one name's two branch values (the rewrite's ``select`` call). Values of one layout merge: traced values
    and numbers by select, tuples and lists of one length and dicts of one key set element by element, equal Python
    values as themselves; two returned values are refused naming both ``return`` lines when they differ."""
    on_true, on_false = _live(on_true), _live(on_false)
    if isinstance(cond, bool):
        return on_true if cond else on_false
    if on_true is on_false:
        return on_true
    if isinstance(on_true, Late):
        on_true = _typed(on_true, on_false)
    elif isinstance(on_false, Late):
        on_false = _typed(on_false, on_true)
    if isinstance(on_true, Returned) and isinstance(on_false, Returned):
        try:
            value = _merged(cond, on_true.value, on_false.value, shared)
        except _Mismatch:
            first, second = sorted((on_true, on_false), key=lambda found: found.line)
            raise HawkError(
                f"{first.body!r} returns {_layout(first.value)} at line {first.line} and "
                f"{_layout(second.value)} at line {second.line}; every `return` gives the same layout"
            ) from None
        return Returned(value, on_true.line, on_true.body)
    try:
        return _merged(cond, on_true, on_false, shared)
    except _Mismatch:
        raise HawkError(
            f"{name!r} holds {_layout(on_true)} on one path and {_layout(on_false)} on the other; "
            "both paths give the same layout"
        ) from None


def holds_components(value: Any) -> bool:
    """Whether ``value`` is a traced value with components (rank >= 1): the only kind a store changes, so the only
    kind whose identity the alias rules follow (a number rebinds, as Python numbers do)."""
    return isinstance(value, Value) and bool(_ir.type_of(node_of(value)).shape)


def merges(
    cond: Any,
    on_true: tuple,
    on_false: tuple,
    names: tuple,
    shared: bool,
    line: int,
    facts: dict,
) -> tuple:
    """The merges of one ``if`` (:func:`merge` per name) in a body that stores: names whose two arm values are
    pairwise the same objects get ONE object, so a store through one is seen through the others. Each pair of names
    that is one value on one path only is recorded in ``facts`` for :func:`alias_store` to refuse a store through
    either."""
    made: dict = {}
    out = []
    for t, f, name in zip(on_true, on_false, names):
        t, f = _live(t), _live(f)
        paired = holds_components(t) and holds_components(f)
        if paired and (id(t), id(f)) in made:
            out.append(made[id(t), id(f)])
            continue
        value = merge(cond, t, f, name, shared)
        if paired:
            made[id(t), id(f)] = value
        out.append(value)
    if not isinstance(cond, bool):
        arms = [(_live(t), _live(f)) for t, f in zip(on_true, on_false)]
        for i, j in ((i, j) for i in range(len(arms)) for j in range(i + 1, len(arms))):
            (ti, fi), (tj, fj) = arms[i], arms[j]
            if all(holds_components(a) for a in (ti, fi, tj, fj)) and (ti is tj) != (
                fi is fj
            ):
                facts.setdefault(("split", id(out[i])), []).append(
                    (out[i], names[i], names[j], out[j], line)
                )
                facts.setdefault(("split", id(out[j])), []).append(
                    (out[j], names[j], names[i], out[i], line)
                )
    return tuple(out)


def alias_store(
    old: Any, new: Any, holders: tuple, names: tuple, stored: str, facts: dict
) -> tuple:
    """``holders`` after a store through ``stored`` made ``old`` into ``new`` (``v[k] = e``, ``v op= e`` on a value
    with components, a write-back): each holder that is ``old`` becomes ``new``, as every Python name of a mutated
    object sees the change. Refused: a holder that is one value with ``stored`` on one path of an ``if`` only
    (``facts``, from :func:`merges`), and a list, tuple or dict holding ``old`` at any depth (its element cannot be
    rebound).

    Inside a lowered ``for``, ``old`` may be a carry that stood for a value at entry (``facts``, from
    :meth:`_LoopBuilder.carries`): the names that are still that value, or another carry of it, are rebound too, and
    the loop learns that a store reached it (its names must then stay one value through the iteration)."""
    if new is old or not holds_components(old):
        return holders
    current = dict(zip(names, holders))
    for _, own, partner, partner_value, line in (
        s for s in facts.get(("split", id(old)), ()) if s[0] is old
    ):
        if current.get(partner) is partner_value:
            raise HawkError(
                f"{own!r} is the same value as {partner!r} on one path of the `if` at line {line} and not on the "
                f"other; a store through it cannot follow both; assign a copy (`{own} = {partner} * 1`) or rebind "
                "it on both paths"
            )
    for name, held in current.items():
        if _holds(held, old):
            raise HawkError(
                f"{name!r} holds the value {stored!r} names; a store through {stored!r} cannot update it; store "
                f"before building {name!r}"
            )
    same = [old]  # old, and what it stood for when each enclosing loop started
    entry = facts.get(("entry", id(old)))
    while entry is not None and entry[0] is same[-1]:
        entry[2].stored(entry[1])
        same.append(entry[1])
        entry = facts.get(("entry", id(entry[1])))

    def reached(held: Any) -> bool:
        if any(held is s for s in same):
            return True
        mate = facts.get(
            ("entry", id(held))
        )  # another carry that was the same value at entry
        return (
            mate is not None and mate[0] is held and any(mate[1] is s for s in same[1:])
        )

    return tuple(new if reached(held) else held for held in holders)


def _holds(container: Any, value: Any) -> bool:
    """Whether ``container`` is a list, tuple or dict holding ``value`` at any depth of lists, tuples and dicts (an
    instance or another object is not looked into)."""
    open_, seen = [container], set()
    while open_:
        held = open_.pop()
        if id(held) in seen:
            continue
        seen.add(id(held))
        elements = (
            held.values()
            if isinstance(held, dict)
            else held
            if isinstance(held, (tuple, list))
            else ()
        )
        for element in elements:
            if element is value:
                return True
            open_.append(element)
    return False


class _Mismatch(Exception):
    """Two branch values of different layouts: :func:`merge` words the refusal."""


def _merged(cond: Any, on_true: Any, on_false: Any, shared: bool) -> Any:
    if on_true is on_false:
        return on_true
    layouts = (tuple, list, dict, type(None))
    if isinstance(on_true, Value) or isinstance(on_false, Value):
        if isinstance(on_true, layouts) or isinstance(on_false, layouts):
            raise _Mismatch
        if (
            isinstance(on_true, Value)
            and isinstance(on_false, Value)
            and _ir.type_of(node_of(on_true)).shape
            != _ir.type_of(node_of(on_false)).shape
        ):
            raise _Mismatch
        stored = _store_under(cond, on_true, on_false)
        return (
            stored
            if stored is not None
            else _as_switch(_where(cond, on_true, on_false), shared)
        )
    if isinstance(on_true, layouts[:3]) or isinstance(on_false, layouts[:3]):
        if type(on_true) is not type(on_false) or len(on_true) != len(on_false):
            raise _Mismatch
        if isinstance(on_true, dict):
            if on_true.keys() != on_false.keys():
                raise _Mismatch
            return {k: _merged(cond, on_true[k], on_false[k], False) for k in on_true}
        return type(on_true)(
            _merged(cond, a, b, False) for a, b in zip(on_true, on_false)
        )
    if on_true == on_false:
        return on_true
    numbers = (int, float)
    if (
        isinstance(on_true, numbers)
        and isinstance(on_false, numbers)
        and not isinstance(on_true, bool)
        and not isinstance(on_false, bool)
    ):
        return _where(cond, on_true, on_false)
    raise _Mismatch


def _layout(value: Any) -> str:
    """``value``'s layout in words: "a float64 scalar", "a float64 vector of 3", "a tuple of 2", "a dict with keys
    a, b"."""
    if isinstance(value, Value):
        ttype = _ir.type_of(node_of(value))
        words = {
            "f64": "float64",
            "f32": "float32",
            "i32": "int32",
            "i64": "int64",
            "u32": "uint32",
        }
        dtype = words.get(ttype.dtype, ttype.dtype)
        if not ttype.shape:
            return f"a {dtype} scalar"
        return (
            f"a {dtype} vector of {ttype.shape[0]}"
            if len(ttype.shape) == 1
            else f"a {dtype} array of shape {tuple(ttype.shape)}"
        )
    if isinstance(value, (tuple, list)):
        return f"a {type(value).__name__} of {len(value)}"
    if isinstance(value, dict):
        return "a dict with keys " + ", ".join(map(str, value))
    return f"the Python value {value!r}"


class Late:
    """A value returned from inside a loop whose type is not known yet: it exists only where the first ``return`` is
    traced, so the loop that traces it mints its carry there (:meth:`_LoopBuilder.mint`).

    The root, made before the outermost loop, has no loop; each loop that carries it makes its own for it.
    ``placeholder`` is the typed carry once minted."""

    __slots__ = ("loop", "position", "name", "placeholder")

    def __init__(
        self, loop: _LoopBuilder | None = None, position: int = -1, name: str = ""
    ) -> None:
        self.loop, self.position, self.name = loop, position, name
        self.placeholder: Returned | None = None


def _live(value: Any) -> Any:
    """``value``, or the typed carry it became when it is a :class:`Late` that has been minted."""
    return (
        value.placeholder
        if isinstance(value, Late) and value.placeholder is not None
        else value
    )


def _unwrapped(value: Any) -> Any:
    """What a loop reads of a carried value: the returned value inside its :class:`Returned`, the carry of a minted
    :class:`Late`."""
    value = _live(value)
    return value.value if isinstance(value, Returned) else value


def _typed(late: Late, other: Any) -> Any:
    """An unminted ``late`` merged with ``other``: typed like it when it is a returned value."""
    return (
        late.loop.mint(late, other)
        if isinstance(other, Returned) and late.loop is not None
        else other
    )


class Returned:
    """The value a ``return`` gives, with its line and the name of its body: two returns of different layouts are
    refused naming both lines."""

    __slots__ = ("value", "line", "body")

    def __init__(self, value: Any, line: int, body: str) -> None:
        self.value, self.line, self.body = value, line, body


def _store_under(cond: Any, on_true: Any, on_false: Any) -> Any:
    """``select(c, v, set(v, i, x))`` as ``set(v, i, select(c, v[i], x))`` (and the arms the other way round) for a
    value written at a run-time index: the same value, but the store stays one store of one element, so the
    vector is neither copied nor selected whole, and what lives in a plane is written in place.

    Only a vector written at a run-time index (placed from width 1); every other
    ``if`` keeps the select, so a kernel with no such value renders as it did. A build with ``wide_form="thread"``
    puts the select back."""
    if not (isinstance(on_true, Value) and isinstance(on_false, Value)):
        return None
    for held, stored, taken in ((on_true, on_false, False), (on_false, on_true, True)):
        node, base = node_of(stored), node_of(held)
        if (
            _ir.is_a(node, "op")
            and node.field_text("kind") == "set_component_at"
            and node.operands[0] == base
            and len(_ir.type_of(base).shape) == 1
            and not _ir.is_a(node.operands[1], "const")
            and not _ir.type_of(node_of(cond)).shape
        ):
            index, value = node.operands[1], Value(node.operands[2])
            current = Value(_ir.make("component_at", (base, index)))
            merged = (
                _where(cond, value, current) if taken else _where(cond, current, value)
            )
            return Value(_ir.make("set_component_at", (base, index, node_of(merged))))
    return None


_I32 = _ir.TensorType((), "i32")


def _as_switch(value: Value, shared: bool = False) -> Value:
    """An ``if``/``elif``/``else`` chain as a ``switch`` dispatch, when its ``select``
    would run an arm's costly work on every path: the value is a vector or matrix
    (a select evaluates every arm), one of several names the same ``if`` merges
    (``shared``: their arms read the same work, so a ``?:`` names it ahead and runs it in every
    sample), or an arm's own transcendental, division, loop or dispatch is read twice in it. A lone
    rank-0 chain whose costly work inlines into the ``?:`` is lazy already and stays a ``select``.

    The selector is ``c0 ? 0 : c1 ? 1 : ... : n`` over the chain's conditions, so
    the dispatch picks exactly the arm the chain picks, whatever the conditions."""
    node = node_of(value)
    if not _ir.is_a(node, "select") or _ir.type_of(node.operands[0]).shape:
        return value
    conds: list = []
    arms: list = []
    rest = node
    while True:
        tail = _switch_chain(rest)
        if tail is not None:  # an inner `elif` already lowered
            conds += tail[0]
            arms += tail[1]
            break
        if not _ir.is_a(rest, "select") or _ir.type_of(rest.operands[0]).shape:
            arms.append(rest)
            if not _costly_arm(arms, conds, bool(_ir.type_of(node).shape) or shared):
                return value
            break
        conds.append(rest.operands[0])
        arms.append(rest.operands[1])
        rest = rest.operands[2]
    selector = _ir.const(node.ctx, len(conds), _I32)
    for j in range(len(conds) - 1, -1, -1):
        selector = _ir.make_node(
            "Select", _I32, [conds[j], _ir.const(node.ctx, j, _I32), selector]
        )
    return Value(
        dispatch_node(selector, _one_node_per_value(arms), "switch", _ir.type_of(node))
    )


def _one_node_per_value(arms: list) -> list:
    """``arms`` with equal-structure nodes merged to one, so a value written twice
    in a case is named once there (a case renders by node, not by structure)."""
    while True:
        order = _ir.post_order(arms)
        key = _ir.structural_keys(order)
        first, swaps = {}, {}
        for n in order:
            rep = first.setdefault(key[n], n)
            if rep != n:
                swaps[n] = rep
        if not swaps:
            return arms
        arms = list(_ir.substitute(arms, swaps))


def _switch_chain(node: Any) -> tuple | None:
    """``(conditions, arms)`` of a dispatch :func:`_as_switch` built, else ``None``."""
    if (
        node.cls != "Dispatch"
    ):  # the core kind is the ``switch`` strategy; a pinned one is a kind of its own
        return None
    selector, *branches = node.operands
    conds, sel = [], selector
    while _ir.is_a(sel, "select"):
        cond, pick, sel = sel.operands
        if literal_int(pick) != len(conds):
            return None
        conds.append(cond)
    if literal_int(sel) != len(conds) or len(conds) != len(branches) - 1:
        return None
    return conds, branches


def _costly_arm(arms: list, conds: list, shared: bool) -> bool:
    """Whether some arm owns (no other arm and no condition reads it) a costly node that a
    ``select`` would compute on every path. ``shared`` says the value is not read alone: a vector or
    matrix, or one of several names an ``if`` merges, whose arms read the same work (a ``?:`` is lazy
    only while nothing else reads that work, so a named transcendental runs in every sample). Alone, a
    transcendental or division counts when its arm reads it twice, by structure: a value written
    twice is read twice."""
    key = _ir.structural_keys(_ir.post_order([*arms, *conds]))
    reach = [_reached(a) for a in arms]
    common = _reached(*conds)
    for j, mine in enumerate(reach):
        others = set(common).union(*(r for k, r in enumerate(reach) if k != j))
        own = {k: n for k, n in mine.items() if k not in others}
        reads: dict = {}
        for n in own.values():
            for o in n.operands:
                reads[key[o]] = reads.get(key[o], 0) + 1
        for k, n in own.items():
            if _ir.is_a(n, "loop", "dispatch"):
                return True
            costly = _ir.is_a(n, "op") and (
                n.field_text("kind") in _ir.SPECIAL_KINDS
                or n.field_text("kind") == "div"
            )
            if costly and (shared or reads.get(key[k], 0) >= 2):
                return True
    return False


def _reached(*roots: Any) -> dict:
    """``{node: node}`` of every node ``roots`` read, themselves included."""
    seen: dict = {}
    stack = list(roots)
    while stack:
        n = stack.pop()
        if n not in seen:
            seen[n] = n
            stack.extend(n.operands)
    return seen


#: The local a value-returning body's final `return` expression is bound to.
RESULT_NAME = "hawk_returned_value"


def return_shape(expr: ast.expr, filename: str) -> Any:
    """The static shape of a final ``return`` expression, read for slot names:
    a name is its identifier, a tuple / list is ``("tuple" | "list", items)``, a
    dict literal is ``("dict", ((key, item), ...))``, anything else is ``None``."""
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, (ast.Tuple, ast.List)):
        return (
            "tuple" if isinstance(expr, ast.Tuple) else "list",
            tuple(return_shape(e, filename) for e in expr.elts),
        )
    if isinstance(expr, ast.Dict):
        for key in expr.keys:
            if not (isinstance(key, ast.Constant) and isinstance(key.value, str)):
                raise _err(
                    key or expr,
                    filename,
                    "a returned dict names its outputs with string literals "
                    '(`return {"pos": p}`); a computed key cannot name a slot',
                )
        return (
            "dict",
            tuple(
                (k.value, return_shape(v, filename))
                for k, v in zip(expr.keys, expr.values)
            ),
        )
    return None


def transform(
    fn: ast.FunctionDef,
    filename: str,
    sinks: frozenset[str],
    mutables: frozenset[str],
    returns_value: bool = False,
    *,
    finishes: frozenset[str] = frozenset(),
) -> ast.FunctionDef:
    """Normalise, validate and rewrite one kernel body. With ``returns_value``
    the body is a traced EXPRESSION instead: every path of it ends with
    ``return <expr>``, rewritten like any assignment and returned.

    ``mutables`` names every Mutable AND WideOut own-column parameter — both
    forms get the SAME plain-variable treatment
    (:func:`_rewrite_mutable_stores`): a read before the array's first store
    is its launch-start value, lazily; the final value commits once at the
    end. ``finishes`` are the ``Terminated`` parameters the body may finish
    with ONE ``mask = cond`` statement each
    (:class:`hawk.trace.value.TerminatedRef`): its TARGET is renamed like a
    mutable store, seeded first with the mask's "does not finish" value so an
    ``if`` folds a one-sided finish into a ``select`` — but its READS stay
    the mask's own bare value, unaffected (see :func:`_rewrite_mutable_stores`
    for why finishes and mutables need different treatment here).

    A literal ``.prior`` on a Mutable/Terminated/WideOut own-column name is
    refused here, syntactically, on the author's OWN un-rewritten source
    (the ``[...] = e`` half of the same refusal is caught inside
    :func:`_rewrite_mutable_stores`, which also sees every other store) —
    before this function's own later `.prior` reads (the lazy seed) are
    even minted."""
    body = nest_returns(list(fn.body), returns_value, fn.name, filename)
    body = _lower_row_loops(body, filename)
    _validate(body, filename, sinks, in_branch=False)
    body = _lower_break_blocks(body, [0])
    body = _rewrite_view_stores(body, filename=filename)
    _check_no_prior_attr(body, filename, mutables | finishes)
    if returns_value:
        _ReturnMarks(fn.name).visit(ast.Module(body=body, type_ignores=[]))
    body, written = _rewrite_mutable_stores(
        body, sinks, mutables, finishes, filename, fn.name
    )
    grouped = _group_commits(body, filename)
    written = [name for name in written if name not in grouped]
    body = [
        _assign(
            _mutable_name(name),
            ast.Call(
                func=ast.Attribute(
                    value=ast.Name(id=name, ctx=ast.Load()),
                    attr="unset",
                    ctx=ast.Load(),
                ),
                args=[],
                keywords=[],
            ),
        )
        for name in written
        if name in finishes
    ] + body
    params = fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs
    local = {a.arg for a in params} | {
        n.id
        for st in body
        for n in ast.walk(st)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }
    body = _MaxMin(local).block(body)
    body = [_Logic().visit(st) for st in body]
    stores = any(
        _store_through(n)
        for st in body
        for n in ast.walk(st)
        if isinstance(n, ast.stmt)
    )
    body = _Rewriter(filename, stores).block(body, {a.arg for a in params})
    body += [_commit(name) for name in written]
    if stores:
        body = [
            _assign(ALIASES_NAME, ast.Dict(keys=[], values=[])),
            *_commits_through_aliases(
                body, sorted(mutables - set(written) - set(grouped))
            ),
        ]
    if returns_value:
        body.append(
            ast.Return(
                value=ast.Attribute(
                    value=ast.Name(RESULT_NAME, ast.Load()),
                    attr="value",
                    ctx=ast.Load(),
                )
            )
        )
    out = ast.FunctionDef(
        name=fn.name,
        args=fn.args,
        body=body,
        decorator_list=[],
        returns=None,
        type_comment=None,
    )
    out.type_params = []  # py312 field; harmless where absent
    return ast.fix_missing_locations(ast.copy_location(out, fn))


# --------------------------------------------------------------------------
# (1) returns outside loops


def returns_a_value(fn: ast.FunctionDef) -> bool:
    """Whether some ``return`` of ``fn`` carries a value."""
    return any(isinstance(n, ast.Return) and n.value is not None for n in ast.walk(fn))


def final_return(fn: ast.FunctionDef) -> ast.Return | None:
    """The last ``return <expr>`` of ``fn`` in source order: the one whose expression names the output slots."""
    found = [
        n for n in ast.walk(fn) if isinstance(n, ast.Return) and n.value is not None
    ]
    return max(found, key=lambda n: (n.lineno, n.col_offset), default=None)


def nest_returns(
    stmts: list[ast.stmt], returns_value: bool, where: str, filename: str
) -> list[ast.stmt]:
    """``stmts`` with every ``return`` outside a loop made the end of its path.

    Each path ends in one assignment to :data:`RESULT_NAME` (a value-returning body) or falls through (a bare
    ``return`` is the end of the path). An ``if`` that returns on some paths only takes the statements after it into
    each branch that does not return, so k such ``if`` in sequence copy the tail at most 2**k times. A path of a
    value-returning body that ends without a ``return`` is refused naming ``where`` and the line."""
    body, open_line = _nest(stmts, ([], None), returns_value, filename, 0)
    if returns_value and open_line is not None:
        raise HawkError(
            f"{filename}:{open_line}: {where!r}: a body that returns a value returns one on every path; "
            f"this one can end without a `return` (line {open_line})"
        )
    return body


def _nest(
    stmts: list[ast.stmt],
    after: tuple[list[ast.stmt], int | None],
    returns_value: bool,
    filename: str,
    line: int,
) -> tuple[list[ast.stmt], int | None]:
    """``stmts`` followed, on every path that falls out of them, by ``after`` (statements already nested, with the
    line where a path falls out of them, ``None`` when every path returns). Gives the same pair for the whole."""
    for i, st in enumerate(stmts):
        if isinstance(st, ast.Return):
            return stmts[:i] + _ending(st, returns_value, filename), None
        if not _holds_return(st):
            continue
        if isinstance(st, ast.With):
            raise _return_in_with(st, filename)
        if isinstance(st, ast.For) and not st.orelse:
            lowered = loop_returns(st, returns_value, filename)
            return _nest(
                stmts[:i] + lowered + stmts[i + 1 :],
                after,
                returns_value,
                filename,
                line,
            )
        if not isinstance(st, ast.If):
            continue  # another statement holding a return is refused by the validation
        rest = _nest(stmts[i + 1 :], after, returns_value, filename, st.lineno)
        body, body_open = _nest(st.body, rest, returns_value, filename, st.lineno)
        orelse, else_open = _nest(st.orelse, rest, returns_value, filename, st.lineno)
        nested = ast.copy_location(
            ast.If(test=st.test, body=body or [ast.Pass()], orelse=orelse), st
        )
        nested.hawk_terminal = (
            True  # nothing follows: a name one side alone assigns is dead after it
        )
        return stmts[:i] + [nested], body_open if body_open is not None else else_open
    tail, tail_open = after
    return stmts + copy.deepcopy(tail), tail_open if tail else (
        stmts[-1].lineno if stmts else line
    )


def _return_in_with(st: ast.With, filename: str) -> HawkError:
    """The refusal of a ``return`` inside a ``with``: the group's own words, or the ``with`` words."""
    if _is_group_scope(st):
        return _err(
            st,
            filename,
            "a `return` may not leave a `with hawk.group(...)` scope: every lane of the "
            "group reaches its barriers",
        )
    return _not_a_form(st, filename)


class _ReturnMarks(ast.NodeTransformer):
    """Each path's assignment of its returned value made a :class:`Returned`, with its line and the body's name; the
    value a loop's ``return`` sets likewise, and the one it starts from a :class:`Late`."""

    def __init__(self, where: str) -> None:
        self.where = where

    def _returned(self, node: ast.Assign) -> ast.Call:
        return ast.copy_location(
            ast.Call(
                func=ast.Name(RETURN_HELPER, ast.Load()),
                args=[node.value, ast.Constant(node.lineno), ast.Constant(self.where)],
                keywords=[],
            ),
            node,
        )

    def visit_Assign(self, node: ast.Assign) -> ast.Assign:
        target = node.targets[0]
        if not isinstance(target, ast.Name):
            return node
        if target.id.startswith(LOOP_VALUE):
            if getattr(node, "hawk_late", False):  # the start, before the loop
                node.value = ast.copy_location(
                    ast.Call(
                        func=ast.Name(LATE_HELPER, ast.Load()), args=[], keywords=[]
                    ),
                    node,
                )
            else:
                node.value = self._returned(node)
        elif target.id == RESULT_NAME and not (
            isinstance(node.value, ast.Name) and node.value.id.startswith(LOOP_VALUE)
        ):
            node.value = self._returned(node)
        return node


def _holds_return(st: ast.stmt) -> bool:
    return any(isinstance(n, ast.Return) for n in ast.walk(st))


def _ending(st: ast.Return, returns_value: bool, filename: str) -> list[ast.stmt]:
    """The end of a path at ``st``: the assignment of its value, or nothing for a bare ``return``. A body returns a
    value when any of its ``return`` carries one."""
    if not returns_value:
        return []
    if st.value is None:
        raise _err(
            st,
            filename,
            "a bare `return` in a body that returns a value: every path returns one",
        )
    return [
        ast.copy_location(
            ast.Assign(targets=[ast.Name(RESULT_NAME, ast.Store())], value=st.value), st
        )
    ]


def loop_returns(loop: ast.For, returns_value: bool, filename: str) -> list[ast.stmt]:
    """``loop``, a ``for`` holding a ``return``, rewritten as the loops it is made of, and the statements around it.

    Before the outermost such loop: a done flag (false) and, in a value-returning body, the value (late: its type
    exists where the ``return`` is traced). At a ``return`` both are set and the rest of its path is guarded by
    ``not done``; every loop between it and the outermost leaves with ``if done: break`` where it can take an exit,
    and otherwise (a loop bounded at run time, a loop with its own ``break``) guards its whole body, so it runs its
    count. After the loop: ``if done: return value``, which :func:`nest_returns` then nests like any other."""
    scatters = any(
        isinstance(n, ast.Call) and _named_call(n.func, "scatter")
        for n in ast.walk(loop)
    )
    if scatters:
        first = min(
            (n for n in ast.walk(loop) if isinstance(n, ast.Return)),
            key=lambda n: n.lineno,
        )
        raise _err(
            first,
            filename,
            "a `return` inside a `for` that scatters is not a body form: the loop is unrolled while the body "
            "is traced and each iteration is its own commit. Keep the value in a name bound before the loop "
            "(`r = m.where(cond, v, r)`) and return it after the loop",
        )
    done, value = f"{LOOP_DONE}{loop.lineno}", f"{LOOP_VALUE}{loop.lineno}"
    _LoopReturns(done, value, returns_value, filename).loop(loop)
    start = [_assign(done, ast.Constant(False))]
    if returns_value:
        late = _assign(value, ast.Constant(None))
        late.hawk_late = True
        start.append(late)
    after = ast.If(
        test=ast.Name(done, ast.Load()),
        body=[ast.Return(value=ast.Name(value, ast.Load()) if returns_value else None)],
        orelse=[],
    )
    return [
        ast.fix_missing_locations(ast.copy_location(st, loop))
        for st in (*start, loop, after)
    ]


class _LoopReturns:
    """The rewrite of the ``return``s inside one outermost ``for`` (and the ``for`` loops inside it)."""

    def __init__(
        self, done: str, value: str, returns_value: bool, filename: str
    ) -> None:
        self.done, self.value, self.returns_value, self.filename = (
            done,
            value,
            returns_value,
            filename,
        )

    def _done(self, ctx: ast.expr_context) -> ast.Name:
        return ast.Name(self.done, ctx)

    def _running(self, body: list[ast.stmt]) -> list[ast.stmt]:
        """``body`` run only while no ``return`` was reached (a name it alone assigns is dead after it)."""
        if not body:
            return []
        guard = ast.If(
            test=ast.UnaryOp(ast.Not(), self._done(ast.Load())), body=body, orelse=[]
        )
        guard.hawk_guard = True
        return [ast.copy_location(guard, body[0])]

    def loop(self, loop: ast.For) -> None:
        """Rewrite ``loop`` in place."""
        exits = [i for i, st in enumerate(loop.body) if _is_exit(st)]
        if exits:
            at = exits[0]
            exit_if = loop.body[at]
            exit_if.test = ast.BoolOp(
                ast.And(),
                [ast.UnaryOp(ast.Not(), self._done(ast.Load())), exit_if.test],
            )
            loop.body = [
                *self._running(self.block(loop.body[:at])),
                exit_if,
                *self._running(self.block(loop.body[at + 1 :])),
            ]
            return
        top = self._running(self.block(loop.body))
        for guard in top:
            guard.hawk_live = True
        finish = ast.If(test=self._done(ast.Load()), body=[ast.Break()], orelse=[])
        finish.hawk_finish = True
        loop.body = [*top, ast.copy_location(finish, loop)]

    def block(self, stmts: list[ast.stmt]) -> list[ast.stmt]:
        """``stmts`` with each ``return`` made the end of its path, and what follows a statement holding one guarded."""
        out: list[ast.stmt] = []
        for i, st in enumerate(stmts):
            if isinstance(st, ast.Return):
                return out + self._returning(st)
            if not _holds_return(st):
                out.append(st)
                continue
            if isinstance(st, ast.With):
                raise _return_in_with(st, self.filename)
            if isinstance(st, ast.If):
                st.body, st.orelse = self.block(st.body), self.block(st.orelse)
            elif isinstance(st, ast.For) and not st.orelse:
                self.loop(st)
            return out + [st] + self._running(self.block(stmts[i + 1 :]))
        return out

    def _returning(self, st: ast.Return) -> list[ast.stmt]:
        """The end of a path at ``st``: the value kept and the flag set."""
        flag = ast.Assign(
            targets=[self._done(ast.Store())],
            value=ast.BinOp(self._done(ast.Load()), ast.BitOr(), ast.Constant(True)),
        )
        if not self.returns_value:
            return [ast.copy_location(flag, st)]
        if st.value is None:
            raise _err(
                st,
                self.filename,
                "a bare `return` in a body that returns a value: every path returns one",
            )
        keep = ast.Assign(targets=[ast.Name(self.value, ast.Store())], value=st.value)
        return [ast.copy_location(keep, st), ast.copy_location(flag, st)]


# --------------------------------------------------------------------------
# (2) default-deny validation


class _RowLoops(ast.NodeTransformer):
    """``for x in row.bounded(K): body`` as the run-time bounded ``range`` loop it states.

    The row is bound to a name first, then ``for k in range(row.length, max=K): x = row.entry(k); body`` runs
    the existing bounded loop with the count ``min(length, K)``: no loop form of its own."""

    def __init__(self, filename: str) -> None:
        self.filename = filename
        self.count = 0

    def visit_For(self, node: ast.For):
        self.generic_visit(node)
        call = node.iter
        if not (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "bounded"
        ):
            return node
        if (
            len(call.args) != 1
            or call.keywords
            or not isinstance(node.target, ast.Name)
        ):
            raise _err(
                node,
                self.filename,
                "a row loop is `for x in row.bounded(K):` with ONE compile-time bound K and a single "
                "loop name",
            )
        k, self.count = self.count, self.count + 1
        row, step = f"__row{k}", f"__row_k{k}"

        def load(name: str) -> ast.expr:
            return ast.Name(id=name, ctx=ast.Load())

        entry = _assign(
            node.target.id,
            ast.Call(
                func=ast.Attribute(value=load(row), attr="entry", ctx=ast.Load()),
                args=[load(step)],
                keywords=[],
            ),
        )
        bounded = ast.Call(
            func=load("range"),
            args=[ast.Attribute(value=load(row), attr="length", ctx=ast.Load())],
            keywords=[ast.keyword(arg="max", value=call.args[0])],
        )
        loop = ast.For(
            target=ast.Name(id=step, ctx=ast.Store()),
            iter=bounded,
            body=[entry, *node.body],
            orelse=node.orelse,
            type_comment=None,
        )
        return [
            ast.copy_location(ast.fix_missing_locations(s), node)
            for s in (_assign(row, call.func.value), loop)
        ]


def _lower_row_loops(stmts: list[ast.stmt], filename: str) -> list[ast.stmt]:
    """The statements with every row loop (``for x in row.bounded(K)``) lowered to a bounded ``range`` loop."""
    lowerer = _RowLoops(filename)
    out: list[ast.stmt] = []
    for st in stmts:
        lowered = lowerer.visit(st)
        out.extend(lowered if isinstance(lowered, list) else [lowered])
    return out


def _validate(
    stmts: list[ast.stmt],
    filename: str,
    sinks: frozenset[str],
    in_branch: bool,
    in_loop: bool = False,
    in_group: tuple | None = None,
) -> None:
    for st in stmts:
        if isinstance(st, ast.With) and _is_group_scope(st):
            _check_group_scope(
                st, filename, in_branch or in_loop or in_group is not None
            )
            _validate(st.body, filename, sinks, False, False, _group_names(st))
            continue
        if (
            in_group is not None
            and isinstance(st, (ast.If, ast.For))
            and not (in_branch or in_loop)
        ):
            _check_phase_free(st, in_group, filename)
        if isinstance(st, ast.Break):
            raise _err(
                st,
                filename,
                "a `break` is a hawk form only as `if cond: break` or "
                "`if cond: <assignments>; break` — an `if` with no `else` "
                "whose body is plain assignments and ends in the `break` — "
                "written as a TOP-LEVEL statement of a `for` body (not "
                "inside another `if`)",
            )
        if isinstance(st, ast.Continue):
            raise _err(
                st,
                filename,
                "`continue` is not a hawk body form — guard the rest of "
                "the iteration with an `if` instead",
            )
        if isinstance(st, ast.While):
            raise _err(
                st,
                filename,
                "`while` is not a body form: a loop needs a compile-time "
                "trip count. Write `for _ in range(CAP):` with "
                "`if logical_not(cond): break` as its first statement",
            )
        if not isinstance(st, _ALLOWED_STMTS):
            raise _not_a_form(st, filename)
        for expr in _expressions(st):
            _check_expr(expr, filename)
        _check_view_store(st, filename, in_branch, in_loop)
        _check_targets(st, filename)
        if (
            isinstance(st, ast.Expr)
            and _is_sink_call(st, sinks)
            and st.value.func.attr in ("add", "write", "contribute")
        ):
            from .value import retired_sink_method

            raise _err(
                st,
                filename,
                retired_sink_method(st.value.func.value.id, st.value.func.attr),
            )
        if isinstance(st, ast.Expr) and in_branch and _is_sink_call(st, sinks):
            raise _err(
                st,
                filename,
                "a sink commit may not sit inside a branch — it would commit "
                "unconditionally; assign the value and commit once",
            )
        if (
            isinstance(st, ast.Expr)
            and in_loop
            and isinstance(st.value, ast.Call)
            and _method_site(st) is None
        ):
            if _is_sink_call(st, sinks):
                raise _err(
                    st,
                    filename,
                    "a sink commit may not sit inside a `for` — the body is "
                    "traced ONCE against a symbolic index, so the "
                    "commit would happen once instead of once per iteration; "
                    "accumulate into a loop-carried name and commit once "
                    "after the loop",
                )
            raise _err(
                st,
                filename,
                "a bare call statement may not sit inside a `for`: it "
                "discards its value, so the only thing it can do is mutate "
                "a python object, and the body is traced ONCE against a "
                "symbolic index — a list appended to here would hold "
                "ONE element. To fill a rank-1 value component by "
                "component, write the component: `v[k] = …` inside the "
                "loop, with `v` bound before it",
            )
        if isinstance(st, ast.If):
            _validate(st.body, filename, sinks, True, in_loop)
            _validate(st.orelse, filename, sinks, True, in_loop)
        elif isinstance(st, ast.For):
            if st.orelse:
                raise _err(st, filename, "a `for ... else` clause is not a hawk form")
            _check_range(st, filename)
            exits = [x for x in st.body if _is_exit(x)]
            if len(exits) > 1:
                raise _err(
                    exits[1],
                    filename,
                    "a `for` may hold ONE `if cond: break`; combine the "
                    "conditions with logical_or(...)",
                )
            for x in exits:
                _check_expr(x.test, filename)
                _check_exit_block(x, filename)
                _validate(x.body[:-1], filename, sinks, True, True)
            _validate(
                [x for x in st.body if not _is_exit(x)],
                filename,
                sinks,
                in_branch,
                True,
            )


def _not_a_form(st: ast.stmt, filename: str) -> HawkError:
    """The default-deny refusal of a statement the body surface does not hold."""
    return _err(
        st,
        filename,
        f"`{type(st).__name__}` is not a hawk body form; the surface is assignment, "
        "expression, if/elif/else and a bounded `for` (default-deny)",
    )


def _is_group_scope(st: ast.With) -> bool:
    """``st`` is ``with hawk.group(...) as name:`` (or ``with group(...)``)."""
    return (
        len(st.items) == 1
        and isinstance(st.items[0].context_expr, ast.Call)
        and _named_call(st.items[0].context_expr.func, "group")
    )


def _group_names(st: ast.With) -> tuple:
    """``(the group's name, the names of the scratch planes its scope declares)``."""
    group = st.items[0].optional_vars.id
    scratch = {
        n.targets[0].id
        for n in ast.walk(st)
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name)
        and isinstance(n.value, ast.Call)
        and isinstance(n.value.func, ast.Attribute)
        and n.value.func.attr == "scratch"
        and isinstance(n.value.func.value, ast.Name)
        and n.value.func.value.id == group
    }
    return group, scratch


#: What a group offers that every lane of the group must reach: it cannot depend on a branch or a loop.
_EVERY_LANE = ("barrier", "scratch", "sum", "min", "max", "any", "all")


def _check_phase_free(st: ast.stmt, names: tuple, filename: str) -> None:
    """Refuse, inside the ``if`` or ``for`` ``st`` of a group's scope, what every lane of the group must reach (a barrier
    ends a phase for all of them, a reduction combines all of them, a scratch plane is declared once) and a store into
    scratch (it would run for every lane whatever the condition)."""
    group, scratch = names
    for n in ast.walk(st):
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and isinstance(n.func.value, ast.Name)
            and n.func.value.id == group
            and n.func.attr in _EVERY_LANE
        ):
            raise _err(
                n,
                filename,
                f"{group}.{n.func.attr}(...) inside an `if` or a `for`: a barrier ends a phase for every lane of the "
                "group, a reduction combines every lane and a scratch array is declared once, so none may depend on "
                "a branch or a loop; write it at the top level of the scope",
            )
        stores = (
            n.targets
            if isinstance(n, ast.Assign)
            else [n.target]
            if isinstance(n, ast.AugAssign)
            else []
        )
        for t in stores:
            if (
                isinstance(t, ast.Subscript)
                and isinstance(t.value, ast.Name)
                and t.value.id in scratch
            ):
                raise _err(
                    n,
                    filename,
                    f"a store into the scratch array {t.value.id!r} inside an `if` or a `for` would run for every lane "
                    "whatever the condition; choose the value with m.where(cond, a, b) and store it at the top level "
                    "of the scope",
                )


def _check_group_scope(st: ast.With, filename: str, nested: bool) -> None:
    """The static refusals of one ``with hawk.group(...) as g:`` statement."""
    if nested:
        raise _err(
            st,
            filename,
            "a `with hawk.group(...)` scope sits at the top level of the kernel body: not inside an `if`, a `for` "
            "or another group",
        )
    item = st.items[0]
    if not isinstance(item.optional_vars, ast.Name):
        raise _err(
            st,
            filename,
            "a group is bound to a name, `with hawk.group(...) as g:`, to state its scratch, rank and barriers",
        )
    _check_expr(item.context_expr, filename)


def _is_seed(st: ast.stmt) -> bool:
    """``st`` is the start value :func:`_rewrite_mutable_stores` gives a mutable plane: ``__hawk_m_y = None``, or built from
    the plane's own name (``y.prior``, ``y.zero_cover(...)``), which no store of the author's body names any more."""
    if not (
        isinstance(st, ast.Assign)
        and isinstance(st.targets[0], ast.Name)
        and st.targets[0].id.startswith(MUT_PREFIX)
    ):
        return False
    plane = st.targets[0].id[len(MUT_PREFIX) :]
    return (isinstance(st.value, ast.Constant) and st.value.value is None) or any(
        isinstance(n, ast.Name) and n.id == plane for n in ast.walk(st.value)
    )


def _stores_in_order(stmts: list[ast.stmt]):
    """The assignments of ``stmts`` in the order they are written, those inside an ``if`` or a ``for`` included."""
    for st in stmts:
        if isinstance(st, (ast.Assign, ast.AugAssign)):
            yield st
        elif isinstance(st, (ast.If, ast.For)):
            yield from _stores_in_order(st.body)
            yield from _stores_in_order(st.orelse)


def _group_commits(stmts: list[ast.stmt], filename: str) -> list[str]:
    """Commit, at the end of every group's scope, the mutable planes (their shadow names) the scope stores, in the order
    of their first store, so that each plane's sink belongs to the group; return their raw names. A plane stored both
    inside a scope and outside it is refused: a plane has one commit."""
    inside: list[str] = []
    for st in stmts:
        if not (isinstance(st, ast.With) and _is_group_scope(st)):
            continue
        mine: list[str] = []
        for inner in _stores_in_order(st.body):
            target = (
                inner.targets[0]
                if isinstance(inner, ast.Assign)
                else getattr(inner, "target", None)
            )
            if isinstance(target, ast.Name) and target.id.startswith(MUT_PREFIX):
                name = target.id[len(MUT_PREFIX) :]
                if name not in mine:
                    mine.append(name)
        st.body += [_commit(name) for name in mine]
        inside += [name for name in mine if name not in inside]
    for st in stmts:
        if (isinstance(st, ast.With) and _is_group_scope(st)) or _is_seed(st):
            continue
        stored = {
            n[len(MUT_PREFIX) :] for n in _assigned([st]) if n.startswith(MUT_PREFIX)
        }
        both = [name for name in inside if name in stored]
        if both:
            raise _err(
                st,
                filename,
                f"the output {both[0]!r} is stored inside a group's scope and outside it; an array is stored in one "
                "place, so store it in the scope or after it",
            )
    return inside


#: The reductions over sample axes: a collective, never inside a branch or a ``for``.
_REDUCTIONS = ("sum", "max", "min", "mean")


def _check_view_store(
    st: ast.stmt, filename: str, in_branch: bool, in_loop: bool
) -> None:
    """The static refusals of one store through ``hawk.scatter(y)[...]``, and of
    a reduction over sample axes inside a branch or a ``for``."""
    if in_branch or in_loop:
        for expr in _expressions(st):
            for n in ast.walk(expr):
                if (
                    isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute)
                    and n.func.attr in _REDUCTIONS
                    and isinstance(n.func.value, ast.Name)
                    and n.func.value.id == "hawk"
                ):
                    raise _err(
                        n,
                        filename,
                        f"hawk.{n.func.attr}(...) reduces over the samples, a "
                        "collective every sample reaches: it may not sit inside a "
                        "branch or a `for`; reduce at the top level and fold the "
                        "condition into where=",
                    )
    if _append_site(st) is not None:
        if in_branch:
            raise _err(
                st,
                filename,
                "hawk.append(out, value=v, when=cond) may not sit inside a branch: the sample that asks "
                "is the one whose `when` is true; write the condition as when=",
            )
        return
    if _append_site(st) is not None:
        if in_branch:
            raise _err(
                st,
                filename,
                "hawk.append(out, value=v, when=cond) may not sit inside a branch: the sample that asks "
                "is the one whose `when` is true; write the condition as when=",
            )
        return
    site = _method_site(st)
    target = (
        st.targets[0]
        if isinstance(st, ast.Assign) and len(st.targets) == 1
        else getattr(st, "target", None)
    )
    t = (
        site[0]
        if site is not None
        else (_view_target(target) if target is not None else None)
    )
    if t is None:
        return
    if site is not None:
        _check_method_site(st, site, filename)
    if in_branch:
        raise _err(
            st,
            filename,
            "a store through hawk.scatter(y)[...] may not sit inside a "
            "branch: it would commit unconditionally; add "
            "m.where(cond, v, 0.0) instead",
        )
    call = t.value
    if (
        len(call.args) != 1
        or not isinstance(call.args[0], ast.Name)
        or any(k.arg not in ("contract", "conflict", "edge") for k in call.keywords)
    ):
        raise _err(
            st,
            filename,
            "a store target is hawk.scatter(name)[...] (or "
            "hawk.scatter(name, contract=..., conflict=..., edge=...)[...]) with the name of an output parameter",
        )
    if isinstance(st, ast.AugAssign) and not isinstance(st.op, (ast.Add, ast.BitOr)):
        raise _err(
            st,
            filename,
            "only `hawk.scatter(y)[key] += t` accumulates by key and `hawk.scatter(y)[key] |= bits` sets "
            "bits; `-=` is `+= -t`; the other operations are methods: "
            f"{_METHOD_FORMS}",
        )


_STORE_OPS = {ast.Add: "+=", ast.BitOr: "|="}

#: The methods of ``hawk.scatter(y)[key]``, as the refusals list them.
_METHOD_FORMS = (
    "hawk.scatter(y)[key].min(v), .max(v), .and_(bits), .xor(bits), old = .exchange(v), "
    "old = .compare_exchange(expected, v), old = .add(v, old=True)"
)
#: The positional operands of each method, in the order the author writes them.
_METHOD_OPS = MappingProxyType(
    {
        "min": "min",
        "max": "max",
        "and_": "and",
        "xor": "xor",
        "exchange": "exchange",
        "compare_exchange": "compare_exchange",
        "add": "add",
    }
)
_METHOD_ARGS = MappingProxyType(
    {
        "min": 1,
        "max": 1,
        "and_": 1,
        "xor": 1,
        "exchange": 1,
        "compare_exchange": 2,
        "add": 1,
    }
)


def _method_site(st: ast.stmt) -> tuple[ast.Subscript, ast.Call] | None:
    """``(target, call)`` when ``st`` is ``hawk.scatter(y)[key].method(...)`` as a statement or as the value of one
    assignment to a name, else ``None``."""
    call = (
        st.value
        if isinstance(st, ast.Expr)
        or (
            isinstance(st, ast.Assign)
            and len(st.targets) == 1
            and isinstance(st.targets[0], ast.Name)
        )
        else None
    )
    if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute):
        t = _view_target(call.func.value)
        if t is not None:
            return t, call
    return None


def _returns_old(call: ast.Call) -> bool:
    """Whether the method call returns the value the element held."""
    return call.func.attr in ("exchange", "compare_exchange") or any(
        k.arg == "old" and isinstance(k.value, ast.Constant) and k.value.value is True
        for k in call.keywords
    )


def _check_method_site(
    st: ast.stmt, site: tuple[ast.Subscript, ast.Call], filename: str
) -> None:
    """The static refusals of a method of ``hawk.scatter(y)[key]``: an unknown method, the wrong operands, a returned value
    that the method does not give."""
    _, call = site
    method = call.func.attr
    if method not in _METHOD_ARGS:
        raise _err(
            st,
            filename,
            f"hawk.scatter(y)[key].{method}(...) is not an operation; the forms are: {_METHOD_FORMS}",
        )
    if len(call.args) != _METHOD_ARGS[method] or any(
        k.arg != "old" or method != "add" for k in call.keywords
    ):
        raise _err(
            st,
            filename,
            f".{method}() takes {_METHOD_ARGS[method]} operand"
            f"{'s' if _METHOD_ARGS[method] > 1 else ''}{' and old=True' if method == 'add' else ''}; "
            f"the forms are: {_METHOD_FORMS}",
        )
    if isinstance(st, ast.Assign) and not _returns_old(call):
        raise _err(
            st,
            filename,
            f".{method}() returns nothing: the methods that return the old value are "
            ".exchange(v), .compare_exchange(expected, v) and .add(v, old=True)",
        )


def _append_site(st: ast.stmt) -> ast.Call | None:
    """The call ``hawk.append(...)`` when ``st`` is one as a statement or as the value of an assignment to a name, else ``None``."""
    call = (
        st.value
        if isinstance(st, ast.Expr)
        or (
            isinstance(st, ast.Assign)
            and len(st.targets) == 1
            and isinstance(st.targets[0], ast.Name)
        )
        else None
    )
    return (
        call
        if isinstance(call, ast.Call)
        and _named_call(call.func, "append")
        and (isinstance(call.func, ast.Attribute))
        else None
    )


def _rewrite_append_site(
    st: ast.stmt, call: ast.Call, in_loop: bool, filename: str
) -> list[ast.stmt]:
    """``slot = hawk.append(out, value=v, when=c)`` as the pair ``(out, slot)`` of the helper that stores by key (the name ``out``
    takes the marker a store leaves, as after ``hawk.scatter``)."""
    keywords = {k.arg: k.value for k in call.keywords}
    positional = call.args[1:]
    value = positional[0] if positional else keywords.pop("value", None)
    if (
        len(call.args) < 1
        or not isinstance(call.args[0], ast.Name)
        or len(positional) > 1
        or value is None
        or (positional and "value" in keywords)
        or set(keywords) - {"when"}
    ):
        raise _err(
            st,
            filename,
            "hawk.append(out, value=v, when=cond): `out` is the name of a list array, `value` is required "
            "and `when` is optional",
        )
    name = call.args[0].id
    helper = ast.Call(
        func=ast.Name(id=SCATTER_HELPER, ctx=ast.Load()),
        args=[
            ast.Name(id=REFS, ctx=ast.Load()),
            ast.Constant(value=name),
            ast.Constant(value=None),
            value,
            ast.Constant(value="append"),
            ast.Name(id=name, ctx=ast.Load()),
        ],
        keywords=[ast.keyword(arg="when", value=keywords["when"])]
        if "when" in keywords
        else [],
    )
    marker = ast.Name(id=name, ctx=ast.Store())
    if isinstance(st, ast.Assign):
        slot = st.targets[0]
        made = (
            ast.Assign(
                targets=[slot],
                value=ast.Subscript(
                    value=helper, slice=ast.Constant(value=1), ctx=ast.Load()
                ),
            )
            if in_loop
            else ast.Assign(
                targets=[ast.Tuple(elts=[marker, slot], ctx=ast.Store())], value=helper
            )
        )
    else:
        made = (
            ast.Expr(value=helper)
            if in_loop
            else ast.Assign(
                targets=[marker],
                value=ast.Subscript(
                    value=helper, slice=ast.Constant(value=0), ctx=ast.Load()
                ),
            )
        )
    return [ast.copy_location(made, st)]


def _rewrite_view_stores(
    stmts: list[ast.stmt], in_loop: bool = False, filename: str = "<kernel>"
) -> list[ast.stmt]:
    """``hawk.scatter(y, contract=c)[k] (op)= e`` as
    ``y = __hawk_scatter__(__hawk_refs__, "y", k, e, "op=", y, contract=c)``: the
    name carries a marker after a store by key. Inside a ``for`` the call is a
    statement of its own, so the sink is not a loop-carried name."""
    out = []
    for st in stmts:
        if isinstance(st, ast.With) and _is_group_scope(st):
            st.body = _rewrite_view_stores(st.body, False, filename)
            out.append(st)
            continue
        if isinstance(st, ast.For):
            st.body = _rewrite_view_stores(st.body, True, filename)
            out.append(st)
            continue
        appended = _append_site(st)
        if appended is not None:
            out.extend(_rewrite_append_site(st, appended, in_loop, filename))
            continue
        site = _method_site(st)
        if site is not None:
            out.extend(_rewrite_method_site(st, site, in_loop))
            continue
        target = (
            st.targets[0]
            if isinstance(st, ast.Assign) and len(st.targets) == 1
            else getattr(st, "target", None)
        )
        t = _view_target(target) if target is not None else None
        if t is None:
            out.append(st)
            continue
        name = t.value.args[0].id
        call = ast.Call(
            func=ast.Name(id=SCATTER_HELPER, ctx=ast.Load()),
            args=[
                ast.Name(id=REFS, ctx=ast.Load()),
                ast.Constant(value=name),
                t.slice,
                st.value,
                ast.Constant(
                    value=_STORE_OPS[type(st.op)]
                    if isinstance(st, ast.AugAssign)
                    else "="
                ),
                ast.Name(id=name, ctx=ast.Load()),
            ],
            keywords=t.value.keywords,
        )
        out.append(
            ast.copy_location(
                ast.Expr(value=call)
                if in_loop
                else ast.Assign(
                    targets=[ast.Name(id=name, ctx=ast.Store())], value=call
                ),
                st,
            )
        )
    return out


def _rewrite_method_site(
    st: ast.stmt, site: tuple[ast.Subscript, ast.Call], in_loop: bool
) -> list[ast.stmt]:
    """``hawk.scatter(y)[k].method(args)`` as a call of the same helper that answers the pair ``(marker, old)``: the
    statement keeps the marker in ``y`` (outside a ``for``) and binds ``old`` when it is assigned."""
    t, call = site
    name = t.value.args[0].id
    values = list(call.args)
    positional = [t.slice, values[-1]]
    keywords = list(t.value.keywords)
    if call.func.attr == "compare_exchange":
        keywords.append(ast.keyword(arg="expected", value=values[0]))
    if any(k.arg == "old" for k in call.keywords):
        keywords.append(ast.keyword(arg="old", value=ast.Constant(value=True)))
    helper = ast.Call(
        func=ast.Name(id=SCATTER_HELPER, ctx=ast.Load()),
        args=[
            ast.Name(id=REFS, ctx=ast.Load()),
            ast.Constant(value=name),
            *positional,
            ast.Constant(value=_METHOD_OPS[call.func.attr]),
            ast.Name(id=name, ctx=ast.Load()),
        ],
        keywords=keywords,
    )

    def pick(k: int) -> ast.Subscript:
        return ast.Subscript(value=helper, slice=ast.Constant(value=k), ctx=ast.Load())

    marker = ast.Name(id=name, ctx=ast.Store())
    if isinstance(st, ast.Assign):
        old = st.targets[0]
        made = (
            ast.Assign(targets=[old], value=pick(1))
            if in_loop
            else ast.Assign(
                targets=[ast.Tuple(elts=[marker, old], ctx=ast.Store())], value=helper
            )
        )
    else:
        made = (
            ast.Expr(value=helper)
            if in_loop
            else ast.Assign(targets=[marker], value=pick(0))
        )
    return [ast.copy_location(made, st)]


def _is_break_if(st: ast.stmt) -> bool:
    """``if cond: break`` exactly: no ``else``, the ``break`` its whole body."""
    return (
        isinstance(st, ast.If)
        and not st.orelse
        and len(st.body) == 1
        and isinstance(st.body[0], ast.Break)
    )


def _is_exit(st: ast.stmt) -> bool:
    """A loop exit: ``if cond: break``, or ``if cond: S; break`` with no ``else``."""
    return (
        isinstance(st, ast.If)
        and not st.orelse
        and bool(st.body)
        and isinstance(st.body[-1], ast.Break)
    )


def _check_exit_block(st: ast.If, filename: str) -> None:
    """``S`` of ``if cond: S; break``: plain assignments only."""
    for x in st.body[:-1]:
        if not isinstance(x, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            raise _err(
                x,
                filename,
                "`if cond: S; break` takes only assignments in S (names, "
                "scalars or vectors, augmented assignment included) — no "
                "nested `if` or `for`, no sink call or other statement; "
                "assign the value and use it after the loop",
            )


def _lower_break_blocks(stmts: list[ast.stmt], count: list[int]) -> list[ast.stmt]:
    """``if c: S; break`` -> ``snap = c``, ``if snap: S``, ``if snap: break``.
    ``c`` is read once, before ``S`` runs; the exit then sees ``S`` applied."""
    out: list[ast.stmt] = []
    for st in stmts:
        if isinstance(st, ast.If):
            st.body = _lower_break_blocks(st.body, count)
            st.orelse = _lower_break_blocks(st.orelse, count)
        elif isinstance(st, ast.For):
            st.body = _lower_break_blocks(st.body, count)
        if _is_exit(st) and not _is_break_if(st):
            name = f"{PREFIX}brk{count[0]}"
            count[0] += 1
            snap = lambda: ast.Name(id=name, ctx=ast.Load())  # noqa: E731
            out += [
                ast.copy_location(x, st)
                for x in (
                    ast.Assign(
                        targets=[ast.Name(id=name, ctx=ast.Store())], value=st.test
                    ),
                    ast.If(test=snap(), body=st.body[:-1], orelse=[]),
                    ast.If(test=snap(), body=[st.body[-1]], orelse=[]),
                )
            ]
        else:
            out.append(st)
    return out


def _expressions(st: ast.stmt) -> list[ast.expr]:
    if isinstance(st, (ast.Assign, ast.AugAssign, ast.Expr)):
        return [st.value]
    if isinstance(st, ast.AnnAssign):
        return [st.value] if st.value is not None else []
    if isinstance(st, ast.If):
        return [st.test]
    if isinstance(st, ast.For):
        return [st.iter]
    return []


def _check_expr(expr: ast.expr, filename: str) -> None:
    for n in ast.walk(expr):
        banned = _BANNED_EXPR.get(type(n))
        if banned is not None:
            advice = (
                _COMPREHENSION_ADVICE if isinstance(n, _COMPREHENSION_NODES) else ""
            )
            raise _err(n, filename, f"{banned} is not a hawk body form{advice}")
        if isinstance(n, ast.Compare):
            if len(n.ops) != 1:
                raise _err(
                    n,
                    filename,
                    "a chained comparison is not a hawk body form; `x >= 0 & x <= 3` parses as the chain "
                    "`x >= (0 & x) <= 3`, so parenthesise each comparison around & and |: `(x >= 0) & (x <= 3)`",
                )
            if isinstance(n.ops[0], (ast.Is, ast.IsNot, ast.In, ast.NotIn)):
                raise _err(
                    n,
                    filename,
                    "identity / membership (`is`, `in`) is not a hawk body form",
                )
        if isinstance(n, ast.Name) and n.id.startswith(PREFIX):
            raise _err(n, filename, f"the name prefix {PREFIX!r} is reserved")


def _named_call(f: ast.AST, name: str) -> bool:
    """``f`` is ``name`` or ``hawk.name``."""
    return (isinstance(f, ast.Name) and f.id == name) or (
        isinstance(f, ast.Attribute)
        and f.attr == name
        and isinstance(f.value, ast.Name)
        and f.value.id == "hawk"
    )


def _view_target(t: ast.AST) -> ast.Subscript | None:
    """``t`` when it is a store through ``hawk.scatter(y)[...]`` or
    ``scatter(y)[...]``; the retired ``hawk.all_samples(y)[...]`` is refused."""
    if not (isinstance(t, ast.Subscript) and isinstance(t.value, ast.Call)):
        return None
    if _named_call(t.value.func, "all_samples"):
        refuse_retired("all_samples store", line=t.lineno)
    return t if _named_call(t.value.func, "scatter") else None


def _stored(t: ast.AST):
    """The nodes a store target writes through; a subscript's index is a
    read, so ``acc[M.index(v, 5)] = ...`` is not an attribute store."""
    yield t
    if isinstance(t, (ast.Subscript, ast.Attribute, ast.Starred)):
        yield from _stored(t.value)
    elif isinstance(t, (ast.Tuple, ast.List)):
        for e in t.elts:
            yield from _stored(e)


def _check_targets(st: ast.stmt, filename: str) -> None:
    targets = getattr(st, "targets", None) or (
        [st.target] if hasattr(st, "target") else []
    )
    for t in targets:
        if _view_target(t) is not None:
            continue
        for n in _stored(t):
            if isinstance(n, ast.Attribute):
                raise _err(n, filename, "an attribute store is not a hawk body form")
            if isinstance(n, ast.Name) and n.id.startswith(PREFIX):
                raise _err(n, filename, f"the name prefix {PREFIX!r} is reserved")


def _check_range(st: ast.For, filename: str) -> None:
    """The STRUCTURAL half of the bounded-``for`` rule: a ``range`` call over a
    single name, at most three arguments, no keywords. Whether each bound is a
    compile-time integer is the other half, checked on the VALUE by
    :func:`bounded_range` — the AST can't tell a factory-local bound from a
    traced one."""
    call = st.iter
    ok = (
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == "range"
        and call.args
        and len(call.args) <= 3
        and all(k.arg == "max" for k in call.keywords)
        and len(call.keywords) <= 1
    )
    if not ok or not isinstance(st.target, ast.Name):
        raise _err(
            st,
            filename,
            "a `for` must be bounded by a `range(...)` over a single name — "
            "the trip count is a compile-time extent, not a runtime value "
            "",
        )


def _is_sink_call(st: ast.Expr, sinks: frozenset[str]) -> bool:
    call = st.value
    return (
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id in sinks
    )


# --------------------------------------------------------------------------
# (3) mutable stores, then the if -> select rewrite


#: Prefix for a rewritten mutable store, so a mutable written on both `if`
#: sides merges through select like an author's own name.
MUT_PREFIX = PREFIX + "m_"


def _mutable_name(name: str) -> str:
    return f"{MUT_PREFIX}{name}"


def _check_no_prior_attr(
    stmts: list[ast.stmt], filename: str, own_column: frozenset[str]
) -> None:
    """A literal ``x.prior`` on a Mutable/Terminated/WideOut own-column name
    is no longer a hawk form — the plane's bare name is an ordinary local,
    and a read before its first store is the launch-start value
    automatically. Scans the AUTHOR's own, un-rewritten source; ``.prior``
    on any OTHER name (a by-key plane, which has no own-column form
    and keeps `.prior`'s existing "scattered or reduced" refusal unchanged)
    is not this rule's concern."""
    for st in stmts:
        for n in ast.walk(st):
            if (
                isinstance(n, ast.Attribute)
                and n.attr == "prior"
                and isinstance(n.value, ast.Name)
                and n.value.id in own_column
            ):
                raise _err(
                    n,
                    filename,
                    "`.prior` is no longer a hawk form — "
                    f"{own_column_rewrite_advice(n.value.id)}",
                )


def _rewrite_mutable_stores(
    stmts: list[ast.stmt],
    sinks: frozenset[str],
    mutables: frozenset[str],
    finishes: frozenset[str] = frozenset(),
    filename: str = "<kernel>",
    kernel: str = "?",
) -> tuple[list[ast.stmt], list[str]]:
    """Every plain-variable commit in the body, rewritten so the ``if``/
    ``for`` pass downstream sees exactly the shape it already knows how to
    merge or carry — the SAME ``__hawk_m_x`` + ``x.write(...)`` machinery as
    before, keyed on a Name target instead of a Subscript.

    A Mutable/WideOut own-column name ``m`` (``mutables`` — merged by
    :mod:`hawk.trace.kernel` from both forms, which share this exact
    treatment) is renamed EVERYWHERE in the body — every read and every
    store alike, by :class:`_RenameOwnColumn` — to the reserved shadow
    ``__hawk_m_m``, so the body's bare ``m`` never changes meaning out from
    under it and the shadow is free to carry the evolving value through
    Python's OWN sequential / tuple / for-carry rules, unaided. Where the
    body's first access to ``m`` (:func:`_needs_prior`, a conservative,
    control-flow-aware scan) is a READ, the shadow is seeded from ``m.prior``
    first — the plane's launch-start value, lazily, so a write-only plane
    mints no leaf at all.

    A ``Terminated`` finish name is different: ONLY its one finish-statement
    TARGET is renamed here (never its reads, which keep reading the mask's
    own bare value, unaffected by a later finish — there is no "new" value a
    finish exposes back to the body, unlike a Mutable), so the existing
    ``.unset()`` select-merge machinery for a one-sided finish applies
    unchanged to a bare ``terminated = cond``.

    A component store ``v[k] = e`` on an ordinary local is a REBINDING
    (:func:`set_component`) — unaffected by any of this; it already made
    ``v``'s own bare name the carrier, before a Mutable/WideOut's own bare
    name needed one, and now applies uniformly to a Mutable/WideOut's own
    bare name too (no longer "committed whole" only).

    The ``[...] = e`` half of the ban on the old spelling is caught HERE, on
    every Subscript store/aug-store (the ``.prior`` half is caught
    separately, before this runs, by :func:`_check_no_prior_attr`, on the
    author's own un-rewritten source)."""
    written: list[str] = []
    finished: list[str] = []
    own_column = mutables | finishes

    class _T(ast.NodeTransformer):
        loops = 0

        def visit_For(self, node: ast.For):
            self.loops += 1
            self.generic_visit(node)
            self.loops -= 1
            return node

        def visit_Assign(self, node: ast.Assign):
            if len(node.targets) != 1:
                return node
            t = node.targets[0]
            if isinstance(t, ast.Name):
                if t.id in finishes:
                    _finish_store(node, t.id, self.loops, finished, filename, kernel)
                    if t.id not in written:
                        written.append(t.id)
                    node.targets = [
                        ast.copy_location(
                            ast.Name(id=_mutable_name(t.id), ctx=ast.Store()), t
                        )
                    ]
                return node  # a mutable/WideOut/ordinary local: untouched
                # here, bulk-renamed below if it is own-column
            if not isinstance(t, ast.Subscript) or not isinstance(t.value, ast.Name):
                return node
            name = t.value.id
            whole = isinstance(t.slice, ast.Constant) and t.slice.value is Ellipsis
            if whole and name in own_column:
                raise _err(
                    node,
                    filename,
                    f"kernel {kernel!r}: `{name}[...] = …` is no longer a "
                    f"hawk form — {own_column_rewrite_advice(name)}",
                )
            if name in finishes:
                raise _err(
                    node,
                    filename,
                    f"kernel {kernel!r}: a mask is finished whole — write "
                    f"`{name} = cond`",
                )
            if name in mutables:
                return _component_store(node, t, node.value)
            if name in sinks:
                return node  # a by-key store: its own protocol
            if whole:
                raise _err(
                    node,
                    filename,
                    f"kernel {kernel!r}: `{name}[...] = …` commits "
                    "an array the kernel did not declare — an array is "
                    "written through its own parameter (a Mutable, or a "
                    "declared `Terminated` mask finished with "
                    f"`{name} = cond`)",
                )
            # `v[k] = e`: a REBINDING (see `set_component`), rewritten here
            # because both subscript stores must become name assignments
            # before the loop rewrite decides which names a `for` carries.
            return _component_store(node, t, node.value)

        def visit_AugAssign(self, node: ast.AugAssign):
            """``v[k] += e`` — the accumulate spelling of the same store.

            Rewritten here because a traced value has no ``__setitem__``:
            Python's own augmented subscript store relies on
            ``__getitem__``/``__setitem__``, so this writes the read out
            explicitly and folds into the plain ``v[k] <op> e`` store. A
            bare-Name augmented store (``t += dt``) is NOT handled here —
            left untouched, it is bulk-renamed below like any other own-
            column occurrence, and Python's own ``+=`` already reads-then-
            stores correctly once the shadow carries the value."""
            t = node.target
            if not isinstance(t, ast.Subscript) or not isinstance(t.value, ast.Name):
                return node
            name = t.value.id
            whole = isinstance(t.slice, ast.Constant) and t.slice.value is Ellipsis
            if whole and name in own_column:
                raise _err(
                    node,
                    filename,
                    f"kernel {kernel!r}: `{name}[...] = …` is no longer a "
                    f"hawk form — {own_column_rewrite_advice(name)}",
                )
            if name in finishes:
                raise _err(
                    node,
                    filename,
                    f"kernel {kernel!r}: the mask {name!r} is finished "
                    f"with `{name} = cond`, never an augmented assignment",
                )
            if name in mutables or name in sinks:
                return node  # a plane's own commit protocol
            read = ast.copy_location(
                ast.Subscript(
                    value=ast.Name(id=name, ctx=ast.Load()),
                    slice=t.slice,
                    ctx=ast.Load(),
                ),
                t,
            )
            combined = ast.copy_location(
                ast.BinOp(left=read, op=node.op, right=node.value), node
            )
            return _component_store(node, t, combined)

    out = [_T().visit(st) for st in stmts]
    present = sorted(m for m in mutables if _mentions(out, m))
    seeds: list[ast.stmt] = []
    for name in present:
        if _needs_prior(out, name) and not _needs_prior(
            _drop_scatter_marks(out, name), name
        ):
            # read only as a store by key's marker: no start value (a WideOut has none)
            seeds.append(_assign(_mutable_name(name), ast.Constant(value=None)))
        elif _needs_prior(out, name):
            spec = _cover_spec(out, name)
            if spec is not None:
                # the body may store every element before it reads one: decided
                # at trace time against the plane's width (hawk.trace.cover)
                seeds.append(
                    _assign(
                        _mutable_name(name),
                        ast.Call(
                            func=ast.Attribute(
                                value=ast.Name(id=name, ctx=ast.Load()),
                                attr="zero_cover",
                                ctx=ast.Load(),
                            ),
                            args=[spec],
                            keywords=[],
                        ),
                    )
                )
            else:
                seeds.append(
                    _assign(
                        _mutable_name(name),
                        ast.Attribute(
                            value=ast.Name(id=name, ctx=ast.Load()),
                            attr="prior",
                            ctx=ast.Load(),
                        ),
                    )
                )
        if _is_stored(out, name) and name not in written:
            written.append(name)
    if present:
        renamer = _RenameOwnColumn(set(present))
        out = [renamer.visit(st) for st in out]
    return seeds + out, written


def _mentions(stmts: list[ast.stmt], name: str) -> bool:
    """Whether ``name`` is referenced anywhere (read or write) in ``stmts``."""
    return any(
        isinstance(n, ast.Name) and n.id == name for st in stmts for n in ast.walk(st)
    )


def _is_stored(stmts: list[ast.stmt], name: str) -> bool:
    """Whether ``name`` is EVER a bare-Name store target in ``stmts``."""
    return any(
        isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Store)
        for st in stmts
        for n in ast.walk(st)
    )


def _drop_scatter_marks(stmts: list[ast.stmt], name: str) -> list[ast.stmt]:
    """A copy of ``stmts`` with the ``name`` that :func:`_rewrite_view_stores` passes
    to each store by key as its marker replaced by ``None``: that argument is not a
    read of the plane's value."""

    class _Drop(ast.NodeTransformer):
        def visit_Call(self, node: ast.Call) -> ast.Call:
            self.generic_visit(node)
            if (
                isinstance(node.func, ast.Name)
                and node.func.id == SCATTER_HELPER
                and isinstance(node.args[-1], ast.Name)
                and node.args[-1].id == name
            ):
                node.args[-1] = ast.Constant(value=None)
            return node

    return [_Drop().visit(copy.deepcopy(st)) for st in stmts]


def _needs_prior(stmts: list[ast.stmt], name: str) -> bool:
    """True when ``name`` may be read before this body assigns it, i.e. the body
    needs the plane's launch-start value.

    A read before any assignment needs it; so does a branch that leaves the name
    unassigned (a one-sided ``if`` keeps the old value), and any mention inside a
    loop (a loop-carried value starts from the launch-start value). An ``if``
    whose branches all assign the name before reading it does not. Over-triggering is harmless for a Mutable (an unused seed
    never reaches a sink, so the walk digest is unchanged) but wrong for a WideOut
    own column, which has no launch-start value."""
    return _first_access(stmts, name) == "read"


def _cover_spec(stmts: list[ast.stmt], name: str) -> ast.expr | None:
    """The expression building :mod:`hawk.trace.cover`'s spec of how ``stmts``
    store and read the elements of ``name``, or ``None`` when no element store
    is there to analyse. Every index and bound becomes a lambda over the loop
    variables in scope, evaluated at trace time in the kernel's own namespace
    (see the module for the node shapes); a construct the analysis does not
    model becomes ``("opaque",)``, which it reports as unprovable."""
    if not any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == SETITEM_HELPER
        and n.args
        and isinstance(n.args[0], ast.Name)
        and n.args[0].id == name
        for st in stmts
        for n in ast.walk(st)
    ):
        return None
    return _spec_seq(stmts, name, ())


def _spec_const(value: str) -> ast.expr:
    return ast.Constant(value=value)


def _spec_tuple(*elts: ast.expr) -> ast.expr:
    return ast.Tuple(elts=list(elts), ctx=ast.Load())


def _spec_list(elts: list) -> ast.expr:
    return ast.List(elts=elts, ctx=ast.Load())


def _spec_fn(expr: ast.expr, scope: tuple) -> ast.expr:
    """``(lambda <scope>: expr, scope)`` — the expression evaluated against the
    loop variables of ``scope``."""
    lam = ast.Lambda(
        args=ast.arguments(
            posonlyargs=[],
            args=[ast.arg(arg=v) for v in scope],
            kwonlyargs=[],
            kw_defaults=[],
            defaults=[],
        ),
        body=copy.deepcopy(expr),
    )
    return _spec_tuple(lam, _spec_tuple(*[_spec_const(v) for v in scope]))


def _is_setitem(st: ast.stmt, name: str) -> bool:
    return (
        isinstance(st, ast.Assign)
        and len(st.targets) == 1
        and isinstance(st.targets[0], ast.Name)
        and st.targets[0].id == name
        and isinstance(st.value, ast.Call)
        and isinstance(st.value.func, ast.Name)
        and st.value.func.id == SETITEM_HELPER
        and len(st.value.args) >= 3
        and isinstance(st.value.args[0], ast.Name)
        and st.value.args[0].id == name
    )


def _reads_in(node: ast.AST, name: str, scope: tuple, out: list) -> bool:
    """Append the read specs of ``name`` under ``node`` to ``out``; ``False`` when
    an index mentions ``name`` itself (not modelled)."""
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id == name
        and isinstance(node.ctx, ast.Load)
    ):
        if _mentions([ast.Expr(value=node.slice)], name):
            return False
        out.append(_spec_fn(node.slice, scope))
        return True
    if (
        isinstance(node, ast.Name)
        and node.id == name
        and isinstance(node.ctx, ast.Load)
    ):
        out.append(ast.Constant(value=None))
        return True
    return all(
        _reads_in(child, name, scope, out) for child in ast.iter_child_nodes(node)
    )


def _rebinds(loop: ast.For, names: set) -> bool:
    """Whether anything INSIDE ``loop``'s body binds one of ``names`` (an
    assignment, an augmented one, a ``for`` target, a ``with``/``except`` alias):
    ``for i in range(2): i = 0; out[i] = ...`` stores ``out[0]`` twice."""
    for stmt in loop.body:
        for n in ast.walk(stmt):
            if (
                isinstance(n, ast.Name)
                and isinstance(n.ctx, (ast.Store, ast.Del))
                and n.id in names
            ):
                return True
    return False


def _spec_stmt(st: ast.stmt, name: str, scope: tuple) -> ast.expr | None:
    if not _mentions([st], name):
        return None
    opaque = _spec_tuple(_spec_const("opaque"))
    if isinstance(st, ast.For):
        it = st.iter
        if not (
            isinstance(st.target, ast.Name)
            and not st.orelse
            and isinstance(it, ast.Call)
            and isinstance(it.func, ast.Name)
            and it.func.id == "range"
            and not it.keywords
            and 1 <= len(it.args) <= 3
            and not any(
                isinstance(n, (ast.Break, ast.Continue, ast.Return))
                for b in st.body
                for n in ast.walk(b)
            )
        ):
            return opaque
        var = st.target.id
        if _rebinds(st, set(scope) | {var}):
            # the body assigns (or re-loops over) a loop variable in scope: the
            # index the analysis would compute is not the one the trace sees
            return opaque
        args = _spec_fn(ast.Tuple(elts=list(it.args), ctx=ast.Load()), scope)
        return _spec_tuple(
            _spec_const("for"),
            _spec_const(var),
            args,
            _spec_seq(st.body, name, scope + (var,)),
        )
    if isinstance(st, ast.If):
        reads: list = []
        if not _reads_in(st.test, name, scope, reads):
            return opaque
        return _spec_tuple(
            _spec_const("seq"),
            _spec_list(
                [
                    _spec_tuple(
                        _spec_const("stmt"), _spec_list(reads), ast.Constant(value=None)
                    ),
                    _spec_tuple(
                        _spec_const("if"),
                        _spec_seq(st.body, name, scope),
                        _spec_seq(st.orelse, name, scope),
                    ),
                ]
            ),
        )
    reads = []
    if _is_setitem(st, name):
        call = st.value
        if not (
            _reads_in(call.args[1], name, scope, reads)
            and _reads_in(call.args[2], name, scope, reads)
        ):
            return opaque
        if _mentions([ast.Expr(value=call.args[1])], name):
            return opaque
        return _spec_tuple(
            _spec_const("stmt"), _spec_list(reads), _spec_fn(call.args[1], scope)
        )
    if (
        isinstance(st, ast.Assign)
        and len(st.targets) == 1
        and isinstance(st.targets[0], ast.Name)
        and st.targets[0].id == name
    ):
        if not _reads_in(st.value, name, scope, reads):
            return opaque
        return _spec_tuple(_spec_const("stmt"), _spec_list(reads), _spec_const("all"))
    if isinstance(st, (ast.Assign, ast.Expr)) and not any(
        isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Store)
        for n in ast.walk(st)
    ):
        if not _reads_in(st, name, scope, reads):
            return opaque
        return _spec_tuple(
            _spec_const("stmt"), _spec_list(reads), ast.Constant(value=None)
        )
    return opaque


def _spec_seq(stmts: list, name: str, scope: tuple) -> ast.expr:
    parts = [p for p in (_spec_stmt(st, name, scope) for st in stmts) if p is not None]
    return _spec_tuple(_spec_const("seq"), _spec_list(parts))


def _mentions_as(node: ast.AST, name: str, ctx: type) -> bool:
    return any(
        isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ctx)
        for n in ast.walk(node)
    )


def _first_access(stmts: list[ast.stmt], name: str) -> str | None:
    """``"read"`` (the start value may be needed), ``"write"`` (assigned before
    any read on every path) or ``None`` (not touched)."""
    for st in stmts:
        if isinstance(st, ast.If):
            if _mentions_as(st.test, name, ast.Load):
                return "read"
            a, b = _first_access(st.body, name), _first_access(st.orelse, name)
            if "read" in (a, b) or (a is None) != (b is None):
                return "read"
            if a == "write":
                return "write"
            continue
        if isinstance(st, ast.With) and _is_group_scope(st):
            found = _first_access(
                st.body, name
            )  # straight-line, run like the statements around it
            if found is not None:
                return found
            continue
        if isinstance(st, (ast.For, ast.While, ast.With, ast.Try)):
            if any(isinstance(n, ast.Name) and n.id == name for n in ast.walk(st)):
                return "read"
            continue
        if (
            isinstance(st, ast.AugAssign)
            and isinstance(st.target, ast.Name)
            and st.target.id == name
        ):
            return "read"
        if _mentions_as(st, name, ast.Load):
            return "read"
        if _mentions_as(st, name, ast.Store):
            return "write"
    return None


class _RenameOwnColumn(ast.NodeTransformer):
    """Every ``Name`` (read or write alike) for a plain-variable Mutable/
    WideOut name, renamed to its reserved shadow — see
    :func:`_rewrite_mutable_stores`."""

    def __init__(self, names: set[str]) -> None:
        self.names = names

    def visit_Name(self, node: ast.Name) -> ast.Name:
        if node.id in self.names:
            return ast.copy_location(
                ast.Name(id=_mutable_name(node.id), ctx=node.ctx), node
            )
        return node


def _finish_store(
    node: ast.Assign,
    name: str,
    loops: int,
    finished: list[str],
    filename: str,
    kernel: str,
) -> None:
    """The static refusals of one ``mask = cond`` finish statement."""
    if isinstance(node.value, ast.Constant) and isinstance(node.value.value, bool):
        raise _err(
            node,
            filename,
            f"kernel {kernel!r}: the mask {name!r} is finished with the "
            f"Python literal {node.value.value!r}; `= True` is 'always "
            "finish' — spell the condition (`= t >= t_final`) — and "
            "`= False` is a no-op that reads as a bug",
        )
    if name in finished:
        raise _err(
            node,
            filename,
            f"kernel {kernel!r}: the mask {name!r} is finished twice; a "
            f"mask takes exactly ONE `{name} = cond` statement — "
            "combine the conditions with logical_or(...)",
        )
    if loops:
        raise _err(
            node,
            filename,
            f"kernel {kernel!r}: the mask {name!r} is finished inside a "
            "`for`; the body is traced ONCE against a symbolic index — "
            "compute the condition in the loop and finish once after it",
        )
    finished.append(name)


def _component_store(
    node: ast.stmt, target: ast.Subscript, value: ast.expr
) -> ast.stmt:
    """``v[k] = value`` as the REBINDING the IR needs (see :func:`set_component`):
    ``v = __hawk_setitem__(v, k, value, "v")``."""
    name = target.value.id
    return ast.copy_location(
        ast.Assign(
            targets=[ast.Name(id=name, ctx=ast.Store())],
            value=ast.Call(
                func=ast.Name(id=SETITEM_HELPER, ctx=ast.Load()),
                args=[
                    ast.Name(id=name, ctx=ast.Load()),
                    target.slice,
                    value,
                    ast.Constant(value=name),
                ],
                keywords=[],
            ),
        ),
        node,
    )


def _commits_through_aliases(
    body: list[ast.stmt], unwritten: list[str]
) -> list[ast.stmt]:
    """``body`` with each Mutable it reads first and never stores by its own name committed at the end when a store
    through another name of its value changed it: its start value is kept beside it, and the commit runs only when
    the value is no longer that object, so a body without such a store commits nothing more."""
    out = list(body)
    for name in unwritten:
        shadow, start = _mutable_name(name), f"{PREFIX}start_{name}"
        at = next(
            (
                k
                for k, st in enumerate(out)
                if isinstance(st, ast.Assign)
                and len(st.targets) == 1
                and isinstance(st.targets[0], ast.Name)
                and st.targets[0].id == shadow
                and isinstance(st.value, ast.Attribute)
                and st.value.attr == "prior"
            ),
            None,
        )
        if at is None:
            continue
        out.insert(at + 1, _assign(start, ast.Name(id=shadow, ctx=ast.Load())))
        changed = ast.Compare(
            left=ast.Name(id=shadow, ctx=ast.Load()),
            ops=[ast.IsNot()],
            comparators=[ast.Name(id=start, ctx=ast.Load())],
        )
        out.append(
            ast.fix_missing_locations(
                ast.If(test=changed, body=[_commit(name)], orelse=[])
            )
        )
    return out


def _commit(name: str) -> ast.stmt:
    call = ast.Call(
        func=ast.Attribute(
            value=ast.Name(id=name, ctx=ast.Load()), attr="write", ctx=ast.Load()
        ),
        args=[ast.Name(id=_mutable_name(name), ctx=ast.Load())],
        keywords=[],
    )
    return ast.Expr(value=call)


class _MaxMin(ast.NodeTransformer):
    """The builtin ``max(a, b)`` / ``min(a, b)`` reach ``hawk.math.max/min``
    through :func:`hawk.trace.reduce.maxmin`, which keeps the Python builtin
    for operands that are not traced. A bare-name call reaches
    :func:`hawk.trace.helpers.call` with the text of each argument, and after the
    statement holding it each plain-name argument is rebound to what the helper
    wrote back (``v = __hawk_back__("v", v)``); an ``if`` test holding such a call
    is evaluated into a reserved name first, so its write-back precedes both arms. A call through an attribute
    with arguments, outside a ``with`` header, reaches :func:`hawk.trace.helpers.method`."""

    def __init__(self, local: set[str]) -> None:
        self.local = (
            local  # the body's own names: only these can be rebound by a write-back
        )
        self.backs: list[str] | None = (
            None  # the plain-name arguments of the statement being visited
        )
        self.count = 0
        self.header = False  # visiting a `with` header, whose calls stay as written

    def block(self, stmts: list[ast.stmt]) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        for st in stmts:
            visited = self.visit(st)
            out.extend(visited if isinstance(visited, list) else [visited])
        return out

    def _simple(self, node: ast.stmt) -> list[ast.stmt]:
        outer, self.backs = self.backs, []
        self.generic_visit(node)
        names, self.backs = self.backs, outer
        return [node, *(_back(name, node) for name in dict.fromkeys(names))]

    visit_Assign = visit_AugAssign = visit_AnnAssign = visit_Expr = _simple

    def visit_If(self, node: ast.If) -> ast.stmt | list[ast.stmt]:
        outer, self.backs = self.backs, []
        node.test = self.visit(node.test)
        names, self.backs = self.backs, outer
        node.body, node.orelse = self.block(node.body), self.block(node.orelse)
        if not names:
            return node
        self.count += 1
        held = f"{PREFIX}h{self.count}"
        first = ast.copy_location(_assign(held, node.test), node)
        node.test = ast.Name(id=held, ctx=ast.Load())
        return [first, *(_back(name, node) for name in dict.fromkeys(names)), node]

    def visit_For(self, node: ast.For) -> ast.stmt:
        node.iter = self.visit(node.iter)
        node.body = self.block(node.body)
        return node

    def visit_With(self, node: ast.With) -> ast.stmt:
        self.header = (
            True  # a `with` header is a scope form (`hawk.group(...)`), read as written
        )
        node.items = [self.visit(item) for item in node.items]
        self.header = False
        node.body = self.block(node.body)
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id in ("max", "min"):
            return ast.copy_location(
                ast.Call(
                    func=ast.Name(id=MAXMIN_HELPER, ctx=ast.Load()),
                    args=[ast.Constant(value=node.func.id), *node.args],
                    keywords=node.keywords,
                ),
                node,
            )
        if (
            isinstance(node.func, ast.Name)
            and not hasattr(builtins, node.func.id)
            and not node.func.id.startswith("__hawk")
        ):
            return ast.copy_location(
                ast.Call(
                    func=ast.Name(id=CALL_HELPER, ctx=ast.Load()),
                    args=[node.func, self._names(node), *node.args],
                    keywords=node.keywords,
                ),
                node,
            )
        if (
            isinstance(node.func, ast.Attribute)
            and (node.args or node.keywords)
            and not self.header
        ):
            return ast.copy_location(
                ast.Call(
                    func=ast.Name(id=METHOD_HELPER, ctx=ast.Load()),
                    args=[node.func, *node.args],
                    keywords=node.keywords,
                ),
                node,
            )
        return node

    def _names(self, node: ast.Call) -> ast.expr:
        """The text of each argument for :func:`hawk.trace.helpers.call`, positional ones then keyword ones; ``None``
        each where no write-back can follow (an unpacked argument, a name the body does not bind, a ``for`` or
        ``with`` header)."""
        spread = any(isinstance(a, ast.Starred) for a in node.args) or any(
            k.arg is None for k in node.keywords
        )
        given = [*node.args, *(k.value for k in node.keywords)]
        texts: list[str | None] = [
            None
            if spread
            or self.backs is None
            or (isinstance(a, ast.Name) and a.id not in self.local)
            else ast.unparse(a)
            for a in given
        ]
        if self.backs is not None and not spread:
            self.backs += [
                a.id for a in given if isinstance(a, ast.Name) and a.id in self.local
            ]
        return ast.Tuple(elts=[ast.Constant(value=t) for t in texts], ctx=ast.Load())


def _back(name: str, at: ast.stmt) -> ast.stmt:
    """``name = __hawk_back__("name", name)``, marked so a lowered ``for`` does not carry the name for it alone."""
    st = ast.copy_location(
        _assign(
            name,
            ast.Call(
                func=ast.Name(id=BACK_HELPER, ctx=ast.Load()),
                args=[ast.Constant(value=name), ast.Name(id=name, ctx=ast.Load())],
                keywords=[],
            ),
        ),
        at,
    )
    st.hawk_back = True
    return ast.fix_missing_locations(st)


class _Logic(ast.NodeTransformer):
    """`a and b`, `a or b` and `not a` reach :func:`hawk.trace.reduce.logic`."""

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
        self.generic_visit(node)
        return ast.copy_location(
            ast.Call(
                func=ast.Name(id=LOGIC_HELPER, ctx=ast.Load()),
                args=[
                    ast.Constant(value="and" if isinstance(node.op, ast.And) else "or"),
                    *node.values,
                ],
                keywords=[],
            ),
            node,
        )

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.op, ast.Not):
            return ast.copy_location(
                ast.Call(
                    func=ast.Name(id=LOGIC_HELPER, ctx=ast.Load()),
                    args=[ast.Constant(value="not"), node.operand],
                    keywords=[],
                ),
                node,
            )
        return node


class _Rewriter:
    """Turns every ``if``/``IfExp`` into ``select`` merges, and every bounded
    ``for`` into ONE symbolic pass that mints a loop node."""

    def __init__(self, filename: str, stores: bool = False) -> None:
        self.filename = filename
        #: the body stores through a name (:func:`_store_through`): the alias rules apply to it
        self.stores = stores
        self.olds = 0
        self.k = 0
        self.loops = 0
        self.depth = 0
        #: (holder, carried names) of each open ``for``, innermost last.
        self.open_loops: list[tuple[str, list[str]]] = []

    def block(self, stmts: list[ast.stmt], bound: set[str]) -> list[ast.stmt]:
        """Rewrite a statement list, threading the set of names bound so far."""
        out: list[ast.stmt] = []
        olds: dict[str, str] = {}
        for at, st in enumerate(stmts):
            if _is_break_if(st):
                holder, carried = self.open_loops[-1]
                out.append(
                    ast.copy_location(
                        ast.fix_missing_locations(
                            ast.Expr(
                                value=ast.Call(
                                    func=ast.Attribute(
                                        value=ast.Name(id=holder, ctx=ast.Load()),
                                        attr="finish"
                                        if getattr(st, "hawk_finish", False)
                                        else "exit",
                                        ctx=ast.Load(),
                                    ),
                                    args=[
                                        _IfExp(self).visit(st.test),
                                        ast.Tuple(elts=_loads(carried), ctx=ast.Load()),
                                    ],
                                    keywords=[],
                                )
                            )
                        ),
                        st,
                    )
                )
            elif isinstance(st, ast.If):
                out.extend(self._if(st, bound))
            elif isinstance(st, ast.For):
                out.extend(self._for(st, bound))
            elif isinstance(st, ast.With):
                out.append(self._group(st, bound))
            else:
                old = self._olds(stmts, at, bound, olds, out)
                out.append(_IfExp(self).visit(st))
                bound |= _assigned([st])
                if old is not None:
                    out.extend(self._sweep(_store_through(st), old, bound))
        return out

    def _olds(
        self, stmts: list[ast.stmt], at: int, bound: set[str], olds: dict, out: list
    ) -> str | None:
        """Keep, ahead of ``stmts[at]``, the value each name it stores through has before it (and, for the
        write-backs that follow it, the value of each name written back): the name the sweep after the store reads
        it under, or ``None`` when the statement stores through no name bound before it."""
        if not self.stores:
            return None
        name = _store_through(stmts[at])
        if getattr(stmts[at], "hawk_back", False):
            return olds.pop(name, None)
        written = [
            later.targets[0].id
            for later in itertools.takewhile(
                lambda later: getattr(later, "hawk_back", False), stmts[at + 1 :]
            )
        ]
        kept = None
        for target in ([name] if name else []) + written:
            if target in bound:
                self.olds += 1
                held = f"{PREFIX}old{self.olds}"
                out.append(_assign(held, ast.Name(id=target, ctx=ast.Load())))
                if target == name:
                    kept = held
                else:
                    olds[target] = held
        return kept

    def _sweep(self, name: str, old: str, bound: set[str]) -> list[ast.stmt]:
        """``holders = __hawk_alias__(old, name, holders, ...)``: every name bound here that is the value ``name``
        had before its store becomes its new value (:func:`alias_store`)."""
        holders = sorted(n for n in bound if n != name and _holder(n))
        if not holders:
            return []
        return [
            _assign_names(
                holders,
                ast.Call(
                    func=ast.Name(id=ALIAS_HELPER, ctx=ast.Load()),
                    args=[
                        ast.Name(id=old, ctx=ast.Load()),
                        ast.Name(id=name, ctx=ast.Load()),
                        _tuple(holders),
                        _constants(holders),
                        ast.Constant(value=name),
                        ast.Name(id=ALIASES_NAME, ctx=ast.Load()),
                    ],
                    keywords=[],
                ),
            )
        ]

    def _group(self, st: ast.With, bound: set[str]) -> ast.stmt:
        """A group's scope, kept as written: its body is straight-line, rewritten like the body around it, and what it
        stores into the output planes is committed at its end (see :func:`_group_commits`)."""
        item = st.items[0]
        item.context_expr = _IfExp(self).visit(item.context_expr)
        bound.add(item.optional_vars.id)
        st.body = self.block(st.body, bound)
        return st

    def _for(self, st: ast.For, bound: set[str]) -> list[ast.stmt]:
        """One bounded ``for``, rewritten into a SINGLE symbolic pass: open the
        loop, bind the index name, swap every loop-CARRIED name for its
        placeholder, run the body once, then close — minting the loop and
        returning the carried names' final values.

        A name is CARRIED iff the body assigns it AND it was already bound
        before the loop; otherwise it is loop-LOCAL and is left as a refusing
        sentinel rather than leaking one iteration's expression out (the loop
        VARIABLE is treated the same way)."""
        if any(
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == SCATTER_HELPER
            for n in ast.walk(st)
        ):
            return self._unrolled(st, bound)
        assigned = _assigned(st.body, backs=False)
        carried = sorted(assigned & bound)
        locals_ = sorted(assigned - bound)
        for name in locals_:
            if name.startswith(MUT_PREFIX):
                raise _err(
                    st,
                    self.filename,
                    f"the mutable array {name[len(MUT_PREFIX) :]!r} is "
                    "committed only inside this `for`. The body is traced "
                    "ONCE against a symbolic index, so the commit would "
                    "carry one iteration's expression; commit it once after "
                    "the loop, or seed the array before the loop so the write "
                    "is loop-carried",
                )
        k, self.loops = self.loops, self.loops + 1
        holder = f"{PREFIX}L{k}"
        where = f"{self.filename}:{getattr(st, 'lineno', '?')}"
        for n in (n for x in st.body for n in ast.walk(x)):
            if (
                getattr(n, "hawk_back", False)
                and n.targets[0].id not in assigned
                and n.value.func.id == BACK_HELPER
            ):
                n.value.func.id = BACK_IN_LOOP_HELPER  # the loop does not carry it: a write-back is refused
                n.value.args.append(ast.Constant(value=where))
        index_name = st.target.id
        call = st.iter
        followers = (
            sorted(n for n in bound if n not in carried and _holder(n))
            if self.stores
            else []
        )
        aliases = (
            [
                ast.keyword(arg="aliases", value=ast.Constant(value=st.lineno)),
                ast.keyword(
                    arg="facts", value=ast.Name(id=ALIASES_NAME, ctx=ast.Load())
                ),
            ]
            if self.stores
            else []
        )
        out: list[ast.stmt] = [
            _assign(
                holder,
                ast.Call(
                    func=ast.Name(id=LOOP_HELPER, ctx=ast.Load()),
                    args=list(call.args),
                    keywords=[
                        *call.keywords,
                        ast.keyword(arg="where", value=ast.Constant(value=where)),
                        ast.keyword(
                            arg="names",
                            value=ast.Tuple(
                                elts=[ast.Constant(value=n) for n in carried],
                                ctx=ast.Load(),
                            ),
                        ),
                        ast.keyword(
                            arg="index_name", value=ast.Constant(value=index_name)
                        ),
                        ast.keyword(arg="depth", value=ast.Constant(value=self.depth)),
                        *aliases,
                    ],
                ),
            ),
            _assign(
                index_name,
                ast.Attribute(
                    value=ast.Name(id=holder, ctx=ast.Load()),
                    attr="index",
                    ctx=ast.Load(),
                ),
            ),
            ast.Assign(
                targets=[
                    ast.Tuple(
                        elts=[ast.Name(id=n, ctx=ast.Store()) for n in carried],
                        ctx=ast.Store(),
                    )
                ],
                value=ast.Call(
                    func=ast.Attribute(
                        value=ast.Name(id=holder, ctx=ast.Load()),
                        attr="carries",
                        ctx=ast.Load(),
                    ),
                    args=_loads(carried),
                    keywords=[],
                ),
            ),
        ]
        if followers:
            out.append(
                _assign_names(
                    followers,
                    ast.Call(
                        func=ast.Attribute(
                            value=ast.Name(id=holder, ctx=ast.Load()),
                            attr="follow",
                            ctx=ast.Load(),
                        ),
                        args=_loads(followers),
                        keywords=[],
                    ),
                )
            )
        self.depth += 1
        inner = set(bound)
        inner.add(index_name)
        self.open_loops.append((holder, carried))
        out += self.block(st.body, inner)
        self.open_loops.pop()
        self.depth -= 1
        out.append(
            ast.Assign(
                targets=[
                    ast.Tuple(
                        elts=[ast.Name(id=n, ctx=ast.Store()) for n in carried],
                        ctx=ast.Store(),
                    )
                ],
                value=ast.Call(
                    func=ast.Attribute(
                        value=ast.Name(id=holder, ctx=ast.Load()),
                        attr="close",
                        ctx=ast.Load(),
                    ),
                    args=[ast.Tuple(elts=_loads(carried), ctx=ast.Load())],
                    keywords=[],
                ),
            )
        )
        if followers:
            out.append(
                _assign_names(
                    followers,
                    ast.Call(
                        func=ast.Attribute(
                            value=ast.Name(id=holder, ctx=ast.Load()),
                            attr="followed",
                            ctx=ast.Load(),
                        ),
                        args=[
                            _tuple(followers),
                            _constants(followers),
                            _tuple(locals_),
                            _constants(locals_),
                        ],
                        keywords=[],
                    ),
                )
            )
        out.append(
            _assign(index_name, _local_call(holder, index_name, "the loop VARIABLE"))
        )
        for name in locals_:
            out.append(_assign(name, _local_call(holder, name, "a loop-LOCAL name")))
        bound |= set(carried)
        return [ast.copy_location(ast.fix_missing_locations(s), st) for s in out]

    def _unrolled(self, st: ast.For, bound: set[str]) -> list[ast.stmt]:
        """A ``for`` whose body scatters runs as Python's own loop while the
        body is traced: each iteration's add is its own commit, at a static
        index."""
        if any(_is_exit(x) for x in ast.walk(st) if isinstance(x, ast.stmt)):
            raise _err(
                st,
                self.filename,
                "a `for` that scatters is unrolled while the body is traced, so "
                "it may not `break`",
            )
        call = st.iter
        if call.keywords:
            raise _err(
                st,
                self.filename,
                "a `for` that scatters is unrolled while the body is traced, so "
                "its bound is a compile-time int: `max=` belongs to a run-time "
                "`range(n, max=K)` that does not scatter",
            )
        st.iter = ast.copy_location(
            ast.Call(
                func=ast.Name(id=RANGE_HELPER, ctx=ast.Load()),
                args=call.args,
                keywords=[
                    ast.keyword(
                        arg="where",
                        value=ast.Constant(
                            value=f"{self.filename}:{getattr(st, 'lineno', '?')}"
                        ),
                    )
                ],
            ),
            call,
        )
        st.body = self.block(st.body, set(bound) | {st.target.id})
        bound |= _assigned([st])
        return [ast.fix_missing_locations(st)]

    def _if(self, st: ast.If, bound: set[str]) -> list[ast.stmt]:
        k, self.k = self.k, self.k + 1
        cond, snap, then = f"{PREFIX}c{k}", f"{PREFIX}s{k}", f"{PREFIX}t{k}"
        in_body, in_else = _assigned(st.body), _assigned(st.orelse)
        merged = sorted(in_body | in_else)
        guard = getattr(st, "hawk_guard", False)
        if guard or getattr(st, "hawk_terminal", False):
            merged = [
                n
                for n in merged
                if n in (in_body & in_else) or n in bound or n.startswith(MUT_PREFIX)
            ]
        for name in merged:
            if name not in (in_body & in_else) and name not in bound:
                if name.startswith(MUT_PREFIX):
                    raise _err(
                        st,
                        self.filename,
                        f"the mutable array {name[len(MUT_PREFIX) :]!r} is "
                        "committed on only one side of this `if` — commit it on "
                        "both paths, or commit once after the branch",
                    )
                raise _err(
                    st,
                    self.filename,
                    f"{name!r} is assigned in only one branch and is not bound "
                    "before the `if` — it would have no value on the other path "
                    "",
                )
        shared = len(merged) > 1 and self.depth == 0
        if (
            self.stores
        ):  # a store in or after the arms may reach any name bound before the `if`
            merged = sorted(set(merged) | {n for n in bound if _holder(n)})
        pre = sorted(set(merged) & bound)
        body = self.block(st.body, set(bound))
        orelse = self.block(st.orelse, set(bound))
        test = _IfExp(self).visit(st.test)
        if getattr(st, "hawk_live", False):
            test = ast.Call(
                func=ast.Attribute(
                    value=ast.Name(id=self.open_loops[-1][0], ctx=ast.Load()),
                    attr="live",
                    ctx=ast.Load(),
                ),
                args=[test],
                keywords=[],
            )
        out = (
            [_assign(cond, test), _assign(snap, _tuple(pre))]
            + body
            + [_assign(then, _tuple(merged)), _unpack(pre, snap)]
            + orelse
        )
        if self.stores and merged:
            out.append(
                _assign_names(
                    merged,
                    ast.Call(
                        func=ast.Name(id=MERGES_HELPER, ctx=ast.Load()),
                        args=[
                            ast.Name(id=cond, ctx=ast.Load()),
                            ast.Name(id=then, ctx=ast.Load()),
                            _tuple(merged),
                            _constants(merged),
                            ast.Constant(value=shared),
                            ast.Constant(value=st.lineno),
                            ast.Name(id=ALIASES_NAME, ctx=ast.Load()),
                        ],
                        keywords=[],
                    ),
                )
            )
        for i, name in enumerate(merged if not self.stores else []):
            out.append(
                _assign(
                    name,
                    ast.Call(
                        func=ast.Name(id=SELECT_HELPER, ctx=ast.Load()),
                        args=[
                            ast.Name(id=cond, ctx=ast.Load()),
                            ast.Subscript(
                                value=ast.Name(id=then, ctx=ast.Load()),
                                slice=ast.Constant(value=i),
                                ctx=ast.Load(),
                            ),
                            ast.Name(id=name, ctx=ast.Load()),
                            ast.Constant(value=name),
                            ast.Constant(value=shared),
                        ],
                        keywords=[],
                    ),
                )
            )
        bound |= set(merged)
        if guard:
            bound |= in_body  # what the guarded part bound is still a name of the body, unmerged
        return [ast.copy_location(ast.fix_missing_locations(s), st) for s in out]


class _IfExp(ast.NodeTransformer):
    """``a if c else b`` is a select — the expression form of the rewrite."""

    def __init__(self, owner: _Rewriter) -> None:
        self.owner = owner

    def visit_IfExp(self, node: ast.IfExp) -> ast.expr:
        self.generic_visit(node)
        return ast.copy_location(
            ast.Call(
                func=ast.Name(id=SELECT_HELPER, ctx=ast.Load()),
                args=[
                    node.test,
                    node.body,
                    node.orelse,
                    ast.Constant(value="<conditional expression>"),
                ],
                keywords=[],
            ),
            node,
        )


def _assigned(stmts: list[ast.stmt], backs: bool = True) -> set[str]:
    """The names ``stmts`` assign; without ``backs``, a name only a write-back rebinds is not among them."""
    skipped = (
        set()
        if backs
        else {
            id(n.targets[0])
            for st in stmts
            for n in ast.walk(st)
            if getattr(n, "hawk_back", False)
        }
    )
    names: set[str] = set()
    for st in stmts:
        for n in ast.walk(st):
            if (
                isinstance(n, ast.Name)
                and isinstance(n.ctx, ast.Store)
                and id(n) not in skipped
            ):
                names.add(n.id)
    return {n for n in names if not n.startswith(PREFIX) or n.startswith(MUT_PREFIX)}


def _assign(name: str, value: ast.expr) -> ast.stmt:
    return ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=value)


def _assign_names(names: list[str], value: ast.expr) -> ast.stmt:
    """``(a, b, ...) = value``."""
    target = ast.Tuple(
        elts=[ast.Name(id=n, ctx=ast.Store()) for n in names], ctx=ast.Store()
    )
    return ast.fix_missing_locations(ast.Assign(targets=[target], value=value))


def _constants(names: list[str]) -> ast.expr:
    return ast.Tuple(elts=[ast.Constant(value=n) for n in names], ctx=ast.Load())


def _holder(name: str) -> bool:
    """Whether ``name`` is one of the body's own names (a Mutable's shadow included), which a store may reach."""
    return not name.startswith(PREFIX) or name.startswith(MUT_PREFIX)


def _store_through(st: ast.stmt) -> str | None:
    """The name ``st`` stores through, as the rewrite leaves it: ``v = __hawk_setitem__(v, ...)``, ``v op= e`` and a
    write-back ``v = __hawk_back__("v", v)``; ``None`` for any other statement."""
    if isinstance(st, ast.AugAssign) and isinstance(st.target, ast.Name):
        return st.target.id
    if (
        isinstance(st, ast.Assign)
        and len(st.targets) == 1
        and isinstance(st.targets[0], ast.Name)
        and isinstance(st.value, ast.Call)
        and isinstance(st.value.func, ast.Name)
        and st.value.func.id in (SETITEM_HELPER, BACK_HELPER, BACK_IN_LOOP_HELPER)
    ):
        return st.targets[0].id
    return None


def _tuple(names: list[str]) -> ast.expr:
    return ast.Tuple(
        elts=[ast.Name(id=n, ctx=ast.Load()) for n in names], ctx=ast.Load()
    )


def _loads(names: list[str]) -> list[ast.expr]:
    return [ast.Name(id=n, ctx=ast.Load()) for n in names]


def _local_call(holder: str, name: str, what: str) -> ast.expr:
    """``<holder>.local("<name>", "<what>")`` — the sentinel a loop-local and the
    loop variable are left as once the scope has closed."""
    return ast.Call(
        func=ast.Attribute(
            value=ast.Name(id=holder, ctx=ast.Load()), attr="local", ctx=ast.Load()
        ),
        args=[ast.Constant(value=name), ast.Constant(value=what)],
        keywords=[],
    )


def _unpack(names: list[str], source: str) -> ast.stmt:
    if not names:
        return ast.Pass()
    return ast.Assign(
        targets=[
            ast.Tuple(
                elts=[ast.Name(id=n, ctx=ast.Store()) for n in names], ctx=ast.Store()
            )
        ],
        value=ast.Name(id=source, ctx=ast.Load()),
    )
