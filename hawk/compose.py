# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""One composer over built graphs: run a set of already-built members as one launch list, with a routing that says which of
them run, and a history of which did."""

from __future__ import annotations

from types import MappingProxyType

from .errors import HawkError
from .graph import Graph, SkipGuard, skippable
from .runtime import BoundPlan

__all__ = ["GraphComposer"]

#: The refusals for the modes this composer does not have, each pointing at the mode that serves it.
_RETIRED_MODES = MappingProxyType(
    {
        "enabled": "switch a launch between replays with Graph.set_member_enabled, or route with mode='conditional'",
        "rebuild": "route with mode='conditional'; a changed routing never needs a new recording",
    }
)
_MODES = ("sequenced", "conditional")


def _pattern(pattern, count: int) -> list:
    """``pattern`` (a sequence of truthy and falsy values: a list, a tuple or an array) as a list of ``bool``, one per member."""
    flags = [bool(int(value)) for value in pattern]
    if len(flags) != count:
        raise HawkError(
            f"GraphComposer: the routing has {len(flags)} entries for {count} members"
        )
    return flags


class GraphComposer:
    """A set of built members launched as one, which of them run decided by a routing.

    ``mode="sequenced"`` (the default) keeps every member its own replay: a launch runs the active members in registration
    order, and a built sequenced composer is itself a member. ``flags`` is the starting routing, a sequence with one entry per
    member, or ``None`` for every member active.

    ``mode="conditional"`` records the members once into one graph, each under an IF on its own cell of ``flags``, an
    ``int32`` or ``uint32`` array with one cell per member that the caller owns: the decision is read at every replay, so a
    kernel may write it. Its members are built graphs or bound plans.

    The routing changes between launches with :meth:`set_routing`, never needing a new recording. Every :meth:`launch` adds the
    set of members that were active to :meth:`fired_history`.
    """

    def __init__(self, flags=None, *, mode: str = "sequenced") -> None:
        """Hold the routing ``flags`` and the ``mode``; any other mode is refused by name."""
        if mode in _RETIRED_MODES:
            raise HawkError(
                f"GraphComposer: mode {mode!r} is not offered; {_RETIRED_MODES[mode]}"
            )
        if mode not in _MODES:
            raise HawkError(
                f"GraphComposer: mode is one of {list(_MODES)}, got {mode!r}"
            )
        if mode == "conditional" and flags is None:
            raise HawkError(
                "GraphComposer: mode='conditional' needs flags, an int32 or uint32 array with one cell per member"
            )
        self._mode, self._flags = mode, flags
        self._members: list = []
        self._names: set = set()
        self._active: list = []
        self._graph: Graph | None = None
        self._built = False
        self._fired: list = []

    @property
    def mode(self) -> str:
        """``"sequenced"`` or ``"conditional"``."""
        return self._mode

    @property
    def member_flags(self):
        """The routing flags the composer was made with: the caller's array in ``"conditional"`` mode, else the starting routing."""
        return self._flags

    @property
    def num_members(self) -> int:
        """How many members are registered."""
        return len(self._members)

    def register(self, member, *, name: str | None = None) -> int:
        """Add ``member`` and return its index, the order of registration. A member is a built :class:`~hawk.Graph`, a built
        sequenced composer (``"sequenced"`` only) or, in ``"conditional"`` mode, a bound plan. Refused: a member added after
        :meth:`build`, the same one twice, a name already taken, a composer in a conditional composer or a conditional one in
        a sequenced composer (a conditional composer is a recording, not a launch list), and anything else."""
        if self._built:
            raise HawkError(
                "GraphComposer.register: the composer is built; register every member before build()"
            )
        if any(member is held for held in self._members):
            raise HawkError("GraphComposer.register: this member is already registered")
        if name is not None and name in self._names:
            raise HawkError(
                f"GraphComposer.register: the name {name!r} is already taken"
            )
        self._check_member(member)
        self._members.append(member)
        if name is not None:
            self._names.add(name)
        return len(self._members) - 1

    def _check_member(self, member) -> None:
        """Refuse ``member`` by name unless this mode takes it."""
        if isinstance(member, GraphComposer):
            if self._mode != "sequenced" or member._mode != "sequenced":
                raise HawkError(
                    "GraphComposer.register: a composer is a member only of a sequenced composer, and only a "
                    f"sequenced one; this is mode {self._mode!r} holding mode {member._mode!r}"
                )
            if not member._built:
                raise HawkError(
                    "GraphComposer.register: a composer member is built first (build())"
                )
        elif isinstance(member, Graph):
            if member._finalizer is None:
                raise HawkError(
                    "GraphComposer.register: a graph member is built first (g.build())"
                )
        elif not (self._mode == "conditional" and isinstance(member, BoundPlan)):
            raise HawkError(
                "GraphComposer.register takes a built Graph, a built sequenced GraphComposer or, in conditional mode, "
                f"a bound plan; got {type(member).__name__}"
            )

    def build(self) -> GraphComposer:
        """Fix the members. ``"conditional"`` records the one graph, and checks the flags: ``int32`` or ``uint32``, one cell
        per member. Refused with no member, or when built twice."""
        if self._built:
            raise HawkError("GraphComposer.build: already built")
        if not self._members:
            raise HawkError("GraphComposer.build: no member is registered")
        if self._mode == "sequenced":
            self._active = (
                [True] * len(self._members)
                if self._flags is None
                else _pattern(self._flags, len(self._members))
            )
        else:
            self._check_cells()
            self._graph = Graph()
            for index, member in enumerate(self._members):
                self._graph.add(skippable(member, SkipGuard.intent(self._flags, index)))
            self._graph.build()
        self._built = True
        return self

    def _recorded_graph(self, who: str) -> Graph:
        """The one graph a built ``"conditional"`` composer recorded; refused before build and for ``"sequenced"``, whose
        members are separate launches with no single graph to ask."""
        if not self._built:
            raise HawkError(f"GraphComposer.{who}: build the composer first")
        if self._graph is None:
            raise HawkError(
                f"GraphComposer.{who}: mode='sequenced' has no single graph to introspect, it is a list of independent "
                f"members; call {who}() on each registered member instead"
            )
        return self._graph

    def node_labels(self) -> list:
        """The labels of the nodes of the recorded graph of a built ``"conditional"`` composer, as :meth:`Graph.node_labels`."""
        return self._recorded_graph("node_labels").node_labels()

    def num_nodes(self) -> int:
        """The node count of the recorded graph of a built ``"conditional"`` composer, as :meth:`Graph.num_nodes`."""
        return self._recorded_graph("num_nodes").num_nodes()

    def _check_cells(self) -> None:
        """Refuse flags that are not an ``int32`` or ``uint32`` array of one cell per member."""
        dtype = str(getattr(self._flags, "dtype", None))
        if dtype not in ("int32", "uint32"):
            raise HawkError(
                f"GraphComposer.build: the flags are an int32 or uint32 array, got {dtype}"
            )
        if len(self._flags) != len(self._members):
            raise HawkError(
                f"GraphComposer.build: {len(self._flags)} flag cells for {len(self._members)} members"
            )

    def set_routing(self, pattern) -> GraphComposer:
        """Choose the active members: one truthy or falsy entry per member. ``"conditional"`` writes the cells of the flags in
        place; ``"sequenced"`` replaces the list of members the next launch runs."""
        if not self._built:
            raise HawkError("GraphComposer.set_routing: build the composer first")
        routing = _pattern(pattern, len(self._members))
        if self._mode == "conditional":
            for index, on in enumerate(routing):
                self._flags[index] = 1 if on else 0
        else:
            self._active = routing
        return self

    def _active_now(self) -> frozenset:
        """The indices of the members a launch started now would run."""
        if self._mode == "conditional":
            return frozenset(
                i
                for i in range(len(self._members))
                if SkipGuard.intent(self._flags, i).evaluate()
            )
        return frozenset(i for i, on in enumerate(self._active) if on)

    def launch(self, n: int = 1) -> GraphComposer:
        """Replay ``n`` times: each replay runs the active members and adds them to the fired history. A device replay is queued;
        :meth:`synchronize` returns when it has run."""
        if not self._built:
            raise HawkError("GraphComposer.launch: build the composer first")
        for _ in range(n):
            fired = self._active_now()
            self._fired.append(fired)
            if self._mode == "conditional":
                self._graph.launch()
            else:
                for index in sorted(fired):
                    self._members[index].launch()
        return self

    def synchronize(self) -> None:
        """Return when every replay so far has finished."""
        if self._mode == "conditional":
            self._graph.synchronize()
        else:
            for member in self._members:
                member.synchronize()

    def fired_history(self) -> list:
        """One ``frozenset`` of member indices per replay so far, in order."""
        return list(self._fired)

    def reset_fired_history(self) -> None:
        """Forget the fired history."""
        self._fired.clear()
