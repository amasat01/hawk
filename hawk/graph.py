# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Recording launches into a graph and replaying it: :class:`GraphPipeline`, :class:`Graph` and :func:`reverse`.

A graph is a tree of plan launches, conditionals and forks recorded once by the host library and replayed as one. What the
library records is what it can replay: launches of plans bound with :meth:`hawk.plans.Plan.bind`, a conditional that tests one
element of an integer cell, and a fork whose branches it orders by the arrays they touch. Python is recorded only as a
:func:`hawk.host_step`, which the library calls where a launch would run; any other function is refused by name. The arrays are the
caller's memory and a replay sees what they hold at that time.

A graph is written two ways. By hand, ``g.add(bound)`` and ``with g.parallel() as p`` (the exit of the ``with`` is the join; no
edge is ever declared, and two branches that touch one array with a writer among them are refused by the library, ``wait`` being
the way out). Or by :meth:`Graph.builder`, which runs a function once and records the kernel calls it makes
(:mod:`hawk.graph_builder`).
"""

from __future__ import annotations

import re
import sys
import weakref
from dataclasses import dataclass, field
from math import prod
from types import MappingProxyType
from typing import NamedTuple, NoReturn

import _aerie

from . import _place, graph_builder, streams
from ._plane_layout import describe, is_ndarray
from .errors import HawkError, refuse_moved_keywords
from .retired import RETIRED, refuse_retired
from .collectives import Collective
from .runner import GradientReport, Gradients, RunRecord, Runner, check_reverse_options
from .host_steps import BoundHostStep
from .runtime import BoundPlan, PlaneStore, _through_door

__all__ = [
    "ArrayInfo",
    "DriverGraph",
    "Edge",
    "GraphRecord",
    "HostTable",
]

#: The conditional kinds of the library's door.
_IF, _IF_ELSE, _WHILE, _SWITCH = (
    _aerie.EG_COND_IF,
    _aerie.EG_COND_IF_ELSE,
    _aerie.EG_COND_WHILE,
    _aerie.EG_COND_SWITCH,
)


# -- the recorded tree ------------------------------------------------------------------------------------------------------ #
@dataclass
class _Launch:
    """One launch of ``bound``; ``name`` is the label the caller gave it, else the kernel's. ``grad`` False holds the launch
    constant in a reverse: it runs in the forward pass and no gradient flows through it."""

    bound: BoundPlan
    name: str | None = None
    grad: bool = True

    def vjp(self, door):
        """The library's reverse of the launch on ``door``, as the target that runtime serves states it, or ``None`` when the
        launch is held constant or its kernel was deployed with no reverse."""
        return self.bound.kernel._on_runtime(door).graph_vjp() if self.grad else None


@dataclass
class _HostCall:
    """One call of a host step, which the library runs where a launch would run; ``label`` is the name the caller gave it."""

    bound: BoundHostStep
    label: str | None = None

    @property
    def name(self) -> str:
        """The label the caller gave, else the step's own name; it is also the library's name for the node."""
        return self.label or self.bound.step.name


@dataclass
class _Child:
    """One graph another library captured, recorded as one node over the arrays the caller declared its kernels read
    (``reads``) and write (``writes``), each ``{name: array}``. ``owner`` keeps the captured graph alive and ``handle`` is the
    driver graph it held when it was added: a graph captured again is another one."""

    owner: object
    handle: int
    name: str
    reads: dict
    writes: dict
    grad: bool = True
    #: its captured reverse: the owner, the handle it held when added, and the buffers by role (``{forward name: array}``)
    vjp: _Reverse = field(default_factory=lambda: _Reverse())

    @property
    def views(self) -> dict:
        """The arrays the node declares, by name."""
        return {**self.reads, **self.writes}

    def check_owner(self) -> None:
        """Refuse by name when an owner now holds another graph than the one added: it was reset or captured again."""
        for owner, handle, whose in (
            (self.owner, self.handle, self.name),
            (self.vjp.owner, self.vjp.handle, f"the reverse of {self.name}"),
        ):
            if owner is not None and _captured_handle(owner) != handle:
                raise HawkError(
                    f"Graph.launch: the graph the owner of {whose!r} holds changed since it was added (reset or captured "
                    "again); build the hawk graph again"
                )

    def buffers(self) -> list:
        """``[(role, forward name, buffer)]`` of the reverse graph's buffers, in the order they are recorded."""
        return [
            (role, key, buffer)
            for role, given in zip(_CHILD_ROLES, self.vjp.roles())
            for key, buffer in given.items()
        ]

    def declared(self) -> list:
        """``[(array, access)]`` of the declared arrays, one entry per memory region: reads first, then writes, an array in both
        read and written."""
        held: dict = {}
        for access, arrays in (
            (_ACCESS_READ, self.reads),
            (_ACCESS_WRITE, self.writes),
        ):
            for array in arrays.values():
                key = PlaneStore.region(array)
                held[key] = (array, held[key][1] | access if key in held else access)
        return list(held.values())

    def record(self, door, store: PlaneStore) -> None:
        """Record the node into the open recording of ``door`` over the arrays of ``store``."""
        self.check_owner()
        declared = self.declared()
        at = {
            PlaneStore.region(array): index for index, (array, _) in enumerate(declared)
        }
        buffers = self.buffers()
        reverse = {}
        if self.vjp.owner is not None:
            reverse = {
                "vjp": self.vjp.handle,
                "vjp_planes": [store.plane(buffer) for _role, _key, buffer in buffers],
                "vjp_of": [
                    at[PlaneStore.region(self.views[key])] for _role, key, _b in buffers
                ],
                "vjp_role": [_CHILD_ROLES[role] for role, _key, _b in buffers],
                "vjp_owner": self.vjp.owner,
                "flags": _CHILD_NOT_BITWISE,
            }
        elif not self.grad:
            reverse = {"flags": _CHILD_CONSTANT}
        _through_door(
            door.record_child_graph,
            self.name,
            self.handle,
            [store.plane(array) for array, _access in declared],
            [access for _array, access in declared],
            self.owner,
            **reverse,
        )


class _Reverse(NamedTuple):
    """The reverse of a captured graph as the caller gave it on one ``add``: ``owner`` of the reverse graph (``None``: none),
    the ``handle`` it held, and the buffers by role, each ``{forward name: array}``."""

    owner: object = None
    handle: int = 0
    value: dict = MappingProxyType({})
    cotangent: dict = MappingProxyType({})
    gradient: dict = MappingProxyType({})

    def roles(self) -> tuple:
        """The three buffer dicts in the order of :data:`_CHILD_ROLES`."""
        return self.value, self.cotangent, self.gradient


@dataclass
class _Run:
    """One run of ``runner`` to completion, which the library records as a node that restarts the runner at every replay."""

    runner: Runner

    def phases(self) -> list:
        """One :class:`_RunPhase` per plan of the runner, so the graph's reverse sees the arrays the run reads and writes. The
        library holds the run's reverse, the event rule of a refined run included, as :meth:`Runner.reverse` uses it."""
        runner = self.runner
        events = "refine" if runner._refined else "step"
        reads = (
            runner._bounds[0].kernel.gradient_names(events) if runner._recorded else ()
        )
        return [
            _RunPhase(bound, reads if not position else ())
            for position, bound in enumerate(runner._bounds)
        ]


@dataclass
class _RunPhase:
    """What a graph's reverse knows of one plan of a recorded run: the plan's ``bound`` planes, and the names of those the
    run's own reverse differentiates (``reads``: the first plan's, as :meth:`Runner.reverse` does)."""

    bound: BoundPlan
    reads: tuple

    @property
    def name(self) -> str:
        """The plan's kernel name, which labels its arrays in a refusal."""
        return self.bound.kernel.sidecar["kernel"]


@dataclass
class _Cond:
    """A conditional over one element of ``cell`` (an array) compared with ``baseline[baseline_index]`` when there is one;
    ``arms`` are lists of items: one for IF and WHILE, two for IF_ELSE, one per case for SWITCH."""

    kind: int
    cell: object
    arms: list
    negate: bool = False
    max_iters: int = 0
    index: int = 0
    baseline: object = None
    baseline_index: int = 0
    #: of a WHILE: the one-cell arrays the library counts the iterations in, stops at and is told to stop by
    counter: object = None
    limit: object = None
    brk: object = None


@dataclass
class _Fork:
    """The branches of a fork, each a list of items; the end of the fork joins them."""

    branches: list


@dataclass
class _Wait:
    """In a branch: what follows waits for the earlier sibling branches that write ``arrays``."""

    arrays: tuple = field(default_factory=tuple)


#: The library's access codes of a declared array, and its node kind of a graph another library captured: a binding older than
#: the form does not state the kind, and then no node is described by it.
_ACCESS_READ, _ACCESS_WRITE = _aerie.EG_ACCESS_READ, _aerie.EG_ACCESS_WRITE
_CHILD_KIND = getattr(_aerie, "EG_GNODE_CHILD", None)
#: What the library's door does with a reverse buffer, by the keyword that names it, and the flag every captured reverse is
#: recorded with (another library's sums are not known to be reproducible).
_CHILD_ROLES = MappingProxyType(
    {
        "value": getattr(_aerie, "EG_CHILD_VALUE", 1),
        "cotangent": getattr(_aerie, "EG_CHILD_COTANGENT", 2),
        "gradient": getattr(_aerie, "EG_CHILD_GRADIENT", 3),
    }
)
_CHILD_NOT_BITWISE = getattr(_aerie, "EG_CHILD_NOT_BITWISE", 1)
#: The flag of a subgraph held constant in a reverse: the library passes no gradient through it.
_CHILD_CONSTANT = getattr(_aerie, "EG_CHILD_CONSTANT", 2)
#: The words of the library's node and edge kinds, by their codes.
_NODE_WORDS = MappingProxyType(
    {
        _aerie.EG_GNODE_LAUNCH: "launch",
        _aerie.EG_GNODE_RUN: "run",
        _aerie.EG_GNODE_REDUCE: "reduce",
        _aerie.EG_GNODE_SCAN: "scan",
        _aerie.EG_GNODE_COMPACT: "compact",
        _aerie.EG_GNODE_ORDER: "sort",
        _aerie.EG_GNODE_REORDER: "reorder",
        _aerie.EG_GNODE_COPY: "copy",
        _aerie.EG_GNODE_FFT: "fft",
        _aerie.EG_GNODE_GEMM: "gemm",
        _aerie.EG_GNODE_COND: "cond",
        _aerie.EG_GNODE_FORK: "fork",
        _aerie.EG_GNODE_BRANCH: "branch",
        _aerie.EG_GNODE_JOIN: "join",
        _aerie.EG_GNODE_WAIT: "wait",
        _aerie.EG_GNODE_HOST: "host_step",
        **({} if _CHILD_KIND is None else {_CHILD_KIND: "subgraph"}),
    }
)
_EDGE_WORDS = MappingProxyType(
    {
        _aerie.EG_GEDGE_RAW: "RAW",
        _aerie.EG_GEDGE_WAR: "WAR",
        _aerie.EG_GEDGE_WAW: "WAW",
        _aerie.EG_GEDGE_WAIT: "WAIT",
        _aerie.EG_GEDGE_JOIN: "JOIN",
        _aerie.EG_GEDGE_ORDER: "ORDER",
    }
)
_COND_WORDS = MappingProxyType(
    {_IF: "if", _IF_ELSE: "if / else", _WHILE: "while", _SWITCH: "switch"}
)
#: The Mermaid arrow and the DOT style of each edge kind: hazards solid or dashed, a wait bold, a recording-order edge dotted.
_MERMAID_ARROWS = MappingProxyType(
    {
        "RAW": "-->",
        "WAR": "-.->",
        "WAW": "-.->",
        "WAIT": "==>",
        "JOIN": "-->",
        "ORDER": "-.->",
    }
)
_DOT_STYLES = MappingProxyType(
    {
        "RAW": "solid",
        "WAR": "dashed",
        "WAW": "dashed",
        "WAIT": "bold",
        "JOIN": "solid",
        "ORDER": "dotted",
    }
)
_ACCESS_WORDS = MappingProxyType({1: "r", 2: "w", 3: "rw"})


class HostTable:
    """A built graph's stages as plain data for a runtime of the caller's: ``handle`` is the address of the library's table, and
    ``stale`` says that a later :meth:`~hawk.Graph.bind` made the graph give a newer one. It holds the graph alive, and while it
    lives (stale or not: every table the graph handed out is the graph's memory) the graph refuses to close."""

    __slots__ = ("_graph", "handle", "__weakref__")

    def __init__(self, graph: GraphPipeline, handle: int):
        self._graph, self.handle = graph, handle

    @property
    def stale(self) -> bool:
        """Whether the graph now gives another table than this one."""
        return (
            _through_door(self._graph._door.graph_host_table, self._graph._graph)
            != self.handle
        )


class DriverGraph:
    """A built device graph's own driver graph, to be added to another driver graph as a child node: ``handle`` is the driver's
    graph handle as an integer. It is borrowed, never freed by the caller, and valid while this object lives, which holds the
    graph (and so its bound arrays) alive and open: the graph refuses to close while it lives; the child node copies the graph,
    but its host nodes still refer to this one."""

    __slots__ = ("_graph", "handle", "__weakref__")

    def __init__(self, graph: GraphPipeline, handle: int):
        self._graph, self.handle = graph, handle


class ArrayInfo(NamedTuple):
    """One array a built graph carries: its ``name`` (an array's name, or ``<launch label>.<name>`` where two launches bind
    different arrays under one name), its ``dtype`` word, and ``shape``, the shape of one sample (``()`` for a scalar array, the
    component count for a vector one). The array of a host step has no per-sample layout, so its ``shape`` is the array's own."""

    name: str
    dtype: str
    shape: tuple


class Edge(NamedTuple):
    """One edge of a described graph: ``src`` must finish before ``dst`` starts, both indices into
    :meth:`GraphPipeline.node_labels`. ``kind`` is ``"RAW"``, ``"WAR"`` or ``"WAW"`` (a hazard through ``array``, by name),
    ``"WAIT"`` (a writer to a ``wait``), ``"JOIN"`` (a branch to its join) or ``"ORDER"`` (recording order the replay keeps);
    ``array`` is ``None`` for the last two."""

    src: int
    dst: int
    array: str | None
    kind: str

    @property
    def plane(self) -> NoReturn:
        """Refused by name: the array is :attr:`array`."""
        refuse_retired("Edge.plane")


# -- graphs ---------------------------------------------------------------------------------------------------------------- #
class GraphPipeline:
    """A sequence of plan launches recorded once and replayed: ``add`` each :class:`~hawk.runtime.BoundPlan`, ``build``,
    then ``launch`` as often as needed.

    The recorded launches run at every replay in the order they were added; the library decides how a replay is carried
    out. A counter array a plan is bound with receives what each replay counted.
    """

    def __init__(self) -> None:
        """Make an empty pipeline."""
        self._items: list = []
        self._scopes: list = [self._items]
        #: the plain host arrays a copy to or from a device reaches, and the arrays of the host steps, in the order added
        self._staged_arrays: list = []
        self._step_arrays: list = []
        #: the door and the plane store of the graph: those of the memory its first launch's planes live in
        self._door = None
        self._store: PlaneStore | None = None
        self._launches: list[_Launch] = []
        #: how many times :meth:`launch` was called: the library keeps the tape of the latest one only
        self._launch_calls = 0
        #: every launch and host step, in recording order
        self._recorded: list = []
        #: every whole-plane node, in recording order
        self._collectives: list = []
        #: every graph another library captured that the recording holds, whose owner a replay asks again
        self._children: list = []
        self._counting: list[BoundPlan] = []
        self._params: dict | None = None
        #: the library's handle of the built graph; ``None`` before :meth:`build`
        self._graph = None
        #: the arrays of other libraries the built graph reads or writes, which a replay is ordered behind
        self._producers: tuple = ()
        #: the host tables and driver graphs handed out, held weakly so that dropping one is what lets the graph close
        self._handed_out: weakref.WeakSet = weakref.WeakSet()

    def _share_planes(self, other: "GraphPipeline") -> None:
        """Bind this graph's planes through those of ``other``, which has launches: the two then name one plane per region of
        memory, as the graphs of one stepping run must."""
        self._door, self._store = other._door, other._store

    def _store_over(self, door) -> PlaneStore:
        """The plane store of this graph over ``door``. A graph runs on one runtime: the runtime of its device when any item is
        device work, else the host's. Host memory and pinned memory are planes of a device runtime too, so an item over them joins a
        graph whose runtime is a device's (a kernel over them is made again through that runtime when the graph is recorded), and the
        graph moves to the device runtime when device work comes after host work. Planes in two devices are refused by name."""
        if self._door is None:
            self._door, self._store = door, PlaneStore(door)
        elif door is not self._door:
            if not (_is_host_door(self._door) or _is_host_door(door)):
                raise HawkError(
                    f"{type(self).__name__}: a graph runs on one runtime, and this item's arrays are in a second "
                    "device's memory; a graph holds one device's memory and the host's, and moves data "
                    "between them with hawk.copy"
                )
            if _is_host_door(self._door):
                self._door, self._store = door, PlaneStore(door)
        return self._store

    def _check_open(self, verb: str) -> None:
        """Refuse ``verb`` once the pipeline is built: what is recorded cannot grow."""
        if self._graph is not None:
            raise HawkError(
                f"{type(self).__name__}.{verb}: the graph is built; make another to record more"
            )

    def _append(self, item) -> None:
        """Put ``item`` at the end of the scope being recorded, once :meth:`_check_plain_memory` passes it."""
        self._check_plain_memory(item)
        self._scopes[-1].append(item)

    def _check_plain_memory(self, item) -> None:
        """Refuse by name, as ``item`` is added, the two shapes in which plain host memory that a copy to or from a device
        reaches (which a graph of the device stages through pinned memory) takes no part: such a copy in a conditional arm or a
        loop body, where the driver takes no host node, and a host step over memory such a copy reaches, in either order. The
        copies and steps nested in ``item`` (the forks and loops of a built graph added whole) are checked as well."""
        for leaf, in_body in _nested_leaves(item):
            if isinstance(leaf, Collective) and leaf.staged is not None:
                if in_body:
                    raise HawkError(_COPY_IN_BODY)
                _refuse_shared(leaf.staged, self._step_arrays)
                self._staged_arrays.append(leaf.staged)
            elif isinstance(leaf, _HostCall):
                arrays = [
                    leaf.bound.arrays[argument.name]
                    for argument in leaf.bound.step.arguments
                ]
                for array in arrays:
                    _refuse_shared(array, self._staged_arrays)
                self._step_arrays.extend(arrays)

    def add(self, step) -> GraphPipeline:
        """Append the launch of ``step``, a :class:`~hawk.runtime.BoundPlan`, and return the pipeline.

        A function is refused: the library records launches, not Python, so a function would run once at build time and
        never again at a replay. Write the step as a kernel and add its bound plan; a :class:`hawk.Graph` also takes a bound
        :func:`hawk.host_step`.
        """
        self._check_open("add")
        if not isinstance(step, BoundPlan):
            raise HawkError(
                f"{type(self).__name__}.add takes a bound plan (hawk.plan(...).bind(...)), got "
                f"{type(step).__name__}: a graph records launches and never Python; write the step as a kernel"
            )
        step.join(self._store_over(step._door))
        self._append(_Launch(step))
        return self

    def _make_planes(self, items: list) -> None:
        """Make the plane of every array ``items`` name before the recording opens: an array of device memory hands itself over
        with a wait on a stream, which an open capture refuses. A kernel bound over host arrays before the graph moved to a
        device's runtime is made again through that runtime first."""
        for item in items:
            if isinstance(item, _Launch):
                item.bound.join(
                    self._store
                )  # a kernel over host arrays is made through the door of a device graph here
            elif isinstance(item, _HostCall):
                for argument in item.bound.step.arguments:
                    self._store.plane(item.bound.arrays[argument.name])
            elif isinstance(item, _Child):
                for array in (
                    *item.views.values(),
                    *(b for _r, _k, b in item.buffers()),
                ):
                    self._store.plane(array)
            elif isinstance(item, Collective):
                for array in item.arrays:
                    self._store.plane(array)
            elif isinstance(item, _Cond):
                for array in (
                    item.cell,
                    item.baseline,
                    item.counter,
                    item.limit,
                    item.brk,
                ):
                    if array is not None:
                        self._plane_of(array)
                for arm in item.arms:
                    self._make_planes(arm)
            elif isinstance(item, _Fork):
                for branch in item.branches:
                    self._make_planes(branch)
            elif isinstance(item, _Wait):
                for array in item.arrays:
                    self._plane_of(array)

    def _emit(self, items: list, under_condition: bool = False) -> None:
        """Record ``items`` into the open recording, in order; a launch under a conditional does not settle counters."""
        door = self._door
        for item in items:
            if isinstance(item, _Launch):
                item.bound.enqueue()
                self._launches.append(item)
                self._recorded.append(item)
                if not under_condition:
                    self._counting.append(item.bound)
            elif isinstance(item, _HostCall):
                item.bound.record(door, self._store, item.name)
                self._recorded.append(item)
            elif isinstance(item, _Run):
                if item.runner._door is not door:
                    raise HawkError(
                        f"{type(self).__name__}: a runner runs through the runtime of its own memory, which is not the "
                        "runtime of this graph; keep the runner's arrays and the graph's in one memory"
                    )
                _through_door(door.run, item.runner._handle)
                self._recorded += item.phases()
            elif isinstance(item, Collective):
                item.record(door, self._store)
                self._collectives.append(item)
            elif isinstance(item, _Child):
                item.record(door, self._store)
                self._children.append(item)
                self._recorded.append(item)
            elif isinstance(item, _Cond):
                self._emit_cond(item)
            elif isinstance(item, _Fork):
                _through_door(door.record_fork_begin)
                for position, branch in enumerate(item.branches):
                    if position:
                        _through_door(door.record_fork_branch)
                    self._emit(branch, under_condition)
                _through_door(door.record_fork_end)
            else:
                _through_door(
                    door.record_wait, [self._plane_of(array) for array in item.arrays]
                )

    def _emit_cond(self, item: _Cond) -> None:
        """Record the conditional ``item`` and its arms."""
        door = self._door
        plane = {
            name: None if array is None else self._plane_of(array)
            for name, array in (
                ("cell", item.cell),
                ("baseline", item.baseline),
                ("counter", item.counter),
                ("limit", item.limit),
                ("brk", item.brk),
            )
        }
        _through_door(
            door.record_cond_begin,
            item.kind,
            plane["cell"],
            n_arms=len(item.arms) if item.kind == _SWITCH else 0,
            negate=item.negate,
            max_iters=item.max_iters,
            cell_index=item.index,
            baseline=plane["baseline"],
            baseline_index=item.baseline_index,
            counter=plane["counter"],
            limit=plane["limit"],
            brk=plane["brk"],
        )
        for position, arm in enumerate(item.arms):
            if position:
                _through_door(door.record_cond_arm)
            self._emit(arm, True)
        _through_door(door.record_cond_end)

    def _plane_of(self, array):
        """The plane the graph holds over the caller's ``array``: the one a launch bound it with, else one made for it."""
        for launch in self._leaves_everywhere():
            if isinstance(launch, _Child):
                continue
            for name, given in launch.bound.arrays.items():
                if given is array and name in launch.bound.views:
                    return self._store.plane(launch.bound.views[name])
        return self._store.plane(array)

    def _leaves_everywhere(self, items: list | None = None):
        """Every launch, host step and graph of another library of the tree, in recording order."""
        for item in self._items if items is None else items:
            if isinstance(item, (_Launch, _HostCall, _Child)):
                yield item
            elif isinstance(item, _Cond):
                for arm in item.arms:
                    yield from self._leaves_everywhere(arm)
            elif isinstance(item, _Fork):
                for branch in item.branches:
                    yield from self._leaves_everywhere(branch)

    def _described(self) -> tuple:
        """``(description, names)`` as the library gives it: the nodes and edges of the built graph, or, before :meth:`build`, of
        the recording the added items make, which has no schedule (:func:`_is_recording`). Planes are indices into the store's
        planes, and ``names`` has a name for each (the first launch's name for it, else ``cell<i>``)."""
        if self._graph is None:
            description = self._describe_recording()
        elif not self._graph.live:
            raise HawkError(
                f"{type(self).__name__}: the graph is closed, and with it the library's record of it"
            )
        else:
            description = _through_door(
                self._door.graph_describe,
                self._graph,
                [plane for plane, _view in self._store.entries()],
            )
        entries = self._store.entries()
        first = {}
        for launch in self._recorded:
            for name, view in _views_of(launch).items():
                first.setdefault(PlaneStore.region(view), name)
        for name, array in (self._params or {}).items():
            if hasattr(array, "shape"):
                first.setdefault(
                    PlaneStore.region(array), name
                )  # a builder parameter no launch binds: a condition cell
        names = [
            first.get(PlaneStore.region(view), f"cell{i}")
            for i, (_plane, view) in enumerate(entries)
        ]
        return description, names

    def _emit_recording(self) -> None:
        """Open a recording in the library and emit every added item into it, which a refusal discards."""
        self._make_planes(self._items)
        self._refuse_overwritten_values()
        self._forget_emission()
        _through_door(self._door.record_begin)
        try:
            self._emit(self._items)
        except BaseException:
            self._abandon()
            raise

    def _refuse_overwritten_values(self) -> None:
        """Refuse a ``value`` buffer that is its own forward array when a node after the subgraph writes that array: the reverse
        would be handed what the forward last stored, not what the subgraph read."""
        leaves = list(self._leaves_everywhere())
        for at, leaf in enumerate(leaves):
            if not isinstance(leaf, _Child):
                continue
            for key, buffer in leaf.vjp.value.items():
                if buffer is not leaf.reads[key]:
                    continue
                region = PlaneStore.region(buffer)
                if any(region in _written_regions(later) for later in leaves[at + 1 :]):
                    raise HawkError(
                        f"Graph.build: subgraph {leaf.name!r} value {key!r}: a later node writes the array the buffer is; "
                        "give the reverse a buffer of its own"
                    )

    def _describe_recording(self) -> dict:
        """The library's description of the recording the added items make: the items are emitted into a recording that is
        asked and then dropped, so nothing is built and no schedule is stated."""
        if not self._items:
            raise HawkError(
                f"{type(self).__name__}: nothing has been added, so there is nothing to describe"
            )
        self._emit_recording()
        try:
            return _through_door(
                self._door.graph_describe,
                None,
                [plane for plane, _view in self._store.entries()],
            )
        finally:
            _through_door(self._door.record_abort)

    def _check_built(self, verb: str) -> None:
        """Refuse ``verb`` on a graph that is not built, or is closed."""
        if self._graph is None or not self._graph.live:
            raise HawkError(
                f"{type(self).__name__}.{verb}: the graph is not built, or is closed; build it first"
            )

    @property
    def backend(self) -> str | None:
        """The name of the backend (as :func:`hawk.backends.found` lists it) whose library runs this graph, which is where
        its arrays live; ``None`` before :meth:`build` and after :meth:`close`."""
        if self._graph is None or not self._graph.live:
            return None
        return self._door.backend

    def node_labels(self) -> list:
        """The label of every node of the graph, built or not yet, in recording order: a launch by its name, the rest by what it is (``fork``,
        ``branch``, ``join``, ``wait y``, ``if flag[0]``, ``while c[0] (at most 4)``, ``else``). The indices of :meth:`edges` and
        :meth:`schedule` are positions in this list, the ordinals the library names in a refusal."""
        description, names = self._described()
        labels = self._labels()
        nodes = description["nodes"]
        return [_node_label(node, names, labels, nodes) for node in nodes]

    def num_nodes(self) -> int:
        """How many nodes the graph has, built or not yet: launches, conditionals and their arms, forks, branches, joins and waits."""
        return len(self._described()[0]["nodes"])

    def node_kinds(self) -> list:
        """The kind of every node of the graph, built or not yet, in the order of :meth:`node_labels`: ``launch``, ``run``, ``host_step``, ``copy``,
        ``reduce``, ``fft``, ``gemm``, ``cond``, ``fork`` and the rest the library records."""
        return [_NODE_WORDS[node["kind"]] for node in self._described()[0]["nodes"]]

    def arrays(self) -> tuple:
        """The :class:`ArrayInfo` of every array the launches and host steps of the built graph bind, in the order they first
        appear: what a caller needs to map a step of its own onto the arrays the graph carries."""
        self._check_built("arrays")
        planes, _values = _planes_of(self)
        owners: dict = {}
        for plane in planes:
            owners.setdefault(plane.name, set()).add(PlaneStore.region(plane.view))
        seen: dict = {}
        for plane in planes:
            region = PlaneStore.region(plane.view)
            if region in seen:
                continue
            name = (
                plane.name
                if len(owners[plane.name]) == 1
                else f"{plane.label}.{plane.name}"
            )
            seen[region] = ArrayInfo(
                name, *_array_layout(self._door, self._recorded[plane.launch], plane)
            )
        return tuple(seen.values())

    def edges(self) -> tuple:
        """The :class:`Edge` of the graph, built or not yet, in the library's order: every hazard, wait, join and ordering it
        derived from the arrays the nodes touch. hawk derives none of them, and the edges before :meth:`build` are the ones
        after it."""
        return _edges_of(*self._described())

    def schedule(self) -> tuple:
        """The levels of the built graph: a tuple with, for each level, the indices of the nodes that may run at the same time. A
        host replay runs them in recording order, which respects every level. The schedule is the replay's, so a graph that is
        not built yet is refused by name."""
        self._check_built("schedule")
        nodes = self._described()[0]["nodes"]
        return tuple(
            tuple(i for i, node in enumerate(nodes) if node["level"] == level)
            for level in range(1 + max((node["level"] for node in nodes), default=-1))
        )

    def member_nodes(self, member: str) -> tuple:
        """The indices, into :meth:`node_labels`, of the nodes of the launch named ``member`` (the ``name=`` it was added
        with, else its kernel's name): what :meth:`set_member_enabled` switches. A name no launch has is refused, the names
        there are listed."""
        labels, kinds = (
            self.node_labels(),
            [node["kind"] for node in self._described()[0]["nodes"]],
        )
        found = tuple(
            i
            for i, (label, kind) in enumerate(zip(labels, kinds))
            if kind == _aerie.EG_GNODE_LAUNCH and label == member
        )
        if not found:
            known = sorted(
                label
                for label, kind in zip(labels, kinds)
                if kind == _aerie.EG_GNODE_LAUNCH
            )
            raise HawkError(
                f"Graph.member_nodes: no launch is named {member!r}; the launches are {known}"
            )
        return found

    def is_member_toggleable(self, member: str) -> bool:
        """Whether every node of ``member`` can be switched between replays by :meth:`set_member_enabled`; the library decides."""
        self._check_built("is_member_toggleable")
        return all(
            _through_door(self._door.graph_node_toggleable, self._graph, node)
            for node in self.member_nodes(member)
        )

    def set_member_enabled(self, member: str, on: bool) -> GraphPipeline:
        """Switch the launch named ``member`` on or off for the replays that follow, with no new recording; the library keeps
        the setting on the graph. A node the library cannot switch is refused by name."""
        self._check_built("set_member_enabled")
        for node in self.member_nodes(member):
            _through_door(self._door.graph_node_enable, self._graph, node, bool(on))
        return self

    def host_table(self) -> HostTable:
        """The built graph as a table of its stages that another runtime runs from its own parallel region: the result's
        ``handle`` is the address of the library's ``const eagle_host_table*`` (``plugin/graph_handoff.h``). The result holds
        this graph, and so its bound arrays, alive. It is a snapshot: a new :meth:`bind` makes it ``stale``. The library refuses
        a graph that has no such table (a serial launch, a graph over a device), with its reason."""
        self._check_built("host_table")
        table = HostTable(self, _through_door(self._door.graph_host_table, self._graph))
        self._handed_out.add(table)
        return table

    def driver_graph(self) -> DriverGraph:
        """The built graph of a device as the driver's own graph, for a runtime that nests it as a child of a graph it records
        itself. Only a graph that is one capture has one: a graph of a host, a run of a runner and a host step are refused by the
        library with its reason."""
        self._check_built("driver_graph")
        driver = DriverGraph(
            self, _through_door(self._door.graph_driver_graph, self._graph)
        )
        self._handed_out.add(driver)
        return driver

    def to_mermaid(self) -> str:
        """The graph, built or not yet, as Mermaid ``flowchart TD`` text: a node per recorded node, an arrow per edge, drawn by kind."""
        labels = self.node_labels()
        lines = ["flowchart TD"] + [
            f'    n{i}["{i} {_quoted(label)}"]' for i, label in enumerate(labels)
        ]
        for edge in self.edges():
            note = " ".join(
                word
                for word in (
                    edge.array,
                    edge.kind if edge.kind not in ("RAW", "JOIN", "ORDER") else None,
                )
                if word
            )
            arrow = _MERMAID_ARROWS[edge.kind] + (f"|{note}|" if note else "")
            lines.append(f"    n{edge.src} {arrow} n{edge.dst}")
        return "\n".join(lines) + "\n"

    def to_dot(self) -> str:
        """The graph, built or not yet, as Graphviz DOT text: a node per recorded node, an edge per edge, styled by kind."""
        labels = self.node_labels()
        kinds = [node["kind"] for node in self._described()[0]["nodes"]]
        lines = ["digraph hawk_graph {", "    rankdir=TB;"]
        for i, (label, kind) in enumerate(zip(labels, kinds)):
            shape = {
                _aerie.EG_GNODE_COND: "diamond",
                _aerie.EG_GNODE_LAUNCH: "box",
            }.get(kind, "ellipse")
            lines.append(f'    n{i} [label="{i} {_quoted(label)}", shape={shape}];')
        for edge in self.edges():
            note = f', label="{edge.array or ""}"' if edge.array else ""
            lines.append(
                f"    n{edge.src} -> n{edge.dst} [style={_DOT_STYLES[edge.kind]}{note}];"
            )
        return "\n".join(lines + ["}"]) + "\n"

    def __str__(self) -> str:
        """The graph as text, built or not yet: its nodes in recording order, indented by what encloses them, with, for a launch,
        the planes it reads and writes; then its edges. A built graph adds the level of each node. A graph that is not built says
        so on its first line and states no levels: the schedule is the replay's, which :meth:`build` fixes."""
        description, names = self._described()
        nodes, labels = description["nodes"], self._labels()
        recording = bool(description["flags"] & _aerie.EG_DESCRIBE_RECORDING)
        host_steps = sum(
            node["kind"] == _aerie.EG_GNODE_HOST for node in nodes
        )  # a host step is no launch: it is counted by itself
        heading = f"hawk.Graph  {len(self._launches)} launches"
        heading += f" · {host_steps} host steps" if host_steps else ""
        heading += f" · {len(nodes)} nodes"
        if recording:
            heading += " · not built yet: the levels (the schedule) and the replay come with build()"
        else:
            heading += f" · {description['n_levels']} levels{' · recorded for reverse' if description['flags'] else ''}"
        lines = [heading]
        depth: dict = {}
        for i, node in enumerate(nodes):
            depth[i] = 0 if node["parent"] < 0 else depth[node["parent"]] + 1
            touched = ", ".join(
                f"{names[plane]}:{_ACCESS_WORDS[access]}"
                for plane, access in zip(node["planes"], node["access"])
                if plane >= 0
            )
            level = "" if recording else f"L{node['level']:<3}"
            lines.append(
                f"{i:>4}  {level}{'  ' * depth[i]}{_node_label(node, names, labels, nodes)}"
                f"{f'  ({touched})' if touched else ''}"
            )
        lines.append("edges")
        lines += [
            f"{edge.src:>4} -> {edge.dst:<4} {edge.kind}{f' {edge.array}' if edge.array else ''}"
            for edge in _edges_of(description, names)
        ]
        return "\n".join(lines) + "\n"

    def show(self, *, file=None) -> None:
        """Print the graph as text, built or not yet (:func:`str` returns the same): to ``file``, default standard output."""
        print(str(self), end="", file=file)

    def plot(self, ax=None, *, edge_labels: bool = True, show_schedule: bool = True):
        """Draw the built graph with matplotlib, nodes by level, and return the figure; see :func:`hawk.graph_view.plot`.
        matplotlib is an optional extra, refused by name when absent."""
        from .graph_view import plot

        self._check_built("plot")
        return plot(self, ax, edge_labels=edge_labels, show_schedule=show_schedule)

    def _end_recording(self):
        """The graph the recording ends in."""
        return _through_door(self._door.record_end)

    def _labels(self) -> list:
        """The label of each launch in recording order: the name it was given, else its kernel's, numbered from the second use."""
        seen: dict = {}
        labels = []
        for launch in self._launches:
            base = launch.name or launch.bound.kernel.sidecar["kernel"]
            seen[base] = seen.get(base, 0) + 1
            labels.append(base if seen[base] == 1 else f"{base}#{seen[base]}")
        return labels

    def _abandon(self) -> None:
        """Discard the recording a refusal interrupted, whatever was left open in it, so the next graph of the process can
        record: a refused recording call changes nothing, so the library keeps the recording until it is told to drop it."""
        self._forget_emission()
        _through_door(self._door.record_abort)

    def _forget_emission(self) -> None:
        """Forget what the last emission into a recording noted of the items: the launches and nodes it made, and the plans whose
        counters a replay settles."""
        self._launches.clear()
        self._recorded.clear()
        self._collectives.clear()
        self._children.clear()
        self._counting.clear()

    def build(self, **options) -> GraphPipeline:
        """Record the added launches into one graph and return the pipeline, ready to :meth:`launch`. A graph runs where its
        arrays live, so ``backend=``, ``device=`` and ``dispatch=`` are refused by name."""
        refuse_moved_keywords(
            f"{type(self).__name__}.build",
            options,
            dict.fromkeys(
                ("backend", "device", "dispatch"), RETIRED["graph target options"]
            ),
        )
        self._check_open("build")
        if not self._items:
            raise HawkError(f"{type(self).__name__}.build: nothing has been added")
        self._emit_recording()
        try:
            self._graph = self._end_recording()
        except BaseException:
            self._abandon()
            raise
        self._producers = _place.foreign(view for _plane, view in self._store.entries())
        return self

    def launch(self, n: int = 1) -> GraphPipeline:
        """Replay the graph ``n`` times and return the pipeline. A host replay has finished when this returns; a replay over device
        memory is queued, and :meth:`synchronize` (or :func:`hawk.synchronize`) returns when it has run."""
        self._check_built("launch")
        for child in self._children:
            child.check_owner()
        _place.refuse_open_capture(self._door)
        self._launch_calls += 1
        for _ in range(n):
            streams.apply(self._door)
            _place.order_behind(self._door, self._producers)
            _through_door(self._door.graph_launch, self._graph)
            for bound in self._counting:
                bound.settle_counters()
        return self

    def synchronize(self) -> None:
        """Return when every replay so far has finished: a host replay has, when it returns."""
        if self._door is not None:
            _through_door(self._door.sync)

    def close(self) -> None:
        """Free the recorded graph at once; the bound plans stay the caller's. Closing twice is harmless. A host table or a
        driver graph taken from this graph runs in its memory, so while one is alive the close is refused by name."""
        if self._graph is not None and self._graph.live:
            self._refuse_while_handed_out()
            _through_door(self._door.graph_free, self._graph)

    def _refuse_while_handed_out(self) -> None:
        """Refuse to free the graph while a host table or driver graph taken from it is alive, naming how many of each."""
        alive = list(self._handed_out)
        if not alive:
            return
        counts = [
            (sum(isinstance(held, kind) for held in alive), word)
            for kind, word in ((HostTable, "host table"), (DriverGraph, "driver graph"))
        ]
        named = " and ".join(
            f"{n} {word}{'' if n == 1 else 's'}" for n, word in counts if n
        )
        one = len(alive) == 1
        raise HawkError(
            f"close: {named} taken from this graph {'is' if one else 'are'} still alive and {'runs' if one else 'run'} in "
            f"the graph's memory; drop {'it' if one else 'them'} (del the last reference) before closing the graph"
        )

    def __enter__(self) -> GraphPipeline:
        """The graph, closed when the ``with`` block is left."""
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        """Close the graph; an exception raised in the block passes on. A close refused because a host table or driver graph
        is still alive is raised, with the block's own exception, when there is one, as its cause."""
        try:
            self.close()
        except HawkError as refusal:
            if exc is None:
                raise
            raise refusal from exc


def _edges_of(description: dict, names: list) -> tuple:
    """The :class:`Edge` of a description of the library, a plane named by its entry of ``names``."""
    return tuple(
        Edge(
            edge["from"],
            edge["to"],
            None if edge["plane"] in (None, -1) else names[edge["plane"]],
            _EDGE_WORDS[edge["kind"]],
        )
        for edge in description["edges"]
    )


def _quoted(label: str) -> str:
    """``label`` safe inside the double quotes of a Mermaid or DOT label."""
    return label.replace('"', "'")


def _node_label(node: dict, names: list, labels: list, nodes: list) -> str:
    """The label of one node of a description: a launch by its label, a conditional by its test, an arm by its place in the
    conditional (``then`` and ``else``, ``body`` of a loop, ``case k``), the rest by their kind."""
    kind = node["kind"]
    detail = node[
        "arm"
    ]  # the kind of a conditional, or the place of an arm in its conditional
    if kind == _aerie.EG_GNODE_LAUNCH:
        return labels[node["launch"]]
    if kind in (_aerie.EG_GNODE_HOST, _CHILD_KIND):
        return node["unit"]
    touched = [names[plane] for plane in node["planes"] if plane >= 0]
    if kind == _aerie.EG_GNODE_COND:
        if detail == _SWITCH:
            return f"switch {touched[0]}[{node['cell_index']}]"
        test = f"{touched[0]}[{node['cell_index']}]"
        if node["has_baseline"]:
            test += f" {'==' if node['cond_flags'] else '!='} {touched[1]}"
        elif node["cond_flags"]:
            test = f"not {test}"
        cap = f" (at most {node['max_iters']})" if node["max_iters"] else ""
        return f"{_COND_WORDS[detail]} {test}{cap}"
    if kind == _aerie.EG_GNODE_ARM:
        owner = nodes[node["parent"]]["arm"]
        return {_WHILE: "body", _SWITCH: f"case {detail}"}.get(
            owner, ("then", "else")[detail] if detail < 2 else f"case {detail}"
        )
    if kind == _aerie.EG_GNODE_WAIT:
        return f"wait {', '.join(touched)}"
    return _NODE_WORDS[kind]


class GraphRecord:
    """The record of one launch of a recorded graph, what :func:`reverse` is asked to differentiate.

    ``graph`` is the :class:`Graph` it is recorded from. The library keeps the tape of the graph's latest launch only, so a
    record is good until the graph launches again: reversing it after that is refused by name. A record read before any launch
    is of the first launch; one read after launch ``k`` is of launch ``k``.
    """

    def __init__(self, graph: Graph, launch: int) -> None:
        """Hold the graph the record belongs to and the number of the launch it is of (the first launch is 1)."""
        self.graph = graph
        self._launch = launch

    def _check_current(self) -> None:
        """Refuse the reverse of a record whose launch is not the graph's latest: the library's tape is the later one's."""
        at = self.graph._launch_calls
        if at > self._launch:
            raise HawkError(
                f"hawk.reverse: this record is of launch {self._launch} of the graph, which has launched {at} times "
                "and keeps the tape of the latest only; take the gradient before the graph launches again "
                "(launch, hawk.reverse, then launch)"
            )


class _Region:
    """An open fork: its :meth:`branch` es, joined when the ``with`` ends."""

    def __init__(self, graph: Graph) -> None:
        """Open a fork in the scope the graph is recording."""
        self._graph = graph
        self._parent = graph._scopes[-1]
        self._branches: list = []
        self._closed = False

    def __enter__(self) -> _Region:
        """Open the region."""
        return self

    def __exit__(self, error_type, error, trace) -> None:
        """Join: the fork goes into the graph with the branches that hold something."""
        self._closed = True
        kept = [branch for branch in self._branches if branch]
        if error_type is None and kept:
            self._parent.append(_Fork(kept))

    def branch(self) -> _Branch:
        """A branch of the fork: ``with p.branch() as b``."""
        if self._closed:
            raise HawkError("Graph.parallel: the region is closed; open a new one")
        return _Branch(self._graph, self)

    def add(self, step, *, name=None, grad=True):
        """Refused: a step goes into a branch of the fork, ``p.branch()``."""
        raise HawkError(
            "Graph.parallel: add steps in a branch (`with p.branch() as b: b.add(...)`)"
        )

    def parallel(self):
        """Refused: a fork nests in a branch, ``b.parallel()``."""
        raise HawkError(
            "Graph.parallel: open a nested fork from a branch (`b.parallel()`)"
        )


class _Branch:
    """One branch of a fork: the same vocabulary as the graph (``add``, ``parallel``) and ``wait``."""

    def __init__(self, graph: Graph, fork: _Region) -> None:
        """Make the branch of ``fork``."""
        self._graph = graph
        self._fork = fork
        self._items: list = []

    def add(
        self,
        step=None,
        *,
        subgraph=None,
        reads: dict | None = None,
        writes: dict | None = None,
        name: str | None = None,
        grad: bool = True,
        vjp=None,
        value: dict | None = None,
        cotangent: dict | None = None,
        gradient: dict | None = None,
    ) -> _Branch:
        """Append ``step`` or ``subgraph`` (see :meth:`Graph.add`) to this branch and return it."""
        self._graph._check_handle(self, "add")
        self._graph._add_step(
            step,
            subgraph,
            reads,
            writes,
            name,
            grad,
            (vjp, value, cotangent, gradient),
        )
        return self

    def parallel(self) -> _Region:
        """Open a fork nested in this branch; the branches of the outer fork are joined after it."""
        self._graph._check_handle(self, "parallel")
        return _Region(self._graph)

    def __enter__(self) -> _Branch:
        """Record into this branch."""
        self._fork._branches.append(self._items)
        self._graph._scopes.append(self._items)
        self._graph._branches.append(self)
        return self

    def __exit__(self, error_type, error, trace) -> None:
        """Stop recording into this branch."""
        self._graph._scopes.pop()
        self._graph._branches.pop()

    def wait(self, *arrays) -> _Branch:
        """Order what this branch records next after the earlier sibling branches that write ``arrays``: the way out of a race
        the library refuses at the join."""
        self._graph._check_handle(self, "wait")
        if not arrays:
            raise HawkError("Graph.wait: name the arrays to wait for")
        self._items.append(_Wait(tuple(arrays)))
        return self


class Graph(GraphPipeline):
    """A graph of launches, conditionals and forks, written by hand or by a builder, which may keep a record for
    :func:`reverse`.

    ``record=True`` plans the recording for :func:`reverse`: its plans must carry the vjp of their kernel (a builder's kernel
    calls do; a plan added by hand is made with ``hawk.deploy(..., reverse=True)``).
    """

    def __init__(self, *, record: bool = False) -> None:
        """Make an empty graph; ``record`` as in the class. Made inside a builder, the graph is the one the builder records into."""
        super().__init__()
        self._records = record
        self._branches: list[_Branch] = []
        self._result = None
        graph_builder.attach(self)

    # -- writing the graph --
    def _check_handle(self, owner, verb: str) -> None:
        """Refuse ``verb`` on a handle that is not the innermost open scope: a branch's steps and forks go through its handle."""
        self._check_open(verb)
        innermost = self._branches[-1] if self._branches else None
        if owner is not innermost and not (innermost is None and owner is self):
            raise HawkError(
                f"Graph.{verb}: inside a branch, use the branch handle (`with p.branch() as b: b.{verb}(...)`)"
            )

    def add(
        self,
        step=None,
        *,
        subgraph=None,
        reads: dict | None = None,
        writes: dict | None = None,
        name: str | None = None,
        grad: bool = True,
        vjp=None,
        value: dict | None = None,
        cotangent: dict | None = None,
        gradient: dict | None = None,
    ) -> Graph:
        """Append ``step`` or ``subgraph`` (one of the two) and return the graph. A step is a :class:`~hawk.runtime.BoundPlan`, a built :class:`Graph` (its
        launches run here, as they were recorded), a bound :func:`hawk.host_step`, a :class:`~hawk.runner.Runner` (:func:`hawk.until_done`: a phase, run to completion
        at every replay), or a list of these in order. Inside a builder, a function with no arguments whose kernel calls are recorded
        is a step too. ``name`` labels the launch of a bound plan, or names a bound host step in place of its function's name; a runner takes no name and is refused one. Any other function is refused: the library records
        launches, never Python.

        ``grad=False`` holds the launches of a bound plan (or of a list of them) constant in a reverse: they run at every replay
        and :func:`hawk.reverse` passes no gradient through them (a controller that picks a step size, say). What they read gets
        nothing from them; the gradient at what they write is dropped, and an overwrite ends it. Any other step is refused with
        ``grad=False``.

        ``subgraph`` is a built :class:`Graph`, whose steps are recorded again where it stands (``g.add(inner)`` says the same), or
        the object that owns a graph another library captured (a ``wp.Graph``, a ``torch.cuda.CUDAGraph`` made with
        ``keep_graph=True``, any object whose ``raw_cuda_graph()`` returns the driver graph handle). The second runs as one node, and
        ``reads`` and ``writes``, each ``{name: array}``, declare the arrays its captured kernels use: the captured kernels keep the
        addresses they were captured with, and an array in both is read and written. ``name`` labels the node (default ``"graph"``).
        A built graph states its own arrays and reverse, so it takes none of these.

        ``vjp`` is the object that owns the reverse graph the same library captured for a foreign ``subgraph``, and ``value``,
        ``cotangent`` and ``gradient`` name its buffers by the forward's names (``{name: buffer}``): at each :func:`hawk.reverse` the
        buffers of ``value`` are filled with the array as the subgraph read it, those of ``cotangent`` with the gradient of the
        array it wrote (a float array of ``writes``), and those of ``gradient`` are zeroed, the reverse graph replayed and each added
        into the gradient of its array (a float array of ``reads``). With ``grad=False`` the subgraph is held constant and takes no
        ``vjp``; with neither, a gradient that flows through it is refused by the library when it is asked."""
        self._check_handle(self, "add")
        self._add_step(
            step,
            subgraph,
            reads,
            writes,
            name,
            grad,
            (vjp, value, cotangent, gradient),
        )
        return self

    def _add_step(
        self,
        step,
        subgraph,
        reads,
        writes,
        name: str | None,
        grad: bool,
        reverse: tuple,
    ) -> None:
        """Append the items of ``step`` or of ``subgraph`` to the scope being recorded; ``reverse`` is the ``(vjp, value,
        cotangent, gradient)`` of the call."""
        for item in self._items_given(
            step, subgraph, reads, writes, name, grad, reverse
        ):
            self._append(item)

    def _items_given(self, step, subgraph, reads, writes, name, grad, reverse) -> list:
        """The items the arguments of one ``add`` stand for: the form is checked before anything is recorded."""
        if step is not None:
            _refuse_foreign_step(step)
        if (step is None) == (subgraph is None):
            raise HawkError("Graph.add: give one step or one subgraph=")
        if subgraph is not None:
            return self._items_of_subgraph(subgraph, reads, writes, name, grad, reverse)
        if any(given is not None for given in (reads, writes, *reverse)):
            raise HawkError(
                "Graph.add: reads=, writes=, vjp=, value=, cotangent= and gradient= belong to subgraph=; a step states its own "
                "arrays and reverse"
            )
        return self._items_of(step, name, grad)

    def _items_of_subgraph(self, subgraph, reads, writes, name, grad, reverse) -> list:
        """The items of ``subgraph``: a built hawk graph's own, else one :class:`_Child` over the declared arrays."""
        if isinstance(subgraph, int):
            raise HawkError(
                "Graph.add: subgraph= takes the object that owns the captured graph (a wp.Graph, a torch CUDAGraph made "
                "with keep_graph=True), not its handle: hawk keeps that object alive while the graph holds it; the arrays its "
                "kernels use and you do not declare stay yours to keep alive"
            )
        if isinstance(
            subgraph, (DriverGraph, GraphPipeline, Runner, HostTable)
        ) and not isinstance(subgraph, Graph):
            raise HawkError(
                "Graph.add: subgraph= takes a built hawk.Graph or a graph another library captured; got "
                f"{type(subgraph).__name__}"
            )
        if isinstance(subgraph, Graph):
            if subgraph._graph is not None and any(
                given is not None for given in (reads, writes, *reverse)
            ):
                raise HawkError(
                    "Graph.add: a hawk subgraph states its own arrays and reverse; give subgraph=graph alone"
                )
            return self._items_of(subgraph, name, grad)
        handle = _owned_handle(subgraph)
        label = name or _CHILD_NAME
        declared = _declared_arrays(label, reads, writes)
        door = _place.door_of(
            _place.place_of({**declared[0], **declared[1]}, "Graph.add")[0]
        )
        captured = _captured_reverse(
            label, declared, grad, reverse, self._arrays_held(), door
        )
        self._store_over(door)
        return [_Child(subgraph, handle, label, *declared, grad, captured)]

    def _arrays_held(self) -> set:
        """The memory regions of every array the graph records so far, the scopes still open included: what a reverse buffer may
        not be."""
        held = set()
        for scope in self._scopes:
            for leaf in self._leaves_everywhere(scope):
                held |= {PlaneStore.region(a) for a in _views_of(leaf).values()}
                if isinstance(leaf, _Child):
                    held |= {PlaneStore.region(b) for _r, _k, b in leaf.buffers()}
        return held

    def _add_if(self, step, cell, index: int) -> None:
        """Append ``step`` as one IF of the graph over ``cell[index]``: it runs at the replays that find the element nonzero."""
        self._append(_Cond(_IF, cell, [self._items_of(step)], index=index))

    def _items_of(self, step, name: str | None = None, grad: bool = True) -> list:
        """The items ``step`` stands for."""
        if not grad and not isinstance(step, (BoundPlan, list, tuple)):
            raise HawkError(
                f"Graph.add: grad=False holds the launch of a bound plan out of the reverse; a {type(step).__name__} "
                "is not one: a host step, a runner and a conditional state their own reverse, and a built graph keeps "
                "the choice each of its launches was added with"
            )
        if isinstance(step, BoundPlan):
            step.join(self._store_over(step._door))
            return [_Launch(step, name, grad)]
        if isinstance(step, BoundHostStep):
            self._store_over(step._door)
            return [_HostCall(step, name)]
        if isinstance(step, Runner):
            if name is not None:
                raise HawkError(
                    f"Graph.add: name={name!r} was given with a runner; a runner's node takes no name (the run is "
                    "the node, and a refined run's phases are told apart by their order): write g.add(runner)"
                )
            step._check_open("add")
            store = self._store_over(step._door)
            for bound in step._bounds:
                bound.join(
                    store
                )  # one plane per region of memory: the graph's reverse refuses two over one
            return [_Run(step)]
        if isinstance(step, (list, tuple)):
            return [item for part in step for item in self._items_of(part, None, grad)]
        if isinstance(step, Graph):
            if step._graph is None:
                raise HawkError(
                    "Graph.add: a graph added as a step is built first (g.build())"
                )
            self._store_over(step._door)
            return list(step._items)
        if callable(step) and graph_builder.current() is not None:
            scope: list = []
            self._scopes.append(scope)
            try:
                step()
            finally:
                self._scopes.pop()
            return scope
        raise HawkError(
            f"Graph.add takes a bound plan, a built Graph, a host step, a runner or a list of them, got "
            f"{type(step).__name__}: a graph records launches and never Python; write the step as a kernel"
        )

    def parallel(self) -> _Region:
        """Open a fork: ``with g.parallel() as p``, ``with p.branch() as b`` for each branch (``b.add(bound)`` by hand, or kernel
        calls inside a builder); leaving the outer ``with`` joins. No edge is declared: the library orders the branches by the
        arrays they touch and refuses two that race, ``b.wait(array)`` being the way out."""
        self._check_handle(self, "parallel")
        return _Region(self)

    # -- building and replaying --
    def _end_recording(self):
        """The graph the recording ends in; a graph kept for :func:`reverse` names the vjp of each launch that has one."""
        if not self._records:
            return super()._end_recording()
        if not _is_host_door(self._door) and any(
            launch.bound.in_host_memory for launch in self._launches
        ):
            raise HawkError(
                "Graph: a kernel over host arrays in a graph of a device cannot be reversed yet: its reverse is not "
                "built in this pre-release; keep it out of a graph recorded for hawk.reverse"
            )
        vjps = [
            (ordinal, unit)
            for ordinal, launch in enumerate(self._launches)
            if (unit := launch.vjp(self._door)) is not None
        ]
        constants = [
            ordinal for ordinal, launch in enumerate(self._launches) if not launch.grad
        ]
        return _through_door(self._door.record_end, vjps, constants)

    @classmethod
    def from_handle(cls, door, handle) -> Graph:
        """A built graph over ``handle``, a library graph made on ``door`` by a call that records (a runner's captured loop).

        The graph owns the handle from here: :meth:`close` or the graph's collection frees it. It replays and is described
        like a recorded one; it has no launches of its own, so its arrays are named ``cell<i>`` and it cannot be reversed.
        """
        graph = cls()
        graph._door, graph._store = door, PlaneStore(door)
        graph._graph = handle
        return graph

    def build(self, **options) -> Graph:
        """Record the graph and return it, ready to :meth:`launch`. A builder builds the graph it makes."""
        if self._branches:
            raise HawkError(
                "Graph.build: a branch is still open; leave the `with` blocks first"
            )
        return super().build(**options)

    @property
    def record(self) -> GraphRecord | None:
        """The :class:`GraphRecord` of a built graph made with ``record=True``, else ``None``."""
        if self._records and self._graph is not None:
            return GraphRecord(self, max(self._launch_calls, 1))
        return None

    @property
    def result(self):
        """What a builder declared the graph returns: an array, or a tuple, list or dict of arrays, nested; ``None`` when it
        declared nothing. Set it while the graph is being written; read-only once built."""
        return self._result

    @result.setter
    def result(self, tree) -> None:
        """Declare what the graph returns."""
        self._check_open("result")
        _leaves(tree)
        self._result = tree

    def __call__(self, n: int = 1):
        """Replay the graph ``n`` times, wait for it and return :attr:`result`: a graph a builder made is called as the function
        it records, on the arrays it was built over."""
        self.launch(n)
        self.synchronize()
        return self._result

    def bind(self, **planes) -> Graph:
        """Take new arrays for the parameters of the builder that made this graph, with no new record: the launches read them at
        the next replay. Each new array has the shape and dtype of the one it replaces. A parameter that is a Python value was
        decided at build and a parameter that is a condition cell was recorded: both are refused, by name, and the builder is
        called again."""
        if self._params is None:
            raise HawkError(
                "Graph.bind: only a graph made by a builder has parameters; rebind a bound plan with "
                "BoundPlan.rebind"
            )
        if self._graph is None:
            raise HawkError("Graph.bind: the graph is not built")
        swaps = {}
        for name, new in planes.items():
            if name not in self._params:
                raise HawkError(
                    f"Graph.bind: {name!r} is not a parameter of the builder; they are {sorted(self._params)}"
                )
            old = self._params[name]
            if not hasattr(old, "shape"):
                raise HawkError(
                    f"Graph.bind: {name!r} is a Python value, decided at build: call the builder again"
                )
            if (
                not hasattr(new, "shape")
                or tuple(new.shape) != tuple(old.shape)
                or new.dtype != old.dtype
            ):
                raise HawkError(
                    f"Graph.bind: {name!r} must keep its shape and dtype ({tuple(old.shape)}, {old.dtype}); "
                    "call the builder again"
                )
            swaps[name] = (old, new)
        for name, (old, _new) in swaps.items():
            if any(old is cell for cell in self._cells()):
                raise HawkError(
                    f"Graph.bind: {name!r} is a condition cell, recorded at build: call the builder again"
                )
            for leaf in self._leaves_everywhere():
                if isinstance(leaf, _Child) and any(
                    old is array for array, _access in leaf.declared()
                ):
                    raise HawkError(
                        f"Graph.bind: {name!r} is an array of subgraph {leaf.name!r}, whose captured kernels keep the array "
                        "they were captured with; capture again and build the graph again"
                    )
            if any(
                isinstance(leaf, _HostCall)
                and any(old is array for array in leaf.bound.arrays.values())
                for leaf in self._leaves_everywhere()
            ):
                raise HawkError(
                    f"Graph.bind: {name!r} is an argument of a host step, recorded at build: call the builder again"
                )
        for old, new in swaps.values():
            for launch in self._leaves_everywhere():
                if isinstance(launch, _Child):
                    continue
                held = {
                    key: new
                    for key, value in launch.bound.arrays.items()
                    if value is old
                }
                if held:
                    launch.bound.rebind(**held)
            self._result = _swapped(self._result, old, new)
        self._params.update({name: new for name, (_old, new) in swaps.items()})
        return self

    def update(self, values: dict | None = None, /, **named) -> Graph:
        """Change values of a built graph's launches between replays: ``g.update(a=0.3)`` sets ``a`` in every launch that binds
        it by value, ``g.update({"scale#2.a": 0.3})`` in one launch (its label, as :meth:`node_labels` shows it, then the name). Nothing is
        recorded again: the library reads the values at the next replay. An array argument is the caller's own memory (write it, or
        :meth:`bind` a new one), a name no launch binds by value is refused, and so is a graph made with ``record=True``: the
        library refuses to replay a recorded graph whose plans were rebound, so build it again with the new value."""
        self._check_built("update")
        if self._records:
            raise HawkError(
                "Graph.update: a graph kept for reverse holds the values it was recorded with (the library refuses "
                "to replay it once a plan is rebound: a plan of an EG_RECORD_DIFF graph was rebound since "
                "eg_record_end); build the graph again with the new value"
            )
        given = {**(values or {}), **named}
        found: dict = {}
        by_value = set()
        for label, launch in zip(self._labels(), self._launches):
            for name in launch.bound.arrays:
                if name in launch.bound.views:
                    continue
                by_value.add(name)
                found.update(
                    {
                        (key, id(launch.bound)): (launch.bound, name)
                        for key in (name, f"{label}.{name}")
                    }
                )
        for key in given:
            if not any(key == hit_key for hit_key, _ in found):
                raise HawkError(
                    f"Graph.update: {key!r} is not a value any launch binds by value; they are "
                    f"{sorted(by_value)}, or <launch label>.<name>; an array argument is written by the caller"
                )
        for (key, _), (bound, name) in found.items():
            if key in given:
                bound.rebind(**{name: given[key]})
        return self

    def _cells(self, items: list | None = None):
        """The condition cells and baselines of the tree."""
        for item in self._items if items is None else items:
            if isinstance(item, _Cond):
                yield item.cell
                if item.baseline is not None:
                    yield item.baseline
                for arm in item.arms:
                    yield from self._cells(arm)
            elif isinstance(item, _Fork):
                for branch in item.branches:
                    yield from self._cells(branch)

    def __repr__(self) -> str:
        """The launches, by name where one is given."""
        launches = list(self._leaves_everywhere())
        named = ", ".join(launch.name or f"#{i}" for i, launch in enumerate(launches))
        return f"<hawk.Graph {'built' if self._graph is not None else 'unbuilt'}: {named or 'empty'}>"

    @staticmethod
    def builder(function):
        """Decorate ``function`` as a builder or a block.

        A function with no :class:`Graph` parameter is a builder: it makes its graph (``g = hawk.Graph()``), calls kernels, which
        are recorded and return their output arrays, and returns ``g``; calling it builds and returns the graph. A function whose
        first parameter is annotated ``hawk.Graph`` is a block: it appends to the open graph it is given. In either, ``if``,
        ``while``, ``for _ in range(cap)`` with ``if not c: break`` and ``match`` on a one-element ``int32`` or ``uint32`` array
        become conditionals of the graph, decided at every replay; any other condition is a Python
        value, decided once at build.
        """
        return graph_builder._make_builder(function)


#: The label of a graph another library captured when the caller gives none.
_CHILD_NAME = "graph"
#: The first Warp whose ``wp.Graph.graph`` is the captured graph.
_WARP_FLOOR = (1, 20, 1)


def _is_warp_graph(owner) -> bool:
    """Whether ``owner`` is an object of Warp that holds a captured graph in its ``graph`` member."""
    return type(owner).__module__.partition(".")[0] == "warp" and hasattr(
        owner, "graph"
    )


def _is_graph_owner(step) -> bool:
    """Whether ``step`` is an object a captured graph of another library is read from."""
    return callable(getattr(step, "raw_cuda_graph", None)) or _is_warp_graph(step)


def _refuse_foreign_step(step) -> None:
    """Refuse a graph another library captured given as a step, alone or in a list: it needs the arrays it uses declared."""
    if isinstance(step, (list, tuple)):
        for part in step:
            _refuse_foreign_step(part)
    elif _is_graph_owner(step):
        raise HawkError(
            "Graph.add: a graph another library captured is added as a subgraph with the arrays it reads and writes: "
            "g.add(subgraph=graph, reads={name: array}, writes={name: array})"
        )


def _captured_handle(owner) -> int:
    """The driver graph handle ``owner`` holds now: ``raw_cuda_graph()``, else the ``graph`` member of a Warp graph (an integer, or
    a pointer with a ``value``); ``0`` when the owner raises, holds none or gives anything else."""
    try:
        reader = getattr(owner, "raw_cuda_graph", None)
        handle = reader() if callable(reader) else owner.graph
    except Exception:
        return 0
    handle = getattr(handle, "value", handle)
    return handle if isinstance(handle, int) else 0


def _owned_handle(owner) -> int:
    """The handle ``owner`` holds, or a refusal by name when no reader applies, Warp is too old for its reader or the owner holds
    no captured graph."""
    if not _is_graph_owner(owner):
        raise HawkError(
            "Graph.add: subgraph= takes a hawk.Graph, a wp.Graph, a torch CUDAGraph (keep_graph=True), or an object whose "
            f"raw_cuda_graph() returns its driver graph handle; got {type(owner).__name__}"
        )
    warp = sys.modules.get("warp")
    version = getattr(warp, "__version__", "")
    if _is_warp_graph(owner) and version and _version_of(version) < _WARP_FLOOR:
        raise HawkError(
            f"Graph.add: Warp {version} is older than {'.'.join(map(str, _WARP_FLOOR))}, whose wp.Graph.graph is the captured graph"
        )
    handle = _captured_handle(owner)
    if not handle:
        raise HawkError(
            f"Graph.add: the {type(owner).__name__} holds no captured graph; capture it first (torch: CUDAGraph(keep_graph=True))"
        )
    return handle


def _version_of(version: str) -> tuple:
    """The leading numbers of a version string, as a tuple to compare."""
    return tuple(int(number) for number in re.findall(r"\d+", version)[:3])


def _declared_arrays(name: str, reads, writes) -> tuple:
    """``(reads, writes)`` as ``{name: array}`` dicts of contiguous arrays, one array to a name, or a refusal by name."""
    if not reads and not writes:
        raise HawkError(
            f"Graph.add: subgraph {name!r} of another library declares the arrays its captured kernels read and write: "
            "reads={name: array}, writes={name: array}"
        )
    declared = tuple({} if given is None else given for given in (reads, writes))
    for given in declared:
        if not isinstance(given, dict):
            raise HawkError(
                f"Graph.add: reads= and writes= are {{name: array}} dicts, got {type(given).__name__}"
            )
    asked = _place.Asked()
    for key, array in {**declared[0], **declared[1]}.items():
        if _place.device_of(array) is None:
            raise HawkError(
                f"Graph.add: subgraph {name!r}: {key!r} must be an array (anything that exports DLPack), got "
                f"{type(array).__name__}"
            )
        if not asked.view(array, key).c_contiguous:
            raise HawkError(
                f"Graph.add: subgraph {name!r}: {key!r} is a strided array; declare the contiguous array the captured kernels use"
            )
    for key in declared[0].keys() & declared[1].keys():
        if declared[0][key] is not declared[1][key]:
            raise HawkError(
                f"Graph.add: subgraph {name!r} declares {key!r} as two different arrays; a name is one array"
            )
    return declared


#: the refusal of a host step over plain host memory a copy to or from a device reaches
_STEP_OVER_STAGED = (
    "hawk.host_step: inside a device graph a step's array that a copy to or from a device reaches is pinned memory; make it "
    "with hawk.pinned(shape, dtype)"
)
#: the refusal of a copy of plain host memory in a conditional arm or a loop body of a device graph
_COPY_IN_BODY = (
    "hawk.copy: inside a conditional arm or a loop body of a device graph, the host side of a copy to or from a device is "
    "pinned memory; make it with hawk.pinned(shape, dtype)"
)


def _nested_leaves(item, in_body: bool = False):
    """``(leaf, in_body)`` for ``item`` and every item its conditional arms, loop bodies and fork branches hold, at any depth;
    ``in_body`` says whether the leaf is in a conditional arm or a loop body."""
    if isinstance(item, _Cond):
        for arm in item.arms:
            for nested in arm:
                yield from _nested_leaves(nested, True)
    elif isinstance(item, _Fork):
        for branch in item.branches:
            for nested in branch:
                yield from _nested_leaves(nested, in_body)
    else:
        yield item, in_body


def _host_view(array):
    """``array`` as NumPy over the same memory when it is plain host memory another object exports by DLPack; a NumPy array,
    an array of any other memory and an object that exports none, as it is."""
    import numpy

    array = _place.unmarked(array)
    exported = getattr(array, "__dlpack_device__", None)
    if is_ndarray(array) or exported is None or exported()[0] != _place.HOST[0]:
        return array
    return numpy.from_dlpack(array)


def _refuse_shared(array, others: list) -> None:
    """Refuse a host step by name when ``array`` and one of ``others`` may share memory: host memory by its bounds, seen as
    NumPy, any other array by being one object."""
    import numpy

    array = _host_view(array)
    for other in map(_host_view, others):
        if (
            numpy.may_share_memory(array, other)
            if is_ndarray(array) and is_ndarray(other)
            else array is other
        ):
            raise HawkError(_STEP_OVER_STAGED)


def _written_regions(leaf) -> set:
    """The memory regions a launch, host step or foreign subgraph writes."""
    if isinstance(leaf, _Child):
        written = leaf.writes.values()
    elif isinstance(leaf, _HostCall):
        written = [
            leaf.bound.arrays[a.name] for a in leaf.bound.step.arguments if a.writes
        ]
    else:
        outputs = leaf.bound.kernel.output_names()
        written = [view for name, view in leaf.bound.views.items() if name in outputs]
    return {PlaneStore.region(array) for array in written}


def _views_of(leaf) -> dict:
    """The arrays a launch, host step or foreign subgraph is bound over, by name."""
    return leaf.views if isinstance(leaf, _Child) else leaf.bound.views


def _captured_reverse(
    name: str, declared: tuple, grad: bool, given: tuple, held: set, door
) -> _Reverse:
    """The :class:`_Reverse` of a foreign subgraph from the ``(vjp, value, cotangent, gradient)`` of its ``add``, or a refusal by
    name: the buffers are arrays the forward declares, floats where the library adds or fills a gradient, and no array of the
    graph (a ``value`` buffer may be its own array when that array is only read)."""
    owner, *roles = given
    reads, writes = declared
    if owner is None:
        if any(role is not None for role in roles):
            raise HawkError(
                "Graph.add: value=, cotangent= and gradient= name the buffers of vjp=; give vjp="
            )
        return _Reverse()
    if isinstance(owner, GraphPipeline) or not _is_graph_owner(owner):
        raise HawkError(
            "Graph.add: vjp= takes the reverse graph another library captured"
        )
    if not grad:
        raise HawkError(
            "Graph.add: grad=False holds the subgraph constant; it takes no vjp="
        )
    handle = _captured_handle(owner)
    if not handle:
        raise HawkError(
            f"Graph.add: the {type(owner).__name__} holds no captured graph; capture it first (torch: CUDAGraph(keep_graph=True))"
        )
    mine = {PlaneStore.region(array) for array in {**reads, **writes}.values()}
    checked = []
    for role, buffers in zip(_CHILD_ROLES, roles):
        buffers = {} if buffers is None else buffers
        for key, buffer in buffers.items():
            _check_buffer(name, role, key, buffer, (reads, writes, mine, held), door)
        checked.append(dict(buffers))
    return _Reverse(owner, handle, *checked)


def _check_buffer(name, role, key, buffer, memory: tuple, door) -> None:
    """Refuse by name a reverse ``buffer`` of ``role`` for the forward array ``key``, or return. ``memory`` is the subgraph's
    ``reads`` and ``writes``, the regions it declares and the regions the graph holds."""
    reads, writes, mine, held = memory
    sources = {"value": reads, "cotangent": writes, "gradient": reads}[role]
    where = f"Graph.add: subgraph {name!r} {role} {key!r}: "
    if key not in sources:
        side = "reads" if sources is reads else "writes"
        raise HawkError(f"{where}not a name of {side}=; they are {sorted(sources)}")
    if role != "value" and not _place.dtype_and_shape(door, sources[key])[0].startswith(
        "float"
    ):
        raise HawkError(f"{where}the array is not a float array, so it has no gradient")
    if _place.device_of(buffer) is None:
        raise HawkError(f"{where}the buffer is a {type(buffer).__name__}, not an array")
    region = PlaneStore.region(buffer)
    own = role == "value" and buffer is sources[key] and key not in writes
    if region in mine and not own:
        raise HawkError(
            f"{where}the buffer is an array the subgraph declares; a reverse buffer is its own array"
            + (
                ""
                if role != "value"
                else ", unless it is the value itself and the subgraph only reads it"
            )
        )
    if region in held and not own:
        raise HawkError(
            f"{where}the buffer is an array of the graph; a reverse buffer is its own array"
        )


def _is_host_door(door) -> bool:
    """Whether ``door`` is the host library's, which has no stream."""
    return _place.stream_of(door) is None


def _leaves(tree) -> list:
    """The arrays of a result ``tree`` (an array, or nested tuples, lists and dicts of arrays); anything else is refused."""
    if tree is None:
        return []
    if hasattr(tree, "shape"):
        return [tree]
    if isinstance(tree, (tuple, list)):
        return [leaf for part in tree for leaf in _leaves(part)]
    if isinstance(tree, dict):
        if not all(isinstance(key, str) for key in tree):
            raise HawkError("Graph.result: dict keys are strings")
        return [leaf for part in tree.values() for leaf in _leaves(part)]
    raise HawkError(
        f"Graph.result is an array, or a tuple, list or dict of arrays, nested; got {type(tree).__name__}"
    )


def _swapped(tree, old, new):
    """``tree`` with the array ``old`` replaced by ``new`` wherever it is."""
    if tree is old:
        return new
    if isinstance(tree, dict):
        return {key: _swapped(value, old, new) for key, value in tree.items()}
    if isinstance(tree, (tuple, list)):
        return type(tree)(_swapped(value, old, new) for value in tree)
    return tree


class _Plane(NamedTuple):
    """One plane a launch of a graph binds: the ``view`` the library reads, the array the caller ``given``, and where it is bound."""

    launch: int
    label: str
    name: str
    view: object
    given: object


class _Value(NamedTuple):
    """One value a launch of a graph binds by number: ``ordinal`` is the launch's place among the kernel launches (the library's
    count), ``None`` for a host step or a run, whose values have no gradient."""

    ordinal: int | None
    label: str
    name: str
    given: object
    launch: object
    #: whether the library's reverse of the launch states a gradient of the value: a float value of a kernel deployed with its reverse
    differentiated: bool


def _planes_of(graph: Graph) -> tuple:
    """``(planes, values)`` of the graph's launches: every array plane bound (:class:`_Plane`) and every value bound by number
    (:class:`_Value`), in launch order."""
    planes, values = [], []
    launch_labels = iter(graph._labels())
    kernel_launches = iter(range(len(graph._launches)))
    for ordinal, launch in enumerate(graph._recorded):
        if isinstance(launch, _Child):
            planes += [
                _Plane(ordinal, launch.name, key, array, array)
                for key, array in launch.views.items()
            ]
            continue
        on_door = not isinstance(launch, (_HostCall, _RunPhase))
        label = next(launch_labels) if on_door else launch.name
        at = next(kernel_launches) if on_door else None
        bound = launch.bound
        for name, given in bound.arrays.items():
            if name in bound.views:
                planes.append(_Plane(ordinal, label, name, bound.views[name], given))
            else:
                states = (
                    on_door
                    and launch.vjp(graph._door) is not None
                    and name in bound.kernel.gradient_names()
                )
                values.append(_Value(at, label, name, given, launch, states))
    return planes, values


def _resolve(key: str, planes: list, values: list, what: str) -> _Plane:
    """The plane ``key`` names: a plane name, or ``<launch label>.<plane name>`` when two launches bind different arrays under
    one name. A value bound by number, an unknown name and an ambiguous one are refused by name."""
    qualified = [p for p in planes if f"{p.label}.{p.name}" == key]
    named = [p for p in planes if p.name == key]
    found = qualified or named
    if not found:
        if any(key in (v.name, f"{v.label}.{v.name}") for v in values):
            raise HawkError(
                f"hawk.reverse: {what} {key!r} is bound by number, which no launch writes: it is the seed of an array "
                "the graph writes"
            )
        shown = sorted({p.name for p in planes})
        raise HawkError(
            f"hawk.reverse: {what} {key!r} is not an array of the graph and is bound by no launch as a value; its "
            f"arrays are {shown}"
        )
    if len({PlaneStore.region(p.view) for p in found}) > 1:
        options = list(dict.fromkeys(f"{p.label}.{p.name}" for p in found))
        raise HawkError(
            f"hawk.reverse: {what} {key!r} names different arrays in different launches; use one of {options}"
        )
    return found[0]


def _parameters(values: list, taken: set) -> dict:
    """``{key: [_Value]}``, the values the library gives a gradient of, as ``hawk.reverse`` returns them: one key for a name whose
    launches all bind one number (their gradients add), else one ``<launch label>.<name>`` key per launch. A key an array already
    uses is qualified too."""
    wanted = [v for v in values if v.differentiated]
    out: dict = {}
    for v in wanted:
        same = [w for w in wanted if w.name == v.name]
        one_value = len({float(w.given) for w in same}) == 1
        key = v.name if one_value and v.name not in taken else f"{v.label}.{v.name}"
        out.setdefault(key, []).append(v)
    return out


def _parameter_named(key: str, values: list) -> list:
    """The ``values`` the key ``key`` of ``wrt`` names: the launches that bind the name by number, or the one launch of
    ``<launch label>.<name>``. Several numbers under one name are refused with the choices."""
    qualified = [v for v in values if f"{v.label}.{v.name}" == key]
    found = qualified or [v for v in values if v.name == key]
    if len({float(v.given) for v in found}) > 1:
        options = [f"{v.label}.{v.name}" for v in found]
        raise HawkError(
            f"hawk.reverse: wrt {key!r} names different numbers in different launches; use one of {options}"
        )
    return found


def _contiguous(array, like, maker: _place.Maker, key: str):
    """``array`` as a C-contiguous array of the dtype of ``like`` in the memory of ``maker``, the only order the library reads a seed
    in. A host one is copied there; a device one that is not so already is copied by its own ``astype``, the runtime copying
    contiguous planes only."""
    import numpy

    if _place.device_of(array) in (None, _place.HOST):
        return maker.copy_of(numpy.ascontiguousarray(array, dtype=like.dtype))
    stated = _place.layout(maker.door, array)
    if (
        describe(array).c_contiguous
        and stated["dtype"] == _place.layout(maker.door, like)["dtype"]
    ):
        return array
    own = getattr(array, "astype", None)
    if own is None:
        raise HawkError(
            f"hawk.reverse: the cotangent of {key!r} is not a C-contiguous array of the array's dtype, and it has no "
            "astype to copy it with; pass a contiguous one of that dtype"
        )
    return own(like.dtype, order="C")


def _in_shape(array, plane: _Plane, key: str, maker: _place.Maker):
    """The cotangent ``array`` of ``key`` in the shape of the view the library reads, C-contiguous and in its memory."""
    import numpy

    seed = array if hasattr(array, "shape") else numpy.asarray(array)
    shape = tuple(plane.view.shape)
    if tuple(seed.shape) != shape:
        if tuple(seed.shape[::-1]) == shape:
            seed = seed.T
        elif prod(seed.shape) == prod(shape):
            seed = seed.reshape(shape)
        else:
            raise HawkError(
                f"hawk.reverse: the cotangent of {key!r} has shape {tuple(seed.shape)}; the array is "
                f"{tuple(plane.given.shape)}"
            )
    return _contiguous(seed, plane.view, maker, key)


def _out_shape(grad, plane: _Plane):
    """The gradient ``grad``, in the shape of a view the library reads, as an array shaped like the caller's own."""
    shape = tuple(plane.given.shape)
    if tuple(grad.shape) == shape:
        return grad
    if tuple(grad.T.shape) == shape:
        return grad.T
    return grad.reshape(shape)


def _asked_parameter(key: str, values: list, door) -> list:
    """The values whose gradient ``wrt`` asks under ``key`` (see :func:`_parameter_named`). A value of a host step or a run, or of a
    kernel deployed with no reverse, is refused by name; so is a float value that no launch reads. An integer value has no
    gradient and is left out, as an integer plane is."""
    found = _parameter_named(key, values)
    if any(v.ordinal is None for v in found):
        raise HawkError(
            f"hawk.reverse: wrt {key!r} is bound by number in a host step or a run, whose values have no gradient"
        )
    if any(not v.launch.grad for v in found):
        raise HawkError(
            f"hawk.reverse: wrt {key!r} is bound by number in a launch added with grad=False, which no gradient "
            "flows through"
        )
    if any(v.launch.vjp(door) is None for v in found):
        raise HawkError(
            f"hawk.reverse: wrt {key!r} is bound by number in a launch whose kernel was deployed with no reverse; "
            "deploy it with hawk.deploy(kernel, reverse=True)"
        )
    read = [v for v in found if v.differentiated]
    if not read and any(_is_float(v) for v in found):
        raise HawkError(
            f"hawk.reverse: wrt {key!r} is read by no launch of the graph, so it has no gradient"
        )
    return read


def _is_float(value: _Value) -> bool:
    """Whether a launch binds ``value`` as a float: by the dtype its kernel declares, or, for a parameter the kernel never reads
    and so declares no dtype for, by the number given."""
    import numpy

    declared = value.launch.bound.kernel.declared["arg_dtypes"].get(value.name)
    return (
        numpy.dtype(declared) if declared else numpy.asarray(value.given).dtype
    ).kind == "f"


def _holds_floats(door, plane: _Plane) -> bool:
    """Whether ``plane`` holds floats, and so can have a gradient."""
    return _place.dtype_and_shape(door, plane.view)[0].startswith("float")


def _inputs(graph: Graph, planes: list) -> tuple:
    """``(inputs, written)``: ``{memory key: plane}`` of the planes the graph reads before it writes them and differentiates (the
    inputs a gradient can be asked of, by the first launch that reads each), and of every plane it writes, by the last launch
    that writes it: a gradient asked of one that is no input is the cotangent at that last write."""
    written, inputs, last_writer = set(), {}, {}
    for ordinal, launch in enumerate(graph._recorded):
        mine = {p.name: p for p in planes if p.launch == ordinal}
        if isinstance(launch, _HostCall):
            step = launch.bound.step
            # a step with a reverse may read every float argument, and may write the Mutable ones
            reads = (
                [
                    name
                    for name, plane in mine.items()
                    if _holds_floats(graph._door, plane)
                ]
                if step.reverses
                else []
            )
            writes = [argument.name for argument in step.arguments if argument.writes]
        elif isinstance(launch, _Child):
            # the library adds a gradient only into the arrays given a gradient buffer; a launch of it with no reverse reads none
            reads, writes = list(launch.vjp.gradient), list(launch.writes)
        elif isinstance(launch, _RunPhase):
            reads, writes = launch.reads, launch.bound.kernel.output_names()
        else:
            kernel = launch.bound.kernel
            reads = (
                kernel.gradient_names() if launch.vjp(graph._door) is not None else []
            )
            writes = kernel.output_names()
        for name in reads:
            plane = mine.get(name)
            if plane is not None and PlaneStore.region(plane.view) not in written:
                inputs.setdefault(PlaneStore.region(plane.view), plane)
        written |= {
            PlaneStore.region(mine[name].view) for name in writes if name in mine
        }
        last_writer.update(
            {
                PlaneStore.region(mine[name].view): mine[name]
                for name in writes
                if name in mine
            }
        )
    return inputs, last_writer


def _gradient_keys(inputs: dict, planes: list) -> dict:
    """``{memory key: the name its gradient is returned under}``: the plane's name, or ``<launch label>.<name>`` when two of the
    inputs share a name."""
    count: dict = {}
    for plane in inputs.values():
        count[plane.name] = count.get(plane.name, 0) + 1
    return {
        key: plane.name if count[plane.name] == 1 else f"{plane.label}.{plane.name}"
        for key, plane in inputs.items()
    }


def _array_layout(door, launch, plane: _Plane) -> tuple:
    """``(dtype word, per-sample shape)`` of ``plane``, bound by ``launch``: as its kernel declares it for a launch, else as the
    array is."""
    if isinstance(launch, (_HostCall, _Child)):
        return _place.dtype_and_shape(door, plane.view)
    kernel = launch.bound.kernel
    width = int(kernel.sidecar.get("arg_shapes", {}).get(plane.name) or 1)
    return kernel.declared["arg_dtypes"][plane.name], () if width == 1 else (width,)


def _reverse_graph(
    graph: Graph,
    cotangents: dict,
    wrt,
    strict: bool,
    loose: tuple = (),
    loose_inputs: tuple = (),
) -> Gradients:
    """The gradients of the last replay of ``graph`` for ``cotangents``, by plane name (see :func:`reverse`).

    ``loose`` are ``(array, cotangent)`` pairs for arrays no launch binds, a whole-plane node's result for one, seeded as they
    are: the gradient of a program is asked of the arrays its builder takes (:func:`hawk.diff.vjp`). ``loose_inputs`` are
    ``(name, array)`` pairs of such arrays whose gradient is asked, returned under ``name``."""
    if graph._graph is None or not graph._graph.live:
        raise HawkError("hawk.reverse: the graph is closed")
    if graph._recorded and all(
        isinstance(item, _Launch) and not item.grad for item in graph._recorded
    ):
        raise HawkError(
            "hawk.reverse: every launch of the graph was added with grad=False, so no gradient flows through it; "
            "leave grad=False off the launches the objective depends on"
        )
    planes, values = _planes_of(graph)
    inputs, written = _inputs(graph, planes)
    names = _gradient_keys(inputs, planes)
    parameters = {}
    if wrt is None:
        wanted = dict(inputs)
        parameters = _parameters(values, set(names.values()))
    else:
        wanted = {}
        for key in [wrt] if isinstance(wrt, str) else wrt:
            if not any(key in (p.name, f"{p.label}.{p.name}") for p in planes) and any(
                key in (v.name, f"{v.label}.{v.name}") for v in values
            ):
                entries = _asked_parameter(key, values, graph._door)
                if entries:
                    parameters[key] = entries
                continue
            plane = _resolve(key, planes, values, "wrt")
            if not _holds_floats(graph._door, plane):
                continue  # an integer plane has no gradient and is left out
            memory = PlaneStore.region(plane.view)
            if memory in inputs:
                wanted[memory] = inputs[memory]
            elif memory in written:
                # the graph writes it before anything reads it: the cotangent of the value the launches after its last write read
                wanted[memory] = written[memory]
                names[memory] = key
            else:
                raise HawkError(
                    f"hawk.reverse: wrt {key!r} is neither read nor written by the graph; the inputs are "
                    f"{sorted(names.values())}"
                )
    for name, array in loose_inputs:
        memory = PlaneStore.region(array)
        inputs[memory] = wanted[memory] = _Plane(-1, "", name, array, array)
        names[memory] = name
    door, store = graph._door, graph._store
    seeds = []
    # the planes of a graph live in one place; a graph of programs alone has only the arrays the caller names
    read_at = next(p.view for p in (*planes, *inputs.values()))
    maker = _place.Maker(door, _place.device_of(read_at), read_at)
    for key, array in cotangents.items():
        plane = _resolve(key, planes, values, "cotangent")
        seed = _place.wrap(door, _in_shape(array, plane, key, maker))
        seeds.append((store.plane(plane.view), seed))
    for array, cotangent in loose:
        seed = _place.wrap(
            door,
            _contiguous(cotangent, array, maker, "an input of a program").reshape(
                array.shape
            ),
        )
        seeds.append((store.plane(array), seed))
    gradients, pairs = {}, []
    for memory, plane in wanted.items():
        word, shape = _place.dtype_and_shape(door, plane.view)
        grad = maker.zeros(shape, word)
        handle = _place.wrap(door, grad)
        pairs.append((store.plane(plane.view), handle))
        gradients[names[memory]] = (grad, plane)
    numbers, triples = (
        {},
        [],
    )  # a parameter's gradient: one cell, filled by every launch that reads it
    for key, entries in parameters.items():
        cell, numbers[key] = _place.shared_gradient(
            maker,
            entries[0].launch.bound.kernel.declared["arg_dtypes"][entries[0].name],
        )
        handle = _place.wrap(door, cell)
        triples += [
            (v.ordinal, v.launch.bound.kernel.slot(v.name), handle) for v in entries
        ]
    bitwise, passes = _through_door(
        door.graph_reverse,
        graph._graph,
        seeds,
        pairs,
        strict=strict,
        values=triples,
    )
    flags = dict(zip(gradients, map(bool, bitwise)))
    reported = iter(bitwise[len(gradients) :])
    flags.update(
        {
            key: all([bool(next(reported)) for _ in entries])
            for key, entries in parameters.items()
        }
    )
    return Gradients(
        {
            **{
                name: _out_shape(grad, plane)
                for name, (grad, plane) in gradients.items()
            },
            **numbers,
        },
        GradientReport(flags, max(passes, 1)),
    )


def reverse(
    record,
    cotangents: dict,
    wrt=None,
    strict: bool = False,
    contract: str = "compensated",
    **moved,
) -> Gradients:
    """Reverse a recorded run: the gradients of ``cotangents`` (by array name) through ``record``.

    ``record`` is the ``record`` of a runner made by :func:`hawk.until_done` or of a result of :func:`hawk.simulate`, with
    ``record=True``: see :meth:`hawk.runner.Runner.reverse`.

    ``record`` may be the ``record`` of a built :class:`Graph` made with ``record=True`` and replayed: ``cotangents`` are the
    arrays ``dJ/d(array)`` of the arrays the graph writes, by name, and the result holds the gradient of every float input (an array
    the graph reads before it writes it) in the shape the caller bound it, and of every float value a launch takes by number (a
    ``Param``) as a 0-d array (see :class:`~hawk.runner.Gradients`). A name is an array's name, or
    ``<launch label>.<name>`` where two launches bind different arrays under one name, which an ambiguous bare name is refused
    with; a value is named alike, and two launches that bind one name to different numbers are told apart by label. The gradient
    goes through forks, conditionals and loops as they ran at that replay. ``wrt`` (a name or a sequence of names) asks for
    those inputs and values, and for any float array the graph writes before anything reads it, whose gradient is the cotangent
    of the value the launches after its last write read: an unknown name is refused and an integer array or value is left out.

    The result is a :class:`~hawk.runner.Gradients` (a read-only mapping by array name) whose ``report`` says, for each gradient,
    whether it is bit-reproducible (``report.bitwise``: ``False`` for one fed by a cross-sample scatter-add, whose summing order
    varies from run to run) and in how many passes over the memory the library made it (``report.chunks``). ``strict=True``
    refuses such a gradient, with the library's reason, and returns nothing, instead of reporting it. ``contract`` names how the
    sums over samples are added: the library adds them in one deterministic compensated order, ``"compensated"`` (the
    default); ``"fixed"`` (a plain sum in a fixed order) and any other word are refused by name.
    """
    refuse_moved_keywords(
        "hawk.reverse",
        moved,
        {"returns": RETIRED["reverse returns="], "policy": RETIRED["reverse policy="]},
    )
    strict = check_reverse_options(strict, contract, "hawk.reverse")
    if isinstance(record, RunRecord):
        if wrt is not None:
            raise HawkError(
                "hawk.reverse: wrt= selects among a graph's inputs; a runner's reverse differentiates the arrays of "
                "its step's vjp"
            )
        return record.runner.reverse(cotangents, strict=strict)
    if isinstance(record, GraphRecord):
        record._check_current()
        return _reverse_graph(record.graph, cotangents, wrt, strict)
    raise HawkError(
        f"hawk.reverse takes the record of a run made with record=True, got {type(record).__name__}: "
        "hawk.until_done(..., record=True).record or hawk.simulate(..., record=True).record, or the record of a "
        "Graph(record=True)"
    )
