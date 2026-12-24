# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Running a model until every sample is done: :func:`until_done` builds the loop, :func:`simulate` runs it and returns
the state.

hawk binds the arrays by the rules of :meth:`hawk.plans.Plan.bind` and states how a runner compacts the live samples
(:class:`ActiveSet`); the run itself is the host library's: its picks, its compaction, its counting of steps and finished
samples. The model is a :class:`~hawk.plans.Plan`, a kernel (deployed first) or a list of them run as one step, in order,
over one namespace of arrays: a name is one array in every plan that declares it.

A run can be recorded (``record=True``) and reversed (:func:`hawk.reverse`): the library keeps the states the reverse
needs and runs the vjp of the step backwards over them. The taping twin and the vjp of the step are units of the kernel's own
library, named by the ``derived`` records of its description (:func:`hawk.deploy` with ``record=True`` builds them). ``events="refine"`` locates each
stop inside its stop step (:class:`Runner` ``t_stop`` and ``event_status``).
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, NamedTuple, NoReturn

import _aerie

from . import _place, streams
from .errors import HawkError
from .host_steps import BoundHostStep
from ._plane_layout import describe
from .plans import Plan, deploy, to_numpy
from .retired import refuse_retired
from .runtime import ACTIVE_SET_PLANES, BoundPlan, LoadedKernel, _through_door
from . import _ir
from .trace import Kernel

__all__ = [
    "GradientReport",
    "Gradients",
    "RunRecord",
    "RunReport",
    "Runner",
    "SimResult",
]

#: The door's words for where a stop is taken, and for a sample with no crossing in its stop step.
_EVENTS = MappingProxyType(
    {"step": _aerie.EG_EVENTS_STEP, "refine": _aerie.EG_EVENTS_REFINE}
)
_ON_NO_EVENT = MappingProxyType(
    {"raise": _aerie.EG_NO_EVENT_REFUSE, "zero": _aerie.EG_NO_EVENT_ZERO}
)

#: The door's choice of how a recorded run is reversed, by the word the caller states.
_STEPS_REVERSE = MappingProxyType(
    {
        "per_step": _aerie.EG_STEPS_REVERSE_PER_STEP,
        "fused": _aerie.EG_STEPS_REVERSE_FUSED,
        "auto": _aerie.EG_STEPS_REVERSE_AUTO,
    }
)


class ActiveSet:
    """The live samples of a kernel built under ``Guard(active_set=True)``: how a runner compacts them, or the map and count
    a plain launch runs.

    For a runner, ``every`` is the compaction cadence in steps (``None``: the library's choice) and ``reorder`` the locality
    threshold ``theta`` at which it also reorders the bound arrays (``None``: never); the library makes and compacts the
    set itself, so ``mask`` and ``positions`` are not given. For a plain launch, ``mask`` (a one-dimensional bool or
    ``uint8`` array, set = finished, read where it is every time :meth:`arrays` is called) or ``positions`` (the entries of
    the map, in the order the launch runs them, each at most once) state the set, and :meth:`arrays` returns the arrays to
    bind, in the memory the mask is in. A kernel emitted for groups of ``G`` samples reads group indices: a mask is compacted
    by group, and ``positions`` are group indices.
    """

    def __init__(
        self,
        mask=None,
        *,
        positions=None,
        every: int | None = None,
        reorder: float | None = None,
    ) -> None:
        """Keep the stated set or cadence; refuse a set stated twice and a cadence that is not a whole number."""
        if mask is not None and positions is not None:
            raise HawkError("ActiveSet takes mask= or positions=, not both")
        if (mask is not None or positions is not None) and (
            every is not None or reorder is not None
        ):
            raise HawkError(
                "ActiveSet(every=, reorder=) states a runner's compaction; a mask or positions state a plain "
                "launch's set: give one or the other"
            )
        if every is not None and (
            isinstance(every, bool) or not isinstance(every, int)
        ):
            raise HawkError(
                f"ActiveSet(every=...) is a whole number of steps or None, got {every!r}"
            )
        if reorder is not None and (
            isinstance(reorder, bool) or not isinstance(reorder, (int, float))
        ):
            raise HawkError(
                f"ActiveSet(reorder=...) is a locality threshold or None, got {reorder!r}"
            )
        self.mask, self.positions, self.every, self.reorder = (
            mask,
            positions,
            every,
            reorder,
        )
        self._planes: dict | None = None
        #: the same arrays as the ones :meth:`arrays` writes: hawk's own writable objects, whatever library the caller reads them by
        self._writable: dict = {}

    @property
    def planes(self) -> NoReturn:
        """Refused by name: the arrays are :meth:`arrays`."""
        refuse_retired("planes attribute", owner="ActiveSet")

    def arrays(self, kernel) -> dict:
        """The arrays ``{map name: array, count name: array}`` of this set for ``kernel`` (a :class:`~hawk.plans.Plan` or a
        loaded kernel), to bind with :meth:`hawk.plans.Plan.bind`. The names and the map's dtype are the kernel's.

        The arrays are made on the first call; a later call writes the set again into the same arrays from the mask as it
        is then, so a plan bound earlier sees it. They are of the mask's library and in its memory, a card's included; a set stated
        by ``positions`` is made in host memory. The map is as long as the samples (rounded up to whole groups) and the
        count says how many samples the launch runs.
        """
        import numpy as np

        loaded = kernel.kernel if isinstance(kernel, Plan) else kernel
        # no array is bound yet, so no runtime is known: the set reads the caller surface only
        surface = loaded.surface if isinstance(loaded, LoadedKernel) else {}
        declared = {name for _role, name in surface.get("arg_spec") or ()}
        names = tuple(name for name in ACTIVE_SET_PLANES if name in declared)
        if not names:
            raise HawkError(
                "ActiveSet.arrays: the kernel reads no active set (build it under Guard(active_set=True))"
            )
        if self.mask is None and self.positions is None:
            raise HawkError(
                "ActiveSet.arrays: this set states a runner's compaction; give mask= or positions= to make arrays"
            )
        map_name, count_name = names
        group = int(surface["launch"]["sample_space"]["group"])
        entries = self._entries(group)
        capacity = max(entries.size * group, self._capacity(group))
        if self._planes is None:
            maker = self._maker()
            self._writable = {
                map_name: maker.owned(
                    (max(capacity, 1),), surface["arg_dtypes"][map_name]
                ),
                count_name: maker.owned((1,), "uint32"),
            }
            self._planes = {
                name: maker.returned(array) for name, array in self._writable.items()
            }
        elif set(self._planes) != {map_name, count_name}:
            raise HawkError(
                f"ActiveSet.arrays: the arrays were made for a kernel reading {sorted(self._planes)}, "
                f"this one reads {[map_name, count_name]}"
            )
        dtype, (length,) = _place.dtype_and_shape(
            self._maker().door, self._writable[map_name]
        )
        if entries.size > length:
            raise HawkError(
                f"ActiveSet.arrays: {entries.size} entries do not fit the {length} the map was made for"
            )
        listed = np.zeros(length, dtype=dtype)
        listed[: entries.size] = entries
        self._write(map_name, listed)
        self._write(count_name, np.array([entries.size * group], dtype=np.uint32))
        return dict(self._planes)

    def _maker(self) -> _place.Maker:
        """What makes the arrays of the set: of the mask's library in the mask's memory, else NumPy's."""
        device = None if self.mask is None else _place.device_of(self.mask)
        if device is None or _place.host_type(device[0]):
            return _place.Maker.at(_place.HOST)
        return _place.Maker.at(device, like=self.mask)

    def _write(self, name: str, values) -> None:
        """Write the NumPy array ``values`` into the made array ``name``: in place on the host, by the card's runtime on a card, after
        the launches already queued there, which may still read it."""
        maker, array = self._maker(), self._writable[name]
        if maker.device == _place.HOST:
            array[...] = values
            return
        maker.door.sync()
        maker.door.copy(_place.wrap(maker.door, values), _place.wrap(maker.door, array))
        maker.door.sync()

    def _entries(self, group: int):
        """The map's entries: the live positions of the mask in ascending order (their groups, for a group kernel), or the
        positions as stated."""
        import numpy as np

        if self.positions is not None:
            return np.asarray(self.positions).reshape(-1)
        live = np.flatnonzero(~np.asarray(to_numpy(self.mask), dtype=bool).reshape(-1))
        return np.unique(live // group) if group > 1 else live

    def _capacity(self, group: int) -> int:
        """The entries the map is made with: one per sample of the mask, rounded up to whole groups, because the launch's count
        is in samples and the library refuses a count above the map's length."""
        import numpy as np

        if self.mask is None:
            return 0
        return -(-np.asarray(to_numpy(self.mask)).size // group) * group

    def __repr__(self) -> str:
        """The set as stated."""
        stated = [
            f"{name}={value!r}"
            for name, value in (("every", self.every), ("reorder", self.reorder))
            if value is not None
        ]
        if self.mask is not None:
            stated.append("mask=...")
        if self.positions is not None:
            stated.append("positions=...")
        return f"ActiveSet({', '.join(stated)})"


@dataclass(frozen=True)
class RunReport:
    """What one :meth:`Runner.run` did, as the library counted it.

    ``n`` samples, ``finished`` of them done, ``launches`` of the loop and ``steps`` the loop ran (``exact_steps``: the
    count is exact), the ``compactions`` and ``reorders`` of the set, the samples ``mapped`` over all launches, ``done``
    (every sample finished) and the wall clock ``wall_s`` of the call. ``build_s`` is the seconds the library spent building
    what the loop needed, ``slot_fill`` the share of launch slots that held a live sample (``None`` unless the runner was made
    with ``slot_fill=True`` and the run launched the persistent entry), and ``mode`` the loop's kind as the library numbers it
    (the same number :meth:`Runner.figures` states). ``launches_by_k`` counts the launches by the steps they
    ran, as ``{lower bound: count}`` over the non-empty power-of-two bins the library keeps: a launch of 10000 steps counts under
    8192, one of 64 under 64, and the counts sum to ``launches``. ``dispatch`` is ``None`` unless the run decided an automatic
    dispatch group (:func:`until_done`'s ``dispatch=``): ``{group: (policy, mix, gain, entries, leaves)}``. The ``policy`` is
    the one in force at the end (``"switch"``, ``"segmented"`` or ``"unpriced"``); the ``mix`` (the samples live in each
    branch) and the ``gain`` (the predicted gain of splitting, above 1 the split wins) are those of the last look only, so a
    run that split and went back reads as fused; ``entries`` and ``leaves`` count how many times the run changed into the split
    form and out of it. Read them with ``policy, mix, gain, entries, leaves = report.dispatch["<group>"]``. The policy
    ``"unpriced"`` says the group stayed in the switch form because a branch holds a ``range(n)`` with no ``max=``, whose trips
    cannot be priced: the run did not look, so ``mix``, ``gain``, ``entries`` and ``leaves`` are zeros; give the loop
    ``max=K`` to have the branch priced at ``K`` trips. ``class_sorts`` counts the sorts of samples by branch a split run
    made.
    """

    n: int
    finished: int
    launches: int
    steps: int
    compactions: int
    reorders: int
    mapped: int
    done: bool
    exact_steps: bool
    wall_s: float
    build_s: float
    slot_fill: float | None
    mode: int
    launches_by_k: dict
    class_sorts: int
    dispatch: dict | None


class GradientReport(NamedTuple):
    """How a :class:`Gradients` was made: ``bitwise`` says, for each array returned, whether its sums over samples are reproducible
    bit for bit (``False`` for an array fed by a cross-sample scatter-add, whose summing order varies from run to run), and
    ``chunks`` the passes over the memory the library made."""

    bitwise: dict
    chunks: int = 1


class Gradients(Mapping):
    """The gradients of one reverse pass, read-only, by array name: one row per sample for a per-sample array, in sample order,
    and, for a by-value parameter ``p``, a 0-d array of its dtype under the key ``p``.

    That number is the sum, over every sample of every launch that reads ``p``, of the per-sample derivative, made in one
    order whichever call produced it: per launch the library's canonical compensated pair over the samples in sample order,
    the launches added in launch order. Where two launches bind different numbers to one name, the key is
    ``<launch label>.p``; so it is where an array of the graph already uses the name. A float parameter no launch reads has no
    gradient and is refused by name when asked for; an integer one is left out. :attr:`report` is the :class:`GradientReport`."""

    __slots__ = ("_values", "report")

    def __init__(self, values: dict, report: GradientReport) -> None:
        """Hold ``values`` (``{plane name: array}``) and the ``report`` of how they were made."""
        self._values = dict(values)
        self.report = report

    def __getitem__(self, name):
        return self._values[name]

    def __iter__(self):
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __repr__(self) -> str:
        return f"<hawk.Gradients {sorted(self._values)}>"


def check_reverse_options(strict, contract, who: str) -> bool:
    """``strict`` as a bool, after refusing by name a ``strict`` that is no bool and a ``contract`` the library does not do:
    it adds the sums over samples of a gradient in one deterministic compensated order, ``"compensated"``."""
    if not isinstance(strict, bool):
        raise HawkError(f"{who}: strict= is True or False, got {strict!r}")
    if contract in ("auto", "ordered"):
        refuse_retired("reverse contract word", who=who, word=contract)
    if contract == "fixed":
        raise HawkError(
            f"{who}: contract='fixed' asks for the sums over samples in a plain fixed order; the library adds them in "
            "one deterministic compensated order (contract='compensated'), and strict=True refuses a gradient that is "
            "not reproducible instead of reporting it"
        )
    if contract != "compensated":
        raise HawkError(f"{who}: contract={contract!r} is not 'compensated'")
    return strict


def _difference(latest: dict, earlier: dict) -> dict:
    """The counters a run added: ``latest`` less ``earlier`` (both as :meth:`BoundPlan.counters` answers), a counter the
    unit lacks staying ``None``."""
    finished = (
        None
        if latest["finished"] is None
        else latest["finished"] - (earlier["finished"] or 0)
    )
    mix = tuple(
        value - (earlier["mix"][i] if i < len(earlier["mix"]) else 0)
        for i, value in enumerate(latest["mix"])
    )
    return {"finished": finished, "steps": latest["steps"], "mix": mix}


class Runner:
    """A loop that runs bound plans until every sample is done or ``max_steps`` is reached: what :func:`until_done` returns.

    The library owns the loop; the arrays stay the caller's memory, written in place. A counter array the caller bound
    (``finished_count``) receives what each :meth:`run` finished. A runner made with ``record=True`` keeps what the last run
    needs for :meth:`reverse`.
    """

    def __init__(
        self,
        plans: list[Plan],
        bounds: list[BoundPlan],
        max_steps: int,
        active: ActiveSet | None,
        *,
        layout: str | None = None,
        record: bool = False,
        window: int | None = None,
        memory_budget: int | None = None,
        steps_reverse: str = "per_step",
        events: str = "step",
        on_no_event: str = "raise",
        step_graphs=(),
        slot_fill: bool = False,
    ) -> None:
        """Make the library's runner over ``bounds``, the plans of one step in order, bound from ``plans``; ``layout`` is the
        call's, which a reverse reads its planes by; ``record``, ``window``, ``memory_budget``, ``steps_reverse``, ``events``,
        ``on_no_event`` and ``slot_fill`` are those of :func:`until_done`. ``step_graphs`` are pairs of a built
        :class:`~hawk.graph.Graph` and the count of plans it runs after, in the order written: the library runs each once per step at that place."""
        self._plans = plans
        self._bounds = bounds
        # the framework arrays bound: the door's stream waits for their pending writes before each run and reset
        self._producers = _place.foreign(
            array for bound in bounds for array in bound.views.values()
        )
        self._layout = layout
        self._door = bounds[0]._door
        if any(bound._door is not self._door for bound in bounds):
            raise HawkError(
                "Runner: the plans of one model run on one runtime, and their arrays are in more than one memory; "
                "bind them all in the same place"
            )
        self._counted = [{"finished": 0, "steps": None, "mix": ()} for _ in bounds]
        #: ``(name, branches)`` of the automatic dispatch group the library decides as the run goes, if the unit has one
        self._group = next(
            (
                (entry["name"], int(entry["K"]))
                for entry in bounds[0].kernel.declared.get("dispatch", ())
                if entry.get("strategy") == "auto"
            ),
            None,
        )
        options = {}
        if active is not None:
            options["every"] = active.every or 0
            if active.reorder is not None:
                options["flags"] = _aerie.EG_RUN_REORDER
                options["reorder_theta"] = float(active.reorder)
        if record:
            options["flags"] = options.get("flags", 0) | _aerie.EG_RUN_RECORD
        if slot_fill:
            options["flags"] = options.get("flags", 0) | _aerie.EG_RUN_SLOT_FILL
        refine = events == "refine"
        if refine:
            options["events"] = _EVENTS[events]
            options["on_no_event"] = _ON_NO_EVENT[on_no_event]
        options["window"] = window or 0
        options["memory_budget"] = memory_budget or 0
        options["steps_reverse"] = _STEPS_REVERSE[steps_reverse]
        #: the derived units a recording takes, held for as long as the runner lives
        self._derived = []
        if record or refine:
            kernel = bounds[
                0
            ].kernel  # the kernel on the runner's runtime: its target states the derived units' digests
            roles = kernel.derived_roles(steps_reverse, events, record)
            self._derived = kernel.derived_units(roles, events)
            if record:  # the twin keeps the window it was built with
                options["window"] = window or kernel.recorded_window(events)
            options["derived_roles"] = [role for role, _ in self._derived]
            options["derived_units"] = [unit for _, unit in self._derived]
        self._recorded = record
        self._refined = refine
        #: the graphs of the step, kept for as long as the library's runner names them
        self._step_graphs = [graph for graph, _ in step_graphs]
        if any(graph._door is not self._door for graph in self._step_graphs):
            raise HawkError(
                "Runner: the host steps and the plans of one model run on one runtime, and their arrays are in "
                "more than one memory; bind them all in the same place"
            )
        if step_graphs:
            options["steps"] = [(graph._graph, after) for graph, after in step_graphs]
        self._handle = _through_door(
            self._door.runner_new,
            [bound.handle for bound in bounds],
            max_steps,
            **options,
        )

    def _check_open(self, verb: str) -> None:
        """Refuse ``verb`` on a runner that was closed: the library's handle is freed."""
        if not self._handle.live:
            raise HawkError(f"Runner.{verb}: the runner is closed; make another")

    @property
    def outputs(self) -> tuple:
        """The names of the output arrays of the model, in order: what :func:`simulate` returns as its state."""
        return tuple(
            dict.fromkeys(
                name for bound in self._bounds for name in bound.kernel.output_names()
            )
        )

    @property
    def planes(self) -> NoReturn:
        """Refused by name: the arrays are :attr:`arrays`."""
        refuse_retired("planes attribute", owner="Runner")

    @property
    def arrays(self) -> dict:
        """The arrays bound, by name, as the caller gave them (an array made for an omitted one included)."""
        return {
            name: value
            for bound in reversed(self._bounds)
            for name, value in bound.arrays.items()
        }

    def run(self) -> RunReport:
        """Run until every sample is done or ``max_steps`` is reached and report what the library counted. A second run
        continues from where the first stopped; :meth:`reset` starts the batch over."""
        self._check_open("run")
        streams.apply(self._door)
        _place.order_behind(self._door, self._producers)
        started = time.perf_counter()
        report = _through_door(self._door.run, self._handle)
        _through_door(self._door.sync)
        wall = time.perf_counter() - started
        for i, bound in enumerate(self._bounds):
            latest = bound.counters()
            bound.settle_counters(_difference(latest, self._counted[i]))
            self._counted[i] = latest
        return RunReport(
            n=report["n"],
            finished=report["finished"],
            launches=report["launches"],
            steps=report["steps"],
            compactions=report["compactions"],
            reorders=report["reorders"],
            mapped=report["mapped"],
            done=bool(report["flags"] & _aerie.EG_REPORT_DONE),
            exact_steps=bool(report["flags"] & _aerie.EG_REPORT_EXACT_STEPS),
            wall_s=wall,
            build_s=report["build_s"],
            mode=report["mode"],
            slot_fill=report["slot_fill"]
            if report["flags"] & _aerie.EG_REPORT_SLOT_FILL
            else None,
            launches_by_k={
                1 << i: count
                for i, count in enumerate(report["launches_by_k"])
                if count
            },
            class_sorts=report["class_sorts"],
            dispatch=self._decided(report),
        )

    @staticmethod
    def _policy_word(policy: int) -> str:
        """The word of the library's policy number, as :attr:`RunReport.dispatch` states it."""
        if policy == _aerie.EG_DISPATCH_POLICY_SEGMENTED:
            return "segmented"
        if policy == _aerie.EG_DISPATCH_POLICY_UNPRICED:
            return "unpriced"
        return "switch"

    def _decided(self, report: dict) -> dict | None:
        """``{group: (policy, mix, gain, entries, leaves)}`` of the dispatch group the run decided or found unpriced, as
        :attr:`RunReport.dispatch` states it; ``None`` when the library reports no decision for the group."""
        if not report["flags"] & _aerie.EG_REPORT_DISPATCH:
            return None
        name, branches = self._group
        policy = self._policy_word(report["dispatch_policy"])
        return {
            name: (
                policy,
                tuple(report["dispatch_mix"][:branches]),
                report["dispatch_gain"],
                report["dispatch_entries"],
                report["dispatch_leaves"],
            )
        }

    def reset(self) -> None:
        """Put the loop back as the library made it: the done mask and the counters cleared, every sample live. The caller rewrites
        the state arrays it wants run again."""
        self._check_open("reset")
        streams.apply(self._door)
        _place.order_behind(self._door, self._producers)
        _through_door(self._door.runner_reset, self._handle)
        self._counted = [
            {"finished": 0, "steps": None, "mix": ()} for _ in self._bounds
        ]

    def figures(self) -> dict:
        """The library's figures of the loop as a dict: its ``mode``, the launch it resolved (``block``, ``chunk``, ``grid``;
        ``-1`` where the loop has none), and for a reverse its ``steps_reverse`` choice, ``reverse_passes`` and
        ``reverse_bitwise``. This is the one read-back of the loop's policy."""
        self._check_open("figures")
        return _through_door(self._door.runner_figures, self._handle)

    def t_stop(self):
        """The time each sample stopped at, located inside its stop step, as an array of the time array's type in the runner's
        memory: the last run's, of a runner made with ``events="refine"``."""
        return self._event_results(("t_stop",))[0]

    def event_status(self):
        """How each sample's stop was located, as an ``int8`` array in the runner's memory: ``1`` found inside its stop step, ``2``
        at the step's end, ``3`` no crossing in the stop step (a run that takes ``on_no_event="zero"`` keeps its stepped stop).
        The last run's, of a runner made with ``events="refine"``."""
        return self._event_results(("status",))[0]

    def _event_results(self, which: tuple) -> list:
        """The arrays the library writes for the last refined run, one per name of ``which`` (``"t_stop"``, ``"status"``)."""
        self._check_open("t_stop" if which == ("t_stop",) else "event_status")
        if not self._refined:
            raise HawkError(
                "Runner.t_stop and Runner.event_status read a refined run; make the runner with events='refine'"
            )
        template = self.arrays[self._bounds[0].kernel.sidecar["time_planes"]["plane"]]
        place = _place.Maker(self._door, _place.device_of(template), template)
        made = {
            "t_stop": place.like(template),
            "status": place.zeros(template.shape[-1:], "int8"),
        }
        wrapped = [
            _through_door(_place.wrap, self._door, made[name])
            for name in ("t_stop", "status")
        ]
        _through_door(self._door.run_events, self._handle, *wrapped)
        return [made[name] for name in which]

    def _place_like(self, array):
        """A copy of ``array`` in its own memory."""
        template = array
        place = _place.Maker(self._door, _place.device_of(template), template)
        made = place.like(template)
        from .collectives import copy

        copy(template, made)
        return made

    @property
    def pipeline(self):
        """The loop the library captured for this runner as a :class:`hawk.Graph` that can be launched again."""
        from .graph import Graph  # graph imports this module

        self._check_open("pipeline")
        return Graph.from_handle(
            self._door, _through_door(self._door.runner_graph, self._handle)
        )

    @property
    def record(self) -> RunRecord | None:
        """The :class:`RunRecord` of the last run of a runner made with ``record=True``, else ``None``."""
        return RunRecord(self) if self._recorded else None

    def reverse(self, cotangents: dict, *, strict: bool = False) -> Gradients:
        """The gradients of the last run, given the cotangents ``{state name: array}`` of the final state, as :class:`Gradients`.

        A cotangent has the layout of the state array it belongs to. The result maps each array the step's vjp differentiates
        with respect to (its ``wrt``) to its gradient: an array like the array for a per-sample array, in sample order, and a
        0-d array for a by-value parameter (see :class:`Gradients`). A runner that was not made with ``record=True``, or that has
        not run, is refused by the library by name. The report states, for each gradient, the library's one answer for the run:
        its sums over samples are the canonical compensated pair, so bitwise, in the passes it states; ``strict=True`` refuses
        the gradients of a run the library reports as not reproducing bitwise, by name, and returns none of them.
        """
        strict = check_reverse_options(strict, "compensated", "Runner.reverse")
        self._check_open("reverse")
        if not self._recorded:
            raise HawkError(
                "Runner.reverse: this runner records nothing; make it with record=True"
            )
        kernel = self._bounds[0].kernel
        events = "refine" if self._refined else "step"
        names = kernel.gradient_names(events)
        roles = {name: role for role, name in kernel.bind_spec}
        given = self.arrays
        unknown = sorted((set(cotangents) | set(names)) - set(roles))
        if unknown:
            raise HawkError(
                f"Runner.reverse: {unknown} are not arrays of the kernel {kernel.sidecar['kernel']!r}"
            )
        seeds = {
            name: kernel.plane_view(name, value, self._layout)
            for name, value in cotangents.items()
        }
        gradients, grad_views = {}, {}
        found = _place.place_of(given, "Runner.reverse")
        place = _place.Maker(self._door, *(found or (_place.HOST, None)))
        for name in names:
            if roles[name] == "uniform":
                grad_views[name], gradients[name] = _place.shared_gradient(
                    place, kernel.declared["arg_dtypes"][name]
                )
            else:
                gradients[name] = place.zeros(
                    tuple(describe(given[name]).shape),
                    kernel.declared["arg_dtypes"][name],
                )
                grad_views[name] = kernel.plane_view(
                    name, gradients[name], self._layout
                )
        door, sides = self._door, []
        for views in (seeds, grad_views):
            planes = [_through_door(_place.wrap, door, view) for view in views.values()]
            sides.append(([kernel.slot(name) for name in views], planes))
        _through_door(door.reverse, self._handle, *sides)
        figures = self.figures()
        bitwise = bool(figures["reverse_bitwise"])
        if strict and not bitwise:
            raise HawkError(
                "Runner.reverse: strict=True refuses a gradient the run does not "
                f"reproduce bitwise: {sorted(gradients)}"
            )
        return Gradients(
            gradients,
            GradientReport(
                dict.fromkeys(gradients, bitwise),
                max(int(figures["reverse_passes"]), 1),
            ),
        )

    def close(self) -> None:
        """Free the library's runner and plans at once; every later call on this runner is refused as closed. Closing twice
        is harmless."""
        if self._handle.live:
            _through_door(self._door.runner_free, self._handle)
        for bound in self._bounds:
            bound.close()

    def __enter__(self) -> Runner:
        """The runner, closed when the ``with`` block is left."""
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        """Close the runner; an exception raised in the block passes on."""
        self.close()


class RunRecord:
    """What the library keeps of a recorded runner's last run, the thing :func:`hawk.reverse` differentiates.

    ``runner`` is the :class:`Runner` it belongs to; reversing after the runner is closed is refused.
    """

    def __init__(self, runner: Runner) -> None:
        """Hold the runner the record belongs to."""
        self.runner = runner


def _items_of(model) -> list:
    """The items of ``model`` in order: an iterable (a list, a tuple, a generator) as its items, anything else as one item alone."""
    if isinstance(model, (Plan, Kernel, BoundHostStep, LoadedKernel)) or not hasattr(
        model, "__iter__"
    ):
        return [model]
    return list(model)


def _checked_items(model) -> list:
    """The items of ``model`` once each is of a kind a run takes: a plan, a kernel, a bound host step or a built graph. An
    unknown kind, an unbuilt graph, a loaded kernel and an empty model are refused by name."""
    from .graph import Graph  # graph imports this module

    items = _items_of(model)
    if not items:
        raise HawkError(
            "the model is empty; pass a plan, a kernel, a bound host step, a built graph, or an iterable of them"
        )
    for item in items:
        if isinstance(item, LoadedKernel):
            raise HawkError(
                "the model is a loaded kernel; plan it first (hawk.plan(loaded)) or pass the kernel itself"
            )
        if isinstance(item, Graph) and item._graph is None:
            raise HawkError(
                "the model holds a graph that is not built; build it first (g.build())"
            )
        if not isinstance(item, (Plan, Kernel, BoundHostStep, Graph)):
            raise HawkError(
                f"the model holds a {type(item).__name__}: a run takes plans, kernels, bound host steps "
                "(step(x=a, y=b)) and built graphs, alone or in an iterable"
            )
    return items


def _split_model(model) -> tuple:
    """``(groups, kernels)`` of ``model`` for a stepping run: the plans and kernels it runs as the step, and the host steps and
    graphs between them as ``(items, after)`` groups, ``after`` being the count of plans written before the group."""
    groups, kernels = [], []
    for item in _checked_items(model):
        if isinstance(item, (Plan, Kernel)):
            kernels.append(item)
        elif groups and groups[-1][1] == len(kernels):
            groups[-1][0].append(item)
        else:
            groups.append(([item], len(kernels)))
    if not kernels:
        raise HawkError(
            "the model has no plan or kernel: a stepping run needs one to count its steps"
        )
    return groups, kernels


def _plans_of(
    kernels: list,
    record: bool = False,
    window: int | None = None,
    refine: bool = False,
    dispatch=None,
) -> list[Plan]:
    """The plans of ``kernels`` in order: a :class:`~hawk.plans.Plan` as it is, a kernel deployed with the others in one
    bundle (recordable, with ``window`` steps, when ``record``; with the units of a refined run when ``refine``; with the
    ``dispatch`` of :func:`until_done`)."""
    unbuilt = [item for item in kernels if not isinstance(item, Plan)]
    options = {"refine": True} if refine else {}
    if dispatch is not None:
        options["dispatch"] = dispatch
    deployed = iter(
        deploy(unbuilt, record=record, window=window if record else None, **options)
        if unbuilt
        else ()
    )
    return [item if isinstance(item, Plan) else next(deployed) for item in kernels]


def _reads_active_set(kernel: Kernel) -> bool:
    """Whether ``kernel`` is built for an active set, whose index map the units of a segmented form cannot read."""
    return bool(kernel.kind.guard.active_set)


def _runner_dispatch(
    dispatch, kernels: list, *, record: bool, refine: bool, reorders: bool
):
    """The ``dispatch`` the runner's kernels are deployed with. ``None`` asks the library to re-decide an automatic dispatch group
    as the run goes (what a kernel with such a group does by default) wherever the library takes that: the model is one kernel of
    fixed steps per launch, not recorded, refined or reordered, and not built for an active set. Anywhere else it leaves the group as built,
    which runs fused. A stated ``dispatch`` is the caller's and goes as it is, except that a recorded run takes none: it runs
    every step fused."""
    if dispatch is not None:
        if record:
            raise HawkError(
                "record=True runs each step fused, so dispatch= cannot be combined with it; drop dispatch= to "
                "record this run"
            )
        return dispatch
    if (
        record
        or refine
        or reorders
        or len(kernels) != 1
        or not isinstance(kernels[0], Kernel)
        or kernels[0].steps == "auto"
        or _reads_active_set(kernels[0])
    ):
        return None
    step = kernels[0].step if kernels[0].step is not None else kernels[0]
    return (
        "auto"
        if any(group.strategy == "auto" for group in _ir.dispatch_groups(step.walk))
        else None
    )


def run_once(model, arrays: dict, n_samples: int | None, layout: str | None) -> None:
    """Run ``model`` once, in the order written, and wait: what :func:`hawk.run` does for anything but a loaded kernel. The
    plans and kernels are bound over the one namespace ``arrays``; the items are recorded into a graph and replayed once."""
    from .graph import Graph  # graph imports this module

    items = _checked_items(model)
    unbuilt = list(
        {id(item): item for item in items if isinstance(item, Kernel)}.values()
    )  # a kernel listed twice is built once
    deployed = dict(zip(map(id, unbuilt), _plans_of(unbuilt)))
    graph, bounds = Graph(), []
    try:
        for item in items:
            if isinstance(item, (Plan, Kernel)):
                plan = item if isinstance(item, Plan) else deployed[id(item)]
                names = plan._kernel_for(arrays).program.names
                item = plan.bound(
                    {k: v for k, v in arrays.items() if k in names},
                    n_samples=n_samples,
                    layout=layout,
                    keep=False,
                    outputs=True,
                )
                bounds.append(item)
            graph.add(item)
        graph.build().launch().synchronize()
    finally:
        graph.close()
        for bound in bounds:
            bound.close()


def _step_graphs(groups: list, record: bool, bounds: list[BoundPlan]) -> list:
    """One built graph per group of ``groups`` with the count of plans it runs after; recorded for the reverse when the run is.
    The graphs and the plans of the run are bound through one set of planes, so that steps and plans over one array share one
    plane and a reverse follows the array from one to the other."""
    from .graph import Graph  # graph imports this module

    graphs = []
    for items, _ in groups:
        graph = Graph(record=record)
        if graphs:
            graph._share_planes(graphs[0])
        for item in items:
            graph.add(item)
        graphs.append(graph)
    for bound in bounds:
        bound.join(graphs[0]._store)
    return [(graph.build(), after) for graph, (_, after) in zip(graphs, groups)]


def _bind_model(plans: list[Plan], planes: dict, n_samples, layout) -> list[BoundPlan]:
    """Bind every plan over the one namespace ``planes``: each takes the names it declares, and what an earlier plan made
    (an omitted mask or output) is the same array in the next."""
    unknown = sorted(
        set(planes)
        - set().union(*(plan._kernel_for(planes).program.names for plan in plans))
    )
    if unknown:
        raise HawkError(f"{unknown} are not arrays any plan of the model declares")
    namespace, bounds = dict(planes), []
    try:
        for plan in plans:
            names = plan._kernel_for(namespace).program.names
            bound = plan.bound(
                {name: value for name, value in namespace.items() if name in names},
                n_samples=n_samples,
                layout=layout,
                keep=False,
                outputs=True,
                running=True,
            )
            bounds.append(bound)
            namespace |= (
                bound.arrays
            )  # an array made for an omitted one is the same array in the next plan
    except BaseException:
        for bound in bounds:
            bound.close()
        raise
    return bounds


def _recording_options(record, window, memory_budget, steps_reverse) -> None:
    """Refuse an option of a recorded run that is not of its kind, by name."""
    if not isinstance(record, bool):
        raise HawkError(f"record= is True or False, got {record!r}")
    for name, value in (("window", window), ("memory_budget", memory_budget)):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 1
        ):
            raise HawkError(
                f"{name}= is a positive whole number or None (the library's choice), got {value!r}"
            )
    if steps_reverse not in _STEPS_REVERSE:
        raise HawkError(
            f"steps_reverse= is one of {sorted(_STEPS_REVERSE)}, got {steps_reverse!r}"
        )


def _event_options(events, on_no_event) -> None:
    """Refuse by name an ``events=`` or ``on_no_event=`` that is not a word the library takes, and ``on_no_event`` without
    ``events="refine"``, which has no crossing to miss."""
    if events not in _EVENTS:
        raise HawkError(f"events= is one of {sorted(_EVENTS)}, got {events!r}")
    if on_no_event not in _ON_NO_EVENT:
        raise HawkError(
            f"on_no_event= is one of {sorted(_ON_NO_EVENT)}, got {on_no_event!r}"
        )
    if on_no_event != "raise" and events != "refine":
        raise HawkError("on_no_event= applies to events='refine' only")


def until_done(
    model,
    *,
    max_steps: int,
    active: ActiveSet | None = None,
    n_samples: int | None = None,
    layout: str | None = None,
    record: bool = False,
    window: int | None = None,
    memory_budget: int | None = None,
    steps_reverse: str = "per_step",
    events: str = "step",
    on_no_event: str = "raise",
    dispatch=None,
    slot_fill: bool = False,
    **planes,
) -> Runner:
    """Bind ``model`` and make the loop that runs it until every sample is done; ``.run()`` of the result runs it.

    ``model`` is a plan, a kernel, a bound :func:`hawk.host_step` or a built :class:`hawk.Graph`, alone or in any iterable of them
    (a list, a tuple, a generator), run as one step in the order written (see the module): a host step or graph runs once per
    step at its place among the plans; a recorded run takes them ahead of the plans only. the arrays given by name are bound by
    the rules of :meth:`hawk.plans.Plan.bind`, except the finished counter and the active set, which the library makes; an
    omitted ``terminated`` mask starts all-false and an omitted output is made, zeroed. ``max_steps`` caps the steps a
    sample may take. ``active`` states the compaction of a kernel built under ``Guard(active_set=True)``.

    ``record=True`` keeps what :func:`hawk.reverse` needs of each run, for a model of one plan built recordable
    (``hawk.deploy(..., record=True)``; a kernel passed here is deployed so). ``window`` is the steps between kept states, which
    the build fixes: ``None`` is the window built, and another is refused by the library by name. ``memory_budget`` is the bytes
    the record may hold (``None``: the library's choice), over which the reverse runs the samples in passes; both are refused
    without ``record``. ``steps_reverse`` is ``"per_step"``, ``"fused"`` (one K-step unit for K steps, for a kernel taking a fixed
    K, built with window K) or ``"auto"`` (the library picks from the kernel's measured table).

    ``events="refine"`` locates each stop inside its stop step instead of at the step (for a kernel that declares
    ``time_step=`` and stops on a smooth crossing, built with ``hawk.deploy(..., record=True, refine=True)``; a kernel passed
    here is deployed so): the time array of a finished sample holds the located stop time, :meth:`Runner.t_stop` and :meth:`Runner.event_status` read it, and a
    recorded run reverses through it. ``on_no_event`` says what a sample with no crossing in its stop step does: ``"raise"`` refuses
    the run by name, ``"zero"`` keeps the stepped stop with no event sensitivity. The step must be one kernel, built with
    ``steps=1``.

    ``dispatch`` is what :func:`hawk.deploy` takes (``"switch"``, ``"segmented"``, ``"predicated"`` or a ``{group: strategy}``
    dict) for the automatic dispatch groups of a kernel the call deploys, and ``"auto"`` (or ``None``, the default) has the
    library re-decide such a group as the run goes: it starts from the live branch mix, runs the split form while that is
    predicted faster, and looks again every 16 steps (:attr:`RunReport.dispatch`). It does so for a model of one kernel built
    with a fixed step count per launch; for any other model ``None`` runs the group as built, fused, and ``"auto"`` is refused
    by the library by name. A recorded run takes no ``dispatch=``.

    ``slot_fill=True`` has the library count the share of launch slots that held a live sample, which :attr:`RunReport.slot_fill`
    then reports; the library takes it for a device loop of a kernel of automatic steps that is not recorded, and refuses any
    other by name.
    """
    _recording_options(record, window, memory_budget, steps_reverse)
    if not isinstance(slot_fill, bool):
        raise HawkError(f"slot_fill= is True or False, got {slot_fill!r}")
    _event_options(events, on_no_event)
    refine = events == "refine"
    if active is not None and (active.mask is not None or active.positions is not None):
        raise HawkError(
            "until_done: a runner makes its own active set; pass ActiveSet(every=, reorder=), or bind "
            "ActiveSet(mask=...).arrays(kernel) to a plain plan"
        )
    groups, kernels = _split_model(model)
    plans = _plans_of(
        kernels,
        record or refine,
        window,
        refine,
        _runner_dispatch(
            dispatch,
            kernels,
            record=record,
            refine=refine,
            reorders=active is not None and active.reorder is not None,
        ),
    )
    bounds = _bind_model(plans, planes, n_samples, layout)
    try:
        return Runner(
            plans,
            bounds,
            max_steps,
            active,
            layout=layout,
            record=record,
            window=window,
            memory_budget=memory_budget,
            steps_reverse=steps_reverse,
            events=events,
            on_no_event=on_no_event,
            step_graphs=_step_graphs(groups, record, bounds) if groups else (),
            slot_fill=slot_fill,
        )
    except BaseException:
        for bound in bounds:
            bound.close()
        raise


#: The names a result states itself; a state plane of one of them is reached through ``state``.
_RESULT_FIELDS = (
    "state",
    "report",
    "record",
    "history",
    "t_stop",
    "event_status",
    "n",
    "finished",
    "terminated",
    "done",
    "steps",
    "status",
    "wall_s",
)


@dataclass(frozen=True)
class SimResult:
    """What :func:`simulate` returns: the state arrays and the report of the run.

    A state array is an attribute of the result by its name (``result.x``) and an item of ``state``. ``finished`` samples
    of ``n``, ``terminated`` the per-sample mask of them (the ``terminated`` array you bound, or the one the run made), ``steps`` the loop ran, ``wall_s`` seconds; ``status`` is ``"done"``, or ``"max_steps"`` when the cap is
    reached first (a result, not an error). ``record`` is the :class:`RunRecord` of a run made with ``record=True``, else
    ``None``. ``history`` is, for a run made with ``history=``, the state arrays as ``(rows, ...)`` arrays by name: row 0 is
    the start and row ``i`` the state after ``i * stride`` steps; else ``None``. ``t_stop`` and ``event_status`` are, for a run
    made with ``events="refine"``, what :meth:`Runner.t_stop` and :meth:`Runner.event_status` read; else ``None``.
    """

    state: dict
    report: RunReport
    record: RunRecord | None = None
    history: dict | None = None
    t_stop: Any = None
    event_status: Any = None
    terminated: Any = None

    def __getattr__(self, name: str):
        """A state plane by its name."""
        try:
            return self.__dict__["state"][name]
        except KeyError:
            raise AttributeError(name) from None

    @property
    def n(self) -> int:
        """The samples run."""
        return self.report.n

    @property
    def finished(self) -> int:
        """The samples done at the end."""
        return self.report.finished

    @property
    def done(self) -> bool:
        """Whether every sample finished."""
        return self.report.done

    @property
    def steps(self) -> int:
        """The steps the loop ran."""
        return self.report.steps

    @property
    def status(self) -> str:
        """``"done"`` or ``"max_steps"``."""
        return "done" if self.report.done else "max_steps"

    @property
    def wall_s(self) -> float:
        """The seconds the run took."""
        return self.report.wall_s


def _history_stride(history, record, active, events) -> int:
    """``history`` as the row stride in steps (``0``: no history), refusing a stride that is no whole number of at least one
    and the options a loop of single-step runs cannot honour."""
    if history is False or history is None:
        return 0
    stride = 1 if history is True else history
    if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
        raise HawkError(
            f"history= is True or a step interval of at least 1, got {history!r}"
        )
    if (
        record
        or events != "step"
        or (active is not None and active.reorder is not None)
    ):
        raise HawkError(
            "history= runs one step per launch and keeps the state in place, so it cannot be combined with "
            "record=, events= or an active set that reorders"
        )
    return stride


def _run_history(runner: Runner, max_steps: int, stride: int) -> tuple[RunReport, dict]:
    """Run ``runner``, built to take one step per run, until it is done or ``max_steps`` are taken, copying the state planes
    after every ``stride``-th step into ``(rows, ...)`` arrays. A sample that finished keeps its state in the rows; once the
    run is over the rows left repeat the final state. The report is the last run's, with the steps and seconds summed."""
    import numpy as np

    bound = runner.arrays
    names = [name for name in runner.outputs if name in bound]
    rows = max_steps // stride + 1
    history = {}

    def keep(row: int) -> None:
        for name in names:
            current = np.asarray(to_numpy(bound[name]))
            history.setdefault(
                name, np.zeros((rows, *current.shape), dtype=current.dtype)
            )[row] = current

    keep(0)
    steps, wall = 0, 0.0
    while steps < max_steps:
        report = runner.run()
        steps += report.steps
        wall += report.wall_s
        if steps % stride == 0 and steps // stride < rows:
            keep(steps // stride)
        if report.done or not report.steps:
            break
    for row in range(steps // stride + 1, rows):
        keep(row)
    return replace(report, steps=steps, wall_s=wall), history


def simulate(
    model,
    *,
    max_steps: int,
    active: ActiveSet | None = None,
    n_samples: int | None = None,
    layout: str | None = None,
    record: bool = False,
    window: int | None = None,
    memory_budget: int | None = None,
    steps_reverse: str = "per_step",
    history: bool | int = False,
    events: str = "step",
    on_no_event: str = "raise",
    dispatch=None,
    **planes,
) -> SimResult:
    """Run ``model`` until every sample is done or ``max_steps`` is reached and return the state.

    The model, the arrays, ``active`` and the recording options are those of :func:`until_done`. The state is every output
    array of the model, the caller's own array where it bound one and a zeroed one where it left one out. With
    ``record=True`` the result's ``record`` goes to :func:`hawk.reverse` and keeps the library's runner alive until the
    result is collected.

    ``history=True`` (or a step interval ``k``) keeps the state after every step (every ``k``-th) in ``result.history``;
    the model then takes one step per launch (a kernel built with ``steps=1``), and the run is refused together with
    ``record=`` and a reordering active set. ``events="refine"`` locates each stop inside its stop step (see
    :func:`until_done`); the result's ``t_stop`` and ``event_status`` are then set.
    """
    stride = _history_stride(history, record, active, events)
    runner = until_done(
        model,
        max_steps=1 if stride else max_steps,
        active=active,
        n_samples=n_samples,
        layout=layout,
        record=record,
        window=window,
        memory_budget=memory_budget,
        steps_reverse=steps_reverse,
        events=events,
        on_no_event=on_no_event,
        dispatch=dispatch,
        **planes,
    )
    try:
        report, kept = (
            _run_history(runner, max_steps, stride) if stride else (runner.run(), None)
        )
        bound = runner.arrays
        state = {name: bound[name] for name in runner.outputs if name in bound}
        located = (
            (runner.t_stop(), runner.event_status())
            if events == "refine"
            else (None, None)
        )
    except BaseException:
        runner.close()
        raise
    clash = sorted(set(state) & set(_RESULT_FIELDS))
    if clash or not record:
        runner.close()
    if clash:
        raise HawkError(
            f"hawk.simulate: the arrays {clash} are names of the result; read them from the arrays you bound"
        )
    return SimResult(
        state=state,
        report=report,
        record=runner.record,
        history=kept,
        t_stop=located[0],
        event_status=located[1],
        terminated=bound["terminated"],
    )
