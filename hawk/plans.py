# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The verbs that plan, bind and launch a loaded host kernel, deploy a kernel, and move arrays in and out of it.

A :class:`Plan` is a loaded kernel (:func:`hawk.load`) under a stated structure and partitioning; nothing is decided here
about how it runs. Every run form ends in :meth:`Plan.bound`: :meth:`Plan.bind` returns the
:class:`~hawk.runtime.BoundPlan` to launch, :meth:`Plan.run` binds, launches once and returns the outputs, and calling the
plan (``plan(x, a=3)``, which a kernel's own call ``k(x, a=3)`` is) does so with the kernel's own signature. A plan
:func:`deploy` made keeps its kernel, so a per-sample input of a ``Grid`` kernel may be given broadcast: the plan builds, once
per pattern, the kernel's twin (:mod:`hawk._broadcast`) and binds the caller's buffer compact. The tiles, threads and
memory of a launch are the host library's.

Where a plan runs is where its arrays live. Every array crosses by the DLPack protocol, NumPy's and any other library's, host
memory or device memory alike, and the plan's runtime is that of the memory the arrays are in (:mod:`hawk._place`): the host
library's for host memory, the device library's for device memory, one launch never mixing the two. An output the caller
leaves out is made by that runtime and handed back by the same protocol: a NumPy array for host inputs, an array of the library the
caller's own arrays come from for device inputs. A launch over device memory is queued; the one-call forms (:meth:`Plan.run`,
calling the plan) wait before they return, and :meth:`~hawk.runtime.BoundPlan.launch` leaves it to :func:`synchronize`.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import NoReturn

import _aerie
import numpy as np

from . import _broadcast, _ir, _place, graph_builder, backends
from ._bind_checks import expand_records, sorted_check_asked
from ._plane_layout import is_ndarray
from .errors import BufferRequirementError, HawkError, refuse_moved_keywords
from .retired import RETIRED, refuse_retired
from .runtime import BoundPlan, LoadedKernel, load, _place_of_value, _through_door
from .targets import DEFAULT_TARGETS, runs_here
from .trace.kernel import Kernel, resolve_dispatch

# The calls and structures of this module are spelled at the top level (hawk.deploy, hawk.plan, hawk.zeros, ...): that is
# their one public path, so this module lists only what the top level does not.
__all__ = ["Plan"]


@dataclass(frozen=True)
class Structure:
    """How a plan launches its partitions: a marker the caller names, never a decision about hardware.

    ``code`` is the runtime's structure code.
    """

    name: str
    code: int

    def __repr__(self) -> str:
        return f"hawk.{self.name}"


#: The host library's team of workers over contiguous tiles of the range.
HostTeam = Structure("HostTeam", _aerie.EG_STRUCTURE_HOST_TEAM)
#: One serial call per partition: the reference every other structure is judged against.
HostSerial = Structure("HostSerial", _aerie.EG_STRUCTURE_HOST_SERIAL)
#: One device launch per partition, through the device library's runtime.
DeviceKernel = Structure("DeviceKernel", _aerie.EG_STRUCTURE_DEVICE)


@dataclass(frozen=True)
class Partition:
    """The samples ``[base, base + count)`` of a range of ``n_samples``.

    For a kernel that computes several samples per thread the positions are threads, and for a kernel that reads an index set
    they are positions of the set; the host library says which and refuses a partition outside the range.
    """

    base: int
    count: int
    n_samples: int

    @classmethod
    def whole(cls, n_samples: int) -> Partition:
        """The one partition that covers all ``n_samples``."""
        return cls(0, n_samples, n_samples)


@dataclass(frozen=True)
class PlaceProgram:
    """What a plan's bind needs of one place, resolved at the first bind through it: the runtime that serves the memory, the
    structure code a launch there runs under, the maker of the host's memory (a device's maker holds the call's array,
    so it is made per call) and the kernel that talks to that runtime: every slot, unit and
    stage a bind there reads is that kernel's, as the target the runtime serves describes the unit."""

    door: object
    structure: int
    maker: _place.Maker
    kernel: LoadedKernel


@dataclass(frozen=True)
class _Deployed:
    """What a plan built by :func:`deploy` keeps of its build: the traced ``kernel``, the ``settings`` it was deployed with
    (which its twins are deployed with) and the ``bundle`` digest that names its unit to a derivative of it."""

    kernel: Kernel
    settings: dict
    bundle: str


class Plan:
    """A loaded kernel under a structure and a partitioning: what :func:`plan` and :func:`deploy` return.

    The sample count belongs to the arrays, so the library's plan is made at :meth:`bind`, once the count is known.
    """

    def __init__(self, kernel: LoadedKernel, structure: Structure, npartitions: int | None,
                 partitions: tuple | None, *, deployed: _Deployed | None = None, forced: bool = False) -> None:
        """Keep the stated structure and partitioning; ``npartitions`` and ``partitions`` are never both given. ``deployed``
        is set by :func:`deploy` only: a plan over a loaded artifact has no source kernel. ``forced`` is set by :meth:`on`:
        the structure is the caller's whatever memory the arrays are in."""
        self.kernel = kernel
        self.structure = structure
        self.npartitions = npartitions
        self.partitions = partitions
        self._deployed = deployed
        self._forced = forced
        self._twins: dict = {}
        #: ``{shapes of a call: its broadcast classification}`` of the calls this plan routed (:func:`~hawk._broadcast.routed`)
        self._routes: dict = {}
        self._twin_locks: dict = {}
        self._lock = threading.Lock()
        #: ``{device: PlaceProgram}`` of each place a bind has gone through
        self._places: dict = {}

    def _ranges(self, n_samples: int, span: tuple | None = None) -> dict:
        """The partitioning in the host library's words for a plan over ``n_samples``: its ``part_base`` and
        ``part_count``, its ``split_evenly``, or nothing (the whole range). ``span`` is ``(base, count)`` of one launch over
        part of the range, which replaces the plan's own partitioning."""
        if span is not None:
            base, count = span
            if self._is_partial(n_samples, span):
                return {"part_base": [base], "part_count": [n_samples - base if count is None else count]}
            return {}
        if self.partitions is not None:
            wrong = {p.n_samples for p in self.partitions if p.n_samples != n_samples}
            if wrong:
                raise HawkError(f"{self.kernel.path.name}: the partitions are over n_samples={sorted(wrong)[0]}, "
                                f"the arrays hold {n_samples}")
            return {"part_base": [p.base for p in self.partitions], "part_count": [p.count for p in self.partitions]}
        return {} if self.npartitions is None else {"split_evenly": self.npartitions}

    def _is_partial(self, n_samples: int, span: tuple | None = None) -> bool:
        """Whether a launch covers less than the whole range in one piece."""
        if span is not None:
            base, count = span
            return base != 0 or count not in (None, n_samples)
        if self.partitions is not None:
            return [(p.base, p.count) for p in self.partitions] != [(0, n_samples)]
        return self.npartitions not in (None, 1)

    def _twin(self, patterns: dict) -> Plan:
        """The plan of the kernel's twin for ``patterns`` (:mod:`hawk._broadcast`), deployed with this plan's settings on the
        first use of the pattern and kept; a repeat compiles nothing, the build being cached on disk."""
        key = tuple(sorted(patterns.items()))
        with self._twin_lock(key):
            held = self._twins.get(key)
            if held is None:
                twin = _broadcast.twin(self._deployed.kernel, patterns)
                held = self._twins[key] = self._as_forced(deploy(twin, **self._deployed.settings))
        return held

    def _twin_lock(self, key) -> threading.Lock:
        """The lock of the twin ``key``: a build holds only its own, so twins of different keys build side by side."""
        with self._lock:
            return self._twin_locks.setdefault(key, threading.Lock())

    def _as_forced(self, built: Plan) -> Plan:
        """``built``, a plan this one's build settings made, under the structure this plan was forced to when it was."""
        return built.on(self.structure) if self._forced else built

    def on(self, structure: Structure) -> Plan:
        """This plan with its structure fixed to ``structure`` (:data:`HostTeam`, :data:`HostSerial` or :data:`DeviceKernel`),
        keeping what :func:`deploy` built it with: its call signature, broadcast inputs and build settings. Without it a
        deployed plan runs under :data:`HostTeam` over host arrays and :data:`DeviceKernel` over device arrays; a forced one
        runs under ``structure`` and the library refuses arrays in memory that structure cannot take, by its reason."""
        if not isinstance(structure, Structure):
            raise HawkError(f"structure={structure!r} is none of hawk.HostTeam, hawk.HostSerial, hawk.DeviceKernel")
        return Plan(self.kernel, structure, self.npartitions, self.partitions, deployed=self._deployed, forced=True)

    def _reversible(self) -> Plan:
        """This plan when it carries the vjp of its kernel or has no kernel to take it from, else the plan of the same kernel built
        with it, made on the first use and kept: what a graph kept for :func:`hawk.reverse` launches."""
        deployed = self._deployed
        if deployed is None or deployed.settings["reverse"] or deployed.settings["record"]:
            return self
        with self._twin_lock("reverse"):
            held = self._twins.get("reverse")
            if held is None:
                held = self._twins["reverse"] = self._as_forced(
                    deploy(deployed.kernel, **{**deployed.settings, "reverse": True}))
        return held

    def _reads_first(self, kernel: LoadedKernel) -> frozenset[str]:
        """The names of the arrays the user's step reads before it writes: a deployed plan's traced kernel states them, a loaded
        plan's record does, as ``kernel`` (this plan's kernel on the runtime of the call) reads it: the mutables it marks as
        updated from their previous value."""
        if self._deployed is not None:
            return self._deployed.kernel.reads_first
        return frozenset(m["name"] for m in kernel.declared.get("mutables") or () if m.get("prior"))

    def _device_of(self, planes: dict, asked: _place.Asked) -> tuple | None:
        """The place that decides the call's runtime for the program, and with it the kernel every read of the call goes
        through (:meth:`_place_at`): the first array that is no NumPy array, asked once, else the host. A NumPy array is host
        memory by NumPy's own statement, so it never stands for an array not asked. ``None`` when a NumPy array is beside
        another place: the general path asks every array and refuses the call by name (:meth:`_place`)."""
        first, numpy = None, False
        for value in planes.values():
            if type(value) is np.ndarray:
                numpy = True
            elif first is None:
                first = _place_of_value(value, np.ndarray, asked)
        if first is None:
            return _place.HOST
        return None if numpy and first != _place.HOST else first

    def _kernel_for(self, planes: dict) -> LoadedKernel:
        """This plan's kernel on the runtime of the memory ``planes`` live in."""
        return self._place_at(self._place(planes).device).kernel

    def bound(self, planes: dict, *, n_samples: int | None = None, layout: str | None = None, keep: bool,
              outputs: bool = False, running: bool = False, span: tuple | None = None,
              asked: _place.Asked | None = None) -> BoundPlan:
        """Check the arrays given and bind them: the one path every run form takes (:meth:`bind`, :meth:`run`, a call of the plan,
        :func:`hawk.run`, a runner's bind).

        A plan from :func:`deploy` first classifies the read-only per-sample inputs by shape: when one is given broadcast the
        arrays bind to that pattern's twin, compact. The checks are those of :meth:`~hawk.runtime.LoadedKernel.arguments`
        (``keep``, ``outputs`` and ``running`` as there); ``span=(base, count)`` launches over part of the range.
        ``asked`` is the table of what the caller's arrays answered (:class:`~hawk._place.Asked`), when the caller asked
        already: each array is asked its device and described once for the whole bind.
        """
        asked = _place.Asked() if asked is None else asked
        device = self._device_of(planes, asked)
        if (device is not None and layout is None and not running and graph_builder.current() is None
                and self._place_at(device).kernel.program.general is None):
            bound = self._by_program(planes, n_samples, keep, outputs, span, asked, device)
            if bound is not None:
                return bound
        name = self.kernel.surface["kernel"]
        planes = expand_records(self.kernel.surface, planes, name)  # records are of the caller surface
        place = self._place(planes, asked)
        kernel = self._place_at(place.device).kernel  # every read of the call is the target's of that runtime
        for read_first in sorted(self._reads_first(kernel)):     # a plane made here starts at zero: not one the kernel reads first
            if read_first not in planes:
                written = name if self._deployed is None else (self._deployed.kernel.step or self._deployed.kernel).name
                raise HawkError(f"{written}(): {read_first!r} is updated from its previous value, so it needs an initial "
                                f"value: pass {read_first}=...")
        recorder = graph_builder.current()
        if recorder is not None and recorder.reverse and self._reversible() is not self:
            return self._reversible().bound(planes, n_samples=n_samples, layout=layout, keep=keep, outputs=outputs,
                                            running=running, span=span)
        deployed = self._deployed
        # the checks and the wrap export the caller's arrays: their device made current once, each export finds it current
        with place.card_current():
            plan, patterns, shown = self, {}, None
            if deployed is not None:
                patterns, shown, planes = _broadcast.routed(
                    deployed.kernel, planes, deployed.kernel.name, make=place
                )
                if patterns:
                    plan = self._twin(patterns)
                    kernel = plan._place_at(place.device).kernel
                    # a derivative linear in an input does not take it
                    taken = {name for _role, name in kernel.arg_spec}
                    planes = {
                        name: value
                        for name, value in planes.items()
                        if name in taken or name not in patterns
                    }
            arguments = kernel.arguments(
                planes,
                n_samples,
                layout,
                keep=keep,
                make=place,
                outputs=outputs,
                running=running,
                shown=shown,
                asked=asked,
            )
            n = arguments.n_samples
            kernel.refuse_partial_stages(plan._is_partial(n, span))
            route = None if deployed is None else (deployed.kernel, patterns)
            return BoundPlan(
                kernel,
                arguments,
                plan._structure_code(place.device),
                plan._ranges(n, span),
                place=place,
                n_samples=n_samples,
                layout=layout,
                broadcast=route,
                settings=None if deployed is None else deployed.settings,
                store=None if recorder is None else recorder.store(place.door),
            )

    def _by_program(self, planes: dict, n_samples: int | None, keep: bool, outputs: bool, span: tuple | None,
                    asked: _place.Asked, device: tuple) -> BoundPlan | None:
        """Bind ``planes`` by the kernel's program (:class:`~hawk.runtime.KernelProgram`), or, for a plan :func:`deploy` made of
        a kernel with a ``Grid`` given an input broadcast, by the program of the twin plan of its pattern
        (:func:`~hawk._broadcast.routed`) over the compact planes. ``None`` when the call leaves the program or the runtime
        refuses it: the general path then checks the call and words the refusal, the runtime's own sentence when hawk's checks
        accept what the runtime refuses. ``device`` is the place of the call's arrays."""
        deployed = self._deployed
        samples = self._place_at(device).kernel.program.samples
        if deployed is None or samples is None or samples.axes is None:
            route = None if deployed is None else (deployed.kernel, {})
            return self._program_bound(planes, planes, n_samples, keep, outputs, span, asked, route, device)
        try:
            patterns, shown, planes = _broadcast.routed(deployed.kernel, planes, deployed.kernel.name, self._routes,
                                                         self._place_at(device).maker)
        except HawkError:
            return None
        if not patterns:
            return self._program_bound(planes, planes, n_samples, keep, outputs, span, asked, (deployed.kernel, {}), device)
        twin = self._twin(patterns)
        twin_kernel = twin._place_at(device).kernel
        if twin_kernel.program.general is not None:
            return None
        taken = {name for _role, name in twin_kernel.arg_spec}  # a derivative linear in an input does not take it
        planes = {name: value for name, value in planes.items() if name in taken or name not in patterns}
        return twin._program_bound(planes, shown, n_samples, keep, outputs, span, asked, (deployed.kernel, patterns),
                                   device, deployed.settings)

    def _program_bound(self, planes: dict, given: dict, n_samples: int | None, keep: bool, outputs: bool,
                       span: tuple | None, asked: _place.Asked, broadcast: tuple | None, device: tuple,
                       settings: dict | None = None) -> BoundPlan | None:
        """Bind ``planes`` by this plan's kernel's program: its records expanded, its samples settled (the records and samples
        steps), one walk over the kernel's slots views each array (:meth:`~hawk.runtime.LoadedKernel.program_call`), the
        steps of the kernel's features run when it has any or a plane is left out, and the plan is made with the arrays bound
        in one runtime call, which checks them and reads the sample count they state. ``given`` is what the plan reports as the
        caller's arrays, ``broadcast`` the ``(kernel, patterns)`` the call was routed by (:class:`~hawk.runtime.BoundPlan`),
        ``settings`` those of the deployment it came from, when not this plan's own. Every read is of this plan's kernel on the
        runtime of ``device``, the place of the call's arrays. ``None`` when the call leaves the program or the runtime
        refuses it."""
        kernel = self._place_at(device).kernel
        program = kernel.program
        if program.sorted_inputs and sorted_check_asked():
            return None  # the order check is hawk's alone: the general path makes it
        if not self._reads_first(kernel) <= planes.keys():
            return None
        if settings is None and self._deployed is not None:
            settings = self._deployed.settings
        stated = (n_samples, None)
        try:
            if program.records:
                planes = expand_records(kernel.declared, planes, kernel.declared.get("kernel", "?"))
                given = planes if broadcast is None or not broadcast[1] else given
            extents = {}
            if program.samples is not None:
                sample = kernel.program_samples(planes, n_samples)
                if sample is None:
                    return None
                planes, n_samples, extents = sample
                given = {name: value for name, value in given.items() if name not in extents}
            call = kernel.program_call(planes, n_samples, asked, device)
            if call is None:
                return None
            place = self._place_at(call.device)
            if place.kernel is not kernel:  # the walk found the arrays elsewhere: the general path words the call
                return None
            whole = span is None and self.partitions is None and self.npartitions is None
            if call.n is None and not (whole and call.complete):  # a step or a range needs the count before the door call
                n = kernel.program_count(call)
                if n is None:
                    return None
                call = call._replace(n=n, votes=[])
            if place.kernel.in_stages and not whole and self._is_partial(call.n, span):
                return None  # a launch over part of the range of a kernel in stages: the general path refuses it by name
            ranges = {} if whole else self._ranges(call.n, span)
            kept = (stated, extents, broadcast, settings)
            if call.like is None and call.complete:  # host memory, nothing to make: no device to make current
                return BoundPlan.of_program(kernel, call, given, place.maker, place.structure,
                                            ranges, kept)
            make = place.maker if call.like is None else _place.Maker(place.door, call.device, call.like)
            with make.card_current():
                if not call.complete:
                    stepped = kernel.program_steps(call, planes, given, keep=keep, outputs=outputs, make=make)
                    if stepped is None:
                        return None
                    call, given = stepped
                return BoundPlan.of_program(kernel, call, given, make, place.structure,
                                            ranges, kept)
        except HawkError:
            return None

    def _place_at(self, device: tuple) -> PlaceProgram:
        """What a bind through the place ``device`` needs, resolved at its first bind: its runtime, the structure code, the
        host's maker and this plan's kernel on that runtime. The one place a plan's kernel for a call is decided."""
        place = self._places.get(device)
        if place is None:
            door = _through_door(_place.door_of, device)
            place = self._places[device] = PlaceProgram(door, self._structure_code(device), _place.Maker(door, device, None),
                                                        self.kernel._on_runtime(door))
        return place

    def _place(self, planes: dict, asked: _place.Asked | None = None) -> _place.Maker:
        """The maker, and with it the runtime, of the memory ``planes`` live in: the host's when none is an array. Planes in two
        places are refused by name. ``asked``: the bind's table of what its arrays answer (:class:`~hawk._place.Asked`)."""
        device, like = _place.place_of(planes, self.kernel.path.name, asked) or (_place.HOST, None)
        place = self._place_at(device)
        return place.maker if like is None or is_ndarray(like) else _place.Maker(place.door, device, like)

    def _structure_code(self, device: tuple) -> int:
        """The runtime's structure code of a launch over memory on ``device``: the plan's own, which a plan from :func:`deploy`
        replaces by the device structure when its planes are in device memory."""
        deployed_over_device = self._deployed is not None and device != _place.HOST and not self._forced
        return DeviceKernel.code if deployed_over_device else self.structure.code

    def bind(self, /, *, n_samples: int | None = None, layout: str | None = None, capacity: int | None = None,
             **planes) -> BoundPlan:
        """Bind the caller's own arrays by name and return the :class:`~hawk.runtime.BoundPlan` to launch.

        A bind never makes an array (a direct call, ``plan(...)``, makes an output it is not given). The checks are those of
        :func:`hawk.run`, which every argument failing at once is named in one refusal; the arrays are
        the caller's memory, written in place, and an ``Index`` array of another width than the kernel declares is refused
        because a copy would go stale. A plan from :func:`deploy` takes a read-only per-sample input of a ``Grid`` kernel
        broadcast (a scalar, axes of size 1, fewer axes) as the caller's own buffer, never copied; a plan made from a loaded
        artifact refuses the shape by name. ``n_samples`` (default: the count every per-sample array agrees on) and
        ``layout`` are as in :func:`hawk.run`. ``self`` is positional-only so an array may be named ``self``.

        ``capacity=n`` is for a kernel built with ``IndexSet(prefix=True)``: the arrays hold ``n`` samples, the plan is made at
        ``n``, and the library makes the one-element count array, set to ``n``, instead of you binding it.
        :meth:`~hawk.runtime.BoundPlan.set_count` then runs any count up to ``n`` with this one bind. A kernel without a prefix
        index set refuses it, and so does a bind that also names the count array or a different ``n_samples``.
        """
        if capacity is not None:
            planes = self._with_count_plane(planes, capacity, n_samples)
            n_samples = capacity
        return self.bound(planes, n_samples=n_samples, layout=layout, keep=True)

    def _with_count_plane(self, planes: dict, capacity: int, n_samples: int | None) -> dict:
        """``planes`` and the count plane of the kernel's prefix index set, one ``uint32`` cell holding ``capacity``, in the
        memory of ``planes``. Refuses, by name, a kernel without a prefix index set and a bind that states the count itself."""
        import numpy as np

        name = self.kernel.path.name
        spec = (self._kernel_for(planes).declared.get("launch") or {}).get("index_set")
        if not spec or not spec.get("prefix"):
            raise HawkError(f"{name}: capacity= is for a kernel built with IndexSet(prefix=True)")
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 0:
            raise HawkError(f"{name}: capacity= takes a whole number of samples, got {capacity!r}")
        if spec["count"] in planes:
            raise HawkError(f"{name}: capacity= makes the count array {spec['count']!r}; do not bind it as well")
        if n_samples is not None and n_samples != capacity:
            raise HawkError(f"{name}: capacity={capacity} is the plan's sample count, but n_samples={n_samples}")
        return {**planes, spec["count"]: self._place(planes).copy_of(np.array([capacity], dtype=np.uint32))}

    def _outputs(self, planes: dict, n_samples: int | None, layout: str | None) -> dict:
        """Bind ``planes``, launch once and return the outputs by name: the planes the kernel's sinks are, the ones the caller
        left out made, zeroed, in the shape and dtype the kernel declares. Inside a graph builder the launch is recorded into
        the graph instead, and the outputs are the arrays the recorded launches write."""
        bound = self.bound(planes, n_samples=n_samples, layout=layout, keep=False, outputs=True)
        recorder = graph_builder.current()
        if recorder is not None:                  # inside a builder a call is recorded, and the graph keeps the plan
            recorder.record(bound, self.kernel.surface["kernel"])
            planes = bound.arrays
            return {name: planes[name] for name in bound.kernel.program.outputs if name in planes}
        try:
            bound.launch()
            bound.wait()
            planes = bound.arrays
            return {name: planes[name] for name in bound.kernel.program.outputs if name in planes}
        finally:
            bound.close()

    @property
    def run(self) -> NoReturn:
        """Refused by name: a plan runs as a call, ``plan(...)``."""
        refuse_retired("Plan.run")

    def __call__(self, /, *args, n_samples: int | None = None, layout: str | None = None, **planes):
        """Run the kernel once where the arrays live and return its outputs; one convention for every plan.

        The arrays are named by plane (``plan(x=x, a=3)``) and a runtime extent by its label; ``n_samples`` and ``layout`` are
        as in :meth:`bind`. A plan from :func:`deploy` has the kernel's signature, so it also takes the planes by position, in
        the order the kernel declares them (a ``Grid`` declaration is no plane), and returns what the kernel body returns,
        sample-shaped. A plan made from a loaded artifact carries no signature: it takes its planes by name only. A kernel
        that returns nothing gives its one output plane, or a ``dict`` of its outputs by name, or ``None`` with none.

        A call makes an output it is not given (a bind never does: it writes into your own arrays). An output left out is made, zeroed, in the shape and dtype the kernel declares (a plane whose length only the caller
        knows is refused: bind it; so is an in-out plane the kernel reads before it writes, which needs its initial value); an
        output given is written in place and returned as given. Inputs bind as in :meth:`bind`, broadcast included for a plan
        from :func:`deploy`. :func:`hawk.to_numpy` of the result gives NumPy arrays.
        """
        deployed = self._deployed
        if deployed is None and args:
            raise HawkError(f"{self.kernel.path.name}: this plan was made from a loaded artifact, which carries no call "
                            "signature; pass its arrays by name, plan(x=..., y=...)")
        if deployed is not None:
            planes = self._named(deployed.kernel, args, planes)
        outputs = self._outputs(planes, n_samples, layout)
        tree = deployed.kernel.returns if deployed is not None else None
        if tree is not None:
            return _filled(tree, outputs)
        return next(iter(outputs.values())) if len(outputs) == 1 else (outputs or None)

    def _named(self, kernel: Kernel, args: tuple, kwargs: dict) -> dict:
        """``{plane: value}`` of a call ``kernel(*args, **kwargs)``: ``args`` in the order the kernel declares its planes."""
        order = [name for name, declared in kernel.arrays.items() if not getattr(declared, "grid", None)]
        if len(args) > len(order):
            raise HawkError(f"{kernel.name}(): {len(args)} positional arguments, but the kernel declares "
                            f"{len(order)} arrays{'; pass them by name' if not order else ''}")
        given = dict(zip(order, args))
        twice = sorted(given.keys() & kwargs.keys())
        if twice:
            raise HawkError(f"{kernel.name}(): argument {twice[0]!r} is given both by position and by name")
        planes = {**given, **kwargs}
        return planes


def _filled(tree, outputs: dict):
    """``tree`` (nested tuples, lists and dicts of plane names, or one name) with each name replaced by its output."""
    if isinstance(tree, str):
        return outputs[tree]
    if isinstance(tree, dict):
        return {key: _filled(value, outputs) for key, value in tree.items()}
    return type(tree)(_filled(value, outputs) for value in tree)


def plan(loaded: LoadedKernel, structure: Structure = HostTeam, *, npartitions: int | None = None,
         partitions=None) -> Plan:
    """Plan a loaded kernel (:func:`hawk.load`) under ``structure``: :data:`HostTeam` (default), :data:`HostSerial` or, over
    arrays in device memory, :data:`DeviceKernel`; the runtime refuses a structure that does not fit the memory.

    ``npartitions=k`` splits the range evenly into ``k`` partitions; ``partitions`` states them as
    :class:`Partition` values instead (never both). Neither: the whole range, one partition.
    """
    if isinstance(loaded, Plan):
        raise HawkError("hawk.plan takes a loaded kernel (hawk.load); a plan, deployed or not, already carries its structure")
    if not isinstance(loaded, LoadedKernel):
        raise HawkError(f"hawk.plan takes a loaded kernel (hawk.load), got {type(loaded).__name__}")
    if not isinstance(structure, Structure):
        raise HawkError(f"structure={structure!r} is none of hawk.HostTeam, hawk.HostSerial, hawk.DeviceKernel")
    if npartitions is not None and partitions is not None:
        raise HawkError("npartitions= and partitions= are two ways to partition the range; give one")
    if npartitions is not None and (not isinstance(npartitions, int) or npartitions < 1):
        raise HawkError(f"npartitions must be a positive integer, got {npartitions!r}")
    if partitions is not None:
        partitions = tuple(partitions)
        if not partitions or not all(isinstance(p, Partition) for p in partitions):
            raise HawkError("partitions= is a non-empty sequence of hawk.Partition(base, count, n_samples)")
    return Plan(loaded, structure, npartitions, partitions)


def deploy(kernels, *, targets=None, precision="float64", cache_dir=None, record: bool = False,
           window: int | None = None, reverse: bool = False, dispatch: str | None = None, options=None, refine: bool = False,
           **moved):
    """Build one kernel, or a list or tuple of them as one build, and return a :class:`Plan` for a kernel, or a tuple of plans
    in the list's order: the result has the shape of the input. Anything else is refused by name, as :func:`hawk.build`
    refuses it. A derivative deployed without its primal is built alone, keeping its record (its primal's name, no unit).

    A repeat deploy of an unchanged kernel compiles nothing (the build is cached under ``cache_dir``, default
    :func:`hawk.artifact.default_cache_dir`). ``targets`` defaults to every target whose backend says it runs on this machine; a
    stated target (or list) is exactly those, and one that does not run here is refused with its backend's reason.
    ``precision`` is ``"float64"``, ``"float32"`` (or any NumPy spelling of them, ``np.float32``, ``"f4"``) or, for a device
    target, ``"emulated"``. The plan takes no ``structure=``: it
    runs under :data:`HostTeam` over arrays in host memory and :data:`DeviceKernel` over arrays in device memory; :func:`plan`
    over a loaded kernel is the call that states one. The plan keeps the kernel and these settings: calling it runs the kernel (``k(...)`` is ``deploy(k)(...)``), and a per-sample input given
    broadcast builds the kernel's twin for that shape, once, with the same settings.

    ``record=True`` builds every kernel recordable (:func:`hawk.until_done`, :func:`hawk.reverse`): in the same library as the
    taping twin that keeps ``window`` steps (default 16) and the vjp of its step. A recorded run takes that window, so it is
    built in; ``window`` without ``record`` is refused.

    ``reverse=True`` builds every kernel with its vjp in the same library, which :func:`hawk.reverse` needs for a launch of the
    kernel in a graph kept with ``record=True``; a kernel called inside a builder of such a graph is deployed so on its own.
    It is not combined with ``record``. ``refine=True`` (with ``record``) also builds the units of a run with
    ``events="refine"`` (:func:`hawk.until_done`) for a kernel declaring ``time_step=`` and a smooth stop rule.

    ``dispatch`` (``"switch"``, ``"segmented"`` or ``"predicated"``) is the strategy of every dispatch group a kernel left
    ``"auto"``; a group whose author stated a strategy keeps it, and a kernel with no automatic group is refused. A
    ``{group: strategy}`` dict states them per group. ``"auto"`` (alone or as a group's value) leaves the group automatic and
    builds the units of its segmented form beside the fused unit, so that a runner (:func:`hawk.until_done`,
    :func:`hawk.simulate`) can choose between them as the run goes; the plan alone runs fused. ``None`` leaves the kernels as
    they are. A kernel whose group is segmented builds as one unit per branch and one for the sweep; its
    plan is that of the group, loaded through the branch unit the build's own records name first.

    ``options`` are the target options of the build entries (``{"<target id>.<key>": value}``, :mod:`hawk.options`), handed as
    given to the backend that serves each target: the place to state what a build is made for when that is not this machine
    (the architecture of the device the published library will run on, say). They are part of what names the build.
    """
    from .artifact import default_cache_dir
    from .artifact.build import _kernels_of, build_bundle, precision_word
    from .build_settings import BuildSettings

    refuse_moved_keywords("hawk.deploy", moved, {"scalar_type": RETIRED["precision keyword"]})
    precision = precision_word(precision, "hawk.deploy")
    one = isinstance(kernels, Kernel)
    kernels = _kernels_of(kernels, "hawk.deploy")
    asks = dispatch == "auto" or (isinstance(dispatch, dict) and "auto" in dispatch.values())
    if dispatch is not None:
        _check_dispatch(kernels, dispatch)
        kernels = [_with_dispatch(kernel, dispatch) for kernel in kernels]
    ids = _targets_here(targets)
    settings = {"targets": ids, "precision": precision, "cache_dir": cache_dir, "record": record, "window": window,
                "reverse": reverse, "options": options, "refine": refine,
                "dispatch": "auto" if asks else None}
    if len(kernels) > 1 and any(_has_segmented_group(kernel) for kernel in kernels):
        # the units of a segmented group are told apart by their own records, which is a bundle of one kernel
        return tuple(deploy(kernel, **settings) for kernel in kernels)
    root = Path(cache_dir) if cache_dir else default_cache_dir()
    if window is not None and not record:
        raise HawkError("deploy: window= is the steps a recorded run keeps, so it goes with record=True")
    if refine and not record:
        raise HawkError("deploy: refine= builds the units of a refined run beside a recorded one, so it goes with record=True")
    build_settings = BuildSettings(auto_segmented_set=True if asks else None)
    bundle = build_bundle(kernels, precision=precision, targets=ids, cache_dir=cache_dir, settings=build_settings, record=record, window=window,
                          reverse=reverse, options=options, refine=refine)
    built = {artifact.name for artifact in bundle.artifacts}
    plans = []
    for kernel in kernels:
        unit = kernel.name if kernel.name in built else _group_unit(kernel, bundle)
        plans.append(Plan(load(bundle.place, unit), HostTeam, None, None,
                          deployed=_Deployed(kernel, settings, bundle.key)))
    return plans[0] if one else tuple(plans)


def _check_dispatch(kernels: list, dispatch) -> None:
    """Refuse a ``dispatch=`` that is not ``"auto"``, a strategy word or a ``{group: strategy}`` dict of the groups some kernel
    of ``kernels`` has, by name."""
    if isinstance(dispatch, str):
        return
    if not isinstance(dispatch, dict):
        raise HawkError(f"deploy: dispatch= is None, 'auto', a strategy word or a {{group: strategy}} dict, got "
                        f"{type(dispatch).__name__}")
    names = {group.name for kernel in kernels for group in _ir.dispatch_groups((kernel.step if kernel.step is not None else kernel).walk)}
    unknown = sorted(set(dispatch) - names)
    if unknown:
        raise HawkError(f"deploy: dispatch= names {unknown}, which no kernel has as a dispatch group; its groups are {sorted(names)}")


def _with_dispatch(kernel: Kernel, wanted) -> Kernel:
    """``kernel`` with the dispatch groups its author left ``"auto"`` lowered as ``wanted`` states: one strategy word for all of
    them, or a ``{group: strategy}`` dict for the groups this kernel has. ``"auto"`` leaves a group as it is. The checks of the
    strategy word and of the groups are those of :func:`hawk.resolve_dispatch`; a strategy word for a kernel with no automatic
    group is refused by name."""
    step = kernel.step if kernel.step is not None else kernel
    groups = _ir.dispatch_groups(step.walk)
    automatic = [group.name for group in groups if group.strategy == "auto"]
    if isinstance(wanted, dict):
        chosen = {group: strategy for group, strategy in wanted.items() if group in {found.name for found in groups}}
    elif wanted == "auto":
        chosen = {}
    elif automatic:
        chosen = dict.fromkeys(automatic, wanted)
    else:
        stated = ", ".join(f"{group.name}={group.strategy!r}" for group in groups) or "no dispatch group"
        raise HawkError(f"deploy: dispatch={wanted!r} needs a dispatch group the author left automatic, and {kernel.name!r} "
                        f"has {stated}; drop dispatch= or declare the group strategy='auto'")
    resolved = {group: strategy for group, strategy in chosen.items() if strategy != "auto"}
    return resolve_dispatch(kernel, resolved) if resolved else kernel


def _has_segmented_group(kernel: Kernel) -> bool:
    """Whether a dispatch group of ``kernel`` is lowered as ``"segmented"``, which builds the kernel as several units."""
    step = kernel.step if kernel.step is not None else kernel
    return any(group.strategy == "segmented" for group in _ir.dispatch_groups(step.walk))


def _group_unit(kernel: Kernel, bundle) -> str:
    """The unit to load for ``kernel``, which the bundle holds as the units of one segmented dispatch group: the first branch
    unit its records list, the one that names the group's other units; a group of a derived unit (a vjp built beside the
    kernel) is not the kernel's. Any other kernel that builds as several units is refused."""
    derived = {record["kernel"] for artifact in bundle.artifacts for record in artifact.description.get("derived") or ()}
    groups = {}
    for artifact in bundle.artifacts:
        for record in artifact.description.get("dispatch") or ():
            if record["strategy"] == "segmented" and record.get("units") and record["units"][0] not in derived:
                groups[record["name"]] = record["units"]
    if len(groups) != 1:
        raise HawkError(f"{kernel.name!r} builds as several units ({sorted(a.name for a in bundle.artifacts)}); build it with "
                        "hawk.build and plan each unit of the bundle after hawk.load")
    (units,) = groups.values()
    return units[0]


def _targets_here(targets) -> tuple:
    """The target ids to build and run: every target whose backend says it runs here when ``targets`` is ``None``, else exactly
    the stated ones. A backend that does not run here is refused with its own reason, which is carried as it states it."""
    if targets is None:
        states = {target: runs_here(target) for target in DEFAULT_TARGETS}
        ids = tuple(target for target, (runs, _why) in states.items() if runs)
        if not ids:
            raise HawkError("no installed backend runs here: " + "; ".join(f"{t}: {why}" for t, (_runs, why) in states.items()))
        return ids
    ids = tuple(backends.exact_id(t) for t in ([targets] if isinstance(targets, str) else targets))
    plan = backends._plan(ids)
    alone = {row["target"] for row in plan["alone"] + ([] if plan["stored"] else plan["steps"])}
    for target in ids:
        if target in alone:
            raise HawkError(f"target {target!r} writes source for a build of your own: build it with hawk.build or hawk.embedded.export, "
                            "a deploy runs what a library holds")
        runs, why = runs_here(target)
        if not runs:
            raise HawkError(f"target {target!r} does not run here: {why}")
    return ids


def to_numpy(x):
    """``x`` with every array in it as a NumPy array: an array from NumPy or any DLPack producer gives the same memory for host
    memory, never a copy, and is copied into host memory by its device's runtime when it lives in device memory.

    ``x`` is one array or a whole result: a mapping of arrays, a tuple or list of them, a dataclass of them such as what
    :func:`hawk.simulate` returns, nested as they come. What comes back has the same shape, each array converted; whatever is
    not an array (a number, a report, ``None``) is left as it is; a mapping, sequence or result with no array to convert is
    returned as the same object, and so is an array that is already NumPy."""
    if isinstance(x, np.ndarray):
        return x
    if isinstance(x, Mapping):
        converted = {key: to_numpy(value) for key, value in x.items()}
        return x if all(converted[key] is value for key, value in x.items()) else converted
    if isinstance(x, (tuple, list)):
        converted = [to_numpy(value) for value in x]
        return x if all(new is old for new, old in zip(converted, x)) else type(x)(converted)
    if is_dataclass(x) and not isinstance(x, type):
        changed = {}
        for field in fields(x):
            held = getattr(x, field.name)
            converted = to_numpy(held) if field.init else held
            if converted is not held:
                changed[field.name] = converted
        return replace(x, **changed) if changed else x
    if not hasattr(x, "__dlpack__"):
        return x
    if _place.device_of(x) == _place.HOST:
        return np.from_dlpack(x)
    return _through_door(_place.to_host, x)


def _device_target(device: str, where: str) -> tuple:
    """``(target id, ordinal)`` of the device place ``device`` (``"<target>:<ordinal>"``, or a device target's id for its first
    device) as the binding reads it, or the binding's refusal by name. A target the binding states no ordinal for is no device."""
    try:
        _backend, target, ordinal = backends.device(device)
    except HawkError as refusal:
        raise HawkError(f"{where}: {refusal}") from None
    if ordinal is None:
        raise HawkError(f"{where}: the place {device!r} is not '<target>:<ordinal>' of a device target")
    return target, ordinal


def device_props(device: str) -> Mapping:
    """The properties of ``device``, ``"<target>:<ordinal>"`` of a device target (the form :func:`asarray` takes), as the
    device library's runtime states them: a read-only mapping of exactly the members the runtime answers (the raw properties and the
    peaks and ridge points the library derives from them), whatever the library names them. hawk adds, renames and computes
    nothing. A device the library does not see is refused by its reason."""
    target, ordinal = _device_target(device, "hawk.device_props")
    door = _through_door(_place.open_door, target, ordinal)
    return MappingProxyType(_through_door(door.device_props, ordinal))


def host_threads() -> int:
    """The most threads a host launch of this process uses, as the host library states it."""
    return _through_door(_place.door_of(_place.HOST).ctx_info)["host_threads"]


def set_host_threads(threads: int | None) -> None:
    """Set the most threads a host launch uses (``None``: the library's default). A count the library refuses, such as a
    negative one, is refused by its reason."""
    if threads is not None and (isinstance(threads, bool) or not isinstance(threads, int)):
        raise HawkError(f"hawk.set_host_threads takes a whole number of threads or None, got {threads!r}")
    _through_door(_place.door_of(_place.HOST).host_threads, 0 if threads is None else threads)


def asarray(x, device: str | None = None):
    """``x`` as an array. ``device=None`` gives a NumPy array on the host: an array or DLPack producer shares its memory, a
    sequence or a number is copied.

    ``device="<target>:<ordinal>"`` (``"cuda:0"``) gives the array in the memory of that device, copied by the runtime of the
    backend serving the target: an object that exports DLPack, which the caller's array library reads with its ``from_dlpack``.
    An array already in that memory is returned as it is.
    """
    import numpy as np

    if device is None:
        return _host_array(x)
    target, ordinal = _device_target(device, "hawk.asarray")
    here = _place.device_of(x)
    if here not in (None, _place.HOST):
        if _through_door(_place.door_of, here) is _through_door(_place.open_door, target, ordinal):
            return x
        raise HawkError(f"hawk.asarray: the array is on the DLPack device {here}, not on {device!r}")
    return _through_door(_place.to_device, np.asarray(x), target, ordinal)


def _dtype_word(dtype) -> str:
    """The dtype word the library reads: a word passes through, a NumPy dtype or scalar type gives its name."""
    return dtype if isinstance(dtype, str) else np.dtype(dtype).name


def zeros(shape, dtype: str = "float64", device: str | None = None):
    """A zeroed array of ``shape`` (a whole number or a tuple of them) and ``dtype``, a dtype word as the description spells it
    (``"float64"`` by default, ``"float32"``, ``"int64"``, ``"uint32"``, ``"bool"``, one byte a cell).

    ``device=None`` gives a NumPy array on the host; ``device="<target>:<ordinal>"`` (``"cuda:0"``) gives the array in
    the memory of that device, as :func:`asarray` does.
    """
    shape = (shape,) if isinstance(shape, int) else tuple(shape)
    if device is None:
        maker = _place.Maker.at(_place.HOST)
    else:
        target, ordinal = _device_target(device, "hawk.zeros")
        maker = _through_door(_place.maker_of, target, ordinal)
    return _through_door(maker.zeros, shape, _dtype_word(dtype))


def pinned(shape, dtype: str = "float64", device: str | None = None):
    """A zeroed NumPy array in page-locked host memory of ``device`` (``"<target>:<ordinal>"``), the memory a transfer to or
    from that device runs asynchronously on. Pinning is yours to ask for; nothing pins memory behind your back, and the
    memory is freed with the array.

    ``device=None`` gives an ordinary NumPy array, as :func:`zeros` does, which is what a machine with no device holds.
    ``shape`` and ``dtype`` are as in :func:`zeros`.
    """
    if device is None:
        return zeros(shape, dtype)
    shape = (shape,) if isinstance(shape, int) else tuple(shape)
    target, ordinal = _device_target(device, "hawk.pinned")
    return _through_door(_through_door(_place.maker_of, target, ordinal).pinned, shape, _dtype_word(dtype))


@dataclass(frozen=True)
class Requirements:
    """What a consumer needs of a buffer; a field left at its default is not checked.

    ``dtype`` is a description dtype word, ``count`` the number of cells, ``shape`` the exact shape, ``contiguous`` row-major
    contiguity, ``alignment`` the byte multiple the first cell's address must be, ``device`` the host target's id or
    ``"<target>:<ordinal>"`` as in :func:`asarray`, and ``writable`` that the memory may be written (leave it off for a
    read-only input, which accepts any buffer).
    """

    dtype: str | None = None
    count: int | None = None
    shape: tuple | None = None
    contiguous: bool = False
    alignment: int = 0
    device: str | None = None
    writable: bool = False

    def __post_init__(self) -> None:
        """Refuse a dtype word or a device that is none, by name, before any buffer is looked at."""
        if self.dtype is not None:
            _place.dlpack_dtype(self.dtype)
        if self.device is not None and self.device not in backends.host().targets:
            _device_target(self.device, "hawk.Requirements")


def import_buffer(obj, requirements: Requirements | None = None):
    """``obj``, an array of any library that exports DLPack, checked against ``requirements`` and taken with no copy: a
    NumPy array on the host (sharing ``obj``'s memory), else ``obj`` itself for memory in a device.

    Every check that fails is named in one :class:`BufferRequirementError`; an object that exports no DLPack is refused too.
    """
    want = requirements or Requirements()
    if not hasattr(obj, "__dlpack__"):
        raise BufferRequirementError(f"hawk.import_buffer: {type(obj).__name__} exports no DLPack, so it is not a buffer")
    if _place.device_of(obj) is None:
        raise BufferRequirementError(f"hawk.import_buffer: {type(obj).__name__} exports DLPack but states no __dlpack_device__, "
                            "so the memory it lives in is unknown; pass an array that states one")
    where = _place.device_of(obj)
    stated = _through_door(_place.layout, _through_door(_place.door_of, where), obj)
    refused = _unmet(want, stated, where)
    if refused:
        raise BufferRequirementError("hawk.import_buffer: " + "; ".join(refused))
    return _host_array(obj) if where == _place.HOST else obj


def _unmet(want: Requirements, stated: dict, where: tuple) -> list:
    """One ``"<check>: required <want>, got <have>"`` clause for each check of ``want`` the buffer ``stated`` fails."""
    shape, strides = tuple(stated["shape"]), stated["strides"]
    code, bits, _lanes = stated["dtype"]
    cells = 1
    for extent in shape:
        cells *= extent
    refused = []
    if want.dtype is not None and _place.dlpack_dtype(want.dtype) != (code, bits):
        refused.append(f"dtype: required {want.dtype}, got DLPack type {code} of {bits} bits")
    if want.count is not None and want.count != cells:
        refused.append(f"count: required {want.count}, got {cells}")
    if want.shape is not None and tuple(want.shape) != shape:
        refused.append(f"shape: required {tuple(want.shape)}, got {shape}")
    # DLPack lets an exporter state no strides for a compact row-major tensor (Warp does), which is contiguous by that statement.
    if want.contiguous and strides is not None and not _row_major(shape, tuple(strides)):
        refused.append(f"contiguous: required a row-major contiguous buffer, got strides {strides} for shape {shape}")
    if want.alignment and stated["data"] % want.alignment:
        refused.append(f"alignment: required {want.alignment} bytes, got address {stated['data']:#x}")
    if want.device is not None and not _is_at(want.device, where):
        refused.append(f"device: required {want.device}, got the DLPack device {where}")
    if want.writable and stated["read_only"]:
        refused.append("writable: required writable memory, got read-only")
    return refused


def _row_major(shape: tuple, strides: tuple) -> bool:
    """Whether strides in cells describe one row-major contiguous range of ``shape``; an extent of one has any stride."""
    expected = 1
    for extent, stride in zip(reversed(shape), reversed(strides)):
        if extent != 1 and stride != expected:
            return False
        expected *= extent
    return True


def _is_at(device: str, where: tuple) -> bool:
    """Whether memory on the DLPack device ``where`` is the memory ``device`` (``"host"`` or ``"<target>:<ordinal>"``) names."""
    if device in backends.host().targets:
        return where == _place.HOST
    target, ordinal = _device_target(device, "hawk.Requirements")
    return where != _place.HOST and _through_door(_place.door_of, where) is _through_door(_place.open_door, target, ordinal)


def _host_array(x):
    """``x`` as a NumPy array on the host (see :func:`asarray`)."""
    import numpy as np

    return to_numpy(x) if hasattr(x, "__dlpack__") and not isinstance(x, np.ndarray) else np.asarray(x)


def synchronize() -> None:
    """Return when every launch made so far has finished, on every runtime in use. A host launch has finished when it returns; a
    launch over device memory that was queued (:meth:`~hawk.runtime.BoundPlan.launch`, :meth:`hawk.Graph.launch`) has when this
    returns."""
    for backend in backends.found().values():
        for door in backend._open_doors():
            _through_door(door.sync)


def _emulated_cell(door, who: str) -> np.dtype:
    """The NumPy type of one emulated cell, the unsigned integer of the cell's bytes as the runtime states them; a cell no
    NumPy integer holds is refused by name."""
    cell_bytes, _partial_bytes = _through_door(door.emulated_layout)
    try:
        return np.dtype(f"u{cell_bytes}")
    except TypeError:
        raise HawkError(f"{who}: an emulated cell is {cell_bytes} bytes, which no NumPy integer type holds") from None


def emulated_pack(values):
    """The emulated cells (an array of the same shape, of the unsigned integer type of one cell) of the float64 ``values``;
    a value outside the emulated precision's range is refused by name."""
    values = np.asarray(values, dtype=np.float64)
    door = backends.host()._runtime_door()
    cell = _emulated_cell(door, "hawk.emulated_pack")
    cells = _through_door(door.emulated_pack, values.tobytes())
    return np.frombuffer(cells, dtype=cell).reshape(values.shape).copy()


def emulated_unpack(cells):
    """The float64 values (an array of the same shape) of the emulated ``cells``, the inverse of :func:`emulated_pack`."""
    door = backends.host()._runtime_door()
    cells = np.asarray(cells, dtype=_emulated_cell(door, "hawk.emulated_unpack"))
    values = _through_door(door.emulated_unpack, cells.tobytes())
    return np.frombuffer(values, dtype=np.float64).reshape(cells.shape).copy()
