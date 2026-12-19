# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The derivative tower every framework bridge stands on.

A :class:`Level` is one hawk kernel: the primal, or a derivative of the level below
it (``jvp`` or ``vjp``). Its own derivatives are derived on demand, once, and kept;
nothing is refused for depth (``jvp`` of ``jvp``, ``vjp`` of ``vjp``, any mix). A
level is deployed with :func:`hawk.deploy` once for each float mode and each place
(the targets a bridge asks for) and the :class:`~hawk.Plan` is kept; a later request
for the same mode and place returns it and builds nothing.

Derived plane names are read off the derived kernel itself: hawk spells a derived
plane ``<prefix><level>_<primal plane>`` with one level for the whole derivative,
the first at which none of its names is already held. The tower looks for exactly
those spellings among the derived kernel's own planes, and refuses a plane it
cannot find; it never assumes the first level.

Thread safety: :data:`LOCK` is ONE process-wide re-entrant lock. Every derivation,
name map and deploy, and every framework registration (a rule table, a primitive),
runs under it, and every per-level cache is read inside it, so concurrent first
calls of a fresh kernel derive and deploy each level exactly once. Launches never
take it.
"""

from __future__ import annotations

import copy
import threading
from dataclasses import replace

from ._kernel_planes import Signature, promote

__all__ = [
    "LOCK",
    "Level",
    "finished_identity",
    "gradient_names",
    "per_cell_source",
    "plane_names",
    "reverse_names",
    "step_seeds",
]

#: The process-wide lock around derive / name / deploy / register.
LOCK = threading.RLock()


class Level:
    """One kernel of the tower (see the module doc).

    :ivar kernel: the hawk kernel (``hawk.Kernel``).
    :ivar label: the user's kernel name (``<kernel>_jvp``...), what messages show.
    :ivar name: its name (``<primal>``, ``<primal>_jvp``, ``<primal>_jvp_vjp``...).
    :ivar kind: ``None`` for the primal, else ``"jvp"`` / ``"vjp"``.
    :ivar base: the level this one differentiates (``None`` for the primal).
    :ivar sig: its :class:`~hawk.frameworks._kernel_planes.Signature`.
    :ivar options: the target options of the build (``{"<target id>.<key>": value}``,
        as :func:`hawk.deploy` takes them), one value for the whole tower: every
        derived level inherits it.
    :ivar cache_dir: where the build of every level of the tower is kept (``None``: hawk's
        default folder), one value for the whole tower like :attr:`options`.
    :ivar slots: framework-owned per-level state (a primitive, an autograd function).
    :ivar derivative: the hawk derivative this level was built from (``None`` for the
        primal): its gradient, cotangent and next-value relations.
    """

    def __init__(
        self,
        kernel,
        *,
        kind=None,
        base=None,
        wrt=None,
        who="hawk.frameworks",
        label=None,
        options=None,
        cache_dir=None,
    ):
        """``kernel`` is read as it stands: promote its ``Param`` first
        (:func:`~hawk.frameworks._kernel_planes.promote`) for a bridge to bind it."""
        self.kernel = kernel
        self.name = kernel.name
        self.label = label or kernel.name
        self.kind = kind
        self.base = base
        self.who = who
        self.options = options
        self.cache_dir = cache_dir
        self.chain = (base.chain if base is not None else ()) + (kernel,)
        self.sig = Signature(kernel, primals=self.chain[:-1], who=who, label=self.label)
        self._wrt = None if wrt is None else tuple(wrt)
        self._derived = {}
        self._names = {}
        self._plans = {}
        self.slots = {}
        #: how a level with no base makes its per-cell twin (see :meth:`cell_twin`)
        self.cell_source = None
        self.derivative = None

    def __repr__(self) -> str:
        return f"Level({self.name!r}, kind={self.kind!r})"

    @property
    def root(self) -> Level:
        """The primal level this one descends from."""
        return self if self.base is None else self.base.root

    # -- derivation ---------------------------------------------------------
    @property
    def wrt(self) -> tuple:
        """The inputs this level is differentiated with respect to (hawk's
        resolution: the float planes and cells its body reads)."""
        with LOCK:
            if self._wrt is None:
                which = "step_vjp" if self.sig.state else "jvp"
                self._wrt = (
                    tuple(self._derive(which, self._wrt).wrt)
                    if self._readable()
                    else ()
                )
            return self._wrt

    def _readable(self) -> bool:
        return any(self.sig.differentiable(n) for n in self.sig.inputs)

    def _derive(self, which, wrt):
        from hawk.diff import jvp, step_vjp, vjp

        return {"jvp": jvp, "vjp": vjp, "step_vjp": step_vjp}[which](
            _over_every_sample(self.kernel), wrt=wrt
        )

    def derived(self, which) -> Level:
        """The ``"jvp"`` / ``"vjp"`` level of this one, derived once."""
        with LOCK:
            level = self._derived.get(which)
            if level is None:
                from hawk import Kernel

                wrt = self.wrt
                if not wrt:
                    raise ValueError(
                        f"{self.who}: {self.label!r} has no differentiable input"
                    )
                derivative = self._derive(which, wrt)
                # the scattered gradient of a per-cell kernel is not a member of its primal's
                # derivative set: it builds alone, untagged
                alone = self.sig.per_cell and which == "vjp"
                kernel = Kernel(
                    f"{self.name}_{which}",
                    tuple(derivative) if alone else derivative,
                    index_width=self.kernel.index_width,
                )
                # a cell's seed is a scalar in the derivative: a one-cell plane here
                level = Level(
                    promote(kernel),
                    kind=which,
                    base=self,
                    who=self.who,
                    options=self.options,
                    cache_dir=self.cache_dir,
                    label=f"{self.label}_{which}",
                )
                if alone:
                    level.chain = (level.kernel,)
                # promoting a Param rebuilds the kernel without the derivative's relations
                level.derivative = derivative
                self._derived[which] = level
            return level

    def stepped(self) -> Level:
        """The vjp of ONE step of this carried-state level (``hawk.diff.step_vjp``),
        derived once. It reads each plane's value before the step and
        ``bar_<plane>_next`` (the adjoint after it), and writes ``bar_<input>``. It
        reads no mask: a bridge applies :func:`finished_identity` itself."""
        with LOCK:
            level = self._derived.get("step_vjp")
            if level is None:
                from hawk import Kernel
                from hawk.diff import step_vjp

                derived = step_vjp(self.kernel, wrt=self.wrt)
                level = Level(
                    Kernel(
                        f"{self.name}_step_vjp",
                        derived,
                        index_width=self.kernel.index_width,
                    ),
                    kind="vjp",
                    base=self,
                    who=self.who,
                    options=self.options,
                    cache_dir=self.cache_dir,
                    label=f"{self.label}_step_vjp",
                )
                level.derivative = derived
                self._derived["step_vjp"] = level
            return level

    def cell_twin(self):
        """This level with each ``Param`` read from a table of one entry per parameter
        cell (``hawk.diff.param_planes(per_cell=True)`` and its derivatives), so one
        launch runs a batch of parameter values; ``None`` when hawk refuses the kernel
        (it reduces over samples itself, or has a ``jump=`` plan) or this level has no
        source for one."""
        with LOCK:
            if "twin" not in self._derived:
                from hawk.errors import HawkError

                try:
                    if self.base is not None:
                        below = self.base.cell_twin()
                        twin = None if below is None else below.derived(self.kind)
                    else:
                        twin = (
                            None if self.cell_source is None else self.cell_source(self)
                        )
                except HawkError:
                    twin = None
                self._derived["twin"] = twin
            return self._derived["twin"]

    def step_function(self) -> Level:
        """ONE step of this carried-state level as a pure kernel, derived once: it
        reads each plane's value before the step and writes ``<output>_next``. It is
        an ordinary level, so its jvp is hawk's and its transpose is the vjp of one
        step."""
        with LOCK:
            level = self._derived.get("step_function")
            if level is None:
                from hawk.diff import step_function

                level = Level(
                    promote(step_function(self.kernel)),
                    who=self.who,
                    label=self.label,
                    options=self.options,
                    cache_dir=self.cache_dir,
                )
                level._wrt = tuple(n for n in self.wrt if n in level.wrt)
                level.cell_source = lambda _me, root=self: _twin_step(root)
                self._derived["step_function"] = level
            return level

    def step_names(self) -> tuple:
        """``(nexts, grads)`` of :meth:`stepped`: ``{output: bar_<output>_next}`` for
        every float output and ``{input: bar_<input>}`` for every :attr:`wrt` input,
        read off the derived kernel (a ``wrt`` input with none is refused)."""
        with LOCK:
            got = self._names.get("step_vjp")
            if got is None:
                derived = self.stepped().derivative
                nexts = {
                    o: c
                    for o, c in step_seeds(derived).items()
                    if o in self._float_outputs()
                }
                grads = gradient_names(self.who, self.label, self.wrt, derived)
                got = self._names["step_vjp"] = (nexts, grads)
            return got

    def names(self, which) -> dict:
        """``{plane of this level: its plane in the derived level}`` for every
        :attr:`wrt` input and every float output (``which`` = ``"jvp"``: tangents;
        ``"vjp"``: adjoints). A plane with no counterpart (an integer output) is
        absent."""
        with LOCK:
            got = self._names.get(which)
            if got is None:
                derived = self.derived(which).derivative
                match = reverse_names if which == "vjp" else plane_names
                got = self._names[which] = match(
                    self.who, self.label, self.wrt, self._float_outputs(), derived
                )
            return got

    def _float_outputs(self) -> list:
        sig = self.sig
        return [o for o in sig.outputs if o != sig.terminated and sig.is_float(o)]

    # -- deploy -------------------------------------------------------------
    def plan(self, mode, targets=None):
        """This level's :class:`~hawk.Plan` for float ``mode`` and ``targets`` (hawk's
        own target values; ``None`` is every target that runs here), deployed once and
        kept. A deployed kernel whose outputs differ from the signature's is refused
        by name: the bridge would return planes the kernel does not make."""
        key = (mode, None if targets is None else tuple(targets))
        with LOCK:
            plan = self._plans.get(key)
            if plan is None:
                import hawk

                plan = hawk.deploy(
                    self.kernel,
                    targets=targets,
                    scalar_type=mode,
                    options=self.options,
                    cache_dir=self.cache_dir,
                )
                made = set(plan.kernel.output_names())
                stated = set(self.sig.outputs) - {self.sig.terminated}
                if made != stated:
                    raise ValueError(
                        f"{self.who}: kernel {self.label!r} deploys outputs {sorted(made)}, "
                        f"its signature states {sorted(stated)}"
                    )
                self._plans[key] = plan
            return plan


def _twin_step(root):
    """The per-cell twin of ``root``'s step function, or ``None`` when it has none."""
    twin = root.cell_twin()
    return twin and twin.step_function()


def per_cell_source(declared):
    """The :attr:`Level.cell_source` of the primal level of the kernel ``declared``."""

    def make(level):
        from hawk.diff import param_planes

        twin = Level(
            param_planes(declared, per_cell=True),
            who=level.who,
            label=level.label,
            options=level.options,
            cache_dir=level.cache_dir,
        )
        twin._wrt = tuple(n for n in level.wrt if n in twin.sig.inputs)
        return twin

    return make


def finished_identity(where, mask, bar_next, jt):
    """The adjoint of one step for each sample: a finished sample's step is the
    identity, so its adjoint passes through (``bar_next``); a live sample's is the
    step's transposed Jacobian times ``bar_next`` (``jt``). ``where`` is the
    framework's select."""
    return where(mask, bar_next, jt)


def gradient_names(who, name, wrt, derived) -> dict:
    """``{input: its gradient plane}`` for every ``wrt`` input, as the reverse
    derivative ``derived`` states it (``gradients``); an input with none is refused."""
    gradient = {inp: plane for plane, inp in derived.gradients.items()}
    missing = [p for p in wrt if p not in gradient]
    if missing:
        raise ValueError(
            f"{who}: the vjp of {name!r} declares no gradient plane for {missing[0]!r} "
            f"(its gradients: {sorted(gradient)})"
        )
    return {p: gradient[p] for p in wrt}


def reverse_names(who, name, wrt, outputs, derived) -> dict:
    """``{plane: its plane in the reverse derivative}``: every ``wrt`` input's gradient
    and each of ``outputs``' cotangent, as the derivative states them (``gradients``,
    ``cotangents``); an output with no cotangent (an integer one) is absent."""
    seeds = {out: plane for plane, out in derived.cotangents.items()}
    return {
        **gradient_names(who, name, wrt, derived),
        **{o: seeds[o] for o in outputs if o in seeds},
    }


def step_seeds(derived) -> dict:
    """``{carried plane: the cotangent seeding its next value}`` of a step derivative:
    a cotangent names the next value it seeds (``cotangents``), and that names the
    plane it carries (``next_values``)."""
    return {
        derived.next_values[out]: plane
        for plane, out in derived.cotangents.items()
        if out in derived.next_values
    }


def plane_names(who, name, wrt, outputs, derived) -> dict:
    """``{plane: its tangent plane}`` for every ``wrt`` input and every ``outputs``
    plane, as the forward derivative ``derived`` states them (``tangents``: each
    tangent plane with the plane it is the tangent of, at that derivative's own
    level). A plane with no tangent (an integer output) is absent; a ``wrt`` input
    with none is refused."""
    tangent = {primal: plane for plane, primal in derived.tangents.items()}
    missing = [p for p in wrt if p not in tangent]
    if missing:
        raise ValueError(
            f"{who}: the jvp of {name!r} declares no tangent plane for {missing[0]!r} "
            f"(its tangents: {sorted(tangent)})"
        )
    return {p: tangent[p] for p in list(wrt) + list(outputs) if p in tangent}


def _over_every_sample(kernel):
    """``kernel`` as a bridge serves it: over every sample, so its derivatives are those of that function and not of one
    over a listed set (the bridge binds the identity map to a kernel that reads one)."""
    kind = kernel.kind
    if not kind.guard.active_set:
        return kernel
    plain = copy.copy(kernel)
    plain.kind = replace(kind, guard=replace(kind.guard, active_set=False))
    return plain
