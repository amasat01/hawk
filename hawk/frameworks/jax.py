# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A hawk per-sample kernel as a JAX function: :func:`function`.

The kernel becomes a JAX primitive that lowers to one foreign call, which runs the
deployed kernel in place on XLA's own buffers: on the memory the call's arrays live
in, through the launch handler the binding provides. An eager call and ``jax.jit``
take the same path, a pass is one launch, and nothing is taped.

Derivatives come from hawk, never from a tape: the forward-mode rule runs the kernel
:func:`hawk.diff.jvp` derives, that kernel is linear in its tangents and its transpose
runs the :func:`hawk.diff.vjp` kernel, and every further level is derived on demand.
So ``jax.grad``, ``jvp``, ``vjp``, ``linearize``, ``jacfwd``, ``jacrev``, ``hessian`` and
nested derivatives of any order work, under ``jit`` or not. ``jax.vmap`` folds the batch
into the sample axis (one launch; zero-copy for ``in_axes=-1``, a leading batch axis
costs one transpose); a batched ``Param`` is one launch too (each sample reads its entry
of a table; a kernel that reduces over samples itself, or has a ``jump=`` plan, runs one
launch per entry with ``lax.map``).

Conventions, off the kernel's own declaration (as for every bridge): inputs are its
arrays, ``Param`` cells and ``Terminated`` mask in declared order; outputs are its
``Mutable`` arrays, its sums over samples (the finished cell, one value per column) and
the updated mask last when the kernel's body finishes it (pass it with
``donate_argnums`` to update it in place). A per-sample array is ``(n,)``, or for a
vector or matrix ``(width, n)`` (component-major) or ``(n, width)`` (sample-major):
``layout=`` of :func:`function` reads or states which of the two a call is in, and the
results are in it (a sample-major call transposes in and out, with a
``LayoutWarning``; a non-contiguous NumPy input is copied with one). A ``Param`` is a
number or a one-cell array. A result
is zero where the kernel does not write (a terminated sample). A ``Mutable`` array the
kernel also reads (carried state, the shape ``until_done`` steps) is an input too and
comes back aliased to it: a sample the kernel does not write keeps its input value, so a
loop body carries it with no ``jnp.where``. Its derivatives are those of ONE step at
the values the step read, and a sample already finished passes its tangent and its
adjoint through, so ``jax.grad`` or ``jacfwd`` of a ``lax.scan`` over it needs no
``where`` either (``grad`` through ``while_loop`` is JAX's own refusal).
``function(kernel, wrt=())`` wraps any kernel forward-only. The mask carries no
derivative; a terminated sample's derivatives are zero.

dtype: a call runs the float32 build or the float64 one, chosen by the dtype of its
floating arrays (the wider wins, with a ``LayoutWarning``
naming each array copied up); an array of another dtype is refused by name. Without
``jax_enable_x64`` every JAX array is float32, so the float32 build is what runs.

Placement: hawk chooses no device. A lowering names a recipe, and the recipe has one
member for every device JAX lists for the lowering's platform, each a plan of its own on
that device's runtime over the sample count of the lowering, all prepared at the first
lowering. A call runs on the member of the device XLA runs it on, so one jitted function
runs on whichever device its arrays are on. JAX's rule tables keep every primitive, so a
recipe lives until the process exits, where its members are freed before their plans.

Thread safety: tracing, deriving, deploying and registering a kernel run under one
process-wide lock (:data:`hawk.frameworks._tower.LOCK`), so concurrent first calls of a
fresh kernel build each level once; launches take no lock.

A recipe is named by a key made of the kernel's build, the device type (never a device), the float mode and the sample
count, the same in every process: a lowered module (``jax.export``, or a compilation-cache hit) runs in a process that registers its recipes first
with :func:`preload`, given the ``cache_dir=`` the function was made with.

The other way round, a JAX function is a step of a :class:`hawk.Graph`: :func:`node`.

``import hawk`` stays JAX-free: this module is imported on purpose by a user who has
JAX.
"""

from __future__ import annotations

import atexit
import contextlib
import functools
import hashlib
import json
import os
import re
from pathlib import Path
from collections.abc import Callable, Mapping

import _aerie
import jax
import jax.numpy as jnp
import numpy as np
from jax import extend as jex
from jax.interpreters import ad, batching, mlir

import hawk
from hawk import _ir, _place
from hawk.errors import HawkError
from hawk.host_steps import BoundHostStep, HostStep, copy_returned
from hawk.runner import ActiveSet

from ._kernel_planes import call_mode, promote
from ._layout import (
    CallLayout,
    ShapeError,
    is_vector,
    sample_shape,
    scalar_plane,
    warn_noncontiguous,
    warn_promoted,
)
from ._tower import LOCK, Level, finished_identity, per_cell_source

__all__ = ["KernelFunction", "function", "node"]

#: The foreign-call target every kernel of every platform registers its handler under.
TARGET = "hawk_launch"

_WHO = "hawk.frameworks.jax"

#: The oldest JAX that has both what the bridge needs: the foreign-call interface (XLA FFI 0.4) the compiled library's
#: launch handler is built against, and a versioned DLPack hand-over, which states that a JAX array is read-only (the
#: releases before it hand over a capsule without flags, so a write into an immutable array is not refused).
JAX_FLOOR = (0, 12, 0)


def _require_jax_floor(version: str) -> None:
    """Refuse a JAX older than :data:`JAX_FLOOR`, naming the floor and the version found."""
    found = tuple(int(n) for n in re.match(r"(\d+)\.(\d+)\.(\d+)", version).groups())
    if found < JAX_FLOOR:
        floor = ".".join(map(str, JAX_FLOOR))
        raise HawkError(
            f"{_WHO} needs jax >= {floor} (its foreign-call interface matches hawk's launch handler and its "
            f"arrays state that they are read-only); found jax {version}: upgrade jax"
        )


_require_jax_floor(jax.__version__)

#: The roles whose planes have one entry per sample (the last axis).
_SAMPLE_ROLES = frozenset({"plane_in", "terminated"})


def function(kernel, *, wrt=None, cache_dir=None, options=None, layout="auto"):
    """Wrap ``kernel`` as a JAX-differentiable, jit-able, vmap-able callable.

    :param kernel: a per-sample hawk kernel (``@hawk.kernel``). Its inputs may be
        ``Scalar`` / ``Vector`` / ``Matrix`` arrays, ``Param`` cells and a ``Terminated``
        mask; its outputs are ``Mutable`` arrays and sums over samples.
    :param wrt: names to differentiate (default: every float input it reads).
    :param cache_dir: where builds are kept (default: hawk's own build folder). Give one
        folder to every process that should share builds.
    :param options: the target options of the build (``{"<target id>.<key>": value}``, as
        :func:`hawk.deploy` takes them), one value for the kernel and every derivative.
    :param layout: how vector and matrix arrays lie: ``"auto"`` (read from each call's
        shapes), ``"samples_last"`` ``(width, n)`` or ``"samples_first"`` ``(n, width)``.
    :returns: a :class:`KernelFunction`.
    """
    return KernelFunction(
        kernel, wrt=wrt, cache_dir=cache_dir, options=options, layout=layout
    )


class KernelFunction:
    """A hawk kernel as a JAX function (see :func:`function`).

    :ivar name: the kernel's name.
    :ivar inputs: the input names, in positional order.
    :ivar outputs: the output names, in return order: the kernel's own slot order, the
        ``Terminated`` mask last when :attr:`finishes_terminated`. Read it here instead of
        assuming.
    :ivar wrt: the inputs that carry a derivative.
    :ivar finishes_terminated: whether the kernel's body finishes its mask.
    """

    def __init__(
        self, kernel, *, wrt=None, cache_dir=None, options=None, layout="auto"
    ):
        """Read ``kernel`` as a bridge binds it; nothing is deployed until the first call.
        A kernel built to read an active set runs every sample: its plans bind the identity map."""
        self._layout = CallLayout(_WHO, layout)
        promoted = promote(kernel)
        with LOCK:
            self.level = Level(
                promoted,
                wrt=wrt,
                who=_WHO,
                label=kernel.name,
                options=options,
                cache_dir=cache_dir,
            )
            self.level.slots["owner"] = self
            self.level.cell_source = per_cell_source(kernel)
        sig = self.level.sig
        role = {n: r for r, n in kernel.arg_spec}
        self.name = kernel.name
        # positional order: the kernel's declared planes
        self.inputs = tuple(
            n for n in kernel.arrays if n in sig.role and n in sig.inputs
        )
        self._params = frozenset(n for n in self.inputs if role.get(n) == "uniform")
        self.outputs = sig.outputs
        self.finishes_terminated = sig.finishes
        differentiable = any(sig.differentiable(n) for n in sig.inputs)
        self.wrt = tuple(self.level.wrt) if differentiable else ()
        #: a differentiable carried-state kernel runs through the jvp of one step
        self._stepped = _stepped(self) if sig.state and self.wrt else None

    def __repr__(self) -> str:
        return (
            f"KernelFunction({self.name!r}, inputs={list(self.inputs)}, "
            f"outputs={list(self.outputs)}, wrt={list(self.wrt)})"
        )

    def __call__(self, *args, **kwargs):
        """Run the kernel on ``args`` / ``kwargs``; its outputs as JAX arrays (bare when
        there is one)."""
        bound = self._named(args, kwargs)
        sig = self.level.sig
        planes = {}
        for name in self.inputs:
            value = bound[name]
            if name in self._params and not hasattr(value, "dtype"):
                continue  # a Python number: cast to the call's mode below
            traced = isinstance(value, jax.Array) or hasattr(value, "aval")
            if isinstance(value, np.ndarray) and not value.flags.contiguous:
                warn_noncontiguous(name, stacklevel=2)
            planes[name] = value if traced else jnp.asarray(value)
        shapes = {n: v.shape for n, v in planes.items()}
        layout = self._layout.read(self.name, sig, shapes, {}, stacklevel=2)
        if layout == "samples_first":
            self._transpose_in(planes)
        floats = [(n, v.dtype) for n, v in planes.items() if sig.is_float(n)]
        sample_floats = [(n, d) for n, d in floats if n not in self._params]
        mode = call_mode(f"{_WHO} {self.name}", sample_floats or floats, promote=True)
        for name, value in planes.items():
            if sig.is_float(name) and value.dtype != sig.dtype(name, mode):
                warn_promoted(
                    name, value.dtype.name, sig.dtype(name, mode).name, stacklevel=2
                )
                planes[name] = value.astype(sig.dtype(name, mode))
        for name in self._params:
            value = planes.get(name, bound[name])
            if not hasattr(value, "dtype"):
                value = jnp.asarray([value], dtype=sig.dtype(name, mode))
            planes[name] = jnp.reshape(value, (1,)) if jnp.ndim(value) == 0 else value
        call = self._stepped or _primitive(self.level, self)
        out = list(call(*(planes[n] for n in sig.inputs)))
        if layout == "samples_first":
            out = [
                value.T if is_vector(sig, name) else value
                for name, value in zip(sig.outputs, out)
            ]
        return out[0] if len(out) == 1 else tuple(out)

    def _transpose_in(self, planes) -> None:
        """Replace each sample-major vector plane of ``planes`` by its component-major
        transpose; one of another shape is refused by name."""
        sig = self.level.sig
        for name, value in planes.items():
            if not is_vector(sig, name):
                continue
            want = sample_shape(sig, name, "n", "samples_first")
            if value.ndim != 2 or value.shape[1] != want[1]:
                raise ShapeError(
                    f"{_WHO}: {self.name}: input {name!r} must have shape "
                    f"(n, {want[1]}) in a sample-major call, got {tuple(value.shape)}"
                )
            planes[name] = value.T

    def _named(self, args, kwargs) -> dict:
        """``{input name: value}`` of a call, each input given once; a surplus, an unknown
        or a missing one is refused by name."""
        if len(args) > len(self.inputs):
            raise TypeError(
                f"{self.name}: takes {len(self.inputs)} inputs {list(self.inputs)}, "
                f"got {len(args)}"
            )
        bound = dict(zip(self.inputs, args))
        for name, value in kwargs.items():
            if name not in self.inputs:
                raise TypeError(
                    f"{self.name}: {name!r} is not an input (inputs: {list(self.inputs)})"
                )
            if name in bound:
                raise TypeError(f"{self.name}: input {name!r} given twice")
            bound[name] = value
        missing = [n for n in self.inputs if n not in bound]
        if missing:
            raise TypeError(f"{self.name}: missing input(s) {missing}")
        return bound


def _stepped(owner):
    """The call of a carried-state kernel with its derivative rule: the primitive forward
    (state planes alias their operands), and its tangent is the jvp of ONE step (the
    kernel's pure step function, whose transpose is the vjp of one step) at the values
    the step read. A sample that was already finished is the identity (its step changed
    nothing): its state tangent passes through and its other outputs have none. Reverse
    mode is that rule transposed."""
    level, sig = owner.level, owner.level.sig
    prim = _primitive(level, owner)
    step = level.step_function()
    fstep = _primitive(step, owner)
    wrt = tuple(step.wrt)
    # each carried plane's next-value plane
    next_of = {plane: nxt for nxt, plane in step.kernel.next_values.items()}

    @jax.custom_jvp
    def call(*operands):
        return tuple(prim(*operands))

    @call.defjvp
    def rule(primals, tangents):
        outs = call(*primals)
        by, tan = dict(zip(sig.inputs, primals)), dict(zip(sig.inputs, tangents))
        fixed = {n: by[n] for n in step.sig.inputs}

        def run(*moving):
            values = dict(fixed, **dict(zip(wrt, moving)))
            return tuple(fstep(*(values[n] for n in step.sig.inputs)))

        _, moved = jax.jvp(run, tuple(by[n] for n in wrt), tuple(tan[n] for n in wrt))
        mask = by[sig.terminated] if sig.finishes else None
        res = []
        for name, out in zip(sig.outputs, outs):
            nxt = next_of.get(name)
            if not sig.is_float(name):
                res.append(np.zeros(out.shape, jax.dtypes.float0))
            elif nxt not in step.sig.outputs:
                res.append(jnp.zeros_like(out))
            else:
                t = moved[step.sig.outputs.index(nxt)]
                if mask is not None:
                    if name in sig.state:
                        t = finished_identity(jnp.where, mask, tan[name], t)
                    else:
                        t = jnp.where(mask, jnp.zeros_like(t), t)
                res.append(t)
        return outs, tuple(res)

    return call


# -- the launch recipes of a level ---------------------------------------------------

#: The file a recipe leaves beside the build it runs, so :func:`preload` can register it again in another process.
_MANIFEST = ".jax_recipe.json"

#: ``{(key, place): (door, plan)}`` of every member registered in this process, whoever asked for it: a key names one
#: recipe and a place one member of it, so a second ask for it (another function over the same kernel, or :func:`preload`
#: after a trace) shares the first.
_LIVE: dict = {}


def _free_all() -> None:
    """Free every member of every recipe, then the plans they run: the runtime refuses the other order."""
    members = list(reversed(_LIVE.items()))
    for (key, _), (door, _) in members:
        door.launch_recipe_free(key)
    for _, (_, bound) in members:
        bound.close()
    _LIVE.clear()


@functools.cache
def _free_at_exit() -> None:
    """Free the recipes when the process ends. Registered after the first plan exists, so it runs before the plans' own
    finalizers."""
    atexit.register(_free_all)


def _recipe_key(
    digest: str,
    device_type: int,
    mode: str,
    n: int,
    cells: int,
    convention: _Convention,
) -> int:
    """The key of the recipe of the unit ``digest`` for the DLPack ``device_type``, float ``mode``, ``n`` samples and ``cells``
    parameter cells, as ``convention`` binds the call's buffers (two levels may run one unit with different buffers). It is made of
    those facts alone, so every process that builds the kernel names the recipe by the same number and a lowered module can
    be run by a process that did not lower it."""
    binding = [
        convention.operands,
        convention.results,
        convention.zero,
        convention.aliases,
    ]
    text = f"{digest}/{device_type}/{mode}/{n}/{cells}/{json.dumps(binding)}"
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") >> 1


def _bind_placeholders(plan, device: tuple, spec: dict):
    """Bind ``plan`` over placeholder planes of ``device`` made as ``spec`` states. The placeholders only give the plan its
    sample count and shapes: every call binds the buffers XLA hands it before the launch."""
    maker = _place.Maker.at(device, None)
    planes = {
        name: maker.zeros(tuple(shape), dtype)
        for name, (shape, dtype) in spec["planes"].items()
    }
    if spec["cell_plane"] is not None:
        # sample ``i`` reads cell ``i % cells``
        index = np.tile(
            np.arange(spec["cells"], dtype=spec["cell_dtype"]),
            spec["n"] // spec["cells"],
        )
        planes[spec["cell_plane"]] = maker.copy_of(index)
    kernel = plan._place_at(device).kernel
    if kernel.active_set or kernel.index_set:
        # every sample live, in order: the map and count the plan owns for this shape
        every = ActiveSet(mask=np.zeros(spec["n"], dtype=bool)).arrays(plan)
        planes |= {name: maker.copy_of(array) for name, array in every.items()}
    return plan.bind(layout="samples_last", **planes)


def _register(spec: dict, bound, place: tuple) -> None:
    """Register the member at ``place`` of the recipe ``spec`` describes, over the bound plan ``bound`` there, unless that
    member is registered already (the plan is then dropped)."""
    with LOCK:
        if (spec["key"], place) in _LIVE:
            bound.close()
            return
        try:
            bound._door.launch_recipe(
                bound.handle,
                spec["operands"],
                spec["results"],
                zero=spec["zero"],
                aliases=[tuple(pair) for pair in spec["aliases"]],
                key=spec["key"],
            )
        except BaseException:
            bound.close()
            raise
        _LIVE[spec["key"], place] = (bound._door, bound)
        _free_at_exit()


def _places(device_type: int | None = None, platform: str | None = None) -> list:
    """The DLPack places of the devices JAX lists, of ``platform`` or of every platform with ``device_type``, each once and
    in JAX's order. Read off an array on each, so the framework's own devices decide, never a name in hawk; the host's
    devices share one place."""
    places = []
    for device in jax.devices(platform) if platform else jax.devices():
        kind, ordinal = jax.device_put(
            np.zeros(1, np.float32), device
        ).__dlpack_device__()
        place = int(kind), int(ordinal)
        if place not in places and device_type in (None, place[0]):
            places.append(place)
    return places


class _Recipes:
    """The launch recipes of one level: one for each platform, float mode, sample count and parameter-cell count it was
    lowered for, made at the first lowering with a member for every device JAX lists for the platform, and kept until the
    process exits. A member runs a plan of its own, never one an ordinary launch uses."""

    def __init__(self) -> None:
        self._numbers: dict = {}

    def number(self, level, platform, mode, n, cells) -> tuple:
        """``(door, recipe key, convention)`` of ``level`` lowered for ``platform`` for ``n`` samples; the runtime is one
        member's, for the platform's handler."""
        key = (platform, mode, n, cells)
        with LOCK:
            made = self._numbers.get(key)
            if made is None:
                made = self._numbers[key] = self._make(level, platform, mode, n, cells)
            return made

    def _make(self, level, platform, mode, n, cells) -> tuple:
        """Deploy ``level``, bind a plan of its own over placeholder planes on every device of ``platform``, register each
        as a member of one recipe and leave the manifest :func:`preload` reads."""
        sig = level.sig
        plan = level.plan(mode)
        places = _places(platform=platform)
        # the devices of one platform share a target: the plan's kernel on the first one's runtime states the names
        known = plan._place_at(places[0]).kernel.program.names
        spec = {
            "device_type": places[0][0],
            "n": n,
            "cells": cells,
            "cell_plane": sig.cell_plane if sig.per_cell else None,
            "cell_dtype": sig.dtype(sig.cell_plane, mode).name
            if sig.per_cell
            else None,
            "planes": {
                name: [list(sig.shape(name, n, cells)), sig.dtype(name, mode).name]
                for name in (*sig.inputs, *sig.outputs)
                if name in known
            },
        }
        members = [(place, _bind_placeholders(plan, place, spec)) for place in places]
        # the kernel on the runtime of the bound place: its target states the unit's digest and slots
        placed = members[0][1].kernel
        convention = _Convention(level, known, placed.slot)
        build = plan.kernel.path
        spec |= {
            "key": _recipe_key(
                placed.sidecar["digest"],
                spec["device_type"],
                mode,
                n,
                cells,
                convention,
            ),
            "kernel": plan.kernel.surface["kernel"],
            "operands": convention.operands,
            "results": convention.results,
            "zero": convention.zero,
            "aliases": convention.aliases,
        }
        for place, bound in members:
            _register(spec, bound, place)
        manifest = build.parent / f"{spec['key']:016x}{_MANIFEST}"
        if not manifest.exists():
            # written whole, then moved into place, so a process reading the folder never sees half of it
            partial = manifest.with_suffix(f".{os.getpid()}.tmp")
            partial.write_text(json.dumps(spec))
            partial.replace(manifest)
        return members[0][1]._door, spec["key"], convention


def _register_handler(door) -> None:
    """Register the launch handler with JAX for the platform of ``door``'s memory: the handler of a device platform when the
    runtime's context states a device memory type, else the host platform's. Registering it again is harmless: the name and
    the capsule are the same."""
    info = door.ctx_info()
    on_device = not _place.host_type(info["device_type"])
    jax.ffi.register_ffi_target(
        TARGET, _aerie.launch_target(on_device), platform=info["platform"]
    )


def preload(cache_dir) -> list:
    """Register every recipe that a function lowered with ``cache_dir`` as its ``cache_dir=`` left there, with a member for
    every device of the recipe's device type JAX lists, so a module that names them (a ``jax.export`` artifact, or a
    compilation-cache hit in a fresh process) runs without the function being traced again. A recipe left by an earlier
    release names one device and is refused: lower and export the module again. Returns the keys registered."""
    keys = []
    with LOCK:
        for path in sorted(Path(cache_dir).rglob(f"*{_MANIFEST}")):
            spec = json.loads(path.read_text())
            if "device_type" not in spec:
                raise HawkError(
                    f"{_WHO}: {path} is a launch recipe of an earlier release, made for one device; lower the "
                    "function and export the module again with this release"
                )
            for place in _places(device_type=spec["device_type"]):
                structure = hawk.HostTeam if place == _place.HOST else hawk.DeviceKernel
                plan = hawk.plan(hawk.load(path.parent, spec["kernel"]), structure)
                bound = _bind_placeholders(plan, place, spec)
                # a process that never traced the function has not registered the handler either
                _register_handler(bound._door)
                _register(spec, bound, place)
            keys.append(spec["key"])
    return keys


class _Convention:
    """What one call of a level passes the launch handler, in slot numbers.

    :ivar operands: the slot of each input, in input order; ``None`` for an input the
        kernel does not read or one that comes back aliased to its result.
    :ivar results: the slot of each result buffer: a plane's, a cell's one for each column.
    :ivar span: ``{output name: its result buffers (a range of indices into results)}``.
    :ivar zero: the results the handler clears before the launch (all that carry no input).
    :ivar aliases: ``(operand index, result index)`` of a carried plane and of the mask a
        kernel finishes: the result is the operand's own memory.
    """

    def __init__(self, level, known, slot_of) -> None:
        """Read the convention off ``level``'s signature; ``known`` are the names the
        deployed kernel declares and ``slot_of`` gives a plane's slot number."""
        sig = level.sig
        carried = set(sig.state) | ({sig.terminated} if sig.finishes else set())
        self.operands = [
            None if name in carried or name not in known else slot_of(name)
            for name in sig.inputs
        ]
        self.results, self.span = [], {}
        for name in sig.outputs:
            columns = sig.shape(name, 0)[0] if name in sig.cells else 1
            first = len(self.results)
            self.span[name] = range(first, first + columns)
            self.results += [slot_of(plane) for plane in _ir.planes(name, columns)]
        self.zero = [
            i for name in sig.outputs if name not in carried for i in self.span[name]
        ]
        self.aliases = [
            (sig.inputs.index(name), self.span[name][0]) for name in sorted(carried)
        ]


# -- the primitive per level ---------------------------------------------------------


def _primitive(level, owner):
    """The JAX primitive of ``level``, made (and its rules registered) once."""
    with LOCK:
        made = level.slots.get("jax")
        if made is None:
            made = _Prim(level, owner)
            level.slots["jax"] = made
            level.slots["recipes"] = _Recipes()
        return made


class _Prim:
    """The primitive of one level and its rules: abstract evaluation, lowering, forward
    mode, the transpose of a forward level and batching."""

    def __init__(self, level, owner):
        self.level, self.owner = level, owner
        self.sig = level.sig
        p = jex.core.Primitive(f"hawk_{level.name}")
        p.multiple_results = True
        # ``n``: the sample count, given when no input plane is per sample (the
        # vjp of a kernel whose only output is a cell reads the cell's cotangent)
        eager = jax.jit(lambda *a, n=None: p.bind(*a, n=n), static_argnames=("n",))
        p.def_impl(lambda *a, n=None: eager(*a, n=n))
        p.def_abstract_eval(self._abstract)
        ad.primitive_jvps[p] = self._jvp
        if level.kind == "jvp":
            ad.primitive_transposes[p] = self._transpose
        batching.primitive_batchers[p] = self._batch
        mlir.register_lowering(p, self._lower)
        self.prim = p

    def __call__(self, *operands, n=None):
        return self.prim.bind(*operands, n=n)

    # -- shapes ---------------------------------------------------------------------
    def _mode_n(self, avals, n=None):
        """``(float mode, sample count)`` of a call over ``avals``, each input checked
        against the shape and dtype the kernel declares for them."""
        sig = self.sig
        mode = call_mode(
            f"{_WHO} {self.level.label}",
            [(nm, a.dtype) for nm, a in zip(sig.inputs, avals) if sig.is_float(nm)],
        )
        stated = scalar_plane(sig, {nm: a.shape for nm, a in zip(sig.inputs, avals)})
        counted = (
            stated[1]
            if stated is not None
            else next(
                (
                    a.shape[-1]
                    for nm, a in zip(sig.inputs, avals)
                    if (sig.role[nm] in _SAMPLE_ROLES or nm in sig.state) and a.ndim
                ),
                n,
            )
        )
        if counted is None:
            raise ShapeError(
                f"{_WHO}: {self.level.label!r} needs a per-sample input array"
            )
        cells = self._cells(avals)
        for name, a in zip(sig.inputs, avals):
            want = sig.shape(name, counted, cells)
            dtype = sig.dtype(name, mode)
            if tuple(a.shape) != want:
                raise ShapeError(
                    f"{_WHO}: {self.level.label}: input {name!r} must have shape "
                    f"{want} for n={counted}, got {tuple(a.shape)}"
                )
            if np.dtype(a.dtype) != dtype:
                raise TypeError(
                    f"{_WHO}: {self.level.label}: input {name!r} must be {dtype.name} "
                    f"in a {mode} call, got {np.dtype(a.dtype).name}"
                )
        return mode, counted

    def _cells(self, avals):
        """The entries of a per-cell kernel's parameter tables (1 for any other kernel)."""
        sig = self.sig
        return next(
            (a.shape[0] for nm, a in zip(sig.inputs, avals) if sig.is_table(nm)), 1
        )

    def _abstract(self, *avals, n=None):
        mode, n = self._mode_n(avals, n)
        cells = self._cells(avals)
        return [
            jax.core.ShapedArray(self.sig.shape(o, n, cells), self.sig.dtype(o, mode))
            for o in self.sig.outputs
        ]

    # -- lowering ---------------------------------------------------------------------
    def _lower(self, ctx, *args, n=None):
        mode, n = self._mode_n(ctx.avals_in, n)
        run = self._launch(
            ctx.module_context.platforms, mode, n, self._cells(ctx.avals_in)
        )
        return mlir.lower_fun(run, multiple_results=True)(ctx, *args)

    def _launch(self, platforms, mode, n, cells):
        """The function of one lowering: its operands in, the kernel's outputs out, by one
        foreign call of the launch handler on the recipe of this lowering, whose member for
        the device XLA runs the call on launches it."""
        if len(platforms) != 1:
            raise HawkError(
                f"{_WHO}: {self.level.label!r} is lowered for {list(platforms)}; the launch "
                "runs on the memory of one platform, so lower it for one"
            )
        sig, level = self.sig, self.level
        door, number, convention = level.slots["recipes"].number(
            level, platforms[0], mode, n, cells
        )
        _register_handler(door)
        shapes = [
            jax.ShapeDtypeStruct(
                sig.shape(o, n, cells) if o not in sig.cells else (1,),
                sig.dtype(o, mode),
            )
            for o in sig.outputs
            for _ in convention.span[o]
        ]
        aliases = {operand: result for operand, result in convention.aliases}
        call = jax.ffi.ffi_call(TARGET, shapes, input_output_aliases=aliases or None)

        def run(*operands):
            out = call(*operands, recipe=np.int64(number))
            return [
                out[convention.span[o][0]]
                if len(convention.span[o]) == 1 and o not in sig.cells
                else jnp.concatenate([out[i] for i in convention.span[o]])
                for o in sig.outputs
            ]

        return run

    # -- forward mode -----------------------------------------------------------------
    def _jvp(self, primals, tangents, *, n=None):
        level, sig = self.level, self.sig
        outs = self.prim.bind(*primals, n=n)
        by = dict(zip(sig.inputs, primals))
        live = [
            (nm, t)
            for nm, t in zip(sig.inputs, tangents)
            if nm in level.wrt and type(t) is not ad.Zero
        ]
        zero_out = [_zero(o) for o in outs]
        if level.wrt == () and any(
            type(t) is not ad.Zero and sig.differentiable(nm)
            for nm, t in zip(sig.inputs, tangents)
        ):
            raise NotImplementedError(
                f"{_WHO}: {level.label!r} was wrapped with wrt=() (forward-only): it has no "
                "derivative, so jax.grad / jvp / vjp through it is refused; "
                "wrap it without wrt=() to differentiate it"
            )
        if not live:
            return outs, zero_out
        derived = level.derived("jvp")
        names = level.names("jvp")
        given = dict(live)
        for w in level.wrt:
            p = by[w]
            by[names[w]] = given.get(w, jnp.zeros(p.shape, p.dtype))
        touts = _primitive(derived, self.owner)(
            *(by[k] for k in derived.sig.inputs), n=n
        )
        res = []
        for o, z in zip(sig.outputs, zero_out):
            t = names.get(o) if o != sig.terminated else None
            res.append(
                touts[derived.sig.outputs.index(t)] if t in derived.sig.outputs else z
            )
        return outs, res

    # -- reverse mode: the transpose of a jvp level is the vjp of its base -------------
    def _transpose(self, cts, *args, n=None):
        level = self.level
        # the vjp may read no per-sample plane (a cell's cotangent only): it is
        # told the sample count this call ran over
        _, n = self._mode_n(
            [a.aval if ad.is_undefined_primal(a) else jax.typeof(a) for a in args], n
        )
        base = level.base
        tangent_of = {d: w for w, d in base.names("jvp").items() if w in base.wrt}
        known = {}
        for name, a in zip(level.sig.inputs, args):
            if ad.is_undefined_primal(a):
                if name not in tangent_of:
                    raise NotImplementedError(
                        f"{_WHO}: {level.label!r} is linear in its tangents only; "
                        f"{name!r} cannot be transposed"
                    )
            else:
                known[name] = a
        reverse = base.derived("vjp")
        bars = base.names("vjp")
        jnames = base.names("jvp")
        by = dict(known)
        for o in base.sig.outputs:
            if o == base.sig.terminated or o not in bars:
                continue
            t = jnames.get(o)
            if t not in level.sig.outputs:  # no tangent output: a zero cotangent
                sized = [
                    (nm, a)
                    for nm, a in zip(level.sig.inputs, args)
                    if level.sig.role[nm] in _SAMPLE_ROLES
                ]
                _, a = sized[0]
                aval = a.aval if ad.is_undefined_primal(a) else a
                mode = next(
                    np.dtype(x.aval.dtype if ad.is_undefined_primal(x) else x.dtype)
                    for k, x in zip(level.sig.inputs, args)
                    if level.sig.is_float(k)
                )
                by[bars[o]] = jnp.zeros(base.sig.shape(o, aval.shape[-1]), mode)
                continue
            ct = cts[level.sig.outputs.index(t)]
            if type(ct) is ad.Zero:
                ct = jnp.zeros(ct.aval.shape, ct.aval.dtype)
            by[bars[o]] = ct
        missing = [nm for nm in reverse.sig.inputs if nm not in by]
        if missing:
            raise NotImplementedError(
                f"{_WHO}: transposing {level.label!r} needs {missing}, which are "
                "not known primal values here"
            )
        grads = _primitive(reverse, self.owner)(
            *(by[k] for k in reverse.sig.inputs), n=n
        )
        res = []
        for name, a in zip(level.sig.inputs, args):
            if not ad.is_undefined_primal(a):
                res.append(None)
                continue
            w = tangent_of[name]
            aval = a.aval
            g_name = bars.get(w)
            if g_name not in reverse.sig.outputs:
                res.append(ad.Zero(aval))
                continue
            g = grads[reverse.sig.outputs.index(g_name)]
            if tuple(g.shape) != tuple(
                aval.shape
            ):  # a per-sample term: sum it to the cell
                g = (g if g_name in reverse.sig.cells else jnp.sum(g)).reshape(
                    aval.shape
                )
            res.append(g.astype(aval.dtype))
        return res

    # -- vmap ---------------------------------------------------------------------------
    def _batch(self, args, dims, *, n=None):
        sig = self.sig
        size = next(a.shape[d] for a, d in zip(args, dims) if d is not None)
        batched_param = any(
            d is not None and sig.is_cell(nm) for nm, d in zip(sig.inputs, dims)
        )
        # a Param's gradient is a sum over the folded samples: one entry per batch entry
        twin = (
            self.level.cell_twin()
            if (batched_param or sig.cells) and not sig.per_cell
            else None
        )
        if (
            twin is not None
            and set(sig.inputs) <= set(twin.sig.inputs)
            and set(sig.outputs) <= set(twin.sig.outputs)
        ):
            return self._batch_cells(twin, args, dims, size, n)
        # a batched cell input, or a cell output (a sum over the folded samples), cannot fold;
        # nor can a per-cell kernel (its cell index counts the samples of one entry)
        if sig.cells or batched_param or sig.per_cell:
            moved = [
                jnp.moveaxis(a, d, 0) if d is not None else None
                for a, d in zip(args, dims)
            ]

            def one(xs):
                return self.prim.bind(
                    *(x if x is not None else a for x, a in zip(xs, args)), n=n
                )

            outs = jax.lax.map(one, moved)
            return outs, [0] * len(outs)
        folded = [
            a if sig.is_cell(nm) else _fold(a, d, size)
            for nm, a, d in zip(sig.inputs, args, dims)
        ]
        outs = self.prim.bind(*folded, n=None if n is None else n * size)
        res = [o.reshape(o.shape[:-1] + (o.shape[-1] // size, size)) for o in outs]
        return res, [o.ndim - 1 for o in res]

    def _batch_cells(self, twin, args, dims, size, n):
        """A batch of ``Param`` values as ONE launch over ``n * size`` samples, sample ``i``
        of entry ``b`` at ``i * size + b`` reading cell ``b`` of the parameter tables
        (entry ``b`` of a table is its gradient too: the table's scatter is the sum over
        the samples that read it)."""
        sig = self.sig
        by = {nm: (a, d) for nm, a, d in zip(sig.inputs, args, dims)}
        folded = []
        for name in twin.sig.inputs:
            a, d = by[name]
            if sig.is_cell(name):
                a = (
                    jnp.broadcast_to(a, (size,))
                    if d is None
                    else jnp.moveaxis(a, d, 0).reshape(size)
                )
            else:
                a = _fold(a, d, size)
            folded.append(a)
        outs = _primitive(twin, self.owner)(*folded, n=None if n is None else n * size)
        res, bdims = [], []
        for name in sig.outputs:
            o = outs[twin.sig.outputs.index(name)]
            if name in sig.cells:  # a sum over the samples: one entry per cell
                res.append(o.reshape(size, 1))
                bdims.append(0)
            else:
                res.append(o.reshape(o.shape[:-1] + (o.shape[-1] // size, size)))
                bdims.append(o.ndim)
        return res, bdims


def _fold(a, d, size):
    """A plane batched along axis ``d`` (or not at all) as one sample axis, sample-major."""
    if d is None:
        a = jnp.broadcast_to(a[..., None], a.shape + (size,))
    else:
        a = jnp.moveaxis(a, d, -1)
    return a.reshape(a.shape[:-2] + (a.shape[-2] * size,))


def _zero(x):
    """The symbolic zero tangent of ``x`` (float0 for a bool or integer)."""
    return ad.Zero(jax.typeof(x).to_tangent_aval())


# -- a JAX function as a step of a graph ------------------------------------------ #
def node(
    fn: Callable, *, reads: Mapping, writes: Mapping, name: str | None = None
) -> BoundHostStep:
    """A JAX function as a step of a :class:`hawk.Graph`:
    ``g.add(node(jax.jit(fn), reads={"w": w}, writes={"y": y}))``.

    :param fn: takes one JAX array per entry of ``reads``, in order, and returns one per
        entry of ``writes``, in order (a tuple or list for several). Jit it: the host
        runs it at every replay.
    :param reads: ``{name: array}`` of what ``fn`` is given.
    :param writes: ``{name: array}`` its results are copied into. An array updated in
        place is in both, under one name.
    :param name: the node's name (default: the function's).
    :returns: a bound step, as :func:`hawk.host_step` makes one;
        ``.step.reverse(function)`` gives it a gradient.

    The arrays are NumPy's on the host and CuPy's on a device, all in one place. The
    node runs in its place in the graph, on the arrays' device whatever device is
    current, and the host waits there until the results are copied. A 64-bit array
    needs ``jax_enable_x64``.
    """
    label = getattr(fn, "__name__", "jax_function") if name is None else name
    where = f"{_WHO}.node {label!r}"
    reads, writes = dict(reads), dict(writes)
    for key in reads.keys() & writes.keys():
        if reads[key] is not writes[key]:
            raise HawkError(
                f"{where}: {key!r} names one array in reads and another in writes; give "
                "the two arrays two names"
            )
    planes = {**reads, **writes}
    # asked here: the node's callback must not launch on its own context
    host = _place.door_of(_place.HOST).ctx_info()["platform"]

    def run(**arrays) -> None:
        with _on_device_of(arrays):  # the thread's device is put back after the node
            # a written array is handed over as a copy: a result may alias its argument,
            # and would change while the results before it are copied
            given = [
                _into_jax(
                    where, k, arrays[k].copy() if k in writes else arrays[k], host
                )
                for k in reads
            ]
            results = jax.block_until_ready(fn(*given))
            if not isinstance(results, (tuple, list)):
                results = (results,)
            if len(results) != len(writes):
                raise HawkError(
                    f"{where}: fn returned {len(results)} arrays for the writes "
                    f"{list(writes)}; return one each, in order"
                )
            # entered again: running fn may have left another device current
            with _on_device_of(arrays) as library:
                values = [library.from_dlpack(result) for result in results]
                if writes:
                    copy_returned(where, values, list(writes), arrays)
                if library is not np:
                    # JAX may reuse a result's memory once it is dropped, and the
                    # library orders only its own stream: the copies finish here
                    library.cuda.get_current_stream().synchronize()

    found = _place.place_of(planes, where)
    if found is not None and found[0] != _place.HOST:
        _require_cupy(where, planes)
    step = HostStep(run, name=label, writes={key: key in writes for key in planes})
    return BoundHostStep(step, planes)


def _require_cupy(where: str, planes: dict) -> None:
    """Refuse a device array that is not CuPy's: a node copies its results with CuPy."""
    import cupy

    for key, array in planes.items():
        if not isinstance(_place.unmarked(array), cupy.ndarray):
            raise HawkError(
                f"{where}: {key!r} is a {type(array).__name__}; a node on a device takes "
                "CuPy arrays (cupy.from_dlpack makes one without a copy)"
            )


@contextlib.contextmanager
def _on_device_of(arrays: dict):
    """Yield the array library of a node's ``arrays``; for device arrays CuPy, with
    their device current inside the block and the caller's again after it."""
    first = next(iter(arrays.values()))
    if _place.device_of(first) == _place.HOST:
        yield np
        return
    import cupy

    with _place.card_current(first):
        yield cupy


def _into_jax(where: str, key: str, array, host: str):
    """The array ``array`` of a node as a JAX array in the same place; ``host`` is JAX's name of the host platform."""
    if _place.device_of(array) == _place.HOST:
        # not from_dlpack: JAX asks for the old capsule, which cannot say read-only
        given = jax.device_put(array, jax.devices(host)[0])
    else:
        given = jax.dlpack.from_dlpack(array)
    if given.dtype != array.dtype:
        raise HawkError(
            f"{where}: JAX made the {array.dtype} array {key!r} a {given.dtype} one; "
            'call jax.config.update("jax_enable_x64", True) first'
        )
    return given
