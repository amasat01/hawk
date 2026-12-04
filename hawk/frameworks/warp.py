# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A hawk per-sample kernel inside a Warp program: :func:`function`.

``fn = function(kernel)`` is a callable over ``wp.array`` planes. A call binds the
arrays into a plan of the deployed kernel and launches it on the door of their place:
on Warp's current stream of the arrays' device, stated through :class:`hawk.Stream` (no
host sync, so it orders after earlier Warp launches and before later ones, and a
``wp.ScopedCapture`` records it), or on the host for CPU arrays.

``wp.Tape``: inside ``with wp.Tape()`` (or with ``tape=``) a call whose inputs ask for a
gradient records a backward, and ``tape.backward()`` runs the reverse-mode kernel hawk
derives (:func:`hawk.diff.vjp`), adding each plane's gradient to its ``.grad``. A
``Param`` is read from a one-cell array and its gradient is the cell the library sums
over the samples. Reverse mode only: ``Tape.record_func`` has no forward mode and no
second derivative. The gradients are those of the primal arrays as they are when
``backward`` runs, as for any Warp launch.

Carried state: a ``Mutable`` plane the kernel reads before it writes is an input too
and comes back as a new array that starts as a copy of it, so a sample the kernel does
not step (a terminated one) keeps its value and the input still holds the value before
the step. Under a tape its gradient follows hawk's one-step reverse
(:func:`hawk.diff.step_vjp`) and a terminated sample passes its incoming gradient
through unchanged, so a multi-step loop needs no ``where``. Passing the input array
itself as ``out=`` steps in place, which is refused under a tape.

Planes are component-major: ``(n,)`` for a scalar, ``(width, n)`` for a vector,
``(1,)`` for a ``Param``, one value per column for a sum over samples. The build follows
the call's dtype, float32 or float64; a narrower float plane is cast up on the device
with a :class:`~hawk.frameworks.LayoutWarning` and the cast is on the tape. Outputs are
zeroed before the launch (a terminated sample stays zero); a ``Terminated`` mask the
kernel finishes comes back as the last output, a copy of the input mask.

Bound plans are kept, one for each set of arrays (address, shape and dtype of every
plane, and the stream), and each holds its arrays, so an address is not reused while
its plan lives. Outside captures the sixteen most recently used sets are kept; a loop
that makes new arrays on every call would otherwise grow without bound. A set made by
:meth:`WarpFunction.prepare` or launched inside a capture is kept as long as the
function, because a captured graph replays the plan's own memory: keep the function
alive as long as its graphs.

Capture: a plan cannot be bound while a graph capture is open, so call
:meth:`WarpFunction.prepare` with the arrays (or run the call once on them) before
``wp.capture_begin``, and pass the same ``out=`` arrays inside. A call is bound and
launched on the device's current stream, so a capture on a stream of your own needs
that stream current (``wp.ScopedStream``) around the preparation and the capture. A CPU
graph capture records Warp's own launches only, so a call on CPU arrays inside one is
refused.

warp is imported by this submodule only: ``import hawk`` stays warp-free.
"""

from __future__ import annotations

import contextlib
import threading
import weakref
from collections import OrderedDict
from typing import Any

import numpy as np
import warp as wp

import hawk
from hawk import _place, streams
from hawk.errors import HawkError
from hawk.runner import ActiveSet

from ._kernel_planes import call_mode, promote
from ._layout import warn_promoted
from ._tower import LOCK, Level

__all__ = ["WarpFunction", "function"]

_WHO = "hawk.frameworks.warp"

#: The bound argument sets kept for a function outside captures.
_KEPT = 16

#: The Warp release whose private active-tape attribute this module reads.
_SUPPORTED_WARP = "1.17"

#: The handle of CUDA's legacy default stream, which Warp states as ``None``; a hawk
#: stream reads ``0`` as the library's own queue.
_LEGACY_STREAM = 1


def function(kernel, *, wrt=None, cache_dir=None, options=None):
    """Wrap ``kernel`` as a callable over Warp arrays, with gradients on a ``wp.Tape``.

    :param kernel: a per-sample hawk kernel (``@hawk.kernel``). Its inputs may be
        ``Scalar`` / ``Vector`` / ``Matrix`` planes, ``Param`` cells and a ``Terminated``
        mask; its outputs are ``Mutable`` planes and sums over samples.
    :param wrt: names to differentiate (default: every float input it reads); ``()``
        wraps the kernel forward-only.
    :param cache_dir: where builds are kept (default: hawk's own build folder). Give one
        folder to every process that should share builds.
    :param options: the target options of the build (``{"<target id>.<key>": value}``, as
        :func:`hawk.deploy` takes them), one value for the kernel and its derivative.
    :returns: a :class:`WarpFunction`.
    """
    return WarpFunction(kernel, wrt=wrt, cache_dir=cache_dir, options=options)


@wp.kernel
def _add(dst: wp.array2d(dtype=Any), src: wp.array2d(dtype=Any)):
    i, j = wp.tid()
    dst[i, j] = dst[i, j] + src[i, j]


@wp.kernel
def _add_where(
    dst: wp.array2d(dtype=Any),
    src: wp.array2d(dtype=Any),
    mask: wp.array(dtype=wp.bool),
    finished: wp.bool,
):
    # adds the samples (columns) whose mask equals ``finished``
    i, j = wp.tid()
    if mask[j] == finished:
        dst[i, j] = dst[i, j] + src[i, j]


def _accumulate(kernel, dst, src, *selection) -> None:
    """Launch one of this module's accumulation kernels over the planes ``dst`` and
    ``src``, each taken as ``(width, n)``, off every tape; ``selection`` is the kernel's
    mask and the value of it that is added."""
    wide = [a if a.ndim == 2 else a.reshape((1, a.shape[0])) for a in (dst, src)]
    wp.launch(
        kernel,
        dim=wide[0].shape,
        inputs=[*wide, *selection],
        device=dst.device,
        record_tape=False,
    )


def _copy_values(dst, src) -> None:
    """Copy the values of ``src`` into ``dst`` and nothing else: ``wp.copy`` of the arrays
    themselves would also copy gradients and record itself on a tape, while a carried
    plane's backward accounts for the copy."""
    plain = [
        wp.array(ptr=a.ptr, dtype=a.dtype, shape=a.shape, device=a.device, copy=False)
        for a in (dst, src)
    ]
    wp.copy(*plain)


def _np_dtype(array) -> np.dtype:
    return np.dtype(wp.dtype_to_numpy(array.dtype))


def _active_tape():
    """The ``wp.Tape`` recording now, or ``None``. Warp has no public accessor, so its
    runtime attribute is read here and nowhere else; a Warp without it is refused."""
    context = getattr(getattr(wp, "_src", None), "context", None)
    runtime = getattr(context, "runtime", None)
    if not hasattr(runtime, "tape"):
        raise HawkError(
            f"{_WHO}: cannot find Warp's recording tape (wp._src.context.runtime.tape is "
            f"missing in warp {wp.config.version}); this bridge reads it as warp "
            f"{_SUPPORTED_WARP} states it. Pass tape= to the call, or install that release"
        )
    return runtime.tape


def _stream_of(device):
    """Warp's current stream of ``device``, or ``None`` on the CPU."""
    return device.stream if device.is_cuda else None


def _on(stream):
    """The scope that puts hawk's launches on the Warp ``stream`` (nothing on the CPU)."""
    if stream is None:
        return contextlib.nullcontext()
    return hawk.Stream(stream.cuda_stream or _LEGACY_STREAM)


class _Bound:
    """One bound argument set: the plan, the arrays it holds (the caller's and the
    bridge's own) by plane name, and the Warp stream it runs on."""

    def __init__(self, plan, planes: dict, stream) -> None:
        self.plan = plan
        self.planes = planes
        self.stream = stream
        # the finalizer holds the stream, so the collector cannot destroy it first
        weakref.finalize(self, _close, plan, stream)


def _close(plan, _stream) -> None:
    """Close ``plan`` while ``_stream`` still exists: the library releases the plan's
    own memory on the stream it was bound for."""
    plan.close()


def _bind(level, mode, planes, stream) -> _Bound:
    """Deploy ``level`` and bind ``planes`` into a plan of its own."""
    plan = level.plan(mode)
    known = plan.kernel.declared_names()
    given = {name: array for name, array in planes.items() if name in known}
    device = _place.device_of(next(iter(given.values())))
    if plan.kernel.active_set:
        # every sample live, in order: the map and count this bound set owns
        n = max(a.shape[-1] for a in given.values())
        every = ActiveSet(mask=np.zeros(n, dtype=bool)).planes(plan)
        maker = _place.Maker.at(device)
        given |= {name: maker.copy_of(array) for name, array in every.items()}
    with _on(stream):
        if stream is not None:
            # the library releases the plan's own memory behind the work on this stream
            streams.apply(_place.door_of(device))
        bound = plan.bind(layout="samples_last", **given)
    return _Bound(bound, planes, stream)


def _launch(entry: _Bound) -> None:
    with _on(entry.stream):
        entry.plan.launch()


class _Plans:
    """The bound sets of one function: the most recently used ones, and those a capture
    or :meth:`WarpFunction.prepare` pinned."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._recent: OrderedDict = OrderedDict()
        self._pinned: dict = {}

    def get(self, key, make, *, pin) -> _Bound | None:
        """The set of ``key``, made by ``make`` on the first ask (``None``: never make);
        ``pin`` keeps it as long as the function."""
        with self._lock:
            entry = self._pinned.get(key)
            if entry is not None:
                return entry
            entry = self._recent.pop(key, None)
            if entry is None:
                if make is None:
                    return None
                entry = make()
            if pin:
                self._pinned[key] = entry
            else:
                self._recent[key] = entry
                while len(self._recent) > _KEPT:
                    # dropped, not closed: a launch on another thread may still hold it
                    self._recent.popitem(last=False)
            return entry


def _key(level, device, stream, arrays: dict) -> tuple:
    """What names a bound set: the level, the place, the stream and, for each array,
    its address, shape and dtype (``None`` for an absent one)."""
    return (
        level,
        str(device),
        None if stream is None else stream.cuda_stream,
        tuple(
            (name, None if a is None else (a.ptr, tuple(a.shape), a.dtype))
            for name, a in arrays.items()
        ),
    )


class WarpFunction:
    """A hawk kernel as a callable over Warp arrays (see :func:`function`).

    :ivar name: the kernel's name.
    :ivar inputs: the input names, in positional order.
    :ivar outputs: the output names, in return order: the kernel's own slot order, the
        ``Terminated`` mask last when :attr:`finishes_terminated`.
    :ivar wrt: the inputs that get a gradient.
    :ivar finishes_terminated: whether the kernel's body finishes its mask.
    """

    def __init__(self, kernel, *, wrt=None, cache_dir=None, options=None):
        """Read ``kernel`` as a bridge binds it; nothing is deployed until the first
        call or :meth:`prepare`."""
        with LOCK:
            self._root = Level(
                promote(kernel),
                wrt=wrt,
                who=_WHO,
                label=kernel.name,
                options=options,
                cache_dir=cache_dir,
            )
        sig = self._root.sig
        self.name = kernel.name
        self.inputs = tuple(
            n for n in kernel.planes if n in sig.role and n in sig.inputs
        )
        self.outputs = sig.outputs
        self.finishes_terminated = sig.finishes
        differentiable = any(sig.differentiable(n) for n in sig.inputs)
        self.wrt = tuple(self._root.wrt) if differentiable else ()
        self._plans = _Plans()

    def __repr__(self) -> str:
        return (
            f"WarpFunction({self.name!r}, inputs={list(self.inputs)}, "
            f"outputs={list(self.outputs)}, wrt={list(self.wrt)})"
        )

    def __call__(self, *args, out=None, tape=None, **kwargs):
        """Run the kernel on ``args`` / ``kwargs`` (arrays, in input order or by name);
        its outputs (bare when there is one).

        :param out: preallocated output arrays (a tuple in output order, or a dict by
            name), zeroed first; the others are made here.
        :param tape: the ``wp.Tape`` to record on (default: the one recording now).
        """
        values, device, n = self._values(args, kwargs)
        capturing = device.is_capturing
        if capturing and not device.is_cuda:
            raise HawkError(
                f"{_WHO}: {self.name!r} runs on the host, which a Warp CPU graph capture "
                "does not record (its replay would skip it); call it outside the capture, "
                "or capture on a CUDA device"
            )
        mode = self._mode(values)
        asks = any(
            v.requires_grad
            for k, v in values.items()
            if self._root.sig.differentiable(k)
        )
        if asks and tape is None:
            tape = _active_tape()
        asks = asks and tape is not None
        if asks and not self.wrt:
            self._refuse_forward_only()
        recording = asks and any(values[k].requires_grad for k in self.wrt)
        values = self._promoted(values, mode, may_copy=not capturing)
        if capturing and set(self._given_out(out)) != set(self.outputs):
            raise HawkError(
                f"{_WHO}: {self.name!r}: a Warp graph capture is open, so pass out= with "
                "the arrays that fn.prepare(...) returned (or an earlier call used)"
            )
        outs = self._outputs(values, out, device, n, mode, recording)
        stream = _stream_of(device)
        entry = self._forward(values, outs, device, mode, stream, pin=capturing)
        self._reset(values, outs)
        _launch(entry)
        if recording:
            self._record(tape, values, dict(zip(self.outputs, outs)), device, n, mode)
        return outs[0] if len(outs) == 1 else tuple(outs)

    def prepare(self, *args, out=None, backward=False, **kwargs):
        """Deploy the kernel and bind it to these arrays before a graph capture, without
        launching, and keep the bound plan as long as the function. ``args``, ``kwargs``
        and ``out`` are those of the call; ``backward=True`` also binds the reverse
        kernel for a ``tape.backward()`` inside the capture. The plan is bound for the
        stream that is current now.

        :returns: the output arrays, as the call returns them: pass them as ``out=``.
        """
        values, device, n = self._values(args, kwargs)
        if device.is_capturing:
            raise HawkError(
                f"{_WHO}: {self.name!r}: prepare() binds a plan, which cannot be done "
                "while a graph capture is open; call it before wp.capture_begin"
            )
        if backward and not self.wrt:
            self._refuse_forward_only()
        mode = self._mode(values)
        values = self._promoted(values, mode, may_copy=False)
        outs = self._outputs(values, out, device, n, mode, backward)
        stream = _stream_of(device)
        self._forward(values, outs, device, mode, stream, pin=True)
        if backward:
            outputs = dict(zip(self.outputs, outs))
            self._adjoint_bound(values, outputs, device, n, mode, stream, pin=True)
        return outs[0] if len(outs) == 1 else tuple(outs)

    def _refuse_forward_only(self):
        raise HawkError(
            f"{_WHO}: {self.name!r} was wrapped with wrt=() (forward-only): it has no "
            "derivative to record on a tape; wrap it without wrt=() to differentiate it, "
            "or call it outside the tape"
        )

    # -- the arguments ---------------------------------------------------------------
    def _values(self, args, kwargs) -> tuple:
        """``({input: array}, device, sample count)`` of a call, each input given once
        and checked against the shape the kernel declares."""
        if len(args) > len(self.inputs):
            raise TypeError(
                f"{self.name}: takes {len(self.inputs)} inputs {list(self.inputs)}, "
                f"got {len(args)}"
            )
        values = dict(zip(self.inputs, args))
        for name, value in kwargs.items():
            if name not in self.inputs:
                raise TypeError(
                    f"{self.name}: {name!r} is not an input (inputs: {list(self.inputs)})"
                )
            if name in values:
                raise TypeError(f"{self.name}: input {name!r} given twice")
            values[name] = value
        missing = [n for n in self.inputs if n not in values]
        if missing:
            raise TypeError(f"{self.name}: missing input(s) {missing}")
        sig = self._root.sig
        for name, array in values.items():
            self._check_array(name, array)
        devices = {str(a.device): name for name, a in values.items()}
        if len(devices) > 1:
            raise ValueError(
                f"{self.name}: the planes of one call live on one device, got "
                f"{ {name: device for device, name in devices.items()} }"
            )
        counts = {
            name: a.shape[-1] for name, a in values.items() if not sig.is_cell(name)
        }
        if not counts:
            raise ValueError(
                f"{self.name}: needs a per-sample input plane to count the samples"
            )
        n = next(iter(counts.values()))
        for name, array in values.items():
            want = sig.shape(name, n)
            if tuple(array.shape) != want:
                raise ValueError(
                    f"{self.name}: {name!r} has shape {tuple(array.shape)}, expected "
                    f"{want} for n={n}"
                )
            fixed = None if sig.is_float(name) else sig.dtype(name, "float64")
            if fixed is not None and _np_dtype(array) != fixed:
                raise TypeError(
                    f"{self.name}: {name!r} is {_np_dtype(array).name}, expected "
                    f"{fixed.name}"
                )
        return {n_: values[n_] for n_ in self.inputs}, array.device, n

    def _check_array(self, name, array) -> None:
        if not isinstance(array, wp.array):
            raise TypeError(
                f"{self.name}: {name!r} must be a wp.array, got {type(array).__name__}"
            )
        if wp.types.type_is_composite(array.dtype):
            raise TypeError(
                f"{self.name}: {name!r} has the dtype {array.dtype.__name__}; hawk planes "
                "are component-major arrays of a scalar dtype, shaped (width, n)"
            )
        if not array.is_contiguous:
            raise ValueError(f"{self.name}: {name!r} must be contiguous")

    def _mode(self, values) -> str:
        sig = self._root.sig
        floats = [(k, _np_dtype(v)) for k, v in values.items() if sig.is_float(k)]
        return call_mode(f"{_WHO} {self.name}", floats, promote=True)

    def _promoted(self, values, mode, *, may_copy) -> dict:
        """``values`` with every narrower float plane cast up to ``mode`` on its device,
        by a Warp launch a tape records."""
        sig = self._root.sig
        made = dict(values)
        for name, array in values.items():
            if not sig.is_float(name) or _np_dtype(array) == sig.dtype(name, mode):
                continue
            want = sig.dtype(name, mode)
            if not may_copy:
                raise HawkError(
                    f"{_WHO}: {self.name!r}: plane {name!r} is {_np_dtype(array).name} in "
                    f"a {mode} call, and a cast makes a new array that a capture cannot "
                    f"have bound; pass it as {want.name}"
                )
            warn_promoted(name, _np_dtype(array).name, want.name, stacklevel=2)
            wide = wp.empty(
                array.shape,
                dtype=wp.dtype_from_numpy(want),
                device=array.device,
                requires_grad=array.requires_grad,
            )
            # Warp casts a plane of one axis; both are contiguous, so flat views do
            wp.utils.array_cast(array.flatten(), wide.flatten())
            made[name] = wide
        return made

    def _given_out(self, out) -> dict:
        """``out=`` as ``{output name: array}``."""
        if out is None:
            return {}
        if not isinstance(out, dict):
            if len(out) != len(self.outputs):
                raise ValueError(
                    f"{self.name}: out= needs {len(self.outputs)} arrays {self.outputs}"
                )
            return dict(zip(self.outputs, out))
        unknown = sorted(set(out) - set(self.outputs))
        if unknown:
            raise ValueError(
                f"{self.name}: out= names {unknown}, which are not outputs {self.outputs}"
            )
        return out

    def _outputs(self, values, out, device, n, mode, recording) -> list:
        """The output arrays of a call, in output order: those of ``out`` checked, the
        others made (a float one asks for a gradient when the call is recorded)."""
        sig = self._root.sig
        given = self._given_out(out)
        outs = []
        for name in self.outputs:
            shape, dtype = sig.shape(name, n), sig.dtype(name, mode)
            array = given.get(name)
            if array is None:
                array = wp.empty(
                    shape,
                    dtype=wp.dtype_from_numpy(dtype),
                    device=device,
                    requires_grad=recording and sig.is_float(name),
                )
            else:
                self._check_array(name, array)
                if (tuple(array.shape), array.device, _np_dtype(array)) != (
                    shape,
                    device,
                    dtype,
                ):
                    raise ValueError(
                        f"{self.name}: out[{name!r}] must be {shape} {dtype.name} on "
                        f"{device}"
                    )
                carried = name in sig.state or name == sig.terminated
                if recording and carried and array is values[name]:
                    raise ValueError(
                        f"{self.name}: out[{name!r}] is the input array, and the step "
                        "overwrites the value its gradient needs; pass a new array"
                    )
            outs.append(array)
        return outs

    def _reset(self, values, outs) -> None:
        """Zero the outputs; a carried plane and the finished mask start as a copy of
        their input."""
        sig = self._root.sig
        for name, array in zip(self.outputs, outs):
            if name not in sig.state and name != sig.terminated:
                array.zero_()
            elif array is not values[name]:
                _copy_values(array, values[name])

    # -- the bound sets ----------------------------------------------------------------
    def _bound(self, level, device, stream, arrays, make, *, pin) -> _Bound:
        """The bound set of ``level`` over ``arrays`` (:func:`_key`), made by ``make`` on
        the first ask; inside a capture it must exist already."""
        capturing = device.is_capturing
        key = _key(level, device, stream, arrays)
        entry = self._plans.get(key, None if capturing else make, pin=pin or capturing)
        if entry is None:
            raise HawkError(
                f"{_WHO}: {level.label!r} has no plan bound to these arrays on this "
                "stream, and a Warp graph capture is open (a plan cannot be bound inside "
                "one); call fn.prepare(...) with the same arrays (backward=True for a "
                "tape.backward() inside the capture), or run the call once, before "
                "wp.capture_begin"
            )
        return entry

    def _forward(self, values, outs, device, mode, stream, *, pin) -> _Bound:
        """The bound kernel over the inputs ``values`` and the outputs ``outs``. A
        carried plane is both, so the key holds the two arrays."""
        made = dict(zip(self.outputs, outs))
        arrays = {**values, **{f"out {name}": array for name, array in made.items()}}
        planes = {**values, **made}
        return self._bound(
            self._root,
            device,
            stream,
            arrays,
            lambda: _bind(self._root, mode, planes, stream),
            pin=pin,
        )

    # -- the backward ------------------------------------------------------------------
    def _reverse(self) -> tuple:
        """``(level, names, seeds)``: the reverse kernel, the spelling of each input's
        gradient plane in it, and ``{its cotangent plane: the output it seeds}``. A
        stateless kernel's is its vjp; a state kernel's is the vjp of one step, a pure
        function of the values before it."""
        root = self._root
        if root.sig.state:
            nexts, grads = root.step_names()
            return root.stepped(), grads, {plane: o for o, plane in nexts.items()}
        names = root.names("vjp")
        seeds = {names[o]: o for o in self.outputs if o in names}
        return root.derived("vjp"), names, seeds

    def _adjoint_bound(
        self, values, outputs, device, n, mode, stream, *, pin=False
    ) -> _Bound:
        """The bound reverse kernel for the primal ``values`` and the gradient arrays of
        ``outputs``, with the bridge's own gradient, zero-seed and masked-seed planes."""
        level, _names, seeds = self._reverse()
        grads = {seed: outputs[o].grad for seed, o in seeds.items()}

        def make():
            sig = level.sig
            # the step reverse reads no mask, and a cell it sums would take a finished
            # sample's seed: that one is bound as a copy with those samples zeroed
            root = self._root.sig
            masks = bool(root.state and root.terminated and sig.cells)
            planes = {}
            for name in (*sig.inputs, *sig.outputs):
                if name in sig.inputs and name in values:
                    planes[name] = values[name]
                    continue
                grad = grads.get(name)
                if grad is None or (masks and not sig.is_cell(name)):
                    grad = wp.zeros(
                        sig.shape(name, n),
                        dtype=wp.dtype_from_numpy(sig.dtype(name, mode)),
                        device=device,
                    )
                planes[name] = grad
            return _bind(level, mode, planes, stream)

        arrays = {**values, **grads}
        return self._bound(level, device, stream, arrays, make, pin=pin)

    def _record(self, tape, values, outputs, device, n, mode) -> None:
        """Record the backward of one forward call on ``tape``."""
        sig = self._root.sig
        wanted = [k for k in self.wrt if values[k].requires_grad]
        tracked = [values[k] for k in wanted]
        tracked += [a for a in outputs.values() if a.requires_grad]
        self._reverse()  # derived now, so that backward derives nothing

        def backward():
            level, names, seeds = self._reverse()
            entry = self._adjoint_bound(
                values, outputs, device, n, mode, _stream_of(device)
            )
            mask = values[sig.terminated] if sig.state and sig.terminated else None
            for seed, output in seeds.items():
                grad, bound = outputs[output].grad, entry.planes[seed]
                if grad is not None and bound is not grad:
                    bound.zero_()
                    _accumulate(_add_where, bound, grad, mask, False)
            for name in level.sig.outputs:
                entry.planes[name].zero_()
            _launch(entry)
            for name in wanted:
                into, term = values[name].grad, entry.planes[names[name]]
                if mask is None or sig.is_cell(name):
                    _accumulate(_add, into, term)
                    continue
                _accumulate(_add_where, into, term, mask, False)
                # a finished sample did not step: its incoming gradient passes through
                if name in sig.state and outputs[name].grad is not None:
                    _accumulate(_add_where, into, outputs[name].grad, mask, True)

        tape.record_func(backward, tracked)
