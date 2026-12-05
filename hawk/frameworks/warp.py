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

Planes are ``(n,)`` for a scalar, ``(width, n)`` (component-major) or ``(n, width)``
(sample-major) for a vector or matrix, ``(1,)`` for a ``Param``, one value per column
for a sum over samples. ``layout=`` of :func:`function` reads or states which of the two
a call is in; results, gradients and ``out=`` are in it. A sample-major or
non-contiguous input is copied with a :class:`~hawk.frameworks.LayoutWarning` (a tape
records the copy), ``out=`` is contiguous, and a capture takes no call that copies.
The build follows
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
from typing import Any

import numpy as np
import warp as wp

from hawk.errors import HawkError

from ._bound import (
    BoundSet,
    BoundSets,
    arguments,
    bind,
    given_out,
    launch,
    reverse_of,
    sample_count,
    set_key,
)
from ._kernel_planes import call_mode, promote
from ._layout import (
    CallLayout,
    is_vector,
    sample_shape,
    warn_noncontiguous,
    warn_promoted,
)
from ._tower import LOCK, Level

__all__ = ["WarpFunction", "function"]

_WHO = "hawk.frameworks.warp"

#: The Warp release whose private active-tape attribute this module reads.
_SUPPORTED_WARP = "1.17"


def function(kernel, *, wrt=None, cache_dir=None, options=None, layout="auto"):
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
    :param layout: how vector and matrix planes lie: ``"auto"`` (read from each call's
        shapes), ``"component"`` ``(width, n)`` or ``"sample"`` ``(n, width)``.
    :returns: a :class:`WarpFunction`.
    """
    return WarpFunction(
        kernel, wrt=wrt, cache_dir=cache_dir, options=options, layout=layout
    )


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


def _recording_on(tape):
    """The scope in which the copies this bridge makes are recorded on ``tape``: the
    tape itself where it is not the one recording already."""
    runtime = getattr(getattr(wp, "_src", None), "context", None)
    active = getattr(getattr(runtime, "runtime", None), "tape", None)
    return contextlib.nullcontext() if tape is None or active is tape else tape


def _copied(array, tape):
    """A contiguous copy of ``array``, by a Warp copy recorded on ``tape``."""
    dense = wp.empty(
        array.shape,
        dtype=array.dtype,
        device=array.device,
        requires_grad=array.requires_grad,
    )
    with _recording_on(tape):
        wp.copy(dense, array)
    return dense


def _stream_of(device):
    """Warp's current stream of ``device``, or ``None`` on the CPU."""
    return device.stream if device.is_cuda else None


def _key(level, device, stream, arrays: dict) -> tuple:
    return set_key(level, device, stream, arrays, lambda array: array.ptr)


class WarpFunction:
    """A hawk kernel as a callable over Warp arrays (see :func:`function`).

    :ivar name: the kernel's name.
    :ivar inputs: the input names, in positional order.
    :ivar outputs: the output names, in return order: the kernel's own slot order, the
        ``Terminated`` mask last when :attr:`finishes_terminated`.
    :ivar wrt: the inputs that get a gradient.
    :ivar finishes_terminated: whether the kernel's body finishes its mask.
    """

    def __init__(
        self, kernel, *, wrt=None, cache_dir=None, options=None, layout="auto"
    ):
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
        self._layout = CallLayout(_WHO, layout)
        self._plans = BoundSets()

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
        given = given_out(self.name, self.outputs, out)
        values, device, n, layout = self._values(args, kwargs, given)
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
        if capturing and set(given) != set(self.outputs):
            raise HawkError(
                f"{_WHO}: {self.name!r}: a Warp graph capture is open, so pass out= with "
                "the arrays that fn.prepare(...) returned (or an earlier call used)"
            )
        outs, reordered = self._outputs(
            values, given, device, n, mode, layout, recording
        )
        copies_on = tape if asks else None
        values = self._dense(values, layout, copies_on, may_copy=not capturing)
        values = self._promoted(values, mode, copies_on, may_copy=not capturing)
        stream = _stream_of(device)
        entry = self._forward(values, outs, device, mode, stream, pin=capturing)
        self._reset(values, outs)
        launch(entry)
        made = dict(zip(self.outputs, outs))
        if recording:
            self._record(tape, values, made, device, n, mode)
        for name, target in reordered.items():
            with _recording_on(copies_on):
                wp.copy(target, made[name].transpose())
        result = tuple(reordered.get(name, array) for name, array in made.items())
        return result[0] if len(result) == 1 else result

    def prepare(self, *args, out=None, backward=False, **kwargs):
        """Deploy the kernel and bind it to these arrays before a graph capture, without
        launching, and keep the bound plan as long as the function. ``args``, ``kwargs``
        and ``out`` are those of the call; ``backward=True`` also binds the reverse
        kernel for a ``tape.backward()`` inside the capture. The plan is bound for the
        stream that is current now.

        :returns: the output arrays, as the call returns them: pass them as ``out=``.
        """
        given = given_out(self.name, self.outputs, out)
        values, device, n, layout = self._values(args, kwargs, given)
        if device.is_capturing:
            raise HawkError(
                f"{_WHO}: {self.name!r}: prepare() binds a plan, which cannot be done "
                "while a graph capture is open; call it before wp.capture_begin"
            )
        if backward and not self.wrt:
            self._refuse_forward_only()
        mode = self._mode(values)
        outs, reordered = self._outputs(
            values, given, device, n, mode, layout, backward
        )
        if reordered:
            name = next(iter(reordered))
            self._refuse_copy(f"{name!r} is returned sample-major", "(width, n)")
        values = self._dense(values, layout, None, may_copy=False)
        values = self._promoted(values, mode, None, may_copy=False)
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
    def _values(self, args, kwargs, given) -> tuple:
        """``({input: array}, device, sample count, layout)`` of a call, each input
        given once and checked against the shape the kernel declares in the call's
        layout, which the ``out=`` arrays ``given`` help to read."""
        values = arguments(self.name, self.inputs, args, kwargs)
        sig = self._root.sig
        for name, array in (*values.items(), *given.items()):
            self._check_array(name, array)
        devices = {str(a.device): name for name, a in values.items()}
        if len(devices) > 1:
            raise ValueError(
                f"{self.name}: the planes of one call live on one device, got "
                f"{ {name: device for device, name in devices.items()} }"
            )
        layout = self._layout.read(
            self.name,
            sig,
            {k: v.shape for k, v in values.items()},
            {k: v.shape for k, v in given.items()},
            stacklevel=3,
        )
        n = sample_count(self.name, sig, values, layout)
        for name, array in values.items():
            fixed = None if sig.is_float(name) else sig.dtype(name, "float64")
            if fixed is not None and _np_dtype(array) != fixed:
                raise TypeError(
                    f"{self.name}: {name!r} is {_np_dtype(array).name}, expected "
                    f"{fixed.name}"
                )
        return values, next(iter(values.values())).device, n, layout

    def _check_array(self, name, array) -> None:
        if not isinstance(array, wp.array):
            raise TypeError(
                f"{self.name}: {name!r} must be a wp.array, got {type(array).__name__}"
            )
        if wp.types.type_is_composite(array.dtype):
            raise TypeError(
                f"{self.name}: {name!r} has the dtype {array.dtype.__name__}; hawk planes "
                "are arrays of a scalar dtype, component-major (width, n) or sample-major"
                " (n, width)"
            )

    def _mode(self, values) -> str:
        sig = self._root.sig
        floats = [(k, _np_dtype(v)) for k, v in values.items() if sig.is_float(k)]
        return call_mode(f"{_WHO} {self.name}", floats, promote=True)

    def _refuse_copy(self, what, wanted, copy="a copy"):
        raise HawkError(
            f"{_WHO}: {self.name!r}: {what}, and {copy} makes a new array that a "
            f"capture cannot have bound; pass it {wanted}"
        )

    def _dense(self, values, layout, tape, *, may_copy) -> dict:
        """``values`` component-major and contiguous: a sample-major plane transposed, a
        copy made where the view is not contiguous."""
        sig = self._root.sig
        made = dict(values)
        for name, array in values.items():
            reorder = layout == "sample" and is_vector(sig, name)
            view = array.transpose() if reorder else array
            if not view.is_contiguous:
                if not array.is_contiguous:
                    if not may_copy:
                        self._refuse_copy(f"{name!r} is not contiguous", "contiguous")
                    warn_noncontiguous(name, stacklevel=3)
                elif not may_copy:
                    self._refuse_copy(f"{name!r} is sample-major", "(width, n)")
                view = _copied(view, tape)
            made[name] = view
        return made

    def _promoted(self, values, mode, tape, *, may_copy) -> dict:
        """``values`` with every narrower float plane cast up to ``mode`` on its device,
        by a Warp launch a tape records."""
        sig = self._root.sig
        made = dict(values)
        for name, array in values.items():
            if not sig.is_float(name) or _np_dtype(array) == sig.dtype(name, mode):
                continue
            want = sig.dtype(name, mode)
            if not may_copy:
                self._refuse_copy(
                    f"plane {name!r} is {_np_dtype(array).name} in a {mode} call",
                    f"as {want.name}",
                    "a cast",
                )
            warn_promoted(name, _np_dtype(array).name, want.name, stacklevel=3)
            wide = wp.empty(
                array.shape,
                dtype=wp.dtype_from_numpy(want),
                device=array.device,
                requires_grad=array.requires_grad,
            )
            # Warp casts a plane of one axis; both are contiguous, so flat views do
            with _recording_on(tape):
                wp.utils.array_cast(array.flatten(), wide.flatten())
            made[name] = wide
        return made

    def _outputs(self, values, given, device, n, mode, layout, recording) -> tuple:
        """``(outs, reordered)``: the component-major arrays the kernel writes, in
        output order (those of ``given`` checked, the others made, a float one asking
        for a gradient when the call is recorded), and ``{name: the sample-major array
        returned for it}`` for the outputs a sample-major call copies back."""
        sig = self._root.sig
        outs, reordered = [], {}

        def empty(name, shape):
            return wp.empty(
                shape,
                dtype=wp.dtype_from_numpy(sig.dtype(name, mode)),
                device=device,
                requires_grad=recording and sig.is_float(name),
            )

        for name in self.outputs:
            shape = sample_shape(sig, name, n, layout)
            dtype = sig.dtype(name, mode)
            array = given.get(name)
            if array is not None:
                if not array.is_contiguous:
                    raise ValueError(
                        f"{self.name}: out[{name!r}] is not contiguous; pass a "
                        "contiguous array to write into"
                    )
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
            if layout == "sample" and is_vector(sig, name):
                reordered[name] = array if array is not None else empty(name, shape)
                array = None
            outs.append(array if array is not None else empty(name, sig.shape(name, n)))
        return outs, reordered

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
    def _bound(self, level, device, stream, arrays, make, *, pin) -> BoundSet:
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

    def _forward(self, values, outs, device, mode, stream, *, pin) -> BoundSet:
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
            lambda: bind(self._root, mode, planes, stream),
            pin=pin,
        )

    # -- the backward ------------------------------------------------------------------
    def _adjoint_bound(
        self, values, outputs, device, n, mode, stream, *, pin=False
    ) -> BoundSet:
        """The bound reverse kernel for the primal ``values`` and the gradient arrays of
        ``outputs``, with the bridge's own gradient, zero-seed and masked-seed planes."""
        level, _names, seeds = reverse_of(self._root, self.outputs)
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
            return bind(level, mode, planes, stream)

        arrays = {**values, **grads}
        return self._bound(level, device, stream, arrays, make, pin=pin)

    def _record(self, tape, values, outputs, device, n, mode) -> None:
        """Record the backward of one forward call on ``tape``."""
        sig = self._root.sig
        wanted = [k for k in self.wrt if values[k].requires_grad]
        tracked = [values[k] for k in wanted]
        tracked += [a for a in outputs.values() if a.requires_grad]
        # derived now, so that backward derives nothing
        reverse_of(self._root, self.outputs)

        def backward():
            level, names, seeds = reverse_of(self._root, self.outputs)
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
            launch(entry)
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
