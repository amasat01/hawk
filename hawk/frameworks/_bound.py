# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""What the bridges that bind plans over a caller's arrays share: matching a call to
the kernel's inputs, the bound argument sets and the reverse kernel of a function.

A stream is the framework's own stream object, which states its raw handle as
``cuda_stream`` (Warp's and torch's do), or ``None`` on the host.
"""

from __future__ import annotations

import contextlib
import threading
from collections import OrderedDict

import _aerie
import numpy as np

import hawk
from hawk import _place, streams
from hawk.runner import ActiveSet

from ._layout import ShapeError, is_vector, sample_shape, scalar_plane

#: The bound argument sets kept for a function beside the pinned ones.
KEPT = 16


# -- the arguments of a call -------------------------------------------------------


def arguments(name, inputs, args, kwargs) -> dict:
    """``{input: value}`` of a call of kernel ``name``, in input order: ``args`` in the
    order of ``inputs`` and ``kwargs`` by name, each input given exactly once."""
    if len(args) > len(inputs):
        raise TypeError(
            f"{name}: takes {len(inputs)} inputs {list(inputs)}, got {len(args)}"
        )
    values = dict(zip(inputs, args))
    for key, value in kwargs.items():
        if key not in inputs:
            raise TypeError(f"{name}: {key!r} is not an input (inputs: {list(inputs)})")
        if key in values:
            raise TypeError(f"{name}: input {key!r} given twice")
        values[key] = value
    missing = [n for n in inputs if n not in values]
    if missing:
        raise TypeError(f"{name}: missing input(s) {missing}")
    return {n: values[n] for n in inputs}


def sample_count(name, sig, values, layout) -> int:
    """The sample count of a call read as ``layout``, off its first array of one value
    per sample, else off its first per-sample array, once every array has the shape
    ``sig`` declares for it in that layout."""
    counts = [
        a.shape[0] if layout == "sample" and is_vector(sig, n) else a.shape[-1]
        for n, a in values.items()
        if not sig.is_cell(n) and len(a.shape)
    ]
    if not counts:
        raise ShapeError(f"{name}: needs a per-sample input array to count the samples")
    stated = scalar_plane(sig, {key: a.shape for key, a in values.items()})
    source, n = stated if stated is not None else (None, counts[0])
    for key, array in values.items():
        want = sample_shape(sig, key, n, layout)
        if tuple(array.shape) != want:
            of = f", the length of {source!r}" if source not in (None, key) else ""
            raise ShapeError(
                f"{name}: {key!r} has shape {tuple(array.shape)}, expected {want} "
                f"for n={n}{of}"
            )
    return n


def given_out(name, outputs, out) -> dict:
    """``out=`` (a tuple in output order, a dict by name, or ``None``) as
    ``{output name: array}``."""
    if out is None:
        return {}
    if not isinstance(out, dict):
        if len(out) != len(outputs):
            raise ValueError(f"{name}: out= needs {len(outputs)} arrays {outputs}")
        return dict(zip(outputs, out))
    unknown = sorted(set(out) - set(outputs))
    if unknown:
        raise ValueError(
            f"{name}: out= names {unknown}, which are not outputs {outputs}"
        )
    return out


def reverse_of(root, outputs) -> tuple:
    """``(level, names, seeds)`` of the primal level ``root``: its reverse kernel, the
    spelling of each input's gradient plane in it, and ``{its cotangent plane: the
    output it seeds}``. A stateless kernel's is its vjp; a state kernel's is the vjp of
    one step, a pure function of the values before it."""
    if root.sig.state:
        nexts, grads = root.step_names()
        return root.stepped(), grads, {plane: o for o, plane in nexts.items()}
    names = root.names("vjp")
    seeds = {names[o]: o for o in outputs if o in names}
    return root.derived("vjp"), names, seeds


# -- the bound sets ----------------------------------------------------------------


def _scope(stream):
    """The scope that puts hawk's launches on ``stream`` (nothing on the host)."""
    if stream is None:
        return contextlib.nullcontext()
    # a framework states the driver's default stream as ``None`` or ``0``; a hawk
    # stream reads ``0`` as the library's own queue
    return hawk.Stream(stream.cuda_stream or _aerie.EG_STREAM_DRIVER_DEFAULT)


class BoundSet:
    """One bound argument set: the plan, the arrays it holds (the caller's and the
    bridge's own) by plane name, and the stream it runs on."""

    def __init__(self, plan, planes: dict, stream) -> None:
        # the plan is set before the stream: a set's attributes are dropped in that
        # order, so the library releases the plan's own memory while the stream it
        # was bound for still exists
        self.plan = plan
        self.planes = planes
        self.stream = stream
        #: for a bridge that writes planes of the set before it launches it
        self.lock = threading.Lock()


def bind(level, mode, planes, stream) -> BoundSet:
    """Deploy ``level`` and bind ``planes`` into a plan of its own."""
    plan = level.plan(mode)
    kernel = plan._kernel_for(
        planes
    )  # the plan's kernel on the runtime of the framework's arrays
    given = {
        name: array for name, array in planes.items() if name in kernel.program.names
    }
    device = _place.device_of(next(iter(given.values())))
    if kernel.active_set or kernel.index_set:
        # every sample live, in order: the map and count this bound set owns
        n = max(a.shape[-1] for a in given.values())
        every = ActiveSet(mask=np.zeros(n, dtype=bool)).arrays(plan)
        maker = _place.Maker.at(device)
        given |= {name: maker.copy_of(array) for name, array in every.items()}
    with _scope(stream):
        if stream is not None:
            # the library releases the plan's own memory behind the work on this stream
            streams.apply(_place.door_of(device))
        bound = plan.bind(layout="samples_last", **given)
    return BoundSet(bound, planes, stream)


def refuse_in_capture(entry: BoundSet) -> None:
    """Refuse by name while a stream capture is open, before the bridge writes a plane of ``entry``: the library's own writes
    would be recorded into the caller's graph though the launch after them is refused."""
    if entry.stream is not None:
        device = _place.device_of(next(iter(entry.planes.values())))
        _place.refuse_open_capture(_place.door_of(device))


def launch(entry: BoundSet) -> None:
    """Queue one launch of ``entry`` on its stream (run it now on the host)."""
    with _scope(entry.stream):
        entry.plan.launch()


class BoundSets:
    """The bound sets of one function: the most recently used ones, and the pinned
    ones, which live as long as the function."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._recent: OrderedDict = OrderedDict()
        self._pinned: dict = {}

    def get(self, key, make, *, pin) -> BoundSet | None:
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
                while len(self._recent) > KEPT:
                    # dropped, not closed: a launch on another thread may still hold it
                    self._recent.popitem(last=False)
            return entry


def set_key(level, device, stream, arrays: dict, address) -> tuple:
    """What names a bound set: the level, the place, the stream and, for each array,
    its address (``address(array)``), shape and dtype (``None`` for an absent one)."""
    return (
        level,
        str(device),
        None if stream is None else stream.cuda_stream,
        tuple(
            (name, None if a is None else (address(a), tuple(a.shape), a.dtype))
            for name, a in arrays.items()
        ),
    )
