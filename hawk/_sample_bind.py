# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The launch shape a kernel declares (``hawk.Grid[...]``), read at the host bind runtime.

The description's ``launch.sample_space`` is ``{"axes": [{"label", "extent"}, ...],
"group"}``: the FIRST extent may be ``None`` (runtime-sized), the later ones are
static, and the LAST axis varies fastest. A kernel that declares no ``Grid`` has
one unlabelled runtime axis, and none of this applies to it.

A ``Grid`` kernel takes its runtime extent BY LABEL (``k(x, channel=64)``) or from
a sample-shaped per-sample plane: ``head + sample shape``, which C-contiguous IS the
flat plane, so it binds as a view through the buffer protocol (no copy, no
numpy). ``head`` is the component axis of a ``Vector[w]`` plane; the rank and the
declared head tell the sample form from the flat ``(w, N)`` one. ``n_samples=`` and
``n=`` are the flat kernels' totals and are refused here, naming the label.
"""

from __future__ import annotations

import math
from math import prod
from typing import NamedTuple

from . import _broadcast, _integers, _place
from ._plane_layout import describe
from .errors import HawkError


def sample_axes(sidecar: dict) -> list | None:
    """``[(label, extent|None), ...]`` of a kernel that declares a ``Grid``, else ``None``."""
    space = (sidecar.get("launch") or {}).get("sample_space")
    if not space or space["axes"][0]["label"] is None:
        return None
    return [(ax["label"], ax["extent"]) for ax in space["axes"]]


def gather_columns(sidecar: dict, name: str, n: int):
    """The column count the compact Matrix plane ``name`` must have at ``n`` samples
    (the product of the extents of the axes it varies along, a runtime one being
    ``n`` over the static ones); ``None`` when the description records no pattern."""
    kept = (sidecar.get("gather_mats") or {}).get(name)
    axes = sample_axes(sidecar)
    if kept is None or axes is None:
        return None
    static = math.prod(e for _a, e in axes if e is not None)
    return math.prod(
        (n // static if e is None else e) for (_a, e), k in zip(axes, kept) if k
    )


def spelling(axes) -> str:
    return (
        "Grid["
        + ", ".join(f'"{a}"' if e is None else f'"{a}":{e}' for a, e in axes)
        + "]"
    )


def free_labels(sidecar: dict) -> set:
    """The labels of the sinks' runtime axes that no sample axis shares: each is its
    own extent, given as ``<label>=N`` or by the plane passed."""
    sample = {a for a, _e in sample_axes(sidecar) or ()}
    return {
        ax["label"]
        for spec in (sidecar.get("plane_axes") or {}).values()
        for ax in spec["axes"]
        if ax["extent"] is None and ax["label"] not in sample
    }


class SampleFacts(NamedTuple):
    """What a kernel's declaration says of its samples, read once at load: a kernel with none of them has no facts (``None``)."""

    #: ``((label, extent | None), ...)`` of the ``Grid`` it declares, else ``None``
    axes: tuple | None
    #: the labels of the sinks' runtime axes that no sample axis shares (:func:`free_labels`)
    free: frozenset
    #: the labels a call states an extent by: the free labels and a ``Grid``'s runtime first axis
    stated: frozenset
    #: whether it declares ``samples=IndexSet()``, whose map :func:`bind` checks against the sample count
    index_set: bool
    #: ``((name, head), ...)`` of the per-sample planes a ``Grid`` binds sample-shaped: the component axes ahead of the samples
    heads: tuple


def sample_facts(sidecar: dict, arg_spec, per_sample_roles) -> SampleFacts | None:
    """The :class:`SampleFacts` of the declaration ``sidecar`` (its slots ``arg_spec``), ``None`` for a kernel that declares
    no ``Grid``, no runtime axis of its own and no index set."""
    axes = sample_axes(sidecar)
    free = frozenset(free_labels(sidecar))
    index_set = (sidecar.get("launch") or {}).get("index_set") is not None
    if axes is None and not free and not index_set:
        return None
    first = {axes[0][0]} if axes and axes[0][1] is None else set()
    widths, named = sidecar.get("arg_shapes", {}), sidecar.get("plane_axes") or {}
    compact = sidecar.get("gather_mats") or {}
    heads = tuple(
        (name, (int(widths.get(name) or 1),) if int(widths.get(name) or 1) > 1 else ())
        for role, name in arg_spec
        if role in per_sample_roles
        and name not in named
        and name not in compact
        and not _has_axes_of_its_own(sidecar, name)
    )
    return SampleFacts(
        None if axes is None else tuple(axes), free, free | first, index_set, heads
    )


def bind_exact(facts: SampleFacts, planes: dict, ndarray) -> tuple | None:
    """``(planes, n_samples)`` of a call of a ``Grid`` kernel in the form a bind takes as it is: its extent by a positive
    ``int`` label or none, each per-sample plane a NumPy array either flat or sample-shaped (its component axes, then the
    declared sample axes, C-contiguous), which binds as its flat view; the count settled by the samples. ``None`` for any other
    form, which :func:`bind` refuses or reads with its sentences."""
    axes = facts.axes
    first, runtime = axes[0][0], axes[0][1] is None
    static = tuple(e for _a, e in axes[1:])
    row = prod(static)
    out = dict(planes)
    total = None
    if runtime and first in out:
        extent = out.pop(first)
        if type(extent) is not int or extent < 1:
            return None
        total = extent * row
    seen = flat = None
    for name, head in facts.heads:
        value = out.get(name)
        if value is None:
            continue
        if type(value) is not ndarray:
            return None
        shape, k = value.shape, len(head)
        if shape[:k] != head:
            return None
        dims = shape[k:]
        if len(dims) == 1 and len(axes) > 1:
            flat = dims[0] if flat is None else flat
            if dims[0] != flat:
                return None
            continue
        samples = dims[1:] == static if runtime else dims == tuple(e for _a, e in axes)
        if len(dims) != len(axes) or not samples or not value.flags.c_contiguous:
            return None
        if seen is not None and dims != seen:
            return None
        seen = dims
        out[name] = value.reshape((*head, prod(dims)))
    counts = {
        count
        for count in (total, flat, None if seen is None else prod(seen))
        if count is not None
    }
    if not runtime:
        counts.add(prod(e for _a, e in axes))
    if len(counts) != 1:
        return None
    (n,) = counts
    return (out, n) if n % row == 0 and n > 0 else None


def stated_extents(facts: SampleFacts | None, arrays: dict) -> dict:
    """The runtime extents the caller stated by label in ``arrays`` (:attr:`SampleFacts.stated`). A bound plan keeps them, since
    a call consumes the first-axis label and later reads the sample count from it."""
    if facts is None:
        return {}
    return {label: arrays[label] for label in facts.stated if label in arrays}


def output_shape(
    sidecar: dict, name: str, width: int, n: int, extents: dict | None = None
) -> tuple:
    """The shape to allocate for the output plane ``name`` of ``n`` samples and
    per-sample ``width``: sample-shaped for a ``Grid`` kernel (``(width, *sample
    shape)``, the component axis only when ``width > 1``), the named-axis
    ``(*payload, *axes)`` for a sink declared with axes (a reduction's output:
    the payload, then the kept sample axes; a runtime axis no sample axis shares
    takes its extent from ``extents[label]``). A plane of a kernel with neither is flat, ``(width, n)`` / ``(n,)``, and
    its caller makes it without asking here."""
    declared = (sidecar.get("plane_axes") or {}).get(name)
    axes = sample_axes(sidecar)
    if declared is not None:
        # a kept runtime axis (a reduction's output) is as long as the sample axis
        runtime = n // prod(e for _a, e in axes[1:]) if axes else n
        free = free_labels(sidecar)

        def extent(ax):
            if ax["extent"] is not None:
                return ax["extent"]
            if ax["label"] not in free:
                return runtime
            if (extents or {}).get(ax["label"]) is None:
                raise HawkError(
                    f"hawk.run: {name!r} has a runtime axis "
                    f"{ax['label']!r}; pass {ax['label']}=<extent of {ax['label']!r}>"
                )
            return extents[ax["label"]]

        return tuple(declared["payload"]) + tuple(extent(ax) for ax in declared["axes"])
    head = (width,) if width > 1 else ()
    static = tuple(e for _a, e in axes[1:])
    return head + (n // prod(static),) + static


def check_total(sidecar: dict, n: int) -> None:
    """Refuse a flat sample count ``n`` that is not a whole number of rows of a
    ``Grid``'s static axes."""
    axes = sample_axes(sidecar)
    if axes is None:
        return
    row = prod(e for _a, e in axes[1:])
    if n % row if axes[0][1] is None else n != row * axes[0][1]:
        raise HawkError(
            f"hawk.run: {n} samples do not fit {spelling(axes)} "
            + (
                f"(a whole number of rows of {row})"
                if axes[0][1] is None
                else f"({row * axes[0][1]} samples)"
            )
        )


#: The largest dense extent a 32-bit map word can address: the largest ``i32``.
_NARROW_EXTENT = _integers.range_of("i32")[1]


def index_width(
    extent: int,
    *,
    precision: str = "float64",
    forced: int | str = "auto",
    map_bits: int | None = None,
) -> int:
    """The map word, 32 or 64 bits, of an index set over ``extent`` dense samples.

    ``"auto"`` is 32 and promotes to 64 only past the largest ``i32`` sample (a pair
    grid of 65537 items); ``forced`` 32 or 64 is taken as given. ``map_bits``
    is the width of the map the caller holds, when it holds one: a 64-bit map
    over a 32-bit extent is refused rather than narrowed. A ``float32`` kernel
    over a 64-bit extent is refused: its sample id cannot be held in a ``float``."""
    if forced not in ("auto", 32, 64):
        raise HawkError(f"IndexSet width is 'auto', 32 or 64, got {forced!r}")
    wide = extent > _NARROW_EXTENT
    if wide and precision == "float32":
        raise HawkError(
            f"an index set over {extent} samples needs 64-bit sample ids, which a float32 "
            "kernel cannot hold (a pair kernel's ids are exact only in the 32-bit index range): "
            "build the float64 unit"
        )
    if wide and forced == 32:
        raise HawkError(
            f"IndexSet(width=32) cannot address {extent} samples (more than "
            f"{_NARROW_EXTENT}); use width=64 or leave it 'auto'"
        )
    bits = 64 if wide or forced == 64 else 32
    if map_bits == 64 and bits == 32:
        raise HawkError(
            f"the index map is int64, but the dense extent {extent} fits 32 bits: cast "
            "the map to int32, or build the unit with IndexSet(width=64)"
        )
    return bits


def _on_host(array):
    """``array`` where the bind checks can read its values: a host array as it is, a device array read back."""
    return (
        array
        if _place.device_of(array) in (None, _place.HOST)
        else _place.to_host(array)
    )


def check_index_set(sidecar: dict, arrays: dict, extent: int | None) -> None:
    """The bind checks of a kernel that declares ``samples=IndexSet()``: the map
    holds ``active_count[0]`` samples, each in ``[0, extent)`` and none twice, and
    its word is the unit's. Refuses naming the FIRST offending position. A
    kernel without a index set is returned as it came. A map and a count in
    device memory are read back for the check."""
    spec = (sidecar.get("launch") or {}).get("index_set")
    samples, live = (
        arrays.get("active_map"),
        arrays.get(spec.get("count", "active_count") if spec else "active_count"),
    )
    if spec is None or live is None or (samples is None and not spec.get("prefix")):
        return
    live, samples = _on_host(live), None if samples is None else _on_host(samples)
    where = f"kernel {sidecar.get('kernel', '?')!r}: the index set"
    if spec.get("prefix"):
        held = int(memoryview(live).cast("B").cast("I")[0])
        if extent is not None and held > extent:
            raise HawkError(
                f"{where}: {spec['count']} is {held}, but the kernel is bound at {extent} "
                "samples; a count above the bound sample count needs a rebind"
            )
        return
    mv, held = memoryview(samples), int(memoryview(live).cast("B").cast("I")[0])
    if mv.itemsize * 8 != spec["width"]:
        raise HawkError(
            f"{where} is a {spec['width']}-bit unit, but active_map holds "
            f"{mv.itemsize * 8}-bit words: "
            + (
                "cast the map to int32, or build the unit with IndexSet(width=64)"
                if mv.itemsize == 8
                else "pass an int64 map (the unit reads 64-bit words)"
            )
        )
    if (
        extent is not None
        and extent > _NARROW_EXTENT
        and sidecar.get("precision") == "float32"
    ):
        index_width(extent, precision="float32")
    if held > mv.nbytes // mv.itemsize:
        raise HawkError(
            f"{where}: active_count is {held}, but active_map holds only "
            f"{mv.nbytes // mv.itemsize} entries"
        )
    first: dict = {}
    for position, sample in enumerate(mv.cast("B").cast(mv.format)[:held].tolist()):
        if sample < 0 or (extent is not None and sample >= extent):
            raise HawkError(
                f"{where}: active_map[{position}] = {sample} is outside the "
                f"dense samples [0, {extent})"
            )
        if sample in first:
            raise HawkError(
                f"{where}: active_map[{position}] = {sample} repeats "
                f"active_map[{first[sample]}]; each sample may be listed once"
            )
        first[sample] = position


def _has_axes_of_its_own(sidecar: dict, name: str) -> bool:
    """Whether the plane ``name`` holds a value of rank two or more, whose leading axes are not samples."""
    return len((sidecar.get("slot_shapes") or {}).get(name, ())) >= 2


def flat_extent(sidecar: dict, arg_spec, arrays: dict, per_sample_roles) -> int | None:
    """The sample count a flat kernel's per-sample planes agree on, when one is bound."""
    for role, name in arg_spec:
        if (
            role in per_sample_roles
            and not _has_axes_of_its_own(sidecar, name)
            and name in arrays
        ):
            try:
                return int(describe(arrays[name]).shape[-1])
            except TypeError:
                return None
    return None


def bind(sidecar: dict, arg_spec, arrays: dict, n_samples, per_sample_roles) -> tuple:
    """``(arrays, n_samples)`` for a ``Grid`` kernel: the extent by label consumed,
    sample-shaped planes flattened, the total sample count settled. A kernel with no
    ``Grid`` is returned as it came. A kernel declaring ``samples=IndexSet()`` has its
    map checked against the sample count (:func:`check_index_set`)."""
    out, total = _bind_grid(sidecar, arg_spec, arrays, n_samples, per_sample_roles)
    if (sidecar.get("launch") or {}).get("index_set") is not None:
        check_index_set(
            sidecar,
            out,
            total
            if total is not None
            else n_samples
            if n_samples is not None
            else flat_extent(sidecar, arg_spec, out, per_sample_roles),
        )
    return out, total


def _bind_grid(
    sidecar: dict, arg_spec, arrays: dict, n_samples, per_sample_roles
) -> tuple:
    axes = sample_axes(sidecar)
    if axes is None:
        return arrays, n_samples
    first, runtime = axes[0][0], axes[0][1] is None
    static = tuple(e for _a, e in axes[1:])
    slots = {name for _r, name in arg_spec}
    out = dict(arrays)
    where = f"hawk.run: {spelling(axes)}"
    if n_samples is not None or ("n" in out and "n" not in slots):
        out.pop("n", None)
        raise HawkError(
            f"{where} takes its extent by label, not as a total: pass "
            + (
                f"{first}=<extent of {first!r}>"
                if runtime
                else "no extent (every axis is static)"
            )
            + " instead of n=/n_samples="
        )
    extent = None
    for label, fixed in axes:
        if label in out and label not in slots:
            if not (runtime and label == first):
                raise HawkError(
                    f"{where}: the axis {label!r} is "
                    + (
                        f"static ({fixed}); drop {label}="
                        if fixed is not None
                        else "the runtime one"
                    )
                )
            extent = out.pop(label)
            if isinstance(extent, bool) or not isinstance(extent, int) or extent < 1:
                raise HawkError(
                    f"{where}: {first}= is the extent of the first axis, "
                    f"a positive int; got {extent!r}"
                )
    shapes = sidecar.get("arg_shapes", {})
    named = sidecar.get("plane_axes") or {}
    slot_shapes = sidecar.get("slot_shapes") or {}
    heads = {
        name: tuple(slot_shapes[name])
        if _has_axes_of_its_own(sidecar, name)
        else (int(shapes.get(name) or 1),)
        if int(shapes.get(name) or 1) > 1
        else ()
        for role, name in arg_spec
        if name in out and name not in named
    }
    known = _broadcast.runtime_extent(
        [(_broadcast.shape_of(out[n]), h) for n, h in heads.items()], axes, extent
    )
    seen = None
    for role, name in arg_spec:
        if name in heads:
            shape = _broadcast.shape_of(out[name])
            kept = _broadcast.of(
                name, role, out[name], heads[name], axes, known, where, False
            )
            if kept is not None:
                raise HawkError(
                    _broadcast.loaded_only(
                        sidecar.get("kernel", "?"), name, shape, kept, heads[name], axes
                    )
                )
        if (
            role not in per_sample_roles
            or _has_axes_of_its_own(sidecar, name)
            or name not in out
            or len(axes) < 2
        ):
            continue
        try:
            mv = describe(
                out[name]
            )  # a NumPy array's own view, another library's array as its DLPack states
        except TypeError:
            continue  # a marked array: the layout rules read it
        width = int(shapes.get(name) or 1)
        head = (width,) if width > 1 else ()
        got = tuple(mv.shape)
        if len(got) != len(head) + len(axes):
            continue  # a flat plane: the layout rules read it
        dims = got[len(head) :]
        declared = tuple(e for _a, e in axes)
        if got[: len(head)] != head or (
            dims[1:] != declared[1:] if runtime else dims != declared
        ):
            want = (
                "("
                + ", ".join(
                    map(str, head + ((first, *static) if runtime else declared))
                )
                + ")"
            )
            raise HawkError(
                f"{where}: argument {name!r} has shape {got}, which contradicts the "
                f"declaration; expected {want} (the static extents are part of the kernel"
                + (f", only {first!r} is the caller's)" if runtime else ")")
            )
        if not mv.c_contiguous:
            raise HawkError(
                f"{where}: sample-shaped argument {name!r} (shape {got}) must be C-contiguous "
                f"to bind without a copy — pass np.ascontiguousarray({name})"
            )
        if seen is not None and dims != seen:
            raise HawkError(
                f"{where}: sample-shaped arguments disagree on the sample shape: "
                f"{seen} vs {dims} ({name!r})"
            )
        seen = dims
        out[name] = out[name].reshape((*head, prod(dims)))
    total = None if seen is None else prod(seen)
    if extent is not None:
        want = extent * prod(static)
        if total is not None and total != want:
            raise HawkError(
                f"{where}: {first}={extent} gives {want} samples, but the "
                f"sample-shaped arrays bound hold {total}"
            )
        total = want
    elif total is None and not runtime:
        total = prod(e for _a, e in axes)  # every axis static: no extent to pass
    elif total is None and not any(
        r in per_sample_roles and nm in out for r, nm in arg_spec
    ):
        raise HawkError(
            f"{where} has a runtime first axis {first!r} and this launch binds no "
            f"per-sample array to read it from; pass {first}=<extent of {first!r}> "
            "(a Table's or buffer's length is never the sample count)"
        )
    return out, total
