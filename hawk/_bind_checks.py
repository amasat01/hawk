# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Bind-time inference and validation: the sample count read off the bound
planes, and every argument checked against the description's declaration before
any address is taken."""

from __future__ import annotations

import math
import os

from ._plane_layout import (
    _NO_CHOICE,
    _native_extent,
    layout_refusal,
    mixed_refusal,
    number_refusal,
)
from .errors import HawkError
from . import _integers, _ir
from ._place import Asked

#: The roles whose plane's trailing extent is n_samples by construction
#: (:data:`hawk._ir.PER_SAMPLE_ROLES`).
_PER_SAMPLE_ROLES = _ir.PER_SAMPLE_ROLES

#: Roles that NEVER vote on n_samples, whatever their trailing extent
#: happens to be. A ``lookup``/``wide_in`` plane's length is cross-sample
#: by construction. ``plane_out`` is subtler: when written
#: at their own column their plane genuinely IS n_samples long, but that
#: fact lives in the walk's per-sink ``.index``, invisible to a deployed
#: artifact's flat description — so the role is excluded categorically.
#: Refusing to vote fails loudly; voting on an unrelated buffer's length
#: fails silently (see :func:`_n_from`'s docstring).
_NEVER_VOTES = ("lookup", "wide_in", "plane_out")

assert set(_PER_SAMPLE_ROLES) | set(_NEVER_VOTES) | {"uniform", "nsamples"} == set(
    _ir.ROLE_ORDER
), (
    "hawk.runtime's n_samples-inference vocabulary must classify EVERY "
    "role exactly once (vote, never-vote, or by-value/no-array): "
    f"{sorted(_ir.ROLE_ORDER)}"
)


def _n_from(
    arg_spec,
    arrays: dict,
    arg_shapes: dict | None = None,
    choice=_NO_CHOICE,
    asked: Asked | None = None,
) -> int:
    """The sample count every bound PER-SAMPLE plane agrees on (the ``n``).

    An earlier version read the trailing extent of the FIRST plane in
    ``arg_spec`` order, full stop — silently wrong whenever that plane
    wasn't per-sample. A spline fold's reverse pass leads its ``arg_spec``
    with a scattered ``plane_out`` plane whose own length has nothing to
    do with the sample count; reading its length as ``n_samples`` over-ran
    the correctly-sized cotangent plane and returned garbage with no error
    — the "computes, does not crash" failure mode this module warns about.

    The fix votes ONLY the roles :data:`_PER_SAMPLE_ROLES` names —
    :data:`_NEVER_VOTES` roles are IGNORED regardless of position, never
    merely deprioritised. Every voting plane that IS bound must AGREE (a
    truncated buffer for one input and a full one for another is a real
    mismatch, not something to average), and a kernel with no per-sample
    plane bound at all has nothing to read a count off of — both cases
    refuse, naming what disagreed or was missing, never guessing, since
    ``n_samples`` sizes the entire launch. ``asked`` is the bind's table of
    what its arrays answer (:class:`~hawk._place.Asked`)."""
    asked = Asked() if asked is None else asked
    votes: dict[str, int] = {}
    single, batch = None, None
    for role, name in arg_spec:
        if role not in _PER_SAMPLE_ROLES or name not in arrays:
            continue
        value = arrays[name]
        if isinstance(value, (bool, int, float, complex)):
            raise HawkError(f"hawk.run: {number_refusal(name, value)}")
        # the NATIVE trailing extent: a sample-major (L, w) plane's count is
        # its leading axis, never its width
        width = int((arg_shapes or {}).get(name) or 1)
        mv = asked.view(value, name)
        kind = choice.of(name, mv, width)
        if kind in ("ambiguous", "conflict"):
            raise HawkError(
                "hawk.run: "
                + layout_refusal(
                    kind, name, tuple(mv.shape), width, choice.axes.get(name)
                )
            )
        votes[name] = _native_extent(mv, width, kind)
        if kind == "single":
            single = single or (name, tuple(mv.shape))
        else:
            batch = batch or (name, tuple(mv.shape), votes[name])
    if single is not None and batch is not None:
        raise HawkError(f"hawk.run: {mixed_refusal(single, batch)}")
    if not votes:
        raise HawkError(
            "hawk.run: no bound PER-SAMPLE array to read the sample "
            f"count from (arg_spec carries none of {_PER_SAMPLE_ROLES} bound "
            "in arrays) — a lookup/wide_in/plane_out array's own "
            "length is a runtime quantity unrelated to n_samples and never "
            "votes; pass n_samples= explicitly"
        )
    lengths = set(votes.values())
    if len(lengths) != 1:
        raise HawkError(
            "hawk.run: the bound per-sample arrays disagree on the "
            f"sample count: {sorted(votes.items())} — pass n_samples= "
            "explicitly to say which is right"
        )
    return lengths.pop()


# -- Bind-time validation, run in `LoadedKernel.arguments` before any
# argument's address is taken. The single source of truth is the SIDECAR
# itself (`arg_dtypes`, `arg_shapes`) — never a
# per-feature rule hard-coded here, so a kernel declaring a new role or
# dtype is covered for free. --------------------------------------------- #

#: Wire dtype string -> the (kind, itemsize) its buffer-protocol export
#: must report. `itemsize` is read off the buffer itself; only kind needs
#: a table.
_WIRE_SPEC = {
    "float64": ("f", 8),
    "float32": ("f", 4),
    **{
        _integers.wire_dtype(dtype): ("i", bits // 8)
        for dtype, bits in _integers.BITS.items()
    },
    "bool": ("b", 1),
}

#: `memoryview.format` -> coarse kind. Signed and unsigned integer codes
#: fold to the same two buckets so a platform's `long` vs `long long`
#: spelling of "8-byte integer" is never a false mismatch; `?` is its own
#: kind so a 1-byte integer is never mistaken for a mask.
_FORMAT_KIND = {
    "f": "f",
    "d": "f",
    "e": "f",
    "b": "i",
    "h": "i",
    "i": "i",
    "l": "i",
    "q": "i",
    "n": "i",
    "B": "u",
    "H": "u",
    "I": "u",
    "L": "u",
    "Q": "u",
    "N": "u",
    "c": "u",
    "?": "b",
}

#: The `np.asarray(..., dtype=...)` spelling a FIX suggests for each wire
#: dtype string.
_NP_DTYPE_LITERAL = {
    "float64": "np.float64",
    "float32": "np.float32",
    **{
        _integers.wire_dtype(dtype): f"np.{_integers.wire_dtype(dtype)}"
        for dtype in _integers.BITS
    },
    "bool": "bool",
}


def _buffer_kind(mv: memoryview) -> tuple:
    """``(kind, itemsize)`` off a memoryview — the two facts every dtype
    check below compares, read from the buffer itself rather than assumed."""
    return (_FORMAT_KIND.get(mv.format, "?"), mv.itemsize)


def _dtype_name(kind: str, size: int) -> str:
    """The human-readable dtype name one ``(kind, itemsize)`` pair names, for
    an error's "got" side."""
    if kind == "b":
        return "bool"
    if kind == "f":
        return {4: "float32", 8: "float64"}.get(size, f"{size * 8}-bit float")
    if kind in ("i", "u"):
        return f"{'int' if kind == 'i' else 'uint'}{size * 8}"
    return f"<unrecognised buffer format, itemsize {size}>"


def _dtype_matches(mv: memoryview, expect: str) -> bool:
    """Whether ``mv`` carries the wire dtype ``expect`` names. Signed and
    unsigned integers of the right width both satisfy an ``intNN``
    declaration (signedness is not policed, only width and kind); an
    ``expect`` this table doesn't know is let through."""
    want_kind, want_size = _WIRE_SPEC.get(expect, (None, None))
    if want_kind is None:
        return True
    kind, size = _buffer_kind(mv)
    if want_kind == "i":
        return kind in ("i", "u") and size == want_size
    return kind == want_kind and size == want_size


def _check_plane_arg(
    role: str,
    name: str,
    value,
    arg_dtypes: dict,
    arg_shapes: dict,
    n_samples: int,
    errors: list,
    choice=_NO_CHOICE,
    asked: Asked | None = None,
) -> None:
    """Every check one PLANE-bound argument (every role but ``uniform``/
    ``nsamples``) must pass, appended to ``errors`` rather than raised —
    :func:`_check_bind` reports every failing argument together."""
    if isinstance(value, (bool, int, float, complex)):
        errors.append(number_refusal(name, value))
        return
    if not hasattr(value, "__dlpack__"):
        errors.append(
            f"argument {name!r}: expected an array (a numpy array or anything that exports DLPack), got "
            f"{type(value).__name__}, a plain buffer — wrap it in numpy.asarray({name}, ...)"
        )
        return
    mv = (Asked() if asked is None else asked).view(value, name)

    expect_dtype = arg_dtypes.get(name)
    if expect_dtype is not None and not _dtype_matches(mv, expect_dtype):
        got_kind, got_size = _buffer_kind(mv)
        errors.append(
            f"argument {name!r}: expected dtype {expect_dtype}, got "
            f"{_dtype_name(got_kind, got_size)} — pass np.asarray({name}, "
            f"dtype={_NP_DTYPE_LITERAL.get(expect_dtype, expect_dtype)!s})"
        )

    layout = "native"
    if role in _PER_SAMPLE_ROLES:
        layout = choice.of(name, mv, int(arg_shapes.get(name) or 1))
        if layout in ("copy", "ambiguous", "conflict"):
            errors.append(
                layout_refusal(
                    layout,
                    name,
                    tuple(mv.shape),
                    int(arg_shapes.get(name) or 1),
                    choice.axes.get(name),
                )
            )
            return

    if not mv.c_contiguous and layout != "view":
        errors.append(
            f"argument {name!r}: hawk.runtime binds an array at computed "
            f"sample offsets, so it must be C-contiguous, got a strided "
            f"buffer — pass np.ascontiguousarray({name})"
        )

    if role in _ir.SINK_ROLES and mv.readonly:
        errors.append(
            f"argument {name!r}: role {role!r} is written by the kernel, so "
            f"it must be writable, got a read-only array — pass a writable "
            f"array, e.g. np.array({name}) rather than a read-only view"
        )

    if role in _PER_SAMPLE_ROLES:
        # A per-sample plane holds exactly n_samples samples: the library checks the same, and a longer plane
        # would silently run on its prefix. The leading (per-sample width) extent is a static fact of the
        # compiled body.
        width = int(arg_shapes.get(name) or 1)
        shape = tuple(mv.shape)
        if layout == "view":
            shape = shape[::-1]  # the native (w, L) plane its bytes are
        elif layout == "single":
            # one sample: its contiguous bytes ARE the (w, 1) / (1,) plane
            shape = (1,) if width <= 1 else (width, 1)
        want = (n_samples,) if width <= 1 else (width, n_samples)
        if shape != want:
            errors.append(
                f"array {name!r} is declared {width} component(s) wide, so at n={n_samples} its array is "
                f"{want}; got {shape}; pass a slice of {n_samples} samples"
            )


def narrow_index(names, arrays: dict, kernel: str = "") -> dict:
    """``arrays`` with each signed 64-bit integer array bound to an ``Index`` plane among ``names``
    converted to ``int32`` (a copy), when every value fits the ``int32`` range; refused by name
    when one does not. An ``int32`` array is untouched, so it binds zero-copy."""
    import numpy as np

    out = arrays
    for name in names:
        value = arrays.get(name)
        if value is None or isinstance(value, (bool, int, float, complex)):
            continue
        try:
            mv = memoryview(value)
        except TypeError:
            continue
        if mv.itemsize != 8 or _buffer_kind(mv)[0] != "i" or not mv.c_contiguous:
            continue
        flat = mv.cast("B").cast(mv.format)
        lo, hi = (min(flat), max(flat)) if len(flat) else (0, 0)
        least, most = _integers.range_of("int32")
        if lo < least or hi > most:
            where = f"kernel {kernel!r}: " if kernel else ""
            raise HawkError(
                f"{where}argument {name!r}: values exceed int32; declare Index[int64]"
            )
        if out is arrays:
            out = dict(arrays)
        out[name] = np.ascontiguousarray(value, dtype=np.int32)
    return out


def _check_sorted(name: str, value, n_samples: int, errors: list) -> None:
    """Under ``HAWK_CHECK_SORTED``: a ``Sorted[Index]`` input must not decrease
    along the first ``n_samples`` samples."""
    try:
        mv = memoryview(value)
        flat = mv.cast("B").cast(mv.format).tolist()[:n_samples]
    except (TypeError, ValueError):
        return  # not a buffer: the plane check says so
    for i in range(1, len(flat)):
        if flat[i] < flat[i - 1]:
            errors.append(
                f"argument {name!r} is declared Sorted[Index] but position {i} "
                f"({flat[i]}) is below position {i - 1} ({flat[i - 1]}) — sort it, or "
                "declare it Index"
            )
            return


def _check_axes_arg(
    sidecar: dict,
    name: str,
    value,
    arrays: dict,
    n_samples: int,
    errors: list,
    asked: Asked,
) -> None:
    """A sink declared with named axes is bound ``(*payload, *axes)`` (a runtime
    axis no sample axis shares is the plane's own length, or ``<label>=N``). The
    gradient of a table is also accepted compact, as the table is: an array of
    another rank whose element count is the payload times the stated axes times
    at most one runtime axis, whose extent is the quotient (a count that does not
    divide is refused); with two or more runtime axes only the shape
    ``(*payload, *axes)`` is accepted. The runtime states the same rule for every plane."""
    from ._sample_bind import free_labels, output_shape

    try:
        got = tuple(asked.view(value).shape)
    except TypeError:
        return
    spec = sidecar["plane_axes"][name]
    free = free_labels(sidecar)
    extents = {}
    for label in free:
        if label in arrays:
            extents[label] = arrays[label]
            if (
                isinstance(extents[label], bool)
                or not isinstance(extents[label], int)
                or extents[label] < 1
            ):
                errors.append(
                    f"{label}= is the extent of the runtime axis {label!r}, "
                    f"a positive int; got {extents[label]!r}"
                )
                return
    axes = spec["axes"]
    shape_rank = len(spec["payload"]) + len(axes)
    pending = [
        ax["label"] for ax in axes if ax["label"] in free and ax["label"] not in extents
    ]
    compact = name in (sidecar.get("gradient_of") or {})
    if compact and len(got) != shape_rank and pending:
        if len(pending) > 1:
            errors.append(
                f"argument {name!r}: declared with the runtime axes {pending}, so only the shape "
                f"(*payload, *axes) of {shape_rank} dimensions is accepted, got {got}"
            )
            return
        extents[pending[0]] = 1
        known = math.prod(output_shape(sidecar, name, 1, n_samples, extents))
        total = math.prod(got)
        if total % known:
            errors.append(
                f"argument {name!r}: {total} elements do not divide by the {known} the payload "
                f"and the other axes take, so the runtime axis {pending[0]!r} has no extent"
            )
            return
        extents[pending[0]] = total // known
    else:
        for i, ax in enumerate(axes):
            at = len(spec["payload"]) + i
            if ax["label"] in free and ax["label"] not in extents and at < len(got):
                extents[ax["label"]] = got[at]
    want = output_shape(sidecar, name, 1, n_samples, extents)
    if got == want or (
        compact and len(got) != len(want) and math.prod(got) == math.prod(want)
    ):
        return
    axes_text = ", ".join(
        f"{ax['label']}" if ax["extent"] is None else f"{ax['label']}={ax['extent']}"
        for ax in axes
    )
    errors.append(
        f"argument {name!r}: declared with the axes ({axes_text}), so it is bound "
        f"{want} (payload first), got {got}"
    )


def _check_compact_arg(
    sidecar: dict, name: str, value, n_samples: int, errors: list, asked: Asked
) -> None:
    """A Matrix the kernel reads only at sample indices (a broadcast input) is bound
    compact, ``(rows*cols, columns)``: its columns are the extents of the axes it
    varies along, so a sample can never index past the plane or into another's matrix."""
    from ._sample_bind import gather_columns

    try:
        got = tuple(asked.view(value).shape)
    except TypeError:
        return
    rows = int(sidecar.get("arg_shapes", {}).get(name) or 1)
    cols = gather_columns(sidecar, name, n_samples)
    if (
        len(got) != 2
        or got[0] != rows
        or (got[1] != cols if cols is not None else got[1] < 1)
    ):
        want = f"({rows}, {cols if cols is not None else 'columns'})"
        errors.append(
            f"argument {name!r}: is read at sample indices only, so it is bound compact "
            f"as {want} at n_samples={n_samples}, got shape {got}"
        )


def _check_adjoint_arg(
    sidecar: dict, name: str, value, arrays: dict, errors: list, asked: Asked
) -> None:
    """The gradient of a lookup plane holds as many elements as that plane: the
    kernel scatters into it by the plane's own index, never by sample."""
    like = sidecar["adjoint_like"][name]
    try:
        got, want = asked.view(value).shape, asked.view(arrays[like]).shape
    except (TypeError, KeyError):
        return
    if math.prod(got) < math.prod(want):
        errors.append(
            f"argument {name!r}: the gradient of the lookup array {like!r} (shape "
            f"{tuple(want)}) needs that many elements, got shape {tuple(got)}"
        )


def _check_uniform_arg(name: str, value, errors: list, asked: Asked) -> None:
    """A ``uniform``'s value: a Python number or a 0-d array. Its number crosses as given; the backend converts it to the
    slot's type or refuses it by name (a fraction for an integer slot, a value out of the slot's range)."""
    if isinstance(value, (bool, int, float)):
        return
    try:
        mv = asked.view(value)
    except TypeError:
        errors.append(
            f"argument {name!r}: a uniform binds a Python number (or a "
            f"0-d array), got {type(value).__name__}"
        )
        return
    if tuple(mv.shape) != ():
        errors.append(
            f"argument {name!r}: a uniform is a single broadcast value, "
            f"expected a 0-d array, got shape {tuple(mv.shape)} — pass "
            f"a Python number or {name}.item()"
        )


def _refuse_sample_count(sidecar: dict, n_samples: int) -> None:
    """Refuse a run of more samples than the kernel's sample index holds: a unit built with 4-byte addresses (a kernel
    that does not state ``index_width=64``; a description that states no address width has the default, 4 bytes)
    indexes its samples with an ``i32``."""
    wide = sidecar.get("address_bytes", 4) * 8 == _integers.BITS["i64"]
    most = _integers.range_of("i64" if wide else "i32")[1]
    if n_samples is not None and n_samples > most:
        raise HawkError(
            f"kernel {sidecar.get('kernel', '?')!r}: a run of {n_samples} samples is more than its sample index "
            f"holds ({most}); a kernel run over more samples states it: @hawk.kernel(index_width=64)"
        )


def extent_is_the_callers(sidecar: dict, role: str, name: str) -> bool:
    """Whether the array ``name`` is a wide output whose extent only the caller knows: no call makes it, the caller binds it."""
    return (
        role == "plane_out"
        and name not in sidecar["zeroed_outputs"]
        and name not in (sidecar.get("plane_axes") or {})
    )


def made_by_a_call(sidecar: dict, arg_spec, outputs, arrays: dict) -> frozenset:
    """The outputs of ``outputs`` that a direct call of the plan makes when ``arrays`` leaves them out, as
    :meth:`~hawk.runtime.LoadedKernel._made_outputs` makes them: not one whose extent is the caller's
    (:func:`extent_is_the_callers`), and not one the kernel reads before it writes, which needs its initial value."""
    roles = {name: role for role, name in arg_spec}
    prior = {m["name"] for m in sidecar.get("mutables") or () if m.get("prior")}
    cells = sidecar.get("cells") or {}
    stored = sidecar.get("run_stores") or ()
    adjoint = sidecar.get("adjoint_like") or {}
    return frozenset(
        name
        for name in outputs
        if name not in prior
        and (
            name in cells
            or name in stored
            or adjoint.get(name) in arrays
            or not extent_is_the_callers(sidecar, roles[name], name)
        )
    )


def _check_bind(
    sidecar: dict,
    arg_spec,
    arrays: dict,
    n_samples: int,
    choice=_NO_CHOICE,
    asked: Asked | None = None,
    made: frozenset = frozenset(),
) -> None:
    """Every bound argument, checked against the kernel's own declaration
    — before any address is taken. Raises ONE :class:`~hawk.HawkError`
    naming every failing argument, or returns silently when all match.

    The declaration is read from the description alone — ``arg_dtypes`` and
    ``arg_shapes`` — so nothing here
    special-cases a kernel or feature by name. ``asked`` is the bind's table of
    what its arrays answer (:class:`~hawk._place.Asked`); ``made``: the arguments a direct call would make
    (:func:`made_by_a_call`), whose refusal names the call."""
    asked = Asked() if asked is None else asked
    kernel_name = sidecar.get("kernel", "?")
    _refuse_sample_count(sidecar, n_samples)
    arg_dtypes = sidecar.get("arg_dtypes", {})
    arg_shapes = sidecar.get("arg_shapes", {})
    plane_axes = sidecar.get("plane_axes") or {}
    check_sorted = (sidecar.get("sorted_inputs") or ()) if sorted_check_asked() else ()

    errors: list = []
    for role, name in arg_spec:
        if role == "nsamples":
            continue
        if name not in arrays:
            way_out = (
                ": bind writes into your own arrays, so pass one "
                "(a call of the plan, plan(...), makes it for you)"
                if name in made
                else ""
            )
            errors.append(
                f"argument {name!r}: this kernel declares a {role!r} slot "
                f"for it, but no value was bound{way_out}"
            )
            continue
        if role == "uniform":
            _check_uniform_arg(name, arrays[name], errors, asked)
        elif role == "plane_in" and name in (sidecar.get("gather_mats") or {}):
            _check_plane_arg(
                "wide_in",
                name,
                arrays[name],
                arg_dtypes,
                arg_shapes,
                n_samples,
                errors,
                choice,
                asked,
            )
            _check_compact_arg(sidecar, name, arrays[name], n_samples, errors, asked)
        else:
            _check_plane_arg(
                role,
                name,
                arrays[name],
                arg_dtypes,
                arg_shapes,
                n_samples,
                errors,
                choice,
                asked,
            )
            if name in (sidecar.get("adjoint_like") or {}):
                _check_adjoint_arg(sidecar, name, arrays[name], arrays, errors, asked)
            if name in plane_axes:
                _check_axes_arg(
                    sidecar, name, arrays[name], arrays, n_samples, errors, asked
                )
            if name in check_sorted:
                _check_sorted(name, arrays[name], n_samples, errors)

    if not errors:
        return
    if len(errors) == 1:
        raise HawkError(f"kernel {kernel_name!r}: {errors[0]}")
    raise HawkError(
        f"kernel {kernel_name!r}: {len(errors)} arguments failed validation:\n"
        + "\n".join(f"  - {e}" for e in errors)
    )


def sorted_check_asked() -> bool:
    """Whether the environment asks each bind to check that inputs declared sorted are sorted."""
    return bool(os.environ.get("HAWK_CHECK_SORTED"))


def expand_records(sidecar: dict, arrays: dict, kernel: str) -> dict:
    """``arrays`` with every ``Fields`` or ``Rows`` parameter given under its own name replaced by one array per field.

    The groups are the description's ``records`` and ``rows``, each ``{parameter: {field: plane name}}`` over every field
    the type declares. The value is a mapping or an object with the fields. THE RULE: a declared field the body never
    reads is accepted and ignored (the caller passes the whole record); a declared field the body reads and the value
    lacks is refused, and so is a field the type does not declare (found among a mapping's keys or an object's own
    attributes), each naming the record and the field. Planes bound under their expanded names follow the rule of any
    plane: one the kernel does not take is refused by the caller's later name check.
    """
    records = {**(sidecar.get("records") or {}), **(sidecar.get("rows") or {})}
    if not any(name in arrays for name in records):
        return arrays
    unread = set(sidecar.get("unused_planes") or ())
    out = {name: value for name, value in arrays.items() if name not in records}
    for record, fields in records.items():
        if record not in arrays:
            continue
        value = arrays[record]
        mapping = hasattr(value, "keys")
        own = (
            set(value.keys())
            if mapping
            else {n for n in getattr(value, "__dict__", {}) if not n.startswith("_")}
        )
        offered = own | {
            field for field in fields if not mapping and hasattr(value, field)
        }
        lacking = sorted(
            field
            for field, plane in fields.items()
            if plane not in unread and field not in offered
        )
        stray = sorted(own - set(fields))
        if lacking or stray:
            raise HawkError(
                f"kernel {kernel!r}: record {record!r} declares the fields {sorted(fields)}"
                + (f"; the value lacks {lacking}" if lacking else "")
                + (f"; {stray} are not fields of it" if stray else "")
            )
        for field, plane in fields.items():
            if plane in unread:
                continue
            if plane in arrays:
                raise HawkError(
                    f"kernel {kernel!r}: {plane!r} is given both by itself and as the field {field!r} of {record!r}"
                )
            out[plane] = value[field] if mapping else getattr(value, field)
    return out
