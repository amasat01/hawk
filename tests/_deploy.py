# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The consumer side of a HAWK artifact: the checks a consumer makes of a built unit.

Deliberately in ``hawk/tests/`` and not in ``hawk/hawk/``. What this module holds:

1. :func:`check_declared_planes`, HAWK's own bind rule over the sidecar's
   ``arg_shapes``/``arg_dtypes``: a plane bound at a wrong width, or at a wrong
   integer or bool dtype, is refused naming the slot before anything is packed
   or launched. Integer- and bool-typed planes have no other dtype gate, and
   the v2 sidecar knows every slot's wire dtype;
2. :func:`resolve_primal`, the consumer's walk from a derivative sidecar to its primal's.
"""

from __future__ import annotations


#: The sidecar's ``arg_dtypes`` string -> the numpy dtype a caller-bound array
#: must present. Built from the SAME four-value vocabulary
#: the description writer uses for wire dtypes, so this door and the
#: description cannot silently drift about what a string like ``"int64"`` means.
_NUMPY_OF_WIRE = {
    "float64": "float64",
    "float32": "float32",
    "int64": "int64",
    "int32": "int32",
    "uint32": "uint32",
    "bool": "bool",
}


def check_declared_planes(sidecar: dict, arrays: dict, n_samples: int) -> None:
    """HAWK's OWN bind-time width/dtype guard — the previous code generator's
    ``vec_widths`` bind rule, re-owned on HAWK's v2 sidecar .

    Every declared plane in ``arrays`` is checked against the sidecar's
    ``arg_shapes``/``arg_dtypes`` and a mismatch is refused NAMING THE SLOT,
    before anything is packed or launched — the discipline of the bind door, extended to an integer- or
    bool-typed plane, which has no dtype gate. Read from ``arg_shapes`` rather than
    ``arg_widths``: the two agree on every statically-shaped role, but only
    ``arg_shapes`` is COMPLETE enough to say, for a runtime-length role, that
    there IS no static width to check (``arg_shapes[name] is None``) rather
    than leaving a reader to guess whether an absent key means that or a bug.
    Either way such a slot is skipped: guessing a width for it is exactly
    what this avoids."""
    import numpy as np

    widths = sidecar.get("arg_shapes", {})
    dtypes = sidecar.get("arg_dtypes", {})
    for role, name in (tuple(pair) for pair in sidecar["arg_spec"]):
        if name not in arrays:
            continue
        arr = np.asarray(arrays[name])
        want_dtype = dtypes.get(name)
        if want_dtype is not None:
            got_dtype = np.dtype(_NUMPY_OF_WIRE[want_dtype])
            if arr.dtype != got_dtype:
                raise ValueError(
                    f"hawk consumer bind check: {role} {name!r} is declared "
                    f"dtype {want_dtype!r}, but the bound plane is {arr.dtype} "
                    "(HAWK's own vec_widths behaviour)"
                )
        want_width = widths.get(name)
        if want_width is not None:
            want_shape = (n_samples,) if want_width <= 1 else (want_width, n_samples)
            if tuple(arr.shape) != want_shape:
                raise ValueError(
                    f"hawk consumer bind check: {role} {name!r} is declared "
                    f"{want_width} component(s) wide, so at n={n_samples} its "
                    f"plane is {want_shape}; got {tuple(arr.shape)} "
                    "(HAWK's own vec_widths behaviour)"
                )


def resolve_primal(
    sidecar: dict, own_bundle, other_bundles: dict | None = None
) -> dict:
    """Resolve a derivative sidecar's ``{kind, wrt, primal, primal_unit}``
    back-reference to the PRIMAL's own sidecar — HAWK's producer-side
    contract (the build's per-kernel derivative rule) made
    concrete on the CONSUMER's side, which is where the reference is actually
    walked: a producer names a unit by digest because it may not have that
    unit's ``Bundle`` object in hand any more (a build in a different process,
    or a different session entirely) — a consumer that DOES load a set of
    units is the one that can turn the digest back into a sidecar.

    ``primal_unit`` absent/``None`` means no unit is named: the primal is the
    unit of that name in the same build (the same key), if that build has
    one; it is never looked up elsewhere in a folder or the cache. It is
    looked up in ``own_bundle``, the derivative's own build, and a record
    whose primal is not there was built without its primal, which is an
    answer, not a mistake. Any other value is looked up in
    ``other_bundles``, a ``{unit_digest: Bundle}`` map of every OTHER unit
    this consumer has loaded — the shape a real consumer builds once, from
    every manifest it opened, rather than per reference. Refuses NAMING what
    it could not resolve: an unrecognised digest (the caller loaded the wrong
    set, or the reference is stale/wrong) or a primal name absent from the
    unit its digest does resolve to (a corrupt or hand-edited sidecar) are two
    different mistakes and get two different messages."""
    derivative = sidecar.get("derivative")
    if derivative is None:
        raise ValueError(
            f"{sidecar.get('kernel')!r} carries no derivative block to resolve "
            "a primal reference from"
        )
    primal_name = derivative["primal"]
    unit_digest = derivative.get("primal_unit")
    if unit_digest is None:
        bundle = own_bundle
    else:
        bundle = (other_bundles or {}).get(unit_digest)
        if bundle is None:
            raise ValueError(
                f"{sidecar.get('kernel')!r}'s derivative names primal_unit "
                f"{unit_digest!r}, which is none of the units this consumer "
                f"has loaded ({sorted(other_bundles or {})})"
            )
    for artifact in bundle.artifacts:
        if artifact.name == primal_name:
            return artifact.description
    if unit_digest is None:
        raise ValueError(
            f"{sidecar.get('kernel')!r} was built without its primal: no unit is "
            f"named, and its own build holds no {primal_name!r} (has: "
            f"{[a.name for a in bundle.artifacts]})"
        )
    raise ValueError(
        f"{sidecar.get('kernel')!r}'s derivative names primal {primal_name!r}, "
        f"which is not a member of the resolved unit (has: "
        f"{[a.name for a in bundle.artifacts]})"
    )
