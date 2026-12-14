# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Manifest + sidecar + the ABI exports + bundles.

Nothing in this package imports a backend library: :func:`plan_view`
projects a sidecar into the dict shape the library plans from, so a
consumer can hand a HAWK artifact to the library while HAWK stays severed. :func:`plugins` assembles the whole plan-able object per
kernel the same way, loading the device side through a caller-supplied
loader rather than a library import.
"""

from __future__ import annotations

from .bundle import (
    STAMP_NAME,
    Artifact,
    Bundle,
    Entry,
    build,
    build_bundle,
    build_key,
    cache_stats,
    default_cache_dir,
    describe,
    emit_source,
    reset,
)
from .manifest import (
    EXEC_ACCESS_CLASSES,
    EXEC_OPS,
    EXEC_TARGETS,
    TOP_LEVEL_KEY_ORDER_V2,
    write_manifest,
)
from .sidecar import PARAMS_SCHEMA

__all__ = ["Artifact", "Bundle", "EXEC_ACCESS_CLASSES", "EXEC_OPS", "EXEC_TARGETS", "Entry",
           "PARAMS_SCHEMA", "STAMP_NAME", "TOP_LEVEL_KEY_ORDER_V2", "build", "build_bundle", "build_key", "cache_stats", "default_cache_dir",
           "describe", "emit_source", "plan_view", "reset", "write_manifest"]


def plan_view(sidecar: dict) -> dict:
    """The plan-time declaration a v2 consumer reads off a HAWK sidecar.

    Exactly the attributes the library's planner looks for on a plugin —
    ``arg_spec``, ``exec_access``/``exec_op``, ``scalar_type``,
    ``arg_widths``, ``zeroed_outputs`` (the planes the run zeroes), and the vector-/matrix-shaped ``mutable`` name sets
    — projected with no library import, plus ``derivative`` (the
    sidecar's derivative tag, ``None`` for a primal). The consumer adds the loaded
    entry point; HAWK holds no launch path.

    ``arg_widths`` stays int-only, never ``None`` for a runtime-length
    role: the library's width declaration reads it through an
    unconditional ``int(v)``, including straight off a deployed sidecar,
    and a ``None`` there crashes that path. That fact lives in
    ``arg_shapes`` instead; ``arg_dtypes`` is passed through whole, for
    a consumer that wants to tell an integer-valued handle from a Real
    one."""
    mutables = sidecar.get("mutables", ())
    return {
        "arg_spec": tuple(tuple(pair) for pair in sidecar["arg_spec"]),
        "exec_access": sidecar["exec_access"],
        "exec_op": sidecar.get("exec_op"),
        "scalar_type": sidecar.get("scalar_type", "float64"),
        "arg_widths": dict(sidecar.get("arg_widths", {})),
        "zeroed_outputs": tuple(sidecar.get("zeroed_outputs", ())),
        "arg_shapes": dict(sidecar.get("arg_shapes", {})),
        # the value shape of every slot, which tells a scalar, a vector and a matrix input apart
        "slot_shapes": {name: tuple(shape) for name, shape in sidecar.get("slot_shapes", {}).items()},
        "arg_dtypes": dict(sidecar.get("arg_dtypes", {})),
        # The v2 ``params`` block verbatim: the library boxes an "int"
        # uniform as ``long long``.
        "params": tuple(dict(p) if isinstance(p, dict) else p
                        for p in sidecar.get("params", ())),
        "vec_mutables": frozenset(m["name"] for m in mutables
                                  if m.get("dtype") == "vector"),
        "mat_mutables": frozenset(m["name"] for m in mutables
                                  if m.get("dtype") == "matrix"),
        "kernel": sidecar["kernel"],
        # the launch shape and compaction group (``launch.lane_space``), as written
        "lane_space": sidecar.get("launch", {}).get("lane_space"),
        # a thread box's ``{axis, T, stride}``: base and count count threads
        **({"box": dict(sidecar["launch"]["box"])}
           if sidecar.get("launch", {}).get("box") else {}),
        # the exact threads per block an emit that fixed one needs (``launch.block``)
        **({"block": sidecar["launch"]["block"]} if sidecar.get("launch", {}).get("block") else {}),
        # the lane-set map a kernel runs over (``launch.index_set``), so the runtime checks it at bind
        **({"index_set": sidecar["launch"]["index_set"]}
           if sidecar.get("launch", {}).get("index_set") is not None else {}),
        # per-thread local memory and its limit (``launch.local_*``), so the runtime can refuse at bind
        **{k: sidecar["launch"][k] for k in ("local_bytes", "local_source", "local_limit")
           if sidecar.get("launch", {}).get(k) is not None},
        # the bound ``Sorted[Index]`` inputs and the named-axis sinks, when declared
        **({"sorted_inputs": tuple(sidecar["sorted_inputs"])}
           if sidecar.get("sorted_inputs") else {}),
        **({"plane_axes": dict(sidecar["plane_axes"])} if sidecar.get("plane_axes") else {}),
        # the companion planes the runtime owns (compensated keyed sums)
        **({"companions": dict(sidecar["companions"])} if sidecar.get("companions") else {}),
        **({"gradient_of": dict(sidecar["gradient_of"])} if sidecar.get("gradient_of") else {}),
        **({"adjoint_like": dict(sidecar["adjoint_like"])} if sidecar.get("adjoint_like") else {}),
        **({"cotangent_of": dict(sidecar["cotangent_of"])} if sidecar.get("cotangent_of") else {}),
        **({"next_of": dict(sidecar["next_of"])} if sidecar.get("next_of") else {}),
        **({"tangent_of": dict(sidecar["tangent_of"])} if sidecar.get("tangent_of") else {}),
        **({"gather_mats": dict(sidecar["gather_mats"])} if sidecar.get("gather_mats") else {}),
        "host_entry": sidecar.get("host_entry"),
        # A finishing kernel's ``{mask, counter, steps}``, if present.
        **({"finish": dict(sidecar["finish"])} if "finish" in sidecar else {}),
        # One step's operation count, if the kernel steps.
        **({"step_ops": int(sidecar["step_ops"])} if "step_ops" in sidecar else {}),
        # One step's 64-bit floating-point operations in the IR, if the kernel
        # steps (``ops_per_step``: the same count under its earlier development name).
        **({"fp64_ops_ir": int(sidecar.get("fp64_ops_ir", sidecar.get("ops_per_step")))}
           if "fp64_ops_ir" in sidecar or "ops_per_step" in sidecar else {}),
        # The fast entries count samples finished on entry into the finish counter.
        **({"entry_counts_finished": True} if sidecar.get("entry_counts_finished") else {}),
        # A derivative kernel's ``{kind, wrt, primal, primal_unit}`` tag (its
        # sidecar ``derivative`` block), ``None`` for a primal: a launching
        # runtime refuses a prebuilt derivative at a forward-only door.
        "derivative": (dict(sidecar["derivative"], wrt=tuple(sidecar["derivative"]
                                                           .get("wrt", ())))
                       if sidecar.get("derivative") is not None else None),
    }
