# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""ONE canonical import path per public name, and the public manifest.

The authoring vocabulary (``kernel``, ``Param``, ``Mutable``, ``Table``,
``Vector``, ``Scalar``, ``Quantity``, ``Terminated``,
``HawkError``, …) lives at the top level; math functions live at
``hawk.math``; the dependency-free types (``TensorType``, ``Wire``,
``PER_SAMPLE_ROLES``, …) at ``raptor.ir.types``. ``hawk.trace`` exports nothing,
and ``aether.wings.base`` is internal: their ``__all__`` is the small
"IR access" surface a downstream package reads.

TWO rows pin this:

1. :func:`test_the_public_manifest_is_exactly_this` — the per-surface
   ``__all__`` set, sorted, pinned verbatim. A name silently added or
   removed from a public surface fails here first, by name.
2. :func:`test_no_public_name_answers_to_two_paths` — no public name is
   reachable from more than one of the surfaces below.
"""

from __future__ import annotations

from collections import defaultdict

import hawk
import hawk.artifact
import hawk.compose
import hawk.diff
import hawk.ext
import hawk.graph
import hawk.graph_builder
import hawk.math
import hawk.plans
import hawk.runner
import hawk.runtime
import hawk.trace

#: Every public SURFACE this row accounts for, by its import spelling.
_SURFACES = {
    "hawk": hawk,
    "hawk.trace": hawk.trace,
    "hawk.math": hawk.math,
    "hawk.runtime": hawk.runtime,
    "hawk.plans": hawk.plans,
    "hawk.runner": hawk.runner,
    "hawk.graph": hawk.graph,
    "hawk.compose": hawk.compose,
    "hawk.graph_builder": hawk.graph_builder,
    "hawk.ext": hawk.ext,
    "hawk.diff": hawk.diff,
    "hawk.artifact": hawk.artifact,
}

#: The exact, sorted public name set per surface — the MANIFEST. Any name
#: added to or removed from a surface's ``__all__`` moves this row off its
#: pin; update BOTH here and in the surface's own ``__all__`` together, in
#: the SAME commit, same as any other committed manifest in this repo.
_EXPECTED_MANIFEST = {
    "hawk": [
        "ActiveSet",
        "BufferRequirementError",
        "DerivativeRecord",
        "DeviceKernel",
        "Event",
        "Graph",
        "GraphComposer",
        "GraphPipeline",
        "Grid",
        "HawkError",
        "HostSerial",
        "HostTeam",
        "Index",
        "Int32",
        "Kernel",
        "Matrix",
        "Meta",
        "Mutable",
        "Param",
        "Partition",
        "Portion",
        "Quantity",
        "Quat",
        "Record",
        "Requirements",
        "Rows",
        "Scalar",
        "Sorted",
        "Staged",
        "Stream",
        "Table",
        "Tensor",
        "Terminated",
        "ToolchainAbsentError",
        "UInt32",
        "Value",
        "Vector",
        "Wide",
        "WideOut",
        "__version__",
        "append",
        "asarray",
        "banded_pack",
        "banded_unpack",
        "build",
        "chain",
        "compact",
        "copy",
        "deploy",
        "derivative_is_current",
        "derivative_record",
        "device_props",
        "embedded",
        "empty",
        "fft",
        "function",
        "geometry",
        "group",
        "host_step",
        "host_threads",
        "import_buffer",
        "kernel",
        "load",
        "math",
        "matmul",
        "max",
        "mean",
        "min",
        "native",
        "no_winner",
        "pinned",
        "plan",
        "raise_kernel",
        "reduce",
        "reorder",
        "resolve_dispatch",
        "reverse",
        "run",
        "sample_position",
        "samples_first",
        "samples_last",
        "scan",
        "scatter",
        "set_host_threads",
        "simulate",
        "sort",
        "steps",
        "sum",
        "synchronize",
        "to_numpy",
        "until_done",
        "write_derivative",
        "write_kernel",
        "zeros",
    ],
    "hawk.trace": [],
    "hawk.math": [
        "abs",
        "abs2",
        "absolute",
        "acos",
        "acosh",
        "arg",
        "argmax",
        "as_pure",
        "as_vec3",
        "asin",
        "asinh",
        "atan",
        "atan2",
        "atanh",
        "cbrt",
        "ceil",
        "cho_solve",
        "chol_from",
        "cholesky",
        "clip",
        "cmul",
        "conj",
        "copysign",
        "cos",
        "cosh",
        "cross",
        "det",
        "diag",
        "diagonal",
        "dispatch",
        "dot",
        "eigh",
        "erf",
        "erfc",
        "exp",
        "exp2",
        "expm1",
        "eye",
        "fdim",
        "floor",
        "fma",
        "fmod",
        "hypot",
        "index",
        "inf",
        "int32",
        "inv",
        "isfinite",
        "isinf",
        "isnan",
        "land",
        "lm_step",
        "lnot",
        "log",
        "log10",
        "log1p",
        "log2",
        "lor",
        "lstsq",
        "lu",
        "lu_solve",
        "mat",
        "max",
        "maximum",
        "mean",
        "min",
        "minimum",
        "mvn_sample",
        "n_samples",
        "nan",
        "norm",
        "outer",
        "pair_index",
        "pow",
        "power",
        "quat_conj",
        "quat_mul",
        "quat_recip",
        "quat_rotate",
        "random_bernoulli",
        "random_exponential",
        "random_lognormal",
        "random_multivariate_normal",
        "random_normal",
        "random_poisson1",
        "random_uniform",
        "random_uniform_int",
        "ray_aabb",
        "ray_sphere",
        "ray_tri",
        "real",
        "remainder",
        "rint",
        "round",
        "rsqrt",
        "sample_index",
        "select",
        "sign",
        "sin",
        "sinh",
        "solve",
        "spacing",
        "split_index",
        "sqrt",
        "sum",
        "take",
        "tan",
        "tanh",
        "trace",
        "transpose",
        "tril",
        "trunc",
        "uint32",
        "vec",
        "vsum",
        "where",
    ],
    "hawk.runtime": [
        "BoundPlan",
        "LoadedKernel",
        "PlaneStore",
        "check_scatter_status",
        "dispatch_costs",
        "load",
        "run",
        "steps_reverse_table",
    ],
    "hawk.plans": [
        "BufferRequirementError",
        "DeviceKernel",
        "HostSerial",
        "HostTeam",
        "Partition",
        "Plan",
        "Requirements",
        "asarray",
        "banded_pack",
        "banded_unpack",
        "deploy",
        "device_props",
        "empty",
        "host_threads",
        "import_buffer",
        "pinned",
        "plan",
        "set_host_threads",
        "synchronize",
        "to_numpy",
        "zeros",
    ],
    "hawk.compose": ["GraphComposer"],
    "hawk.graph_builder": ["Recorder", "attach", "current", "make_builder"],
    "hawk.runner": [
        "ActiveSet",
        "GradientReport",
        "Gradients",
        "RunRecord",
        "RunReport",
        "Runner",
        "SimResult",
        "simulate",
        "until_done",
    ],
    "hawk.graph": [
        "ArrayInfo",
        "DriverGraph",
        "Edge",
        "Graph",
        "GraphPipeline",
        "GraphRecord",
        "HostTable",
        "reverse",
    ],
    "hawk.ext": [
        "ATOMIC",
        "DEFAULT_GUARD",
        "DEFAULT_KIND",
        "Guard",
        "IndexSet",
        "KernelKind",
        "Kind",
        "Output",
        "PLAIN",
        "PlaneType",
        "compensated",
        "operands",
        "operation",
        "sink_contract",
    ],
    "hawk.diff": [
        "ADJOINT_PREFIX",
        "CELL_PLANE",
        "Derived",
        "TANGENT_PREFIX",
        "event_jvp",
        "event_vjp",
        "jvp",
        "param_planes",
        "refine_entry",
        "step_function",
        "step_jvp",
        "step_vjp",
        "tape",
        "vjp",
        "with_derivative",
    ],
    "hawk.artifact": [
        "Artifact",
        "Bundle",
        "SourceUnit",
        "build",
        "build_bundle",
        "build_source",
        "cache_stats",
        "default_cache_dir",
        "describe",
        "emit_source",
        "read_published",
        "reset",
    ],
}


def test_the_public_manifest_is_exactly_this():
    """Every surface's ``__all__``, sorted, must be EXACTLY the pinned set —
    a name quietly added or removed fails here, by name."""
    for surface, mod in _SURFACES.items():
        got = sorted(mod.__all__)
        want = sorted(_EXPECTED_MANIFEST[surface])
        assert got == want, (
            f"{surface}.__all__ drifted from the pinned manifest:\n"
            f"  missing (pinned, not exported): {sorted(set(want) - set(got))}\n"
            f"  extra (exported, not pinned):    {sorted(set(got) - set(want))}"
        )


#: The top-level convenience doors (``hawk.__init__``'s ``_TOP_LEVEL_DOORS``)
#: that answer at ``hawk`` ON PURPOSE beside a submodule's own export of the
#: same name -- ``load``/``run`` are the identical object as
#: ``hawk.runtime``'s, and the plan verbs the identical objects as
#: ``hawk.plans``' (and the runner verbs the identical objects as ``hawk.runner``'s, the graph verbs as ``hawk.graph``'s), reached by a second spelling; ``build`` is a
#: DIFFERENT object than ``hawk.artifact.build`` (the deployment-unit door
#: vs. the single-kernel primitive), overloaded across the two surfaces by
#: name alone. Every other duplicate below still fails: this is the one
#: named exception, not a loophole.
_TOP_LEVEL_DOOR_NAMES = frozenset(
    {
        "build",
        "load",
        "run",
        "plan",
        "deploy",
        "Partition",
        "HostTeam",
        "HostSerial",
        "DeviceKernel",
        "asarray",
        "to_numpy",
        "synchronize",
        "banded_pack",
        "banded_unpack",
        "ActiveSet",
        "until_done",
        "simulate",
        "Graph",
        "GraphComposer",
        "GraphPipeline",
        "reverse",
        "device_props",
        "host_threads",
        "set_host_threads",
        "empty",
        "pinned",
        "zeros",
        "import_buffer",
        "Requirements",
        "BufferRequirementError",
    }
)

#: The reductions named twice ON PURPOSE: ``hawk.<op>`` reduces across lanes
#: (``over=``), ``hawk.math.<op>`` within one value (``np.sum`` over its own
#: axes, ``np.fmax``/``np.fmin`` of two values). Different objects, the second
#: named exception.
_ACROSS_AND_WITHIN = frozenset({"sum", "mean", "max", "min"})


def test_no_public_name_answers_to_two_paths():
    """No public name is reachable from more than one surface, except the
    top-level convenience doors in :data:`_TOP_LEVEL_DOOR_NAMES`, which
    answer at ``hawk`` by design beside their submodule's own export, and the
    reductions in :data:`_ACROSS_AND_WITHIN`."""
    owners: dict[str, set] = defaultdict(set)
    for surface, mod in _SURFACES.items():
        for name in mod.__all__:
            owners[name].add(surface)
    duplicates = {name: paths for name, paths in owners.items() if len(paths) > 1}
    unexpected = {
        name: paths
        for name, paths in duplicates.items()
        if not (name in _TOP_LEVEL_DOOR_NAMES and "hawk" in paths and len(paths) == 2)
        and not (name in _ACROSS_AND_WITHIN and paths == {"hawk", "hawk.math"})
    }
    assert not unexpected, (
        f"these public names answer to MORE THAN ONE canonical path: {unexpected}"
    )
    for name in _TOP_LEVEL_DOOR_NAMES:
        assert duplicates.get(name) and "hawk" in duplicates[name], (
            f"{name!r} was expected to answer at both 'hawk' and its own "
            f"submodule; got {duplicates.get(name)} -- update "
            "_TOP_LEVEL_DOOR_NAMES if the door moved or was removed"
        )
