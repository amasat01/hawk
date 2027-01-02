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

:func:`test_the_public_manifest_is_exactly_this` pins the per-surface
``__all__`` set, sorted, verbatim: a name silently added or removed from a
public surface fails here first, by name. That no object answers to two
public paths unless approved is ``tests/test_second_ways.py``.
"""

from __future__ import annotations

import subprocess
import sys

import hawk
import hawk.artifact
import hawk.compose
import hawk.diff
import hawk.errors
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
    "hawk.errors": hawk.errors,
}

#: The exact, sorted public name set per surface — the MANIFEST. Any name
#: added to or removed from a surface's ``__all__`` moves this row off its
#: pin; update BOTH here and in the surface's own ``__all__`` together, in
#: the SAME commit, same as any other committed manifest in this repo.
_EXPECTED_MANIFEST = {
    "hawk": [
        "ActiveSet",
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
        "Fields",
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
        "emulated_pack",
        "emulated_unpack",
        "build",
        "chain",
        "compact",
        "copy",
        "deploy",
        "derivative_is_current",
        "derivative_record",
        "device_props",
        "embedded",
        "artifact",
        "backends",
        "build_settings",
        "diff",
        "frameworks",
        "runner",
        "runtime",
        "targets",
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
        "acos",
        "acosh",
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
        "lm_step",
        "log",
        "log10",
        "log1p",
        "log2",
        "lstsq",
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
        "quat_conj",
        "quat_mul",
        "quat_recip",
        "quat_rotate",
        "random",
        "ray_aabb",
        "ray_sphere",
        "ray_tri",
        "remainder",
        "rint",
        "round",
        "rsqrt",
        "sample_index",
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
        "where",
        "angle",
        "floating",
        "fmax",
        "fmin",
        "logical_and",
        "logical_not",
        "logical_or",
        "lu_factor",
    ],
    "hawk.runtime": [
        "BoundPlan",
        "LoadedKernel",
        "PlaneStore",
        "check_scatter_status",
        "dispatch_costs",
        "steps_reverse_table",
    ],
    "hawk.plans": ["Plan"],
    "hawk.compose": [],
    "hawk.graph_builder": ["Recorder", "attach", "current"],
    "hawk.runner": [
        "GradientReport",
        "Gradients",
        "RunRecord",
        "RunReport",
        "Runner",
        "SimResult",
    ],
    "hawk.graph": [
        "ArrayInfo",
        "DriverGraph",
        "Edge",
        "GraphRecord",
        "HostTable",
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
    "hawk.errors": [
        "BufferRequirementError",
        "FloatModeError",
        "HawkError",
        "LayoutWarning",
        "SettingError",
        "ShapeError",
        "ToolchainAbsentError",
    ],
    "hawk.artifact": [
        "Artifact",
        "Bundle",
        "SourceUnit",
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


_SUBMODULES = (
    "artifact",
    "backends",
    "build_settings",
    "diff",
    "embedded",
    "frameworks",
    "geometry",
    "math",
    "runner",
    "runtime",
    "targets",
)


def test_every_public_submodule_is_reachable_after_a_plain_import():
    """``import hawk`` then ``hawk.<submodule>`` resolves in a fresh interpreter, before any kernel is called."""
    probe = "import hawk\n" + "".join(
        f"assert hawk.{name}.__name__ == 'hawk.{name}'\n" for name in _SUBMODULES
    )
    run = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


def test_a_plain_import_loads_no_public_submodule():
    """A submodule is imported on first use: ``import hawk`` alone leaves each of them unloaded."""
    probe = (
        "import sys, hawk\n"
        f"loaded = [name for name in {_SUBMODULES!r} if 'hawk.' + name in sys.modules]\n"
        "print(','.join(loaded))\n"
    )
    run = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == "", f"import hawk loaded: {run.stdout.strip()}"
