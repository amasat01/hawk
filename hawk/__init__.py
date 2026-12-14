# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""HAWK — Hardware Agnostic Writing of Kernels.

A from-scratch kernel-authoring toolchain: Python authoring surface,
tensor-typed IR, IR-level autodiff and aether-vocabulary codegen — a pure
Python package that emits artifacts the backend libraries load and run, and
reaches them only through the binding they ship.

This module is the authoring surface. Importing it never imports
:mod:`hawk._ir` or :mod:`hawk.backends`.

Runtime dependency: numpy only. Hawk is the only Python package: a kernel call
(``k(...)``) is ``hawk.deploy(k)(...)``, which runs through the compiled backend libraries.

This module also adds the authoring names (``kernel``, the declaration
vocabulary, ``Quantity``), bound lazily through
:pep:`562`'s module ``__getattr__`` because :mod:`hawk.trace` imports
:mod:`hawk._ir` and forbids ``import hawk`` from pulling that in —
touching one authoring name imports the tracer, but importing the
package alone costs nothing beyond this module.
"""

from __future__ import annotations

from typing import Any

#: The authoring names put in front of a kernel author — the one
#: canonical top-level surface, resolved lazily from :mod:`hawk.trace`
#: (and, for :data:`_FROM_IR`, from :mod:`hawk.errors`). Math functions
#: (``dot``, ``norm``, ``sqrt``, ...) live at ``hawk.math`` only.
#: ``TensorType``/``Wire`` stay out on purpose: their canonical path is
#: :mod:`hawk._ir`, not the top level.
_AUTHORING = (
    "kernel", "Kernel", "Value", "Quantity",
    "Scalar", "Index", "Int32", "UInt32", "Quat", "Vector", "Matrix", "Tensor", "Record", "Rows", "Param",
    "Mutable", "Meta", "Table", "Grid", "Sorted", "Staged", "Wide", "WideOut",
    "Terminated", "HawkError", "ToolchainAbsent", "steps", "resolve_dispatch",
    "sum", "max", "min", "mean", "scatter", "append", "group",
)

#: The subset of :data:`_AUTHORING` resolved from :mod:`hawk.errors` rather
#: than :mod:`hawk.trace` — the two refusal types, names
#: :mod:`hawk.trace` never re-exports.
_FROM_IR = ("HawkError", "ToolchainAbsent")

#: The one authoring transform at the top level: ``hawk.steps(kernel, K)``.
_FROM_STEPS = ("steps",)

#: The three top-level convenience doors (plus the two per-array layout
#: markers, ``hawk.samples_first(x)`` / ``hawk.samples_last(x)``: which axis of
#: a per-sample plane holds the samples; see :mod:`hawk._plane_layout`) (:pep:`562`, lazy, pure
#: re-exports): ``{name: (submodule, attribute)}``. ``import hawk`` stays
#: light and the submodule spellings keep working -- these only ever add a
#: second spelling, never replace the first.
#:
#: ``build`` builds one or more traced kernels into a deployment unit on
#: disk (:func:`hawk.artifact.build_bundle`; the single-kernel PRIMITIVE
#: stays at :func:`hawk.artifact.build` under its own name, not re-exported
#: here). ``load`` opens a built unit's kernel back into a runnable object
#: (:func:`hawk.runtime.load`). ``run`` binds arguments and runs a loaded
#: kernel once, in place (:func:`hawk.runtime.run`). ``plan`` plans a loaded kernel under a structure
#: (``HostTeam``, ``HostSerial``, ``DeviceKernel``) and ``deploy`` builds a kernel into a plan
#: (:mod:`hawk.plans`, which also holds ``Partition`` and the array verbs ``asarray``, ``empty``, ``pinned``, ``zeros``, ``to_numpy``, ``synchronize``,
#: ``banded_pack``, ``banded_unpack``). ``until_done`` and ``simulate`` run a model until its samples are done, under an
#: ``ActiveSet`` where the kernel has one (:mod:`hawk.runner`); ``Graph`` and ``GraphPipeline`` record bound plans and
#: replay them (``GraphComposer`` runs built graphs under a routing), and ``reverse`` differentiates a
#: record (:mod:`hawk.graph`).
_TOP_LEVEL_DOORS = {"build": ("artifact", "build_bundle"),
                    "load": ("runtime", "load"),
                    "run": ("runtime", "run"),
                    "plan": ("plans", "plan"),
                    "deploy": ("plans", "deploy"),
                    "Partition": ("plans", "Partition"),
                    "HostTeam": ("plans", "HostTeam"),
                    "HostSerial": ("plans", "HostSerial"),
                    "DeviceKernel": ("plans", "DeviceKernel"),
                    "asarray": ("plans", "asarray"),
                    "empty": ("plans", "empty"),
                    "import_buffer": ("plans", "import_buffer"),
                    "Requirements": ("plans", "Requirements"),
                    "BufferRefused": ("plans", "BufferRefused"),
                    "pinned": ("plans", "pinned"),
                    "zeros": ("plans", "zeros"),
                    "device_props": ("plans", "device_props"),
                    "host_threads": ("plans", "host_threads"),
                    "set_host_threads": ("plans", "set_host_threads"),
                    "to_numpy": ("plans", "to_numpy"),
                    "synchronize": ("plans", "synchronize"),
                    "banded_pack": ("plans", "banded_pack"),
                    "banded_unpack": ("plans", "banded_unpack"),
                    "ActiveSet": ("runner", "ActiveSet"),
                    "Graph": ("graph", "Graph"),
                    "GraphPipeline": ("graph", "GraphPipeline"),
                    "GraphComposer": ("compose", "GraphComposer"),
                    "reverse": ("graph", "reverse"),
                    "host_step": ("host_steps", "host_step"),
                    "until_done": ("runner", "until_done"),
                    "simulate": ("runner", "simulate"),
                    "raise_kernel": ("raising", "raise_kernel"),
                    "write_kernel": ("raising", "write_kernel"),
                    "write_derivative": ("raising", "write_derivative"),
                    "derivative_record": ("raising", "derivative_record"),
                    "derivative_is_current": ("raising", "derivative_is_current"),
                    "DerivativeRecord": ("raising", "DerivativeRecord"),
                    "Portion": ("raising", "Portion"),
                    "samples_first": ("_plane_layout", "samples_first"),
                    "samples_last": ("_plane_layout", "samples_last"),
                    "sample_position": ("trace.value", "sample_position"),
                    "function": ("trace.function", "function"),
                    "native": ("trace.function", "native"),
                    "chain": ("trace.chain", "chain"),
                    "reduce": ("collectives", "reduce"),
                    "copy": ("collectives", "copy"),
                    "matmul": ("collectives", "matmul"),
                    "fft": ("collectives", "fft"),
                    "scan": ("collectives", "scan"),
                    "compact": ("collectives", "compact"),
                    "sort": ("collectives", "sort"),
                    "reorder": ("collectives", "reorder"),
                    "Stream": ("streams", "Stream"),
                    "Event": ("events", "Event")}

#: Submodules ``import hawk`` resolves lazily: the door returns the module
#: itself, imported on first access.
_SUBMODULE_DOORS = ("embedded", "geometry")

__all__ = ["__version__", *_AUTHORING, *_TOP_LEVEL_DOORS, *_SUBMODULE_DOORS]

try:
    from ._version import version as __version__
except ImportError:  # a checkout that was never built: hawk/_version.py is generated
    try:
        from importlib.metadata import version as _metadata_version

        __version__ = _metadata_version("raptor-hawk")
    except Exception:
        __version__ = "0.0.0+unknown"


#: Names that no longer exist, each with the replacement its refusal names.
_RETIRED = {
    "Accum": "Accum is gone: declare Mutable[\"bin\":n] and write "
             "hawk.scatter(bins)[key] += term in the body",
    "Reduce": "Reduce is gone: write total = hawk.sum(term) "
              "(or return it)",
    "all_samples": "hawk.all_samples is gone. all_samples(x).sum() is hawk.sum(x) "
                   "(max/min/mean the same; over=\"<axis>\" keeps the other lane axes); "
                   "all_samples(x)[mask].sum() is hawk.sum(x, where=mask); "
                   "all_samples(m).rows[0].sum() is hawk.sum(m.rows[0]); "
                   "all_samples(y)[key] += v is hawk.scatter(y)[key] += v; "
                   "all_samples(y)[mask] = v is y = m.where(mask, v, y); "
                   "all_samples(u)[i] is u.at(i)",
}


def __getattr__(name: str) -> Any:
    """Bind an authoring name, or a top-level door, lazily (importing hawk
    imports no heavy tier)."""
    if name in _TOP_LEVEL_DOORS:
        import importlib

        module_name, attr = _TOP_LEVEL_DOORS[name]
        value = getattr(importlib.import_module(f".{module_name}", __name__), attr)
        globals()[name] = value
        return value
    if name in _SUBMODULE_DOORS:
        import importlib

        value = importlib.import_module(f".{name}", __name__)
        globals()[name] = value
        return value
    if name in _AUTHORING:
        if name in _FROM_IR:
            from . import errors
            value = getattr(errors, name)
        elif name in _FROM_STEPS:
            from .trace import steps as _steps_module
            value = getattr(_steps_module, name)
        else:
            from . import trace
            value = getattr(trace, name)
        globals()[name] = value
        return value
    if name in _RETIRED:
        from .errors import HawkError
        raise HawkError(_RETIRED[name])
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted((*__all__, *_SUBMODULE_DOORS))
