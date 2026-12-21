# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The description of a kernel's own unit, as the host backend's lowering states it (no build)."""

from __future__ import annotations

import importlib

from hawk import _ir
from hawk.build_settings import default_settings

_build = importlib.import_module("hawk.artifact.build")


def lowered(kernel, kind=None, *, precision: str = "float64") -> dict:
    """The merged answer of the host backend for ``kernel`` lowered for the host."""
    job = _build._job([kernel], [kernel.name], targets=("host",), precision=precision, kind=kind or kernel.kind, options={}, opt_level="",
                      defines=(), cfg=default_settings(), recordings=[()], derivatives=[None], root=_build.default_cache_dir(),
                      exports_block=False, tools_needed=False)
    return _build._lower_all(job)[0]


def lowered_job(kernel, *, targets, root, precision: str = "float64", defines=(), settings=None) -> tuple:
    """``(job, merged answers)`` of ``kernel`` lowered and merged for ``targets``, with no tool run: what a build is asked to run."""
    ids = _build._target_ids(targets)
    job = _build._job([kernel], [kernel.name], targets=ids, precision=precision, kind=kernel.kind, options={}, opt_level="", defines=defines,
                      cfg=_build._resolved_settings(settings, ids), recordings=[()], derivatives=[None], root=root, exports_block=False,
                      tools_needed=False)
    return job, _build._lower_all(job)


def sidecar_of_kernel(kernel, unit_name: str | None = None, *, kind=None, precision: str = "float64", **_unstated) -> dict:
    """The description of the unit ``unit_name`` (default: the kernel's own) of ``kernel`` lowered for the host."""
    answer = lowered(kernel, kind, precision=precision)
    unit = next(u for u in answer["units"] if u["meta"]["name"] == (unit_name or kernel.name))
    return unit["description"]


def finish_mask(kernel):
    """The name of the mask the kernel finishes its sample on (its ``Finish`` sink's), ``None`` when it never finishes."""
    return next((s.field_text("name") for s in kernel.sinks if _ir.is_a(s, "finish")), None)


def build_key(kernels, *, targets, precision: str = "float64", options=None, opt_level: str = "", record=None, derivative=None,
              reverse: bool = False, refine: bool = False, settings=None, defines=()) -> str:
    """The key :func:`hawk.build` would store the build of ``kernels`` under, read from the same job and with no
    lowering, build or compile: the key of the backends' machines, requests and texts."""
    from hawk import backends

    kernels = list(kernels)
    ids = _build._target_ids(targets)
    job = _build._setup(kernels, precision=precision, targets=ids, kind=None, defines=defines, cache_dir=None, names=[k.name for k in kernels],
                        derivative=derivative, opt_level=opt_level, options=options, cfg=_build._resolved_settings(settings, ids),
                        record=record, reverse=reverse, refine=refine, tools_needed=False)
    return backends.build_key(_build.build_inputs(job))
