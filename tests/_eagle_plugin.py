# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The plan-able view of a built unit for ``eagle.plan``: the hand-assembled consumer the eagle-driven rows run.

Held apart from ``_deploy.py`` so that file names no eagle: only the rows that drive a unit's raw entries through the
runtime package import this one.
"""

from __future__ import annotations

import ctypes
import pathlib
from types import MappingProxyType, SimpleNamespace

from _deploy import device_selfcheck, host_selfcheck
from conftest import refuse_device_row

from hawk import _core
from hawk.artifact import fold_entries, plan_view


def load_bundle(directory):
    """``eagle.registry.load_manifest`` over a HAWK bundle -> its registry."""
    from eagle.registry import load_manifest

    return load_manifest(pathlib.Path(directory) / "manifest.json")


class _EagleModule:
    """The module eagle loaded for ``loaded`` (its handle, an int), with the two lookups the tests make:
    a function's driver handle (``.kernel.ptr``) and a device global as a cupy memory pointer."""

    def __init__(self, loaded):
        loaded.function(loaded.device_id)               # loads the module on first use
        self.handle = loaded._modules[loaded.device_id]

    def get_function(self, name):
        from cupy.cuda import driver
        from types import SimpleNamespace

        return SimpleNamespace(kernel=SimpleNamespace(ptr=driver.moduleGetFunction(self.handle, name)))

    def get_global(self, name):
        import cupy as cp
        from cupy.cuda import driver

        ptr = driver.moduleGetGlobal(self.handle, name)           # the global's address; the callers' globals are 16 bytes
        return cp.cuda.MemoryPointer(cp.cuda.UnownedMemory(ptr, 16, self), 0)


def module_of(loaded):
    """:class:`_EagleModule` of an eagle ``LoadedPure`` (its own module, so a device global is the one its launches use)."""
    return _EagleModule(loaded)


def device_plugin(bundle_dir, name, sidecar):
    """The plan-able view of a bundle's DEVICE entry, self-checked."""
    refuse_device_row()
    reg = load_bundle(bundle_dir)
    loaded = reg[name]
    # eagle loads the module through its own seam; the self-check reads the globals off a cupy load of the same image
    import cupy as cp
    device_selfcheck(cp.RawModule(path=loaded.image_path))
    view = plan_view(sidecar)
    view.pop("host_entry", None)
    # the sidecar travels with the view, read-only, as it does on a plugin of ``hawk.artifact.plugins``: the runtime reads from
    # it the facts the view does not repeat (the row width of a kernel that reduces over samples)
    return SimpleNamespace(device_function=loaded.fn.kernel.ptr, sidecar=MappingProxyType(sidecar),
                           _keepalive=(reg, loaded), **view)


def host_plugin(bundle_dir, name, sidecar):
    """The plan-able view of a bundle's HOST entry, self-checked.

    The manifest names the DEVICE artifact (a manifest ``format`` is one of
    ``ptx``/``cubin``/``fatbin``); the host object is its sibling ``<id>.so``
    and the sidecar's ``host_entry`` names the symbol — the previous code
    generator's ``compile_to_ptx(also_host=True)`` convention, so nothing new is invented."""
    so = pathlib.Path(bundle_dir) / f"{name}.so"
    _tag, _sizes, lib = host_selfcheck(so)
    view = plan_view(sidecar)
    entry = getattr(lib, view.pop("host_entry"))
    library = _core.HostLibrary(str(so))
    return SimpleNamespace(host_entry=ctypes.cast(entry, ctypes.c_void_p).value, sidecar=MappingProxyType(sidecar),
                           _keepalive=(lib, library), **fold_entries(library, sidecar), **view)
