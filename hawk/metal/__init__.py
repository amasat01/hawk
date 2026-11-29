# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The Metal target: a hawk kernel rendered as Metal Shading Language (MSL) source for an Apple GPU.

hawk writes the source and does not compile it: eagle's Metal backend compiles it when it loads the bundle
(``MTLDevice newLibrary``), so neither building nor running needs Xcode. The kernel is the C target's body
(:mod:`hawk.embedded`) spelled for MSL by :class:`~hawk.metal.writer.MslWriter`, in the unit and argument table of
:mod:`hawk.metal.abi`; it builds what the C target builds, in float32 only (Metal has no float64 arithmetic).
"""

from __future__ import annotations

from dataclasses import dataclass

from ..embedded.profile import EmbeddedProfile

#: The ``generator`` stamp of every Metal unit.
GENERATOR = "hawk.metal/1"


@dataclass(frozen=True)
class MslSource:
    """One rendered Metal unit: the ``.metal`` text, the bare body, the verify report, the kernel name and the
    scalar mode id."""

    text: str
    body: str
    report: dict
    name: str
    mode: str


def render(kernel, *, name=None, mode="float32", kind=None, profile=None) -> MslSource:
    """Render ``kernel`` as one ``.metal`` unit (see :func:`_render`). A refusal the C target's verify pass or
    writer raises names the metal target, with the same rule and reason."""
    from ..ir import HawkError

    try:
        return _render(kernel, name=name, mode=mode, kind=kind, profile=profile)
    except HawkError as exc:
        text = str(exc)
        relabelled = text.replace("the C target", "the metal target").replace("no C spelling", "no Metal spelling")
        if relabelled == text:
            raise
        raise HawkError(relabelled) from None


def _render(kernel, *, name, mode, kind, profile) -> MslSource:
    """Render ``kernel`` as one ``.metal`` unit.

    ``kernel`` is anything with ``sinks`` and ``walk`` (and ``name``/``kind`` unless given), as for
    :func:`hawk.embedded.render`: the same verify pass refuses what the target does not build and classifies every
    index site, then the body renders through :class:`~hawk.metal.writer.MslWriter`. The kernel's argument table
    follows ``kernel.walk.arg_spec``, the walk its sidecar describes. A mode other than float32 is refused by name.
    Deterministic: the same call gives the same bytes."""
    from ..artifact.bundle import _resolve_kind
    from ..embedded import _traceability, _without_companions, refuse_unclampable
    from ..embedded import abi as c_abi
    from ..embedded import verify
    from ..emit import render_body
    from ..emit.wrapper import scalar_mode
    from ..ir import HawkError
    from . import abi
    from .writer import MslWriter

    sidecar_walk = kernel.walk
    kernel = _without_companions(kernel)
    name = name if name is not None else kernel.name
    kind = _resolve_kind(name, getattr(kernel, "kind", None), kind)
    smode = scalar_mode(getattr(mode, "id", mode))
    if smode.id != "float32":
        raise HawkError(f"{name!r}: the metal target builds float32 only (Metal has no float64 arithmetic); "
                        "build it with mode='float32'")
    profile = profile if profile is not None else EmbeddedProfile()
    sinks, walk = tuple(kernel.sinks), kernel.walk
    verify.refuse_unsupported(name, kernel, kind, walk, sinks)
    report = {**_traceability(kernel, name, walk, smode, profile), "generator": GENERATOR,
              **verify.ir_checks(name, sinks, walk, kind, profile)}
    c_abi.size_mix_rows(report["interface"], walk)
    refuse_unclampable(name, report)
    where = verify.positions(sinks)
    by_pos = {site["node"]: site for site in report["indices"]}
    sites = {nid: by_pos[p]["status"] for nid, p in where.items() if p in by_pos}
    lengths = {nid: by_pos[p]["length"] for nid, p in where.items() if p in by_pos}
    writer = MslWriter(smode, name, sites, lengths=lengths, positions=where)
    body = render_body(sinks, walk, indent="        ", kind=kind, writer=writer).text
    text = abi.tu_text(name, sidecar_walk, smode, body, writer)
    report["core"] = sorted(writer.msl_core)
    report["libm"] = sorted(writer.libm)
    return MslSource(text, body, report, name, smode.id)


def check(source: MslSource, *, profile=None) -> dict:
    """Compile ``source`` with Xcode's Metal compiler when it is installed, as eagle's backend compiles it (fast
    math off), and refuse a fused or fast-math instruction in the result
    (:func:`aether_dsc.msl_core.fused_or_fast`): the bits must be the host build's. With no Metal compiler the
    check is skipped (eagle's backend compiles the unit at load)."""
    import subprocess
    import tempfile
    import time
    from pathlib import Path

    from aether_dsc import msl_core

    from ..ir import HawkError

    compiler = msl_core.metal_compiler()
    if compiler is None:
        return {"skipped": "no Metal compiler (Xcode) on this machine; eagle compiles the unit at load"}
    argv, env = compiler
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / f"{source.name}.metal"
        src.write_text(source.text)
        ir = Path(tmp) / f"{source.name}.ll"
        run = subprocess.run([*argv, "-fno-fast-math", "-c", "-S", "-emit-llvm", "-o", str(ir), str(src)], env=env,
                             capture_output=True, text=True, timeout=120)
        if run.returncode != 0:
            raise HawkError(f"{source.name!r}: the Metal compiler refused the unit:\n{run.stderr}")
        hit = msl_core.fused_or_fast(ir.read_text())
    if hit is not None:
        raise HawkError(f"{source.name!r}: the Metal compile fused or relaxed an operation ({hit.strip()}); the "
                        "unit would not compute the host build's bits")
    return {"compiler": " ".join(argv), "seconds": time.perf_counter() - start}


__all__ = ["EmbeddedProfile", "MslSource", "check", "render"]
