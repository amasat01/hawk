# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Zero-copy interop demo: one hawk kernel fed from, and handed back into, the caller's own NumPy arrays with no copy.

The kernel itself is intentionally trivial (``y = k * x``, a per-sample vector scale): this demo is about the POINTERS a
crossing does or does not copy, not the physics. The host run reads and writes the caller's arrays in place and checks that
the input array is never reallocated and that the result agrees with the NumPy reference.

Run it with ``python examples/zero_copy_interop.py`` (needs no GPU and no torch).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import tempfile

import numpy as np

import hawk

#: Acceptance: the kernel's result must agree with the plain NumPy reference to this relative tolerance (float32
#: arithmetic, so not bit-exact).
REL_TOL = 1e-5


def step_kernel():
    """Trace ``y = k * x``: a ``Vector[3]`` input, a uniform, a mutable output."""

    @hawk.kernel
    def zc_scale(x: hawk.Vector[3], k: hawk.Param, y: hawk.Mutable[hawk.Vector[3]]):
        y = k * x

    return zc_scale


def build_artifact(directory, targets) -> object:
    """Emit, compile and publish the step kernel into ``directory``."""
    return hawk.build([step_kernel()], pathlib.Path(directory), mode="float32", targets=tuple(targets))


def check_manifest(bundle) -> dict:
    """Read the published manifest back and check its top-level keys come in the contractual order."""
    from hawk.artifact import TOP_LEVEL_KEY_ORDER_V2

    doc = json.loads(pathlib.Path(bundle.manifest_path).read_text())
    assert list(doc) == [key for key in TOP_LEVEL_KEY_ORDER_V2 if key in doc], list(doc)
    return doc


def seed_positions(batch: int, seed: int) -> np.ndarray:
    """A ``(3, batch)`` float64 plane of arbitrary vectors: any well-conditioned values do, the physics is not the point."""
    rng = np.random.default_rng(seed)
    return rng.uniform(-10.0, 10.0, size=(3, batch))


def _max_rel(a: np.ndarray, ref: np.ndarray) -> float:
    """The largest relative difference of ``a`` from ``ref``, floored at 1e-6 in the denominator."""
    return float(np.max(np.abs(a - ref) / np.maximum(np.abs(ref), 1e-6)))


def run_host(positions: np.ndarray, k: float) -> dict:
    """Launch the kernel over the caller's own NumPy arrays: nothing is allocated, coerced or copied by the bind."""
    x = np.ascontiguousarray(positions, dtype=np.float32)
    y = np.zeros_like(x)
    plan = hawk.deploy(step_kernel(), scalar_type="float32", targets=("host",))
    bound = plan.bind(x=x, k=k, y=y)
    ptr_before = x.ctypes.data
    bound.launch()
    return {"ptr_stable": bool(ptr_before == x.ctypes.data), "max_rel": _max_rel(y, k * x)}


def run_demo(batch: int = 64, k: float = 2.0, seed: int = 0, target: str = "host", verbose: bool = True) -> dict:
    """Build, run and check on the host; returns every measured number. ``target`` is ``"host"``, the one target this
    script runs."""
    if target != "host":
        raise ValueError(f"target {target!r}: this script runs the host target only")
    with tempfile.TemporaryDirectory() as tmpdir:
        manifest = check_manifest(build_artifact(pathlib.Path(tmpdir) / "zero_copy_interop", ("host",)))
    results = {"target": target, "batch": batch, "k": k, "exec_targets": manifest["exec_targets"],
               **run_host(seed_positions(batch, seed), k)}
    if verbose:
        print(f"target            : {target} (manifest exec_targets {results['exec_targets']})")
        print(f"batch x k         : {batch} x {k}")
        print(f"input array address unchanged: {results['ptr_stable']}; largest relative difference "
              f"from NumPy: {results['max_rel']:.2e} (tolerance {REL_TOL:.0e})")
    assert results["ptr_stable"], "the host input array was reallocated: expected an in-place launch"
    assert results["max_rel"] <= REL_TOL, f"result differs from the NumPy reference by {results['max_rel']:.3e}"
    return results


def main(argv=None) -> int:
    """Command line: run the host demo."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch", type=int, default=64, help="samples")
    run_demo(batch=parser.parse_args(argv).batch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
