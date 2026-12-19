# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A twin of the interpreter that also builds: what a derivative test evaluates, a user's call runs.

``_eval.evaluate`` walks one sample of a sink set in NumPy. It never builds the kernel, so a kernel that cannot be
compiled, or whose built value differs from its walk, passes every row that only interprets it. :func:`twinned` wraps
the interpreter: each call is answered by the interpreter as before and is then repeated the way a user calls a
kernel, ``Kernel(name, sinks)(**planes)`` on NumPy arrays of one lane, and the two are compared.

The bound of a comparison is the rounding of the two implementations, not a tolerance chosen to pass. Both run the same
dataflow, one in NumPy and LAPACK, the other in the library's own math and linear algebra, so each node of the walk may
round in its own way: at most ``4 * 2**-53`` of the largest magnitude met (an input or a value of the call) per node, for
every node reachable from the sinks, times the condition number of the worst-conditioned matrix among the inputs, which a
factorisation or a solve magnifies rounding by. A value that is not finite must be the same non-finite value on both
sides. A sink set that draws random numbers is built and run but its numbers are not compared: the interpreter's draws
are a stand-in for the library's generator, which has its own value row.
"""

from __future__ import annotations

import numpy as np

from hawk import _integers, _ir
from _eval import _RANDOM, _op_kind
from hawk.diff.transform import Derived
from hawk.trace.kernel import Kernel

EPS = 2.0**-53
#: Each node may be off by this many roundings of the largest magnitude of the call, one of its own and the rest the
#: library function's few ulp against NumPy's.
ROUNDINGS_PER_NODE = 4
#: The roles of a plane the kernel only reads; the others are outputs.
_READ = ("plane_in", "lookup", "uniform", "terminated")


def _plane(role: str, value, dtype: str = "") -> np.ndarray:
    """``value``, one sample of the interpreter's environment, as the plane a one-lane call takes: a per-sample plane has
    its components first, flattened, and the lane last (a scalar plane is the lane alone); a lookup is the array as it is and a uniform one number.
    An integer value takes the wire dtype of the slot's integer dtype ``dtype``."""
    array = np.asarray(value)
    if array.dtype != bool and not np.issubdtype(array.dtype, np.integer):
        array = array.astype(np.float64)
    elif dtype in _integers.BITS:
        array = array.astype(_integers.wire_dtype(dtype))
    if role == "lookup":
        return array
    if role == "uniform" and array.ndim == 0:
        return array.item()
    return array.reshape(-1, 1) if array.size > 1 else array.reshape(1)


def reachable(sinks) -> set:
    """The nodes reachable from ``sinks`` through operands and loop bodies."""
    seen, pending = set(), list(sinks)
    while pending:
        node = pending.pop()
        if node not in seen:
            seen.add(node)
            pending += node.operands
            if _ir.is_a(node, "loop"):
                pending += node.field_nodes("body_sinks")
    return seen


def kernel_of(sinks) -> Kernel:
    """``sinks`` as the kernel a user would hold, named by the digest of its walk so that equal sink sets share one build."""
    kernel = Kernel("twin", sinks)
    kernel = Kernel(f"twin_{_ir.digest(kernel.walk)[:16]}", sinks)
    if isinstance(sinks, Derived) and sinks.primal is None:
        # a derivative of a bare sink set has no primal to name; the sidecar needs a name and a unit, not their values
        sinks.primal, sinks.primal_unit = "primal", "0" * 64
    return kernel


def run(kernel: Kernel, env: dict, wanted: dict) -> dict:
    """The outputs of ``kernel`` at the one sample ``env``, called by name on arrays of one lane. A scatter's table is an
    output that is not per-sample: it is passed, zeroed, shaped like the table it is the gradient of.

    A kernel that reads no per-sample plane has no lane count to take from its arguments, so its per-sample outputs are
    passed, zeroed, at the size of the interpreter's; the call then runs one lane."""
    spec = kernel.arg_spec

    def dtype(role: str, plane: str) -> str:
        return _ir.slot_type(kernel.walk, role, plane).dtype

    planes = {
        plane: _plane(role, env[plane], dtype(role, plane))
        for role, plane in spec
        if role in _READ and plane in env
    }
    # an output the kernel updates from its previous value starts from the value the environment gives it
    planes |= {
        plane: _plane("plane_in", env[plane])
        for role, plane in spec
        if role == "mutable" and plane in env
    }
    gradients = getattr(kernel.sinks, "gradients", {})
    planes |= {
        plane: np.zeros(
            np.shape(env[gradients[plane]])
            if plane in gradients
            else np.size(wanted[plane])
        )
        for role, plane in spec
        if role == "plane_out" and plane in wanted
    }
    if not any(role in ("plane_in", "terminated") for role, _ in spec):
        planes |= {
            plane: _plane("plane_in", np.zeros(np.size(wanted[plane])))
            for role, plane in spec
            if role == "mutable" and plane in wanted
        }
    result = kernel(**planes)
    outputs = [plane for role, plane in spec if role not in _READ]
    return {outputs[0]: result} if not isinstance(result, dict) else result


def conditioning(env: dict) -> float:
    """The factor by which a factorisation or a solve magnifies the rounding of its inputs: the largest condition number
    among the matrices of ``env``, at least one and at most ``1 / EPS`` (a singular matrix has no finite one)."""
    matrices = [np.asarray(v, dtype=float) for v in env.values() if np.ndim(v) == 2]
    return min(max([1.0, *(np.linalg.cond(m) for m in matrices)]), 1 / EPS)


def twinned(interpreter):
    """``interpreter`` (``_eval.evaluate``) as a function that also builds what it evaluates and compares the two."""
    #: the kernel of each sink set seen, by identity; the sink set is kept so that its identity is not reused
    kernels: dict = {}

    def evaluate(
        sinks, env: dict, lanes: int = 1, lane: int = 0, shapes: dict | None = None
    ) -> dict:
        wanted = interpreter(sinks, env, lanes=lanes, lane=lane, shapes=shapes)
        built = run(
            kernels.setdefault(id(sinks), (sinks, kernel_of(sinks)))[1], env, wanted
        )
        magnitudes = [
            np.max(np.abs(np.asarray(v, dtype=float)), initial=0.0)
            for v in [*env.values(), *wanted.values()]
        ]
        nodes = reachable(sinks)
        if any(_op_kind(node) in _RANDOM for node in nodes):
            return wanted
        bound = (
            ROUNDINGS_PER_NODE
            * len(nodes)
            * EPS
            * max([1.0, *magnitudes])
            * conditioning(env)
        )
        for plane, got in built.items():
            if plane not in wanted:
                continue
            got, want = (
                np.ravel(np.asarray(got, dtype=float)),
                np.ravel(np.asarray(wanted[plane], dtype=float)),
            )
            if got.size > want.size:
                # a row that leaves the extent of a scatter at its one lane gets from the interpreter the entries that fit;
                # the table is whole in the built plane, and the one sample wrote nothing beyond them
                assert not got[want.size :].any(), (
                    f"{plane}: built {got}, interpreted {want}"
                )
                got = got[: want.size]
            assert got.shape == want.shape, (
                f"{plane}: built {got.shape}, interpreted {want.shape}"
            )
            finite = np.isfinite(want)
            assert np.array_equal(np.isfinite(got), finite) and np.array_equal(
                got[~finite], want[~finite], equal_nan=True
            ), f"{plane}: built {got}, interpreted {want}"
            assert np.all(np.abs(got[finite] - want[finite]) <= bound), (
                f"{plane}: built {got}, interpreted {want}, bound {bound}, largest gap {np.max(np.abs(got - want))}"
            )
        return wanted

    return evaluate
