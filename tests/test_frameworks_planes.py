# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""What a framework bridge reads off a kernel: the signature, the call's float mode and
the promotion of ``Param`` uniforms. NumPy only: no framework is imported."""

from __future__ import annotations

import numpy as np
import pytest

import hawk
from hawk.errors import FloatModeError
from hawk.frameworks._kernel_planes import Signature, call_mode, promote

import _deployable as dep


def _read(kernel, n=5, mode="float64"):
    """``(inputs, outputs, cells, input shapes, output shapes, output dtypes)`` of the
    promoted ``kernel`` for ``n`` samples, as a bridge would allocate them."""
    sig = Signature(promote(kernel))
    return (
        sig.inputs,
        sig.outputs,
        sig.cells,
        [sig.shape(name, n) for name in sig.inputs],
        [sig.shape(name, n) for name in sig.outputs],
        [str(sig.dtype(name, mode)) for name in sig.outputs],
    )


# the literal expectations are read off each kernel's declaration in _deployable.py
SIGNATURES = {
    # a scalar per-sample kernel with two Param
    "axpb": (("x", "a", "b"), ("y",), {}, [(5,), (1,), (1,)], [(5,)], ["float32"]),
    # a Vector plane and one Param: the vector is component-major
    "vec3_scale": (("x", "a"), ("y",), {}, [(3, 5), (1,)], [(3, 5)], ["float32"]),
    # a reduction over samples: the output is the finished cell, one value
    "energy": (("v",), ("total",), {"total": "sum"}, [(3, 5)], [(1,)], ["float32"]),
    # two outputs of different widths, in declaration order
    "two_outputs": (
        ("x",),
        ("s", "y"),
        {},
        [(3, 5)],
        [(5,), (3, 5)],
        ["float32", "float32"],
    ),
}


@pytest.mark.parametrize("name", sorted(SIGNATURES))
def test_a_signature_states_its_inputs_outputs_shapes_and_dtypes(name):
    assert _read(getattr(dep, name), mode="float32") == SIGNATURES[name]


def test_a_cell_is_never_listed_with_the_rows_the_door_makes():
    sig = Signature(promote(dep.energy))
    assert sig.outputs == ("total",)
    assert "total_comp" not in sig.inputs + sig.outputs


def test_a_finishing_kernel_returns_its_mask_last_and_the_door_words_are_not_inputs():
    sig = Signature(promote(dep.two_fin))
    assert sig.inputs == ("lim", "x", "rejected", "terminated")
    assert (sig.terminated, sig.finishes) == ("terminated", True)
    assert sig.outputs == ("y", "terminated")
    assert str(sig.dtype("terminated", "float64")) == "bool"


@hawk.kernel
def _shares(x: hawk.Scalar, y: hawk.Mutable[hawk.Scalar]):
    y = x / hawk.sum(x)


def test_a_kernel_in_stages_has_the_signature_of_the_whole_kernel():
    """Two stages, the sum and then the division that reads it: the summed cell is
    written by the first and read by the second, so it is no input of the caller's, and
    the output is the plane the last stage writes. The single-stage signatures are
    pinned by ``SIGNATURES`` above."""
    sig = Signature(promote(_shares))
    assert (sig.inputs, sig.outputs, sig.cells) == (("x",), ("y",), {})
    assert sig.shape("y", 5) == (5,)


def test_a_mask_nothing_finishes_is_an_input_only():
    sig = Signature(promote(dep.diagnostic))
    assert (sig.terminated, sig.finishes, sig.outputs) == ("terminated", False, ("y",))


def test_an_unpromoted_param_is_refused_by_name():
    with pytest.raises(
        ValueError, match=r"kernel 'axpb' declares a \(uniform\), b \(uniform\)"
    ):
        Signature(dep.axpb)


def test_a_scatter_the_bridge_cannot_finish_is_refused_by_name():
    with pytest.raises(
        ValueError, match=r"kernel 'scatter' declares acc \(plane_out\)"
    ):
        Signature(dep.scatter)


def test_a_float_slot_takes_the_dtype_of_the_mode_and_an_index_slot_keeps_its_own():
    sig = Signature(promote(dep.gather))
    assert str(sig.dtype("table", "float32")) == "float32"
    assert str(sig.dtype("where", "float32")) == "int32"
    assert sig.is_float("table") and not sig.is_float("where")


# -- the float mode of a call ---------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_the_float_mode_is_the_dtype_of_the_floating_planes(dtype):
    planes = [("x", np.dtype(dtype)), ("a", np.dtype(dtype))]
    assert call_mode("k", planes) == np.dtype(dtype).name


def test_a_mixed_call_is_refused_naming_the_plane_and_both_dtypes():
    planes = [("x", np.dtype(np.float32)), ("a", np.dtype(np.float64))]
    with pytest.raises(
        FloatModeError,
        match=r"k: mixed floating dtypes .*array 'a' is float64.*float32",
    ):
        call_mode("k", planes)


def test_a_mixed_call_runs_the_wider_build_when_promotion_is_asked():
    planes = [("x", np.dtype(np.float32)), ("a", np.dtype(np.float64))]
    assert call_mode("k", planes, promote=True) == "float64"


def test_a_plane_that_is_no_float_and_a_call_without_one_are_refused():
    with pytest.raises(
        FloatModeError, match="array 'n' is int32, which is not supported"
    ):
        call_mode("k", [("n", np.dtype(np.int32))])
    with pytest.raises(FloatModeError, match="no floating array bound"):
        call_mode("k", [])


def test_a_framework_dtype_spelled_with_a_module_prefix_is_read_by_its_last_word():
    assert call_mode("k", [("x", "torch.float32")]) == "float32"


# -- Param promotion -------------------------------------------------------------------------


def test_promotion_reads_every_param_as_a_one_cell_plane():
    promoted = promote(dep.axpb)
    assert promoted is not dep.axpb
    assert [pair for pair in promoted.arg_spec if pair[1] in ("a", "b")] == [
        ("lookup", "a"),
        ("lookup", "b"),
    ]


def test_a_kernel_without_a_param_is_returned_as_it_is():
    assert promote(dep.energy) is dep.energy


@pytest.mark.parametrize("mode", ["float64", "float32"])
def test_a_promoted_param_runs_from_its_cell_to_the_value_of_the_formula(mode):
    # oracle: NumPy's a * x + b; one rounding of the product and one of the sum
    dtype = np.dtype(mode)
    x = np.linspace(-2.0, 3.0, 16).astype(dtype)
    a, b = np.array([1.5], dtype), np.array([-0.25], dtype)
    got = hawk.deploy(promote(dep.axpb), precision=mode)(x=x, a=a, b=b)
    bound = 2 * np.finfo(dtype).eps * (np.abs(a * x) + np.abs(b))
    assert np.all(np.abs(got - (a * x + b)) <= bound)


@pytest.mark.parametrize(
    "dtypes",
    [[("n", np.dtype(np.int32))], []],
    ids=["no-float-plane-dtype", "no-floating-plane"],
)
def test_a_bridge_call_with_no_float_build_is_caught_as_a_hawk_error(dtypes):
    """The jax, torch and warp bridges read a call's float mode with ``promote=True``; what they raise is a ``HawkError``."""
    with pytest.raises(hawk.HawkError):
        call_mode("k", dtypes, promote=True)
