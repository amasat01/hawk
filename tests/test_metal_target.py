# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The Metal target (:mod:`hawk.metal`): MSL source for an Apple GPU.

Rows without a GPU pin the unit: the kernel's argument table follows the sidecar's ``arg_spec`` by the ABI rule
of :mod:`hawk.metal.abi`, the prelude pins safe math and no contraction, a real literal is the float32 value the
host build rounds it to, and what the target does not build is refused by name (float64, a sum over samples, a
libm name Metal lacks).

Rows with a GPU (eagle's Metal backend, on an Apple GPU; skipped elsewhere) compile every corpus kernel the
target builds and run three of them: ``drag`` is bit-identical to hawk's float32 host build under the exact
``native`` profile, ``gather`` reads its table, and ``scatter`` adds into shared rows atomically.
"""

from __future__ import annotations

import ctypes
import os

import _kernels as K
import numpy as np
import pytest

from hawk.ir import HawkError
from hawk.metal import abi, render
from hawk.metal.writer import MslWriter


def _metal():
    try:
        from eagle import _core

        return bool(_core.cuda_backend("metal")["loaded"]) and _core.device_count(backend="metal") > 0
    except Exception:
        return False


needs_metal = pytest.mark.skipif(not _metal(), reason="eagle's Metal backend or an Apple GPU is not available")


# --------------------------------------------------------------------------------------------------------------
# the unit


def test_the_argument_table_follows_arg_spec():
    assert [(p["field"], p["kind"]) for p in abi.params(K.drag.walk)] == [
        ("mut_out", "buffer"), ("vin_state", "buffer"), ("uni_rho", "value")]
    # a scalar mutable, a per-sample plane and a lookup each carry their element count
    assert [(p["field"], p["kind"]) for p in abi.params(K.gather.walk)] == [
        ("mut_y", "buffer"), ("mut_y_len", "length"), ("psc_where", "buffer"), ("psc_where_len", "length"),
        ("lut_table", "buffer"), ("lut_table_len", "length")]
    # the companion plane the render drops is still an argument: eagle packs the sidecar's arg_spec
    assert "aout_acc_c" in [p["field"] for p in abi.params(K.scatter.walk)]


def test_the_unit_pins_safe_math_and_names_the_kernel():
    text = render(K.drag).text
    assert "#pragma METAL fp math_mode(safe)" in text and "#pragma clang fp contract(off)" in text
    assert "kernel void drag(device hawk_real_t* mut_out [[buffer(0)]]," in text
    assert "constant long& hawk_base [[buffer(3)]]" in text and "constant long& n_samples [[buffer(5)]]" in text
    assert "aether::msl::vec3_norm(" in text


def test_a_real_literal_is_the_float32_value_of_the_host_build():
    sub = lambda s: abi._REAL_LITERAL.sub(abi._float32_literal, s)  # noqa: E731
    assert sub("((hawk_real_t)0.1)") == "((hawk_real_t)0.10000000149011612)"
    assert sub("((hawk_real_t)1.5)") == "((hawk_real_t)1.5)"
    assert sub("((hawk_real_t)1e300)") == "((hawk_real_t)INFINITY)"
    assert sub("((hawk_real_t)-1e300)") == "((hawk_real_t)-INFINITY)"


def test_float64_is_refused_by_name():
    with pytest.raises(HawkError, match="builds float32 only"):
        render(K.drag, mode="float64")


def test_what_the_target_does_not_build_is_refused_naming_the_metal_target():
    with pytest.raises(HawkError, match="the metal target refuses .* unsupported.sample_reduction"):
        render(K.energy)


def test_a_libm_name_metal_lacks_is_refused():
    from hawk.emit.wrapper import scalar_mode

    writer = MslWriter(scalar_mode("float32"), "k", {})
    assert writer._libm("sqrt") == "aether::msl::libm::sqrt"
    with pytest.raises(HawkError, match="cbrt has no Metal spelling"):
        writer._libm("cbrt")


# --------------------------------------------------------------------------------------------------------------
# on the GPU


def _launch(kernel, n, planes):
    """Run ``kernel``'s Metal unit over ``n`` samples. ``planes`` maps each argument's binding name to a metal:0
    eagle array, a python scalar (a float32 uniform) or an int (a length)."""
    from eagle import _core

    m = {"backend": "metal"}
    module = _core.module_load(render(kernel).text.encode(), -1, **m)
    boxes, addrs, kinds, sizes = [], [], [], []
    for p in abi.params(kernel.walk):
        value = planes[p["field"]]
        if p["kind"] == "buffer":
            addrs.append(value.ptr), kinds.append(_core.PARAM_BUFFER), sizes.append(0)
            continue
        box = ctypes.c_float(value) if p["kind"] == "value" else ctypes.c_int64(value)
        boxes.append(box)
        addrs.append(ctypes.addressof(box)), kinds.append(_core.PARAM_BYTES), sizes.append(ctypes.sizeof(box))
    try:
        fn = _core.module_function(module, kernel.name, **m)
        assert _core.run_device(fn, addrs, _core.Partition(0, n, n), **m, param_sizes=sizes, param_kinds=kinds) == 1
        _core.device_synchronize(-1, **m)
    finally:
        _core.module_release(module, -1, **m)


@needs_metal
@pytest.mark.parametrize("name", [n for n in K.CORPUS if n != "energy"])
def test_every_corpus_kernel_the_target_builds_compiles(name):
    from eagle import _core

    module = _core.module_load(render(K.CORPUS[name]).text.encode(), -1, backend="metal")
    _core.module_function(module, name, backend="metal")
    _core.module_release(module, -1, backend="metal")


@needs_metal
def test_drag_is_bit_identical_to_the_native_float32_host_build(monkeypatch):
    import eagle
    from eagle import arrays

    n, rho = 1000, np.float32(0.37)
    state = np.random.default_rng(0).standard_normal((3, n)).astype(np.float32)
    out = arrays.zeros((3, n), "float32", "metal:0")
    _launch(K.drag, n, {"mut_out": out, "vin_state": arrays.asarray(state, None, "metal:0"), "uni_rho": rho})
    monkeypatch.setenv("HAWK_HOST_PROFILE", "native")   # the exact profile: no FMA contraction
    host = np.zeros((3, n), np.float32)
    eagle.deploy(K.drag, targets=("host",), scalar_type="float32")(state=state, rho=rho, out=host)
    assert np.array_equal(np.asarray(out.get()).view(np.uint32), host.view(np.uint32))


@needs_metal
def test_gather_reads_its_table_and_clamps_the_index():
    from eagle import arrays

    table = np.arange(10, dtype=np.float32) * 1.5
    where = np.array([0, 3, 9, 12, -4], dtype=np.int32)       # 12 and -4 clamp into [0, 10)
    y = arrays.zeros((5,), "float32", "metal:0")
    _launch(K.gather, 5, {"mut_y": y, "mut_y_len": 5, "psc_where": arrays.asarray(where, None, "metal:0"),
                          "psc_where_len": 5, "lut_table": arrays.asarray(table, None, "metal:0"),
                          "lut_table_len": 10})
    np.testing.assert_array_equal(np.asarray(y.get()), table[np.clip(where, 0, 9)])


@needs_metal
def test_scatter_adds_into_shared_rows_atomically():
    from eagle import arrays

    n, rows = 4096, 7
    x = np.random.default_rng(1).standard_normal(n).astype(np.float32)
    lane = (np.arange(n) % rows).astype(np.int32)
    acc = arrays.zeros((rows,), "float32", "metal:0")
    _launch(K.scatter, n, {"aout_acc": acc, "aout_acc_len": rows, "aout_acc_c": acc, "aout_acc_c_len": rows,
                           "psc_lane": arrays.asarray(lane, None, "metal:0"), "psc_lane_len": n,
                           "psc_x": arrays.asarray(x, None, "metal:0"), "psc_x_len": n})
    want = np.bincount(lane, weights=x.astype(np.float64) ** 2, minlength=rows)
    # every sample lands once; the float atomic adds in no fixed order, so the sum is within rounding
    np.testing.assert_allclose(np.asarray(acc.get()), want, rtol=1e-4)


if os.environ.get("HAWK_METAL_PRINT"):        # pragma: no cover - a debugging aid
    print(render(K.drag).text)


def _many_params(count):
    """A kernel with ``count`` uniforms and one output: ``count + 1`` argument-table entries."""
    import hawk
    from hawk import Mutable, Param, Scalar

    from raptor.flow import exec_source

    names = [f"p{i}" for i in range(count)]
    scope = {"hawk": hawk, "Mutable": Mutable, "Param": Param, "Scalar": Scalar}
    exec_source(f"def wide({', '.join(f'{n}: Param' for n in names)}, y: Mutable[Scalar]):\n"
                f"    y = {' + '.join(names)}\n", scope)
    return hawk.kernel(scope["wide"])


def test_an_argument_table_metal_cannot_bind_is_refused_by_name():
    # Metal binds 31 argument slots; the backend takes three (base, count, n_samples), the kernel 28
    render(_many_params(26))                     # 26 uniforms + y and its length: 28
    with pytest.raises(HawkError, match=r"takes 29 argument slots.*Metal binds 28"):
        render(_many_params(27))
