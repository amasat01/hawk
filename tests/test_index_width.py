# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Two facts about the index widths: the TRIPLE is int64, the ``nsamples`` ROLE
is not, and the one switch ``RAPTOR_ADDRESS_BITS`` sets the role's width.

**The role stays narrow.** The role and the triple's ``nSamples`` are different wire
objects. Every consumer packs the ROLE at the address width (4 bytes by default), so
emitting it as ``int64`` would shift every parameter after it by 4 bytes: deterministic
garbage, no crash. HAWK therefore emits the role at ``EAGLE_ABI_INDEX_T``, and these
rows pin that spelling AND the width it resolves to, at the default and under
``-DRAPTOR_ADDRESS_BITS=64``, the build of a kernel stating ``index_width=64``.

**The role's spelling is the build's.** ``EAGLE_ABI_INDEX_T`` is the address type
of the integer contract header, which both libraries include themselves, so the role's
parameter is spelled the same at both widths and the artifact's exported
``eagle_layout_sizes[3]`` (``sizeof(EAGLE_ABI_INDEX_T)``) is read back to measure it;
the body reads the sample count at the kernel's stated width.
"""

from __future__ import annotations

import ctypes

import _deployable as D
import numpy as np
import pytest
from conftest import refuse_device_row

import hawk
from hawk import Mutable, Scalar, kernel
from hawk.artifact import build_bundle
from hawk.math import n_samples

#: The layout array's positional index of ``sizeof(aether::idx_t)``.
IDX_FIELD = 3


def _fraction_stating_64_bit_indices():
    """``D.fraction`` with its index width stated: its units are built with the 64-bit address type."""

    @kernel(index_width=64)
    def fraction(x: Scalar, y: Mutable[Scalar]):
        y = x / n_samples()

    return fraction


@pytest.fixture(scope="module")
def wide_bundle(tmp_path_factory, cache_dir):
    """The SAME kernel, stating a 64-bit index width."""
    return build_bundle(
        [_fraction_stating_64_bit_indices()],
        tmp_path_factory.mktemp("hawk_wideidx"),
        targets=("cuda", "host"),
        cache_dir=cache_dir,
    )


@pytest.mark.gpu
def test_the_exported_width_follows_the_stated_index_width(built, wide_bundle, tmp_path):
    """The observation: the artifact reports its OWN index width, and it is
    the compile's, not a hand-written number."""
    import cupy as cp

    narrow = _layout(built["fraction"].library)
    assert narrow[IDX_FIELD] == 4, narrow

    wide = _layout(wide_bundle.library)
    assert wide[IDX_FIELD] == 8, (
        "under -DRAPTOR_ADDRESS_BITS=64 the exported "
        f"eagle_layout_sizes[{IDX_FIELD}] must report 8; got {wide}"
    )
    # the device image the published record's library holds for the unit, in the format the record states
    library = ctypes.CDLL(str(wide_bundle.library))
    size = ctypes.c_uint64.in_dll(library, "fraction__image_size").value
    image = ctypes.string_at(ctypes.addressof(ctypes.c_char.in_dll(library, "fraction__image")), size)
    fmt = wide_bundle.artifacts[0].description["targets"]["cuda"]["format"]
    path = tmp_path / f"fraction.{fmt}"
    path.write_bytes(image)
    module = cp.RawModule(path=str(path))
    module.get_function("fraction_device")
    sizes = [
        int(v)
        for v in cp.ndarray(
            (5,), dtype=cp.uint64, memptr=module.get_global("eagle_layout_sizes")
        ).get()
    ]
    assert sizes[IDX_FIELD] == 8, sizes


@pytest.mark.parametrize("width", [16, 128, "64", 0, True])
def test_an_index_width_other_than_32_or_64_is_refused_at_the_decoration(width):
    with pytest.raises(
        hawk.HawkError, match=r"kernel 'fraction': index_width is 32 or 64, got"
    ):

        @kernel(index_width=width)
        def fraction(x: Scalar, y: Mutable[Scalar]):
            y = x


def _derivative_request(width):
    """The request of the reverse derivative of ``y = x * x`` declared with ``index_width=width`` (``None``: not stated)."""
    from hawk.diff import vjp
    from hawk.trace.kernel import Kernel
    from test_request_builder import built

    @kernel(index_width=width)
    def square(x: Scalar, y: Mutable[Scalar]):
        y = x * x

    return built(Kernel("square_vjp", vjp(square)))


@pytest.mark.parametrize("width", [32, 64])
def test_a_derivative_states_the_index_width_of_the_kernel_it_derives_from(width):
    assert _derivative_request(width)["index_width"] == width


def test_a_derivative_of_a_kernel_that_states_no_width_states_none():
    assert "index_width" not in _derivative_request(None)


def _requests_of_every_derived_kind(width):
    """``{kind: the widths its request states}`` for each kernel hawk derives from one stated ``index_width=width``: the
    derivatives, the step forms, a kernel calling a traced function, and the derived units a request carries beside its
    kernel (a recorded run's twin and step vjp, a graph's reverse unit). ``None`` stands for a request with no width."""
    from hawk.artifact import request
    from hawk.diff import jvp, vjp, with_derivative
    from hawk.diff.recording import graph_reverse_unit, recording
    from hawk.trace.kernel import Kernel
    from test_request_builder import built

    from hawk import _ir
    from hawk.build_settings import default_settings

    @hawk.function
    def doubled(a: Scalar) -> Scalar:
        return a * 2.0

    @kernel(index_width=width)
    def square(x: Scalar, y: Mutable[Scalar]):
        y = doubled(x) * x

    @kernel(index_width=width, steps=1)
    def walk(terminated: hawk.Terminated, y: Mutable[Scalar], x: Scalar):
        y = y + x
        terminated = y >= 1.0

    def with_units(primal, units):
        roots = request.sinks_of(primal) + [
            sink for unit in units for sink in request.sinks_of(unit.kernel)
        ]
        copies = _ir.adopt(_ir.new_context(), roots)
        asked = request.request(
            primal,
            name=primal.name,
            scalar="float64",
            kind=primal.kind,
            targets=("host",),
            settings=default_settings(),
            position=dict(zip(roots, _ir.dump_numbers(copies))),
            machines={"host": "M-host"},
            derived=units,
        )
        return [asked.get("index_width")] + [
            entry.get("index_width") for entry in asked["derived"]
        ]

    return {
        "function": [built(square).get("index_width")],
        "jvp": [built(Kernel("square_jvp", jvp(square))).get("index_width")],
        "vjp": [built(Kernel("square_vjp", vjp(square))).get("index_width")],
        "with_derivative": [built(with_derivative(square)).get("index_width")],
        "steps": [built(hawk.steps(walk, 4)).get("index_width")],
        "steps_auto": [built(hawk.steps(walk, "auto")).get("index_width")],
        "recording": with_units(walk, recording(walk, 4)),
        "graph_reverse": with_units(square, (graph_reverse_unit(square),)),
    }


@pytest.mark.parametrize("width", [32, 64, None])
def test_every_walk_declaration_of_a_kernel_and_its_derivative_states_one_index_width(
    width, monkeypatch
):
    # oracle: the width the kernel was declared with, 32 for a kernel that states none (the library's default)
    from hawk import _ir
    from hawk.diff import vjp
    from hawk.trace.kernel import Kernel

    written = []
    declaration_text = _ir._declaration_text

    def recorded(slots, index_width):
        written.append(declaration_text(slots, index_width))
        return written[-1]

    monkeypatch.setattr(_ir, "_declaration_text", recorded)

    @kernel(index_width=width)
    def square(x: Scalar, y: Mutable[Scalar]):
        y = x * x

    primal = len(written)
    Kernel("square_vjp", vjp(square))
    bits = 32 if width is None else width
    assert (
        primal >= 1 and len(written) > primal
    )  # the primal's walk and the derivative's
    for text in written:
        assert text.count("IndexWidth(") == 1, text
        assert text.startswith(f"(IndexWidth(bits={bits}), "), text


@pytest.mark.parametrize("width", [32, 64, None])
def test_every_request_of_a_derived_kernel_carries_the_width_its_primal_states(width):
    # oracle: the width the primal was declared with; a primal stating none sends none
    stated = _requests_of_every_derived_kind(width)
    assert stated == {kind: [width] * len(widths) for kind, widths in stated.items()}
    assert len(stated["recording"]) >= 3  # the kernel, its taping twin and its step vjp


@kernel(index_width=64)
def _wide_scale(x: Scalar, y: Mutable[Scalar]):
    y = x * hawk.math.real(hawk.math.sample_index())


@kernel(index_width=64, steps=1)
def _wide_walk(
    dt: hawk.Param,
    t_final: Scalar,
    terminated: hawk.Terminated,
    x: Mutable[Scalar],
    t: Mutable[Scalar],
):
    x = x + dt * hawk.math.real(hawk.math.sample_index()) * x
    tn = t + dt
    t = tn
    terminated = tn >= t_final


_VERBS = {
    "vjp": lambda: hawk.diff.vjp(_wide_scale),
    "jvp": lambda: hawk.diff.jvp(_wide_scale),
    "with_derivative": lambda: hawk.diff.with_derivative(_wide_scale),
    "step_vjp": lambda: hawk.diff.step_vjp(_wide_walk),
    "step_jvp": lambda: hawk.diff.step_jvp(_wide_walk),
    "step_function": lambda: hawk.diff.step_function(_wide_walk),
    "tape": lambda: hawk.diff.tape(_wide_walk, 4),
}


@pytest.mark.parametrize("verb", sorted(_VERBS))
def test_each_derivative_of_a_64_bit_kernel_is_a_64_bit_kernel(verb):
    from hawk.trace.kernel import Kernel

    made = _VERBS[verb]()
    derived = made if isinstance(made, Kernel) else Kernel(f"wide_{verb}", made)
    nodes = hawk._ir.walk_order(derived.walk)
    assert derived.index_width == 64
    assert {hawk._ir.type_of(n).dtype for n in nodes if n.cls == "SampleIndex"} == {
        "i64"
    }


def _layout(so):
    lib = ctypes.CDLL(str(so))
    return list((ctypes.c_uint64 * 5).in_dll(lib, "eagle_layout_sizes"))


# --------------------------------------------------------------------------- #
# -- the nsamples ROLE's width.
# --------------------------------------------------------------------------- #
def test_the_nsamples_role_is_spelled_at_the_abi_index_width(built):
    refuse_device_row()
    cu = (built["fraction"].directory / "fraction.cu").read_text()
    entry = cu.split('extern "C" __global__ void fraction_device(')[1].split(")")[0]
    assert "EAGLE_ABI_INDEX_T p_nsm_n_samples" in entry, entry
    assert "long long p_nsm" not in entry and "std::int64_t p_nsm" not in entry, (
        "int64 is the TRIPLE only; emitting the nsamples ROLE at 64 "
        f"bits shifts every parameter after it by 4 bytes:\n{entry}"
    )
    # ... and the triple that FOLLOWS it is int64, in both entries.
    assert "long long base" in entry and "long long nSamples" in entry
    cpp = (built["fraction"].directory / "fraction.cpp").read_text()
    assert "std::int64_t base" in cpp and "std::int64_t nSamples" in cpp


def test_the_role_width_tracks_the_stated_width_not_a_literal(built, wide_bundle):
    """The role's parameter keeps the macro's spelling under both builds, and the body reads the sample count at
    the kernel's stated width (int32 at the default, int64 under ``index_width=64``): the two texts differ in that
    one read and nowhere else (the exported field above is the measurement)."""
    refuse_device_row()
    narrow = (built["fraction"].directory / "fraction.cu").read_text()
    wide = (wide_bundle.directory / "fraction.cu").read_text()
    assert "EAGLE_ABI_INDEX_T p_nsm_n_samples" in narrow
    assert "EAGLE_ABI_INDEX_T p_nsm_n_samples" in wide
    read32, read64 = (f"static_cast<std::int{bits}_t>(nsm_n_samples)" for bits in (32, 64))
    assert read32 in narrow and read64 not in narrow, narrow
    assert read64 in wide and read32 not in wide, wide
    assert narrow.replace(read32, read64) == wide, "the stated width moves the sample count's read only"
    assert (
        _layout(built["fraction"].library)[IDX_FIELD]
        != _layout(wide_bundle.library)[IDX_FIELD]
    )


def test_the_parameter_block_is_not_shifted_at_the_default_width(built):
    """The executable half: a body whose ``nsamples`` role sat at the wrong
    width would read the parameter after it (or the triple) as its sample
    count. Running it is what says the block lines up."""
    n = 16
    x = np.arange(n, dtype=float) + 1.0
    got = hawk.plan(hawk.load(built["fraction"].directory, "fraction")).run(x=x)
    np.testing.assert_allclose(got, D.ref_fraction(x, n))
