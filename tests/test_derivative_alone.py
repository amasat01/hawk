# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""hawk.build takes one kernel or a list of kernels, and a derivative built without its primal keeps its record.

A kernel made by hawk.diff.vjp/jvp states its record in every build: its primal's name, and no unit when the primal is
not in the same build. "No unit" means no unit is named; the primal is never looked up in the folder or the cache."""

from __future__ import annotations

import numpy as np
import pytest

import hawk
from hawk import HawkError, Kernel, Mutable, Param, Scalar, kernel
from hawk.diff import vjp

from _deploy import resolve_primal


@kernel
def square(x: Scalar, y: Mutable[Scalar]):
    y = x * x


@kernel(jump=0.04)
def step_at(x: Scalar, t: Param, a: Param, b: Param, y: Mutable[Scalar]):
    if x < t:
        y = a
    else:
        y = b


@kernel
def decay(x: Mutable[Scalar]):
    x = x * 0.5


def _square_vjp() -> Kernel:
    return Kernel("square_vjp", vjp(square, wrt=("x",)))


def test_a_derivative_built_alone_states_its_primal_and_names_no_unit(
    tmp_path, cache_dir
):
    hawk.build(_square_vjp(), tmp_path, targets=("host",), cache_dir=cache_dir)
    assert dict(hawk.load(tmp_path, "square_vjp").derivative) == {
        "kind": "vjp",
        "wrt": ["x"],
        "primal": "square",
        "primal_unit": None,
    }


def test_one_kernel_and_a_list_of_it_give_one_build(tmp_path, cache_dir):
    alone = hawk.build(
        square, tmp_path / "alone", targets=("host",), cache_dir=cache_dir
    )
    listed = hawk.build(
        [square], tmp_path / "listed", targets=("host",), cache_dir=cache_dir
    )
    assert type(alone) is type(listed) is hawk.artifact.Bundle
    assert alone.key == listed.key
    assert (
        [a.name for a in alone.artifacts]
        == [a.name for a in listed.artifacts]
        == ["square"]
    )


def _jump_gradient(directory, n: int) -> np.ndarray:
    """``bar_t`` of one host run of the jump derivative ``g`` in ``directory``, bound without its cells."""
    rng = np.random.default_rng(3)
    x = rng.uniform(-1.0, 1.0, n)
    bar_t = np.zeros(n)
    hawk.run(
        hawk.load(directory, "g"),
        bar_y=rng.uniform(-1.0, 1.0, n),
        bar_t=bar_t,
        x=x,
        t=0.1,
        a=1.0,
        b=-1.0,
    )
    return bar_t


def test_a_jump_derivative_built_alone_binds_without_its_cells_and_equals_the_one_built_with_its_primal(
    tmp_path, cache_dir
):
    derived = Kernel("g", vjp(step_at, wrt=("t",)))
    hawk.build(derived, tmp_path / "alone", targets=("host",), cache_dir=cache_dir)
    hawk.build(
        [step_at, derived], tmp_path / "paired", targets=("host",), cache_dir=cache_dir
    )
    alone, paired = (
        _jump_gradient(tmp_path / "alone", 512),
        _jump_gradient(tmp_path / "paired", 512),
    )
    assert np.any(paired != 0.0)
    assert alone.tobytes() == paired.tobytes()  # the same unit body: one compiled code


def test_one_kernel_builds_with_its_vjp(tmp_path, cache_dir):
    built = hawk.build(
        square, tmp_path, targets=("host",), cache_dir=cache_dir, reverse=True
    )
    assert [a.name for a in built.artifacts] == ["square", "square_vjp"]


def test_one_kernel_builds_recorded(tmp_path, cache_dir):
    built = hawk.build(
        decay, tmp_path, targets=("host",), cache_dir=cache_dir, record=True
    )
    assert built.artifacts[0].name == "decay" and len(built.artifacts) > 1


#: the entries that take one kernel or a list of kernels, each called with its stated host target and a cache folder
ENTRIES = {
    "hawk.build": lambda kernels, folder, cache: hawk.build(
        kernels, folder, targets=("host",), cache_dir=cache
    ),
    "hawk.deploy": lambda kernels, folder, cache: hawk.deploy(
        kernels, targets=("host",), cache_dir=cache
    ),
}


@pytest.mark.parametrize("who", sorted(ENTRIES))
@pytest.mark.parametrize(
    ("kernels", "sentence"),
    [
        ((k for k in [square]), "takes a kernel or a list of kernels, got generator"),
        ({square}, "takes a kernel or a list of kernels, got set"),
        ({"square": square}, "takes a kernel or a list of kernels, got dict"),
        ([square, 3], "takes a kernel or a list of kernels, got int at index 1"),
        ([], "needs at least one kernel"),
        ((), "needs at least one kernel"),
    ],
    ids=["generator", "set", "dict", "a_non_kernel_item", "empty_list", "empty_tuple"],
)
def test_what_is_not_a_kernel_or_a_list_of_kernels_is_refused_by_name(
    who, kernels, sentence, tmp_path, cache_dir
):
    with pytest.raises(HawkError, match=f"^{who} {sentence}$"):
        ENTRIES[who](kernels, tmp_path, cache_dir)


@pytest.mark.parametrize("who", sorted(ENTRIES))
def test_a_loaded_kernel_is_refused_by_name(who, tmp_path, cache_dir):
    hawk.build(square, tmp_path, targets=("host",), cache_dir=cache_dir)
    with pytest.raises(
        HawkError,
        match=f"^{who} takes a kernel or a list of kernels, got LoadedKernel$",
    ):
        ENTRIES[who](hawk.load(tmp_path, "square"), tmp_path / "again", cache_dir)


def test_deploy_gives_one_plan_for_a_kernel_and_a_tuple_of_plans_for_a_list_or_tuple(
    cache_dir,
):
    alone = hawk.deploy(square, targets=("host",), cache_dir=cache_dir)
    listed = hawk.deploy([square, decay], targets=("host",), cache_dir=cache_dir)
    tupled = hawk.deploy((square,), targets=("host",), cache_dir=cache_dir)
    assert isinstance(alone, hawk.plans.Plan)
    assert [p.kernel.sidecar["kernel"] for p in listed] == ["square", "decay"]
    assert type(listed) is type(tupled) is tuple and len(tupled) == 1


def test_deploy_of_a_derivative_alone_stores_one_build_and_names_no_unit(tmp_path):
    cache = tmp_path / "cache"
    plan = hawk.deploy(_square_vjp(), targets=("host",), cache_dir=cache)
    assert len(list((cache / "builds").iterdir())) == 1
    assert plan.kernel.derivative["primal_unit"] is None


def test_a_member_named_with_another_units_digest_is_refused_with_both(
    tmp_path, cache_dir
):
    paired = hawk.build(
        [square, _square_vjp()],
        tmp_path / "paired",
        targets=("host",),
        cache_dir=cache_dir,
    )
    named = Kernel("square_vjp", vjp(square, wrt=("x",), primal_unit="ab" * 32))
    with pytest.raises(HawkError, match=f"{'ab' * 32}.*{paired.key}"):
        hawk.build(
            [square, named], tmp_path / "named", targets=("host",), cache_dir=cache_dir
        )


def test_a_member_named_with_its_own_builds_key_is_the_same_build(tmp_path, cache_dir):
    paired = hawk.build(
        [square, _square_vjp()],
        tmp_path / "paired",
        targets=("host",),
        cache_dir=cache_dir,
    )
    named = Kernel("square_vjp", vjp(square, wrt=("x",), primal_unit=paired.key))
    again = hawk.build(
        [square, named], tmp_path / "named", targets=("host",), cache_dir=cache_dir
    )
    assert again.key == paired.key


def test_a_derivative_built_alone_beside_its_primals_earlier_build_is_not_paired_with_it(
    tmp_path, cache_dir
):
    hawk.build(square, tmp_path, targets=("host",), cache_dir=cache_dir)
    built = hawk.build(_square_vjp(), tmp_path, targets=("host",), cache_dir=cache_dir)
    loaded = hawk.load(tmp_path, "square_vjp")
    assert loaded.derivative["primal_unit"] is None
    with pytest.raises(ValueError, match="built without its primal: no unit is named"):
        resolve_primal(loaded.sidecar, own_bundle=built)
