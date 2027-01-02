# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""One sample through the same kernel as a batch.

A value whose shape is a plane's per-sample head (a 0-d array for a scalar plane, ``(w,)`` for a vector, ``(r, c)`` for a
matrix) is ONE sample: it runs as a batch of one.

* **Values** are held against NumPy (the matrix-vector product, the dot product and the scaled matrix), and the single call
  on row ``i`` equals column ``i`` of the batch call bit for bit while differing from every other column, so a call that
  returned any other column would fail. A finishing kernel run to done by ``hawk.simulate`` does the same, its step count
  included.
* **Results** of a call that supplies no outputs are planes of one sample, ``(head, 1)``, as for a batch of one; outputs the
  caller supplies in their head shape are written in place and returned by identity.
* **Refusals** name the argument: a mix of one sample and a batch, a Python number under an output name or for a state plane.
"""

from __future__ import annotations

import numpy as np
import pytest

import hawk
import hawk.math as hm
from hawk import HawkError, Int32, Matrix, Mutable, Param, Scalar, Terminated, Vector

N = 7
HEADS = {"x": (3,), "s": (), "m": (2, 3)}
A = 0.25


@hawk.kernel
def mix(x: Vector[3], s: Scalar, m: Matrix[2, 3], a: Param,
        y: Mutable[Vector[2]], z: Mutable[Scalar], w: Mutable[Matrix[2, 3]]):
    y = (m @ x) * s
    z = hm.dot(x, x) * s + a
    w = m * s


@hawk.kernel
def oscillator(omega: Scalar, nstop: Scalar, dt: Param, terminated: Terminated,
               x: Mutable[Scalar], v: Mutable[Scalar], k: Mutable[Scalar]):
    x0 = x
    v0 = v
    x = x0 + dt * v0
    v = v0 - dt * (omega * omega) * x0
    k1 = k + hm.min(1.0, nstop)
    k = k1
    terminated = k1 >= nstop


@hawk.kernel
def counted(n: Int32, s: Scalar, y: Mutable[Scalar]):
    y = s * hm.floating(n) + 1.0


def _batch():
    """Pairwise-distinct samples: ``x`` is ``(3, N)``, ``s`` ``(N,)`` and ``m`` ``(6, N)``, one sample per column."""
    rng = np.random.default_rng(11)
    return {"x": rng.normal(size=(3, N)), "s": rng.uniform(0.5, 2.0, N), "m": rng.normal(size=(6, N))}


def _row(batch, i):
    """Sample ``i`` of every plane in its head shape; a column of the batch is strided, so this is a contiguous copy."""
    return {k: np.ascontiguousarray(v[..., i]).reshape(HEADS[k]) for k, v in batch.items()}


def test_the_values_of_a_batch_equal_numpy():
    b = _batch()
    out = mix(a=A, **b)
    m = b["m"].reshape(2, 3, N)
    np.testing.assert_allclose(out["y"], np.einsum("rcn,cn->rn", m, b["x"]) * b["s"], rtol=1e-14)
    np.testing.assert_allclose(out["z"], np.einsum("cn,cn->n", b["x"], b["x"]) * b["s"] + A, rtol=1e-14)
    np.testing.assert_allclose(out["w"], b["m"] * b["s"], rtol=1e-14)


def test_one_sample_equals_its_batch_column_and_no_other():
    b = _batch()
    batch = mix(a=A, **b)
    for name, plane in batch.items():
        columns = [plane[..., j].tobytes() for j in range(N)]
        assert len(set(columns)) == N, f"{name}: the batch columns are not pairwise distinct"
    for i in range(N):
        one = mix(a=A, **_row(b, i))
        for name, plane in batch.items():
            assert one[name].tobytes() == plane[..., i].tobytes(), (name, i)
            assert all(one[name].tobytes() != plane[..., j].tobytes() for j in range(N) if j != i), (name, i)


def test_one_sample_results_are_planes_of_one_sample():
    got = mix(x=np.array([1.0, 2.0, 3.0]), s=np.array(2.0), m=np.ones((2, 3)), a=0.5)
    assert got["z"].shape == (1,) and float(got["z"][0]) == 28.5
    assert got["y"].shape == (2, 1) and got["w"].shape == (6, 1)
    np.testing.assert_array_equal(got["y"][:, 0], [12.0, 12.0])
    np.testing.assert_array_equal(got["w"][:, 0], np.full(6, 2.0))


def test_supplied_head_shaped_outputs_are_written_in_place_and_returned():
    y, z, w = np.zeros(2), np.zeros(()), np.zeros((2, 3))
    got = mix(x=np.array([1.0, 2.0, 3.0]), s=np.array(2.0), m=np.ones((2, 3)), a=0.5, y=y, z=z, w=w)
    assert got["y"] is y and got["z"] is z and got["w"] is w
    assert float(z) == 28.5
    np.testing.assert_array_equal(y, [12.0, 12.0])


def test_a_batch_of_one_still_returns_batch_shapes():
    got = mix(x=np.ones((3, 1)), s=np.ones(1), m=np.ones((6, 1)), a=0.0)
    assert got["y"].shape == (2, 1) and got["z"].shape == (1,) and got["w"].shape == (6, 1)


def test_a_mix_of_one_sample_and_a_batch_is_refused_naming_both():
    with pytest.raises(HawkError, match=r"'x' is one sample \(shape \(3,\)\) but 'm' is a batch of 1000 \(shape \(6, 1000\)\); "
                                        r"a call is one sample or one batch, never both"):
        mix(x=np.ones(3), s=np.ones(1000), m=np.ones((6, 1000)), a=0.0)


def test_a_number_under_an_output_name_is_refused():
    with pytest.raises(HawkError, match=r"argument 'z' was given a Python float, which cannot be bound by address or receive "
                                        r"a write; pass a writable 0-d array \(np\.array\(z\)\)"):
        mix(x=np.ones(3), s=np.array(1.0), m=np.ones((2, 3)), a=0.0, z=0.0)


def test_a_number_for_a_one_cell_plane_the_kernel_reads_is_that_sample():
    x, m = np.array([1.0, 2.0, 3.0]), np.ones((2, 3))
    got = mix(x=x, s=2.0, m=m, a=A)
    assert float(got["z"][0]) == 2.0 * np.dot(x, x) + A       # NumPy
    np.testing.assert_array_equal(got["y"][:, 0], 2.0 * (m @ x))
    same = mix(x=x, s=np.float32(2.0), m=m, a=A)
    assert same["z"].tobytes() == got["z"].tobytes()


def test_a_number_goes_through_a_plan_bind_and_a_rebind_the_same_way():
    plan = hawk.deploy(counted)
    y = np.zeros(())
    bound = plan.bind(n=3, s=2.0, y=y)
    bound.launch()
    assert y == 2.0 * 3 + 1.0
    bound.rebind(s=5.0, n=np.int32(4))
    bound.launch()
    assert y == 5.0 * 4 + 1.0


@pytest.mark.parametrize("value", [3.5, 2**40, True])
def test_a_number_the_plane_dtype_cannot_hold_is_refused_by_name(value):
    with pytest.raises(HawkError, match=r"argument 'n': the Python \w+ .* does not fit the array's dtype int32"):
        hawk.deploy(counted)(n=value, s=2.0)


def test_a_number_for_a_read_plane_runs_a_runner_and_a_graph_as_a_0d_array_does():
    omega, nstop = 2.0, 5.0
    state = {"x": 1.0, "v": 0.0, "k": 0.0}
    with_numbers = hawk.simulate(oscillator, max_steps=500, dt=1e-2, omega=omega, nstop=nstop,
                                 **{k: np.array(v) for k, v in state.items()})
    with_cells = hawk.simulate(oscillator, max_steps=500, dt=1e-2, omega=np.array(omega), nstop=np.array(nstop),
                               **{k: np.array(v) for k, v in state.items()})
    assert with_numbers.x.tobytes() == with_cells.x.tobytes() and with_numbers.k == with_cells.k == nstop
    y = np.zeros(())
    graph = hawk.Graph().add(hawk.deploy(counted).bind(n=2, s=1.5, y=y)).build()
    graph()
    assert y == 1.5 * 2 + 1.0


@pytest.mark.gpu
@pytest.mark.parametrize("number", [2.0, np.float64(2.0)], ids=["python", "numpy"])
def test_a_number_beside_device_arrays_is_placed_where_they_live(number):
    cupy = pytest.importorskip("cupy")
    state = {"x": 1.0, "v": 0.0, "k": 0.0}
    runs = [hawk.simulate(oscillator, max_steps=500, dt=1e-2, omega=omega, nstop=nstop,
                          **{k: cupy.array(v) for k, v in state.items()})
            for omega, nstop in ((number, 5.0), (cupy.array(2.0), cupy.array(5.0)))]
    assert all(isinstance(run.x, cupy.ndarray) for run in runs)
    for name in state:
        assert runs[0].state[name].get().tobytes() == runs[1].state[name].get().tobytes(), name
    assert runs[0].k.get() == 5.0
    y = cupy.zeros(())
    bound = hawk.deploy(counted).bind(n=3, s=number, y=y)
    bound.launch()
    assert y.get() == 2.0 * 3 + 1.0
    bound.rebind(s=5.0, n=np.int32(4))
    bound.launch()
    assert y.get() == 5.0 * 4 + 1.0


class _StatedNumber(np.float64):
    """A NumPy number that states a host DLPack device, as the numbers of NumPy 2.6 do."""

    def __dlpack_device__(self):
        return (1, 0)


class _DeviceArray:
    """An array that states the first device of DLPack type 2."""

    def __dlpack_device__(self):
        return (2, 0)


def test_a_numpy_number_that_states_a_dlpack_device_is_a_number_in_no_place():
    from hawk import _place

    number, array = _StatedNumber(2.0), _DeviceArray()
    assert _place.device_of(number) is None
    assert _place.place_of({"s": number, "y": array}, "units") == ((2, 0), array)
    assert _place.place_of({"s": number}, "units") is None


@pytest.mark.gpu
def test_a_number_beside_a_device_batch_is_refused_as_beside_a_host_batch():
    cupy = pytest.importorskip("cupy")
    said = []
    for xp in (np, cupy):
        with pytest.raises(HawkError, match=r"'omega' is one sample \(shape \(\)\) but 'k' is a batch of 8 .*np\.full\(8, omega\)") as refusal:
            hawk.simulate(oscillator, max_steps=5, dt=1e-2, omega=2.0, nstop=xp.full(8, 5.0),
                          x=xp.ones(8), v=xp.zeros(8), k=xp.zeros(8))
        said.append(str(refusal.value))
    assert said[0] == said[1]


def _oscillator_inputs():
    rng = np.random.default_rng(5)
    return {"omega": rng.uniform(1.0, 5.0, N), "nstop": np.arange(3.0, 3.0 + 4 * N, 4.0),
            "x": rng.uniform(-1.0, 1.0, N), "v": rng.uniform(-1.0, 1.0, N)}


def _simulated(inputs, i=None):
    """The oscillator run to done over the whole batch, or over sample ``i`` as 0-d arrays; the result of ``hawk.simulate``."""
    take = (lambda a: a.copy()) if i is None else (lambda a: np.array(a[i]))
    planes = {k: take(v) for k, v in inputs.items()}
    planes["k"] = np.zeros(N) if i is None else np.zeros(())
    result = hawk.simulate(oscillator, max_steps=500, dt=1e-2, **planes)
    assert result.done
    return result


def test_one_trajectory_equals_its_batch_column_through_simulate():
    inputs = _oscillator_inputs()
    batch = _simulated(inputs)
    assert len({batch.x[j].tobytes() for j in range(N)}) == N and len(set(batch.k)) == N
    for i in range(N):
        one = _simulated(inputs, i)
        assert one.x.shape == ()
        for name in ("x", "v", "k"):              # k counts the steps the sample took
            assert one.state[name] == batch.state[name][i], (name, i)
        assert all(one.x != batch.x[j] for j in range(N) if j != i)


def test_a_number_for_a_state_plane_is_refused():
    inputs = {k: np.array(v[0]) for k, v in _oscillator_inputs().items()}
    with pytest.raises(HawkError, match=r"argument 'x' was given a Python float, which cannot be bound by address or receive "
                                        r"a write; pass a writable 0-d array \(np\.array\(x\)\)"):
        hawk.simulate(oscillator, max_steps=10, dt=1e-2, **{**inputs, "x": 0.5}, k=np.zeros(()))
