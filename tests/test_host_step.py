# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``hawk.host_step``: a Python function recorded in a graph beside kernel launches, and its reverse. Each value row names its
oracle: the closed form of the arithmetic, written in NumPy."""

from __future__ import annotations

import numpy as np
import pytest

import hawk
from hawk import HawkError, Mutable, Scalar

N = 9
X = 0.5 + 0.3 * np.arange(N)
W = 1.7 + 0.1 * np.arange(N)


@hawk.kernel
def scale(x: Scalar, w: Scalar, y: Mutable[Scalar]):
    y = w * x


@hawk.kernel
def square(y: Scalar, z: Mutable[Scalar]):
    z = y * y


@hawk.kernel
def grow(x: Scalar, y: Mutable[Scalar]):
    y = y + x


def cell(value: int) -> np.ndarray:
    """A one-element ``uint32`` cell."""
    return np.array([value], dtype=np.uint32)


@hawk.host_step
def double(x, y: Mutable):
    np.multiply(x, 2.0, out=y)


@hawk.host_step
def double_returning(x, y: Mutable[Scalar]):
    return 2.0 * x


@hawk.host_step
def triple_square(y, t: Mutable):
    t[...] = 3.0 * y * y


@triple_square.reverse
def triple_square_reverse(value, cotangent, gradient):
    gradient.y += 6.0 * value.y * cotangent.t


def graph_of(*steps, record: bool = False) -> hawk.Graph:
    """A built graph of ``steps``, added by hand."""
    graph = hawk.Graph(record=record)
    for step in steps:
        graph.add(step)
    return graph.build()


# -- running --


def test_a_step_that_writes_its_mutable_argument_in_place_gives_the_closed_form():
    x, y = X.copy(), np.zeros(N)
    graph = graph_of(double(x=x, y=y))
    graph()
    np.testing.assert_array_equal(y, 2.0 * X)
    x += 1.0
    graph()  # a replay reads the arrays as they are then
    np.testing.assert_array_equal(y, 2.0 * (X + 1.0))


def test_a_graph_text_counts_host_steps_apart_from_launches():
    x, y = X.copy(), np.zeros(N)
    only_a_step = graph_of(double(x=x, y=y))
    assert str(only_a_step).splitlines()[0] == "hawk.Graph  0 launches · 1 host steps · 1 nodes · 1 levels"
    both = hawk.Graph().add(double(x=x, y=y)).add(hawk.deploy(square).bind(y=y, z=np.zeros(N)))
    assert str(both).splitlines()[0].startswith("hawk.Graph  1 launches · 1 host steps · 2 nodes")


@pytest.mark.gpu
def test_a_device_graph_records_over_arrays_no_launch_holds():
    """A host step's arrays, a guard's cell and a loop's limit are the graph's alone: it builds over them and runs."""
    cupy = pytest.importorskip("cupy")
    x, w, y, z = cupy.asarray(X), cupy.asarray(W), cupy.zeros(N), cupy.zeros(N)

    @hawk.host_step
    def mirrored(x, y: Mutable):
        y[...] = 2.0 * x

    guard, limit = cupy.asarray(cell(1)), cupy.asarray(cell(2))
    graph_of(mirrored(x=x, y=y)).launch()
    cupy.testing.assert_array_equal(y, 2.0 * x)

    @hawk.Graph.builder
    def guarded(g: hawk.Graph, guard, limit):
        if guard:
            scale(x, w, y=z)
        for i in range(limit):
            grow(x, y=z)

    graph = hawk.Graph()
    guarded(graph, guard, limit)
    graph.build().launch()
    hawk.synchronize()
    cupy.testing.assert_allclose(z, w * x + 2.0 * x, rtol=1e-14)


def slowly(cupy, array):
    """``array``'s values, queued behind enough work on the card that a read which does not wait finds the old ones."""
    busy = array
    for _ in range(60):
        busy = cupy.sin(busy)
    return array + 0.0 * busy


@pytest.mark.gpu
def test_a_kernel_after_a_device_step_reads_what_the_step_wrote():
    cupy = pytest.importorskip("cupy")
    n = 1 << 22
    x, y, z = cupy.zeros(n), cupy.zeros(n), cupy.zeros(n)

    @hawk.host_step
    def late(x, y: Mutable):
        y[...] = slowly(cupy, x)

    graph = hawk.Graph().add(late(x=x, y=y)).add(hawk.deploy(grow).bind(x=y, y=z)).build()
    for value in (1.0, 2.0, 3.0):
        x[:], z[:] = value, 0.0
        cupy.cuda.get_current_stream().synchronize()
        graph.launch()
        hawk.synchronize()
        cupy.testing.assert_array_equal(z, cupy.full(n, value))


@pytest.mark.gpu
def test_a_kernel_after_a_device_step_that_queued_on_a_stream_of_its_own_reads_what_the_step_wrote():
    """The step's work is on a CuPy stream the default stream does not wait for by itself, so only the step's hand-back orders
    the kernel behind it. Oracle: the value written, which the first replay's old one is not."""
    cupy = pytest.importorskip("cupy")
    n = 1 << 22
    x, y, z = cupy.zeros(n), cupy.zeros(n), cupy.zeros(n)
    apart = cupy.cuda.Stream(non_blocking=True)

    @hawk.host_step
    def late(x, y: Mutable):
        y[...] = slowly(cupy, x)

    graph = hawk.Graph().add(late(x=x, y=y)).add(hawk.deploy(grow).bind(x=y, y=z)).build()
    for value in (1.0, 2.0, 3.0):
        x[:], z[:] = value, 0.0
        cupy.cuda.get_current_stream().synchronize()
        with apart:
            graph.launch()
        hawk.synchronize()
        cupy.testing.assert_array_equal(z, cupy.full(n, value))


@pytest.mark.gpu
def test_a_reverse_kernel_after_a_device_reverse_step_reads_what_it_wrote():
    cupy = pytest.importorskip("cupy")
    n = 1 << 22
    x, w, y, z = cupy.ones(n), cupy.full(n, 3.0), cupy.zeros(n), cupy.zeros(n)

    @hawk.host_step
    def same(y, z: Mutable):
        z[...] = y

    @same.reverse
    def back(value, cotangent, gradient):
        gradient.y[...] = slowly(cupy, cotangent.z)

    graph = hawk.Graph(record=True).add(hawk.deploy(scale, reverse=True).bind(x=x, w=w, y=y)).add(same(y=y, z=z)).build()
    graph.launch()
    hawk.synchronize()
    for seed in (1.0, 2.0, 3.0):
        got = hawk.reverse(graph.record, {"z": cupy.full(n, seed)})["x"]
        hawk.synchronize()
        cupy.testing.assert_array_equal(got, 3.0 * seed * cupy.ones(n))


def test_a_step_may_return_the_values_of_its_mutable_arguments_in_order():
    x, y = X.copy(), np.zeros(N)
    graph_of(double_returning(x, y))()  # positions bind as keywords do
    np.testing.assert_array_equal(y, 2.0 * X)

    @hawk.host_step
    def split(x, low: Mutable, high: Mutable):
        return x - 1.0, x + 1.0

    low, high = np.zeros(N), np.zeros(N)
    graph_of(split(x, low, high))()
    np.testing.assert_array_equal(low, X - 1.0)
    np.testing.assert_array_equal(high, X + 1.0)


def test_an_argument_with_no_mark_arrives_read_only_and_a_write_to_it_is_refused():
    @hawk.host_step
    def writes_its_input(x, y: Mutable):
        x[0] = -1.0

    x, y = X.copy(), np.zeros(N)
    graph = graph_of(writes_its_input(x=x, y=y))
    with pytest.raises(ValueError, match="read-only"):  # NumPy's own exception, as the step raised it
        graph()
    np.testing.assert_array_equal(x, X)


def test_a_value_error_of_the_step_arrives_as_itself_and_the_graph_stays_usable():
    calls = []

    @hawk.host_step
    def mine(x, y: Mutable):
        calls.append(1)
        if len(calls) == 1:
            raise ValueError("mine")
        y[...] = x

    x, y = X.copy(), np.zeros(N)
    graph = graph_of(mine(x=x, y=y))
    with pytest.raises(ValueError, match="^mine$") as raised:
        graph()
    assert type(raised.value) is ValueError
    graph()
    np.testing.assert_array_equal(y, X)


def test_a_step_in_a_builder_sits_next_to_kernels_and_returns_what_it_writes():
    @hawk.Graph.builder
    def build(x, w, y, z, q) -> hawk.Graph:
        g = hawk.Graph()
        scale(x, w, y=y)
        assert triple_square(y, z) is z
        square(z, z=q)
        return g

    x, w, y, z, q = X.copy(), W.copy(), np.zeros(N), np.zeros(N), np.zeros(N)
    build(x, w, y, z, q)()
    np.testing.assert_allclose(q, (3.0 * (W * X) ** 2) ** 2, rtol=1e-12)
    assert "triple_square" in build(x, w, y, z, q).node_labels()


def test_a_builder_step_with_several_mutable_arguments_returns_them_as_a_tuple():
    @hawk.host_step
    def split(x, low: Mutable, high: Mutable):
        return x - 1.0, x + 1.0

    @hawk.Graph.builder
    def build(x, low, high) -> hawk.Graph:
        g = hawk.Graph()
        assert split(x, low, high) == (low, high)
        return g

    build(X.copy(), np.zeros(N), np.zeros(N))


# -- reverse --


def chain(x, w, y, z, q, step) -> hawk.Graph:
    """kernel -> ``step`` -> kernel, recorded for reverse."""
    graph = hawk.Graph(record=True)
    plan = hawk.deploy(scale, reverse=True)
    graph.add(plan.bind(x=x, w=w, y=y))
    graph.add(step(y=y, t=z))
    graph.add(hawk.deploy(square, reverse=True).bind(y=z, z=q))
    return graph.build()


def test_the_gradient_through_kernel_step_kernel_matches_the_closed_form():
    x, w, y, z, q = X.copy(), W.copy(), np.zeros(N), np.zeros(N), np.zeros(N)
    graph = chain(x, w, y, z, q, triple_square)
    graph()
    np.testing.assert_allclose(q, 9.0 * (W * X) ** 4, rtol=1e-12)
    gradients = hawk.reverse(graph.record, {"square.z": np.ones(N)})
    np.testing.assert_allclose(gradients["x"], 36.0 * (W * X) ** 3 * W, rtol=1e-12)
    np.testing.assert_allclose(gradients["w"], 36.0 * (W * X) ** 3 * X, rtol=1e-12)


def test_a_reverse_sees_the_values_the_cotangents_and_names_what_it_may_not_touch():
    seen = {}

    @hawk.host_step
    def probe(a, b: Mutable):
        b[...] = 5.0 * a

    @probe.reverse
    def probe_reverse(value, cotangent, gradient):
        seen["value"] = value.a.copy()
        seen["cotangent"] = cotangent.b.copy()
        seen["read_only"] = not cotangent.b.flags.writeable
        gradient.a += 5.0 * cotangent.b
        with pytest.raises(HawkError, match="cotangent.a does not exist"):
            cotangent.a
        with pytest.raises(HawkError, match="write into the array"):
            gradient.a = np.zeros(N)

    a, b = X.copy(), np.zeros(N)
    graph = graph_of(probe(a=a, b=b), record=True)
    graph()
    seed = np.linspace(1.0, 2.0, N)
    gradients = hawk.reverse(graph.record, {"b": seed})
    np.testing.assert_array_equal(seen["value"], X)
    np.testing.assert_array_equal(seen["cotangent"], seed)
    assert seen["read_only"]
    np.testing.assert_allclose(gradients["a"], 5.0 * seed, rtol=1e-12)


def test_a_gradient_through_a_step_with_no_reverse_is_refused_by_name():
    @hawk.host_step
    def plain(y, t: Mutable):
        t[...] = 3.0 * y * y

    x, w, y, z, q = X.copy(), W.copy(), np.zeros(N), np.zeros(N), np.zeros(N)
    graph = chain(x, w, y, z, q, plain)
    graph()  # a replay needs no reverse
    with pytest.raises(HawkError, match="plain"):
        hawk.reverse(graph.record, {"square.z": np.ones(N)})


# -- failures --


def test_an_exception_of_the_step_arrives_unchanged_and_the_graph_stays_usable():
    class Boom(Exception):
        pass

    calls = []

    @hawk.host_step
    def fails(x, y: Mutable):
        calls.append(1)
        if len(calls) == 1:
            raise Boom("the step failed: 42")
        y[...] = x

    x, y = X.copy(), np.zeros(N)
    graph = graph_of(fails(x=x, y=y))
    with pytest.raises(Boom, match="the step failed: 42"):
        graph()
    graph()
    np.testing.assert_array_equal(y, X)


@pytest.mark.parametrize(
    "returned, match",
    [
        (lambda x: (x, x), "returned 2 values for the Mutable arguments \\['y'\\]"),
        (lambda x: x[:3], "value returned for 'y' has shape \\(3,\\)"),
        (lambda x: x.astype(np.float32), "dtype float32"),
    ],
)
def test_a_returned_value_of_the_wrong_count_shape_or_dtype_is_refused_naming_step_and_argument(
    returned, match
):
    @hawk.host_step
    def wrong(x, y: Mutable):
        return returned(x)

    graph = graph_of(wrong(x=X.copy(), y=np.zeros(N)))
    with pytest.raises(HawkError, match=f"host_step wrong: .*{match}"):
        graph()


def test_a_value_returned_by_a_step_with_no_mutable_argument_is_refused():
    @hawk.host_step
    def reads_only(x):
        return x

    with pytest.raises(
        HawkError,
        match="host_step reads_only: it returned a value but has no Mutable argument",
    ):
        graph_of(reads_only(x=X.copy()))()


def test_binding_refuses_a_wrong_missing_or_repeated_argument_and_a_non_array_by_name():
    x, y = X.copy(), np.zeros(N)
    with pytest.raises(
        HawkError,
        match=r"host_step double: 'z' is not an argument; they are \['x', 'y'\]",
    ):
        double(x=x, z=y)
    with pytest.raises(
        HawkError, match=r"host_step double: give every argument; missing \['y'\]"
    ):
        double(x=x)
    with pytest.raises(
        HawkError, match="host_step double: argument 'x' is given twice"
    ):
        double(x, x=x, y=y)
    with pytest.raises(HawkError, match="host_step double: takes 2 arguments"):
        double(x, y, y)
    with pytest.raises(
        HawkError, match="host_step double: argument 'x' is a float, not an array"
    ):
        double(x=1.0, y=y)


def test_a_step_refuses_what_it_cannot_bind_by_name_and_a_second_reverse():
    with pytest.raises(
        HawkError, match="host_step varying: argument 'rest' cannot be bound by name"
    ):

        @hawk.host_step
        def varying(x, *rest):
            pass

    with pytest.raises(
        HawkError, match="host_step triple_square: it has a reverse already"
    ):
        triple_square.reverse(triple_square_reverse)


def test_a_step_is_named_by_its_function_unless_the_graph_is_given_a_name():
    x, y, z = X.copy(), np.zeros(N), np.zeros(N)
    graph = hawk.Graph().add(double(x=x, y=y)).add(double(x=y, y=z), name="again").build()
    assert graph.node_labels() == ["double", "again"]
    graph()
    np.testing.assert_array_equal(z, 4.0 * X)


def test_a_named_step_shows_its_name_in_the_picture_of_the_graph():
    graph = hawk.Graph().add(double(x=X.copy(), y=np.zeros(N)), name="reset").build()
    assert "reset" in graph.to_mermaid()


def test_two_calls_of_one_step_in_a_graph_both_run():
    x, y, z = X.copy(), np.zeros(N), np.zeros(N)
    graph_of(double(x=x, y=y), double(x=y, y=z))()
    np.testing.assert_array_equal(z, 4.0 * X)


def test_rebinding_a_builder_parameter_a_step_holds_is_refused_by_name():
    @hawk.Graph.builder
    def build(x, y) -> hawk.Graph:
        g = hawk.Graph()
        double(x, y)
        return g

    graph = build(X.copy(), np.zeros(N))
    with pytest.raises(
        HawkError,
        match="Graph.bind: 'x' is an argument of a host step, recorded at build",
    ):
        graph.bind(x=X.copy())


# -- a reverse that is not bit-reproducible --


@hawk.kernel
def product(a: Scalar, b: Scalar, c: Mutable[Scalar]):
    c = a * b


def tainted_chain(step, arrays: dict) -> hawk.Graph:
    """The chain of :func:`chain` and, beside it, one product no step touches, recorded for reverse."""
    graph = hawk.Graph(record=True)
    graph.add(hawk.deploy(scale, reverse=True).bind(x=arrays["x"], w=arrays["w"], y=arrays["y"]))
    graph.add(step(y=arrays["y"], t=arrays["z"]))
    graph.add(hawk.deploy(square, reverse=True).bind(y=arrays["z"], z=arrays["q"]))
    graph.add(hawk.deploy(product, reverse=True).bind(a=arrays["a"], b=arrays["b"], c=arrays["c"]))
    return graph.build()


def _not_bitwise_step(bitwise: bool):
    """A copy of ``triple_square`` whose reverse states ``bitwise``."""

    @hawk.host_step
    def step(y, t: Mutable):
        t[...] = 3.0 * y * y

    step.reverse(triple_square_reverse, bitwise=bitwise)
    return step


@pytest.mark.parametrize("bitwise", [True, False])
def test_a_reverse_states_whether_it_is_bit_reproducible_and_only_the_gradients_through_it_follow(bitwise):
    arrays = {k: np.zeros(N) for k in "yzqc"} | {"x": X.copy(), "w": W.copy(), "a": X.copy(), "b": W.copy()}
    graph = tainted_chain(_not_bitwise_step(bitwise), arrays)
    graph()
    gradients = hawk.reverse(graph.record, {"square.z": np.ones(N), "product.c": np.ones(N)})
    np.testing.assert_allclose(gradients["x"], 36.0 * (W * X) ** 3 * W, rtol=1e-12)  # the closed form, either way
    np.testing.assert_allclose(gradients["a"], W, rtol=1e-12)
    report = gradients.report.bitwise
    assert {name: report[name] for name in "xwab"} == {"x": bitwise, "w": bitwise, "a": True, "b": True}


def test_a_strict_reverse_through_a_step_that_is_not_bit_reproducible_is_refused_naming_the_step():
    arrays = {k: np.zeros(N) for k in "yzqc"} | {"x": X.copy(), "w": W.copy(), "a": X.copy(), "b": W.copy()}
    graph = tainted_chain(_not_bitwise_step(False), arrays)
    graph()
    with pytest.raises(HawkError, match="not bit-reproducible"):
        hawk.reverse(graph.record, {"square.z": np.ones(N)}, strict=True)
