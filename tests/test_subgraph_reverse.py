# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The reverse of a graph another library captured, added with ``g.add(subgraph=..., vjp=..., value=, cotangent=, gradient=)``:
what the binding is asked, every refusal of the keywords at the add, and what the reverse of a recorded graph sees of the node.
The work of the reverse is the library's; a machine with no card checks hawk's half with the stand-in door of
``test_subgraph``, and the rows that replay a real reverse graph carry the ``gpu`` marker."""

from __future__ import annotations

import numpy as np
import pytest
from test_graph_mixed_memory import X
from test_subgraph import Owner, _Door, _graph, _launch

import hawk
from hawk import HawkError
from hawk.graph import _inputs, _planes_of

N = len(X)
VALUE, COTANGENT, GRADIENT = 1, 2, 3
READ, WRITE = 1, 2


@pytest.fixture
def door():
    """The stand-in device, whose graph keeps the calls of the binding it is asked for."""
    return _Door()


def _forward(**given):
    """``(y, u, z)``: a float array the subgraph reads, one it writes and an integer array it reads."""
    return {"y": X.copy(), "u": np.zeros(N), "z": np.zeros(N, dtype=np.int32), **given}


def _added(door, **keywords):
    """A graph holding one launch and a captured subgraph over ``y`` (read) and ``u`` (written); ``keywords`` go to the add."""
    arrays = _forward()
    graph = _graph(door, _launch(X.copy(), np.zeros(N)))
    graph.add(
        subgraph=Owner(500),
        reads={"y": arrays["y"]},
        writes={"u": arrays["u"]},
        name="damp",
        **keywords,
    )
    return graph, arrays


# -- what the binding is asked ------------------------------------------------------------------------------------------------- #
def test_the_reverse_graph_its_owner_and_the_role_buffers_reach_the_binding_as_the_specification_states(
    door,
):
    arrays, reverse = _forward(), Owner(900)
    seen, cotangent, gradient = np.zeros(N), np.zeros(N), np.zeros(N)
    graph = _graph(door, _launch(X.copy(), np.zeros(N)))
    graph.add(
        subgraph=Owner(500),
        reads={"y": arrays["y"]},
        writes={"u": arrays["u"]},
        name="damp",
        vjp=reverse,
        value={"y": seen},
        cotangent={"u": cotangent},
        gradient={"y": gradient},
    )
    graph.build()
    ((name, handle, planes, access, owner, keywords),) = door.asked
    store = graph._store
    assert (name, handle, access) == ("damp", 500, [READ, WRITE])
    assert keywords["vjp"] == 900 and keywords["vjp_owner"] is reverse
    assert keywords["vjp_planes"] == [
        store.plane(b) for b in (seen, cotangent, gradient)
    ]
    assert keywords["vjp_of"] == [0, 1, 0]
    assert keywords["vjp_role"] == [VALUE, COTANGENT, GRADIENT]
    assert keywords["flags"] == 1


def test_a_value_buffer_may_be_its_own_read_only_array(door):
    arrays = _forward()
    graph = _graph(door, _launch(X.copy(), np.zeros(N)))
    graph.add(
        subgraph=Owner(500),
        reads={"y": arrays["y"]},
        writes={"u": arrays["u"]},
        vjp=Owner(900),
        value={"y": arrays["y"]},
    )
    graph.build()
    assert door.asked[-1][5]["vjp_role"] == [VALUE]


def test_a_subgraph_held_constant_is_recorded_with_the_constant_flag_and_no_reverse(
    door,
):
    arrays = _forward()
    graph = _graph(door, _launch(X.copy(), np.zeros(N)))
    graph.add(subgraph=Owner(500), reads={"y": arrays["y"]}, name="step", grad=False)
    graph.build()
    assert door.asked[0][5] == {"flags": 2}


def test_a_subgraph_with_no_reverse_is_recorded_with_none(door):
    graph, _ = _added(door)
    graph.build()
    assert door.asked[0][5] == {}


def test_a_branch_takes_the_reverse_keywords_too(door):
    arrays, reverse = _forward(), Owner(900)
    graph = _graph(door)
    with graph.parallel() as fork, fork.branch() as branch:
        branch.add(_launch(X.copy(), np.zeros(N)))
        branch.add(
            subgraph=Owner(500),
            reads={"y": arrays["y"]},
            vjp=reverse,
            gradient={"y": np.zeros(N)},
        )
    graph.build()
    assert door.asked[0][5]["vjp_role"] == [GRADIENT]


def test_an_owner_of_the_reverse_that_holds_another_graph_at_the_launch_is_refused_naming_the_node(
    door,
):
    reverse = Owner(900)
    graph, _ = _added(door, vjp=reverse, gradient={"y": np.zeros(N)})
    graph.build()
    reverse.handle = 901
    with pytest.raises(HawkError) as refusal:
        graph.launch()
    assert str(refusal.value) == (
        "Graph.launch: the graph the owner of 'the reverse of damp' holds changed since it was added (reset or captured again); "
        "build the hawk graph again"
    )


# -- refusal 8, in the order of the specification ------------------------------------------------------------------------------ #
def _refused(door, sentence, **keywords):
    with pytest.raises(HawkError) as refusal:
        _added(door, **keywords)
    assert str(refusal.value) == sentence


@pytest.mark.parametrize("role", ["value", "cotangent", "gradient"])
def test_buffers_without_a_reverse_graph_are_refused(door, role):
    _refused(
        door,
        "Graph.add: value=, cotangent= and gradient= name the buffers of vjp=; give vjp=",
        **{role: {"y": np.zeros(N)}},
    )


@pytest.mark.parametrize("given", ["hawk_graph", "pipeline", "handle", "object"])
def test_a_reverse_that_is_not_a_graph_another_library_captured_is_refused(door, given):
    reverse = {
        "hawk_graph": hawk.Graph().add(_launch(X.copy(), np.zeros(N))).build(),
        "pipeline": hawk.GraphPipeline(),
        "handle": 900,
        "object": object(),
    }[given]
    _refused(
        door,
        "Graph.add: vjp= takes the reverse graph another library captured",
        vjp=reverse,
    )


def test_a_reverse_graph_that_holds_nothing_is_refused_naming_the_type(door):
    _refused(
        door,
        "Graph.add: the Owner holds no captured graph; capture it first (torch: CUDAGraph(keep_graph=True))",
        vjp=Owner(0),
    )


def test_a_reverse_graph_with_grad_false_is_refused(door):
    with pytest.raises(HawkError) as refusal:
        _graph(door).add(
            subgraph=Owner(),
            reads={"y": X.copy()},
            grad=False,
            vjp=Owner(900),
        )
    assert (
        str(refusal.value)
        == "Graph.add: grad=False holds the subgraph constant; it takes no vjp="
    )


@pytest.mark.parametrize(
    "keywords, why",
    [
        ({"value": {"u": np.zeros(N)}}, "not a name of reads=; they are ['y']"),
        ({"cotangent": {"y": np.zeros(N)}}, "not a name of writes=; they are ['u']"),
        ({"gradient": {"u": np.zeros(N)}}, "not a name of reads=; they are ['y']"),
    ],
    ids=["value", "cotangent", "gradient"],
)
def test_a_role_name_the_forward_lacks_is_refused_naming_the_names(door, keywords, why):
    (role,) = keywords
    (key,) = keywords[role]
    _refused(
        door,
        f"Graph.add: subgraph 'damp' {role} {key!r}: {why}",
        vjp=Owner(900),
        **keywords,
    )


@pytest.mark.parametrize("role, side", [("cotangent", "writes"), ("gradient", "reads")])
def test_a_buffer_for_an_integer_array_has_no_gradient_and_is_refused(door, role, side):
    arrays = _forward()
    declared = {side: {"z": arrays["z"]}}
    with pytest.raises(HawkError) as refusal:
        _graph(door).add(
            subgraph=Owner(),
            name="damp",
            vjp=Owner(900),
            **{role: {"z": np.zeros(N)}},
            **declared,
        )
    assert str(refusal.value) == (
        f"Graph.add: subgraph 'damp' {role} 'z': the array is not a float array, so it has no gradient"
    )


def test_a_buffer_that_is_not_an_array_is_refused(door):
    _refused(
        door,
        "Graph.add: subgraph 'damp' gradient 'y': the buffer is a int, not an array",
        vjp=Owner(900),
        gradient={"y": 3},
    )


def test_a_buffer_that_is_a_forward_array_is_refused(door):
    arrays = _forward()
    for role, key in (("cotangent", "u"), ("gradient", "y")):
        graph = _graph(door)
        keywords = {"reads": {"y": arrays["y"]}, "writes": {"u": arrays["u"]}}
        with pytest.raises(
            HawkError,
            match=rf"subgraph 'graph' {role} '{key}': the buffer is an array the subgraph declares",
        ):
            graph.add(
                subgraph=Owner(),
                vjp=Owner(900),
                **keywords,
                **{role: {key: arrays[key]}},
            )


def test_a_value_buffer_that_is_a_written_array_is_refused_even_when_it_is_its_own(
    door,
):
    arrays = _forward()
    with pytest.raises(
        HawkError, match=r"value 'y': the buffer is an array the subgraph declares"
    ):
        _graph(door).add(
            subgraph=Owner(),
            reads={"y": arrays["y"]},
            writes={"y": arrays["y"]},
            vjp=Owner(900),
            value={"y": arrays["y"]},
        )


def test_a_buffer_that_is_another_array_of_the_graph_is_refused(door):
    other = np.zeros(N)
    graph = _graph(door, _launch(X.copy(), other))
    with pytest.raises(
        HawkError, match=r"gradient 'y': the buffer is an array of the graph"
    ):
        graph.add(
            subgraph=Owner(),
            reads={"y": X.copy()},
            vjp=Owner(900),
            gradient={"y": other},
        )


def test_a_value_buffer_that_is_its_array_is_refused_when_a_later_node_writes_it(door):
    y = X.copy()
    graph = _graph(door)
    graph.add(
        subgraph=Owner(), reads={"y": y}, vjp=Owner(900), value={"y": y}, name="damp"
    )
    graph.add(_launch(X.copy(), y))
    with pytest.raises(HawkError) as refusal:
        graph.build()
    assert str(refusal.value) == (
        "Graph.build: subgraph 'damp' value 'y': a later node writes the array the buffer is; give the reverse a buffer of its own"
    )


@pytest.mark.parametrize(
    "keywords", [{"vjp": Owner(900)}, {"gradient": {"y": X}}, {"value": {"y": X}}]
)
def test_a_hawk_subgraph_states_its_own_reverse_so_the_keywords_are_refused(
    door, keywords
):
    inner = hawk.Graph().add(_launch(X.copy(), np.zeros(N))).build()
    with pytest.raises(HawkError) as refusal:
        _graph(door).add(subgraph=inner, **keywords)
    assert (
        str(refusal.value)
        == "Graph.add: a hawk subgraph states its own arrays and reverse; give subgraph=graph alone"
    )


# -- what the reverse of a recorded graph sees of the node ---------------------------------------------------------------------- #
def test_the_arrays_of_a_subgraph_are_arrays_of_the_graph_by_name_and_its_gradient_arrays_are_inputs(
    door,
):
    arrays = _forward()
    graph = hawk.Graph()
    graph._store_over(door)
    graph.add(_launch(X.copy(), np.zeros(N)))
    graph.add(
        subgraph=Owner(500),
        reads={"y": arrays["y"], "w": np.ones(N)},
        writes={"u": arrays["u"]},
        name="damp",
        vjp=Owner(900),
        cotangent={"u": np.zeros(N)},
        gradient={"y": np.zeros(N)},
    )
    graph.build()
    planes, _ = _planes_of(graph)
    assert [(p.label, p.name) for p in planes if p.label == "damp"] == [
        ("damp", "y"),
        ("damp", "w"),
        ("damp", "u"),
    ]
    inputs, written = _inputs(graph, planes)
    assert [p.name for p in inputs.values() if p.label == "damp"] == ["y"]
    assert "u" in {p.name for p in written.values()}


def test_a_subgraph_with_no_reverse_has_no_input_and_still_writes(door):
    graph = hawk.Graph()
    graph._store_over(door)
    graph.add(_launch(X.copy(), np.zeros(N)))
    graph.add(
        subgraph=Owner(500),
        reads={"y": X.copy()},
        writes={"u": np.zeros(N)},
        name="damp",
    )
    graph.build()
    planes, _ = _planes_of(graph)
    inputs, written = _inputs(graph, planes)
    assert not [p for p in inputs.values() if p.label == "damp"]
    assert "u" in {p.name for p in written.values()}


# -- rows that need a card: not run on a machine with none ---------------------------------------------------------------------- #
@pytest.mark.gpu
def test_hawk_reverse_through_a_captured_reverse_equals_the_host_step_route_and_the_closed_form():
    wp = pytest.importorskip("warp")
    wp.init()
    n = 16

    @wp.kernel
    def square(y: wp.array(dtype=wp.float64), u: wp.array(dtype=wp.float64)):
        i = wp.tid()
        u[i] = y[i] * y[i]

    def captured():
        y = wp.array(
            np.linspace(0.5, 2.0, n),
            dtype=wp.float64,
            device="cuda:0",
            requires_grad=True,
        )
        u = wp.zeros(n, dtype=wp.float64, device="cuda:0", requires_grad=True)
        tape = wp.Tape()
        with tape:
            wp.launch(square, dim=n, inputs=[y, u], device="cuda:0")
        with wp.ScopedCapture(device="cuda:0") as forward:
            wp.launch(square, dim=n, inputs=[y, u], device="cuda:0")
        with wp.ScopedCapture(device="cuda:0") as backward:
            tape.zero()
            tape.backward(grads={u: u.grad})
        return y, u, forward.graph, backward.graph

    y, u, forward, backward = captured()
    graph = hawk.Graph(record=True)
    graph.add(
        subgraph=forward,
        reads={"y": y},
        writes={"u": u},
        vjp=backward,
        cotangent={"u": u.grad},
        gradient={"y": y.grad},
    )
    graph.build()
    for scale in (1.0, 2.0, -0.5):
        y.assign(scale * np.linspace(0.5, 2.0, n))
        graph.launch()
        graph.synchronize()
        seed = np.full(n, 3.0)
        gradients = hawk.reverse(graph.record, {"u": seed})
        np.testing.assert_allclose(
            gradients["y"].numpy(), 2.0 * seed * y.numpy(), rtol=1e-12
        )


@pytest.mark.gpu
def test_a_subgraph_with_no_reverse_is_refused_by_the_library_only_when_a_gradient_flows_through_it():
    wp = pytest.importorskip("warp")
    wp.init()

    @wp.kernel
    def twice(y: wp.array(dtype=wp.float64), u: wp.array(dtype=wp.float64)):
        i = wp.tid()
        u[i] = wp.float64(2.0) * y[i]

    y, u = (wp.ones(8, dtype=wp.float64, device="cuda:0") for _ in range(2))
    with wp.ScopedCapture(device="cuda:0") as capture:
        wp.launch(twice, dim=8, inputs=[y, u], device="cuda:0")
    graph = hawk.Graph(record=True)
    graph.add(subgraph=capture.graph, reads={"y": y}, writes={"u": u}, name="twice")
    graph.build()
    graph.launch()
    graph.synchronize()
    with pytest.raises(
        HawkError,
        match=r"a gradient flows through child graph 'twice'.*which has no vjp",
    ):
        hawk.reverse(graph.record, {"u": np.ones(8)})
