# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Members of a built graph: the launches of a parallel region, a step run before the launches, and the switching of one launch
between replays. Every value row is held against the same members run one by one. Rows that need a device carry the ``gpu``
marker; rows that need a library member that is not written yet say which."""

from __future__ import annotations

import numpy as np
import pytest

import hawk
from hawk import HawkError, Mutable, Scalar

N = 17
X = np.linspace(0.5, 2.5, N)
UNTOUCHED = -777.0


@hawk.kernel
def twice(x: Scalar, y: Mutable[Scalar]):
    y = x * 2.0


@hawk.kernel
def shift(x: Scalar, y: Mutable[Scalar]):
    y = x + 3.0


@hawk.host_step
def triple(x: Mutable):
    x *= 3.0


def two_members(outs, x, *, parallel: bool) -> hawk.Graph:
    """A built graph of ``twice`` then ``shift`` over ``x``, named ``a`` and ``b``, side by side when ``parallel``."""
    a, b = (
        hawk.deploy(kernel).bind(x=x, y=out)
        for kernel, out in ((twice, outs[0]), (shift, outs[1]))
    )
    graph = hawk.Graph()
    if parallel:
        with graph.parallel() as region:
            with region.branch() as branch:
                branch.add(a, name="a")
            with region.branch() as branch:
                branch.add(b, name="b")
    else:
        graph.add(a, name="a").add(b, name="b")
    return graph.build()


def test_a_launch_is_a_member_by_the_name_it_was_added_with(place):
    outs = [place.zeros(N), place.zeros(N)]
    graph = two_members(outs, place.array(X), parallel=False)
    labels = graph.node_labels()
    assert [labels[i] for i in graph.member_nodes("a")] == ["a"]
    assert [labels[i] for i in graph.member_nodes("b")] == ["b"]
    assert set(graph.member_nodes("a")).isdisjoint(graph.member_nodes("b"))


def test_a_graph_states_the_backend_it_runs_on_once_built_and_none_before():
    graph = hawk.Graph().add(hawk.deploy(twice).bind(x=X.copy(), y=np.zeros(N)))
    assert graph.backend is None
    graph.build()
    host_backend = hawk.backends.host().name  # the backend that serves host memory
    assert graph.backend == host_backend
    assert host_backend in hawk.backends.found()
    graph.close()
    assert graph.backend is None
    with pytest.raises(AttributeError):
        graph.backend = "other"


def test_a_member_nobody_named_is_refused_with_the_launches_listed(place):
    graph = two_members(
        [place.zeros(N), place.zeros(N)], place.array(X), parallel=False
    )
    with pytest.raises(
        HawkError, match=r"no launch is named 'c'; the launches are \['a', 'b'\]"
    ):
        graph.member_nodes("c")


def test_parallel_members_run_side_by_side_and_equal_the_one_by_one_loop(place):
    outs = [place.array(np.full(N, UNTOUCHED)), place.array(np.full(N, UNTOUCHED))]
    graph = two_members(outs, place.array(X), parallel=True)
    levels = [{graph.node_labels()[i] for i in level} for level in graph.schedule()]
    assert {"a", "b"} in levels
    labels = graph.node_labels()
    siblings = {labels.index("a"), labels.index("b")}
    assert not [edge for edge in graph.edges() if {edge.src, edge.dst} == siblings]
    graph.launch()
    graph.synchronize()
    np.testing.assert_array_equal(place.host(outs[0]), 2.0 * X)
    np.testing.assert_array_equal(place.host(outs[1]), X + 3.0)


def test_a_host_step_before_the_launch_is_a_node_of_the_graph_and_runs_first(place):
    x, y = place.array(X), place.zeros(N)
    graph = hawk.Graph().add(triple(x=x)).add(hawk.deploy(twice).bind(x=x, y=y)).build()
    graph.launch()
    graph.synchronize()
    np.testing.assert_allclose(place.host(y), 2.0 * 3.0 * X, rtol=1e-14)


@pytest.mark.gpu
def test_a_replay_waits_for_an_event_recorded_on_another_stream():
    cupy = pytest.importorskip("cupy")
    x, y = hawk.asarray(X, device="cuda"), hawk.asarray(np.zeros(N), device="cuda")
    graph = hawk.Graph().add(hawk.deploy(twice).bind(x=x, y=y)).build()
    seed = hawk.Event()
    with hawk.Stream(device="cuda:0"):
        seed.record()
    with hawk.Stream(device="cuda:0"):
        seed.wait()
        graph.launch()
    hawk.synchronize()
    cupy.testing.assert_allclose(cupy.from_dlpack(y), 2.0 * X, rtol=1e-14)


@pytest.mark.parametrize(
    "pattern", [(True, False), (False, True), (False, False), (True, True)]
)
def test_a_launch_switched_off_between_replays_leaves_its_outputs_alone_and_the_others_equal_the_plain_run(
    pattern,
):
    outs = [np.full(N, UNTOUCHED), np.full(N, UNTOUCHED)]
    graph = two_members(outs, X, parallel=True)
    assert graph.is_member_toggleable("a") and graph.is_member_toggleable("b")
    for member, on in zip("ab", pattern):
        graph.set_member_enabled(member, on)
    graph.launch()
    graph.synchronize()
    for out, expected, on in zip(outs, (2.0 * X, X + 3.0), pattern):
        np.testing.assert_array_equal(out, expected if on else np.full(N, UNTOUCHED))


def test_a_member_stays_switched_off_over_every_replay_until_it_is_switched_on_again():
    outs = [np.full(N, UNTOUCHED), np.full(N, UNTOUCHED)]
    graph = two_members(outs, X, parallel=True)
    assert graph.set_member_enabled("a", False) is graph
    for _ in range(2):
        graph.launch()
        graph.synchronize()
        np.testing.assert_array_equal(outs[0], np.full(N, UNTOUCHED))
        np.testing.assert_array_equal(outs[1], X + 3.0)
    graph.set_member_enabled("a", True).launch()
    graph.synchronize()
    np.testing.assert_array_equal(outs[0], 2.0 * X)


#: kernels named as keywords of C++ and CUDA, each a distinct multiple of ``X``
KEYWORD_KERNELS = {
    "double": (2.0, hawk.kernel(lambda x: x * 2.0, name="double", types=(Scalar,))),
    "int": (3.0, hawk.kernel(lambda x: x * 3.0, name="int", types=(Scalar,))),
    "class": (4.0, hawk.kernel(lambda x: x * 4.0, name="class", types=(Scalar,))),
    "template": (5.0, hawk.kernel(lambda x: x * 5.0, name="template", types=(Scalar,))),
}


@pytest.mark.gpu
@pytest.mark.parametrize("name", list(KEYWORD_KERNELS))
def test_a_kernel_named_as_a_keyword_of_the_device_language_runs_on_the_card(name):
    cupy = pytest.importorskip("cupy")
    factor, kernel = KEYWORD_KERNELS[name]
    x = hawk.asarray(X, device="cuda")
    y = hawk.deploy(kernel)(x=x)
    hawk.synchronize()
    cupy.testing.assert_allclose(cupy.from_dlpack(y), factor * X, rtol=1e-14)
