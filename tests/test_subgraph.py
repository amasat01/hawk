# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``g.add(subgraph=...)``: one form for a graph hawk built and for a graph another library captured, and no launch while a stream
capture is open.

A machine with no card proves what hawk owns with stand-ins: owner objects that read a graph handle, the stand-in device of
``test_graph_mixed_memory`` with a door that records what the binding would be asked, and array libraries put into
``sys.modules`` that answer whether their current stream captures. What needs a card (a real captured graph replayed inside a
hawk graph, a capture another library really opened) carries the ``gpu`` marker."""

from __future__ import annotations

import contextlib
import ctypes
import sys
import types

import numpy as np
import pytest
from test_graph_mixed_memory import TWICE, X, _StandInDevice

import hawk
from hawk import HawkError
from hawk.runtime import PlaneStore, _through_door

N = len(X)
READ, WRITE = 1, 2

#: every call of a door that queues device work through ``_through_door``, spelled by its name
QUEUING = (
    "launch",
    "launch_block",
    "clear",
    "set_count",
    "copy",
    "compact",
    "scan",
    "reduce",
    "reorder",
    "order_by_key",
    "fft_run",
    "gemm_run",
    "run",
    "run_events",
    "reverse",
    "graph_reverse",
)

#: refusal 12, with the library that answered
CAPTURE_OPEN = (
    "hawk: a stream capture is open{who}, and work hawk queued now would run outside it or end it; nothing is launched while "
    "a capture is open: end the capture first, or add g.driver_graph() to it as a child graph"
)


# -- stand-ins ----------------------------------------------------------------------------------------------------------------- #
class Owner:
    """An object that owns a captured graph and says its handle: any object with ``raw_cuda_graph()``."""

    def __init__(self, handle=1000):
        self.handle = handle

    def raw_cuda_graph(self):
        if isinstance(self.handle, Exception):
            raise self.handle
        return self.handle


class PointerOwner:
    """An owner whose ``.graph`` is a ctypes pointer, as Warp's is."""

    __module__ = "warp.context"

    def __init__(self, handle):
        self.graph = ctypes.c_void_p(handle)


class IntegerOwner:
    """An owner whose ``.graph`` is an integer."""

    __module__ = "warp.context"

    def __init__(self, handle):
        self.graph = handle


class Graph:
    """Named and placed as Warp's ``wp.Graph`` is, so that hawk reads it as Warp's."""

    __module__ = "warp.context"

    def __init__(self, handle):
        self.graph = handle


class _Door:
    """The device stand-in with a door that states it has no recording of its own and keeps what ``record_child_graph`` is
    asked, as the binding's method will be."""

    def __init__(self):
        self.device = _StandInDevice()
        self.asked = []

    def __getattr__(self, name):
        return getattr(self.device, name)

    recording = False

    def ctx_info(self):
        return self.device.ctx_info()

    def record_child_graph(self, name, graph, planes, access, owner, **keywords):
        self.asked.append((name, graph, list(planes), list(access), owner, keywords))


@pytest.fixture
def door():
    """The stand-in device, whose graph keeps the calls of the binding it is asked for."""
    return _Door()


def _graph(door, *items) -> hawk.Graph:
    """A graph that runs on the stand-in, holding ``items``."""
    graph = hawk.Graph()
    graph._store_over(door)
    for item in items:
        graph.add(item)
    return graph


@hawk.kernel
def ramp(
    rate: hawk.Scalar,
    goal: hawk.Param,
    terminated: hawk.Terminated,
    x: hawk.Mutable[hawk.Scalar],
):
    xn = x + rate
    x = xn
    terminated = xn >= goal


def _launch(x, y):
    """One bound plan over host arrays: the node that makes a recording with something in it."""
    return TWICE.bind(x=x, y=y)


class _Library:
    """An array library's answer to ``is the current stream capturing``: ``answer`` is a bool, or an exception it raises."""

    def __init__(self, answer):
        self.answer = answer

    def __call__(self):
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def _torch(answer, initialised=True):
    return types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_initialized=lambda: initialised,
            is_current_stream_capturing=_Library(answer),
        )
    )


def _cupy(answer):
    stream = types.SimpleNamespace(is_capturing=_Library(answer))
    return types.SimpleNamespace(
        cuda=types.SimpleNamespace(get_current_stream=lambda: stream)
    )


def _warp(answer, initialised=True, version="1.20.1"):
    cards = []

    def get_cuda_device(ordinal=None):
        cards.append(ordinal)
        return types.SimpleNamespace(is_capturing=answer)

    context = types.SimpleNamespace(runtime=object() if initialised else None)
    return types.SimpleNamespace(
        __version__=version,
        _src=types.SimpleNamespace(context=context),
        get_cuda_device=get_cuda_device,
        asked_cards=cards,
    )


class _Queue:
    """A door that states a stream and queues, by name, every call of ``QUEUING`` it is given."""

    def __init__(self, stream=7, recording=False, card=0):
        self._stream, self.recording, self._card = stream, recording, card
        self.queued = []

    def ctx_info(self):
        return {"stream": self._stream, "device": self._card}

    def sync(self):
        self.queued.append("sync")


def _queues(name):
    def call(self, *arguments):
        self.queued.append(name)
        return name

    call.__name__ = name
    return call


for _name in QUEUING:
    setattr(_Queue, _name, _queues(_name))


@pytest.fixture
def libraries(monkeypatch):
    """Put stand-in libraries into ``sys.modules`` for the row; the real ones, loaded or not, are put back after it."""
    for name in ("torch", "cupy", "warp"):
        monkeypatch.delitem(sys.modules, name, raising=False)

    def put(**modules):
        for name, module in modules.items():
            monkeypatch.setitem(sys.modules, name, module)

    return put


# -- the form: a hawk graph ---------------------------------------------------------------------------------------------------- #
def test_a_built_hawk_graph_given_as_subgraph_records_what_the_positional_form_records(
    door,
):
    x, y, w = X.copy(), np.zeros(N), np.zeros(N)
    inner = hawk.Graph().add(_launch(x, y)).build()
    after = _launch(y, w)
    positional = _graph(door).add(inner).add(after)
    named = _graph(door).add(subgraph=inner).add(after)
    assert named._items == positional._items
    positional.build()
    named.build()
    assert named.node_kinds() == positional.node_kinds() == ["launch", "launch"]
    assert named.edges() == positional.edges()


def test_a_branch_takes_a_hawk_subgraph_by_the_same_keyword(door):
    x, y = X.copy(), np.zeros(N)
    inner = hawk.Graph().add(_launch(x, y)).build()
    positional, named = _graph(door), _graph(door)
    for graph, form in (
        (positional, lambda b: b.add(inner)),
        (named, lambda b: b.add(subgraph=inner)),
    ):
        with graph.parallel() as fork, fork.branch() as branch:
            form(branch)
    assert named._items == positional._items


def test_a_builder_records_a_hawk_subgraph_given_by_keyword_where_it_stands(door):
    x, y, w = X.copy(), np.zeros(N), np.zeros(N)
    inner = hawk.Graph().add(_launch(x, y)).build()

    @hawk.Graph.builder
    def program(flag):
        g = hawk.Graph()
        g._store_over(door)
        if flag:
            g.add(subgraph=inner)
        return g

    graph = program(np.array([1], dtype=np.uint32))
    (condition,) = graph._items
    assert condition.arms == [inner._items]


class _Elsewhere:
    """An array of another device's memory that exports DLPack, for a declaration in two places."""

    def __dlpack__(self, *, stream=None, **kwargs):
        return np.zeros(N).__dlpack__()

    def __dlpack_device__(self):
        return (2, 0)


# -- the refusals, in the order of the specification --------------------------------------------------------------------------- #
def test_a_foreign_owner_given_as_the_step_is_refused_naming_the_subgraph_form(door):
    sentence = (
        "Graph.add: a graph another library captured is added as a subgraph with the arrays it reads and writes: "
        "g.add(subgraph=graph, reads={name: array}, writes={name: array})"
    )
    graph = _graph(door)
    for step in (Owner(), [_launch(X.copy(), np.zeros(N)), Owner()], Graph(5)):
        with pytest.raises(HawkError) as refusal:
            graph.add(step)
        assert str(refusal.value) == sentence


def test_a_step_and_a_subgraph_together_or_neither_is_refused(door):
    inner = hawk.Graph().add(_launch(X.copy(), np.zeros(N))).build()
    for call in (lambda g: g.add(), lambda g: g.add(inner, subgraph=inner)):
        with pytest.raises(HawkError) as refusal:
            call(_graph(door))
        assert str(refusal.value) == "Graph.add: give one step or one subgraph="


def test_reads_or_writes_given_with_a_step_are_refused_rather_than_ignored(door):
    graph = _graph(door)
    for keywords in (
        {"reads": {"x": X.copy()}},
        {"writes": {"y": np.zeros(N)}},
        {"vjp": Owner()},
    ):
        with pytest.raises(HawkError) as refusal:
            graph.add(_launch(X.copy(), np.zeros(N)), **keywords)
        assert str(refusal.value) == (
            "Graph.add: reads=, writes=, vjp=, value=, cotangent= and gradient= belong to subgraph=; a step states its own "
            "arrays and reverse"
        )
    assert graph._items == []


def test_a_handle_given_as_subgraph_is_refused_naming_the_owner(door):
    with pytest.raises(HawkError) as refusal:
        _graph(door).add(subgraph=1000, reads={"y": X.copy()})
    assert str(refusal.value) == (
        "Graph.add: subgraph= takes the object that owns the captured graph (a wp.Graph, a torch CUDAGraph made with "
        "keep_graph=True), not its handle: hawk keeps that object alive while the graph holds it; the arrays its kernels use "
        "and you do not declare stay yours to keep alive"
    )


def test_a_driver_graph_a_pipeline_a_runner_or_a_table_given_as_subgraph_is_refused_by_type(
    door,
):
    x, y = X.copy(), np.zeros(N)
    built = hawk.Graph().add(_launch(x, y)).build()
    runner = hawk.until_done(
        ramp, max_steps=4, rate=np.linspace(0.2, 1.0, N), goal=3.0, x=np.zeros(N)
    )
    for given in (
        hawk.graph.DriverGraph(built, 5),
        hawk.GraphPipeline(),
        runner,
        hawk.graph.HostTable(built, 5),
    ):
        with pytest.raises(HawkError) as refusal:
            _graph(door).add(subgraph=given)
        assert str(refusal.value) == (
            "Graph.add: subgraph= takes a built hawk.Graph or a graph another library captured; got "
            f"{type(given).__name__}"
        )


def test_an_unbuilt_hawk_graph_given_as_subgraph_is_refused_as_a_step_is(door):
    with pytest.raises(HawkError, match="a graph added as a step is built first"):
        _graph(door).add(subgraph=hawk.Graph())


def test_an_object_no_reader_applies_to_is_refused_naming_the_readers(door):
    with pytest.raises(HawkError) as refusal:
        _graph(door).add(subgraph=object(), reads={"y": X.copy()})
    assert str(refusal.value) == (
        "Graph.add: subgraph= takes a hawk.Graph, a wp.Graph, a torch CUDAGraph (keep_graph=True), or an object whose "
        "raw_cuda_graph() returns its driver graph handle; got object"
    )


def test_warp_older_than_the_floor_is_refused_by_version(libraries, door):
    libraries(warp=_warp(False, version="1.19.2"))
    with pytest.raises(HawkError) as refusal:
        _graph(door).add(subgraph=Graph(5), reads={"y": X.copy()})
    assert (
        str(refusal.value)
        == "Graph.add: Warp 1.19.2 is older than 1.20.1, whose wp.Graph.graph is the captured graph"
    )


@pytest.mark.parametrize(
    "handle", [0, None, RuntimeError("freed")], ids=["zero", "none", "raises"]
)
def test_an_owner_that_holds_no_captured_graph_is_refused_by_type(door, handle):
    with pytest.raises(HawkError) as refusal:
        _graph(door).add(subgraph=Owner(handle), reads={"y": X.copy()})
    assert str(refusal.value) == (
        "Graph.add: the Owner holds no captured graph; capture it first (torch: CUDAGraph(keep_graph=True))"
    )


@pytest.mark.parametrize(
    "keywords",
    [
        {"reads": {"x": X}},
        {"writes": {"x": X}},
        {"reads": {"x": X}, "writes": {"y": X}},
    ],
)
def test_a_hawk_subgraph_states_its_own_arrays_so_reads_and_writes_are_refused(
    door, keywords
):
    inner = hawk.Graph().add(_launch(X.copy(), np.zeros(N))).build()
    with pytest.raises(HawkError) as refusal:
        _graph(door).add(subgraph=inner, **keywords)
    assert str(refusal.value) == (
        "Graph.add: a hawk subgraph states its own arrays and reverse; give subgraph=graph alone"
    )


DECLARATION = "Graph.add: subgraph 'graph' of another library declares the arrays its captured kernels read and write: reads={name: array}, writes={name: array}"


@pytest.mark.parametrize(
    "keywords",
    [{}, {"reads": {}}, {"reads": {}, "writes": {}}],
    ids=["none", "empty_reads", "both_empty"],
)
def test_a_foreign_subgraph_with_nothing_declared_is_refused(door, keywords):
    with pytest.raises(HawkError) as refusal:
        _graph(door).add(subgraph=Owner(), **keywords)
    assert str(refusal.value) == DECLARATION


@pytest.mark.parametrize(
    "declared, sentence",
    [
        (
            {"reads": [X.copy()]},
            "Graph.add: reads= and writes= are {name: array} dicts, got list",
        ),
        (
            {"reads": {"a": 3}},
            "Graph.add: subgraph 'graph': 'a' must be an array (anything that exports DLPack), got int",
        ),
        (
            {"reads": {"a": np.zeros((4, 4))[:, ::2]}},
            "Graph.add: subgraph 'graph': 'a' is a strided array; declare the contiguous array the captured kernels use",
        ),
    ],
    ids=["not_a_dict", "no_dlpack", "strided"],
)
def test_a_declaration_that_is_not_contiguous_arrays_by_name_is_refused(
    door, declared, sentence
):
    with pytest.raises(HawkError) as refusal:
        _graph(door).add(subgraph=Owner(), **declared)
    assert str(refusal.value) == sentence


def test_one_name_for_two_arrays_is_refused(door):
    with pytest.raises(HawkError) as refusal:
        _graph(door).add(
            subgraph=Owner(), reads={"a": X.copy()}, writes={"a": np.zeros(N)}
        )
    assert str(refusal.value) == (
        "Graph.add: subgraph 'graph' declares 'a' as two different arrays; a name is one array"
    )


def test_arrays_in_two_places_are_refused_by_the_places_sentence(door):
    with pytest.raises(
        HawkError,
        match=r"Graph\.add: the arrays of one launch live in one place; .*put a hawk\.copy before",
    ):
        _graph(door).add(
            subgraph=Owner(), reads={"a": X.copy()}, writes={"b": _Elsewhere()}
        )


# -- what the binding is asked ------------------------------------------------------------------------------------------------- #
def test_a_foreign_subgraph_is_one_child_node_over_the_declared_planes_with_their_access(
    door,
):
    y, u, z = X.copy(), np.zeros(N), np.zeros(N)
    owner = Owner(1234)
    graph = _graph(door)
    graph.add(_launch(y, u))
    graph.add(
        subgraph=owner, reads={"y": y, "z": z}, writes={"u": u, "z": z}, name="damp"
    )
    graph.build()
    ((name, handle, planes, access, held, keywords),) = door.asked
    store = graph._store
    assert (name, handle, held, keywords) == ("damp", 1234, owner, {})
    assert planes == [store.plane(y), store.plane(z), store.plane(u)]
    assert access == [READ, READ | WRITE, WRITE]


def test_the_node_is_named_graph_unless_the_caller_names_it(door):
    graph = _graph(door, _launch(X.copy(), np.zeros(N)))
    graph.add(subgraph=Owner(), reads={"y": X.copy()})
    graph.build()
    assert door.asked[0][0] == "graph"


@pytest.mark.parametrize(
    "owner",
    [PointerOwner(77), IntegerOwner(77), Graph(77)],
    ids=["pointer", "integer", "warp"],
)
def test_the_handle_is_read_from_raw_cuda_graph_else_the_graph_member(
    door, libraries, owner
):
    libraries(warp=_warp(False))
    graph = _graph(door, _launch(X.copy(), np.zeros(N)))
    graph.add(subgraph=owner, writes={"u": np.zeros(N)})
    graph.build()
    assert door.asked[0][1] == 77


def test_a_branch_and_a_builder_record_a_foreign_subgraph_by_the_same_keyword(door):
    y, u = X.copy(), np.zeros(N)
    owner = Owner()

    @hawk.Graph.builder
    def program(y, u):
        g = hawk.Graph()
        g._store_over(door)
        _launch(y, u)
        with g.parallel() as fork:
            with fork.branch() as branch:
                branch.add(_launch(np.zeros(N), np.zeros(N)))
                branch.add(
                    subgraph=owner, reads={"y": y}, writes={"u": u}, name="in_branch"
                )
        g.add(subgraph=owner, reads={"y": y}, name="in_builder")
        return g

    program(y, u)
    assert [call[0] for call in door.asked] == ["in_branch", "in_builder"]


def test_an_owner_that_gives_another_handle_at_the_record_is_refused_naming_the_node(
    door,
):
    owner = Owner(10)
    graph = _graph(door, _launch(X.copy(), np.zeros(N)))
    graph.add(subgraph=owner, reads={"y": X.copy()}, name="damp")
    owner.handle = 11
    with pytest.raises(HawkError) as refusal:
        graph.build()
    assert str(refusal.value) == (
        "Graph.launch: the graph the owner of 'damp' holds changed since it was added (reset or captured again); build the hawk "
        "graph again"
    )
    assert door.asked == []


def test_an_owner_reset_after_the_build_is_refused_at_every_launch(door):
    owner = Owner(10)
    graph = _graph(door, _launch(X.copy(), np.zeros(N)))
    graph.add(subgraph=owner, reads={"y": X.copy()}, name="damp")
    graph.build()
    owner.handle = RuntimeError("reset")
    with pytest.raises(
        HawkError,
        match=r"Graph\.launch: the graph the owner of 'damp' holds changed since it was added",
    ):
        graph.launch()


def test_binding_an_array_a_foreign_subgraph_declares_is_refused_by_name(door):
    owner = Owner()

    @hawk.Graph.builder
    def program(y, u):
        g = hawk.Graph()
        g._store_over(door)
        g.add(subgraph=owner, reads={"y": y}, writes={"u": u}, name="damp")
        _launch(y, u)
        return g

    graph = program(X.copy(), np.zeros(N))
    with pytest.raises(HawkError) as refusal:
        graph.bind(y=X.copy())
    assert str(refusal.value) == (
        "Graph.bind: 'y' is an array of subgraph 'damp', whose captured kernels keep the array they were captured with; capture "
        "again and build the graph again"
    )


def test_a_tangent_through_a_foreign_subgraph_is_refused_by_name(door):
    owner = Owner()

    @hawk.Graph.builder
    def program(y, u):
        g = hawk.Graph()
        g._store_over(door)
        g.add(subgraph=owner, reads={"y": y}, writes={"u": u}, name="damp")
        return g

    with pytest.raises(HawkError) as refusal:
        hawk.diff.jvp(program)(X.copy(), np.zeros(N), tangents={"y": np.ones(N)})
    assert (
        str(refusal.value)
        == "hawk.diff.jvp: subgraph 'damp' of another library has no tangent; write it as a kernel"
    )


# -- no launch while a capture is open ----------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", QUEUING)
@pytest.mark.parametrize(
    "library, who",
    [("torch", "torch"), ("cupy", "CuPy"), ("warp", "Warp")],
)
def test_a_queuing_call_is_refused_while_a_loaded_library_captures(
    libraries, name, library, who
):
    modules = {"torch": _torch(True), "cupy": _cupy(True), "warp": _warp(True)}
    libraries(**{library: modules[library]})
    queue = _Queue()
    with pytest.raises(HawkError) as refusal:
        _through_door(getattr(queue, name), 1, 2)
    assert str(refusal.value) == CAPTURE_OPEN.format(who=f" ({who})")
    assert queue.queued == []


@pytest.mark.parametrize("name", QUEUING)
def test_a_queuing_call_runs_when_no_loaded_library_captures(libraries, name):
    libraries(torch=_torch(False), cupy=_cupy(False), warp=_warp(False))
    queue = _Queue()
    assert _through_door(getattr(queue, name), 1, 2) == name and queue.queued == [name]


def test_a_call_that_queues_nothing_is_never_refused(libraries):
    libraries(torch=_torch(True))
    queue = _Queue()
    _through_door(queue.sync)
    assert queue.queued == ["sync"]


@pytest.mark.parametrize(
    "queue", [_Queue(stream=-1), _Queue(recording=True)], ids=["no_stream", "recording"]
)
def test_a_door_with_no_stream_or_with_a_recording_of_its_own_is_not_asked(
    libraries, queue
):
    libraries(torch=_torch(True), cupy=_cupy(True), warp=_warp(True))
    _through_door(queue.launch, 1)
    assert queue.queued == ["launch"]


def test_a_torch_query_that_raises_906_is_a_capture_of_nobody_named(libraries):
    libraries(
        torch=_torch(
            RuntimeError(
                "operation not permitted when stream is capturing (cudaErrorStreamCaptureImplicit=906)"
            )
        )
    )
    with pytest.raises(HawkError) as refusal:
        _through_door(_Queue().launch, 1)
    assert str(refusal.value) == CAPTURE_OPEN.format(who="")


@pytest.mark.parametrize(
    "module",
    [
        _torch(RuntimeError("CUDA error: out of memory")),
        _torch(True, initialised=False),
        types.SimpleNamespace(cuda=types.SimpleNamespace(is_initialized=lambda: True)),
        types.SimpleNamespace(),
    ],
    ids=["other_error", "not_initialised", "missing_query", "missing_namespace"],
)
def test_torch_is_not_answered_when_it_raises_otherwise_is_not_initialised_or_lacks_the_query(
    libraries, module
):
    libraries(torch=module)
    queue = _Queue()
    _through_door(queue.launch, 1)
    assert queue.queued == ["launch"]


def test_a_torch_not_initialised_is_not_asked_whether_it_captures(libraries):
    asked = []
    module = _torch(True, initialised=False)
    module.cuda.is_current_stream_capturing = lambda: asked.append(1) or True
    libraries(torch=module)
    _through_door(_Queue().launch, 1)
    assert asked == []


def test_the_library_that_says_it_captures_is_named_though_another_asked_first_raises_906(
    libraries,
):
    """CuPy holds a blocking capture and torch, asked first, only runs into it."""
    libraries(
        torch=_torch(RuntimeError("cudaErrorStreamCaptureImplicit: 906")),
        cupy=_cupy(True),
    )
    with pytest.raises(HawkError) as refusal:
        _through_door(_Queue().launch, 1)
    assert str(refusal.value) == CAPTURE_OPEN.format(who=" (CuPy)")


def test_cupy_that_raises_906_counts_as_capturing_and_any_other_error_does_not(
    libraries,
):
    libraries(cupy=_cupy(RuntimeError("cudaErrorStreamCaptureImplicit: 906")))
    with pytest.raises(HawkError, match="a stream capture is open, and work"):
        _through_door(_Queue().launch, 1)
    libraries(cupy=_cupy(RuntimeError("driver not found")))
    _through_door(_Queue().launch, 1)


def test_warp_is_asked_on_the_card_of_the_call_and_only_once_its_runtime_is_initialised(
    libraries,
):
    uninitialised = _warp(True, initialised=False)
    libraries(warp=uninitialised)
    _through_door(_Queue(card=1).launch, 1)
    assert uninitialised.asked_cards == []
    initialised = _warp(False)
    libraries(warp=initialised)
    _through_door(_Queue(card=1).launch, 1)
    assert initialised.asked_cards == [1]


def test_no_library_is_imported_to_ask_the_question(libraries):
    _through_door(_Queue().launch, 1)
    assert not {"torch", "cupy", "warp"} & set(sys.modules)


# -- every path that queues, through hawk's own objects ------------------------------------------------------------------------ #
def test_an_eager_launch_is_refused_while_a_capture_is_open_and_runs_after_it(
    door, libraries
):
    x, y = X.copy(), np.zeros(N)
    bound = _launch(x, y)
    bound.join(PlaneStore(door))
    libraries(torch=_torch(True))
    with pytest.raises(HawkError, match=r"a stream capture is open \(torch\)"):
        bound.launch()
    assert not y.any()
    libraries(torch=_torch(False))
    bound.launch()
    bound.wait()
    np.testing.assert_array_equal(y, 2.0 * X)


def test_a_graph_launch_is_refused_while_a_capture_is_open_and_replays_after_it(
    door, libraries
):
    x, y = X.copy(), np.zeros(N)
    graph = _graph(door, _launch(x, y)).build()
    libraries(torch=_torch(True))
    with pytest.raises(HawkError) as refusal:
        graph.launch()
    assert str(refusal.value) == CAPTURE_OPEN.format(who=" (torch)")
    assert not y.any()
    libraries(torch=_torch(False))
    graph.launch()
    graph.synchronize()
    np.testing.assert_array_equal(y, 2.0 * X)


def test_a_graph_holding_a_host_step_is_refused_at_its_launch_while_a_capture_is_open(
    door, libraries
):
    @hawk.host_step
    def double(a: hawk.Mutable[hawk.Scalar]):
        a[:] = a * 2.0

    a = X.copy()
    graph = _graph(door, double(a)).build()
    libraries(cupy=_cupy(True))
    with pytest.raises(HawkError, match=r"a stream capture is open \(CuPy\)"):
        graph.launch()
    np.testing.assert_array_equal(a, X)


# -- rows that need a card: not run on a machine with none ---------------------------------------------------------------------- #
@pytest.mark.gpu
@pytest.mark.parametrize("where", ["add", "builder", "branch"])
def test_a_captured_warp_graph_added_by_keyword_equals_the_host_step_route_over_three_replays(
    where,
):
    wp = pytest.importorskip("warp")
    pytest.importorskip("torch")
    wp.init()
    n = 64

    @wp.kernel
    def twice(y: wp.array(dtype=wp.float64), u: wp.array(dtype=wp.float64)):
        i = wp.tid()
        u[i] = wp.float64(2.0) * y[i]

    y, u, v = (wp.zeros(n, dtype=wp.float64, device="cuda:0") for _ in range(3))
    with wp.ScopedCapture(device="cuda:0") as capture:
        wp.launch(twice, dim=n, inputs=[y, u], device="cuda:0")

    @hawk.host_step
    def by_step(a: hawk.Mutable[hawk.Scalar], b: hawk.Mutable[hawk.Scalar]):
        b[:] = 2.0 * a

    def subgraph(g):
        g.add(subgraph=capture.graph, reads={"y": y}, writes={"u": u}, name="twice")

    @hawk.Graph.builder
    def with_builder(y, u):
        g = hawk.Graph()
        subgraph(g)
        return g

    graph = hawk.Graph()
    if where == "builder":
        graph = with_builder(y, u)
    elif where == "branch":
        with graph.parallel() as fork, fork.branch() as branch:
            branch.add(
                subgraph=capture.graph, reads={"y": y}, writes={"u": u}, name="twice"
            )
        graph.build()
    else:
        subgraph(graph)
        graph.build()
    # the step reads the same memory as torch tensors: Warp takes no view a host step is handed
    route = hawk.Graph().add(by_step(wp.to_torch(y), wp.to_torch(v))).build()
    for scale in (1.0, -3.0, 0.25):
        y.assign(scale * np.arange(n, dtype=np.float64))
        graph.launch()
        route.launch()
        graph.synchronize()
        route.synchronize()
        np.testing.assert_array_equal(u.numpy(), v.numpy())
        np.testing.assert_array_equal(u.numpy(), 2.0 * scale * np.arange(n))


@pytest.mark.gpu
def test_a_launch_inside_a_torch_capture_is_refused_by_name_and_the_capture_survives():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no card")
    x = torch.arange(8.0, device="cuda", dtype=torch.float64)
    y = torch.zeros_like(x)
    graph = hawk.Graph().add(_launch_on(x, y)).build()
    side = torch.cuda.CUDAGraph()
    with torch.cuda.graph(side):
        with pytest.raises(HawkError, match=r"a stream capture is open \(torch\)"):
            graph.launch()
        y += 1.0
    side.replay()
    torch.cuda.synchronize()
    assert y.tolist() == [1.0] * 8


@pytest.mark.gpu
def test_a_launch_inside_a_warp_capture_is_refused_by_name():
    wp = pytest.importorskip("warp")
    wp.init()
    x, y = (wp.zeros(8, dtype=wp.float64, device="cuda:0") for _ in range(2))
    graph = hawk.Graph().add(_launch_on(x, y)).build()
    with wp.ScopedCapture(device="cuda:0"):
        with pytest.raises(HawkError, match=r"a stream capture is open \(Warp\)"):
            graph.launch()


@pytest.mark.gpu
@pytest.mark.parametrize("current", [True, False], ids=["current", "not_current"])
def test_a_blocking_cupy_capture_is_never_said_to_be_torchs(current):
    """torch is asked first and its default stream answers 906. CuPy is named while the captured stream is its current one,
    nobody while it is not."""
    cupy, torch = pytest.importorskip("cupy"), pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no card")
    torch.cuda.init()
    x, y = cupy.arange(8.0), cupy.zeros(8)
    graph = hawk.Graph().add(_launch_on(x, y)).build()
    cupy.cuda.Device().synchronize()
    stream = cupy.cuda.Stream()
    stream.begin_capture()
    try:
        with stream if current else contextlib.nullcontext():
            with pytest.raises(HawkError) as refusal:
                graph.launch()
    finally:
        stream.end_capture()
    assert str(refusal.value) == CAPTURE_OPEN.format(who=" (CuPy)" if current else "")


@pytest.mark.gpu
def test_a_launch_inside_a_cupy_capture_is_refused_by_name():
    cupy = pytest.importorskip("cupy")
    x, y = cupy.arange(8.0), cupy.zeros(8)
    graph = hawk.Graph().add(_launch_on(x, y)).build()
    with cupy.cuda.Stream(non_blocking=True) as stream:
        stream.begin_capture()
        try:
            with pytest.raises(HawkError, match=r"a stream capture is open \(CuPy\)"):
                graph.launch()
        finally:
            stream.end_capture()


def _launch_on(x, y):
    """The bound plan of ``twice`` over arrays of a card."""
    return TWICE.bind(x=x, y=y)
