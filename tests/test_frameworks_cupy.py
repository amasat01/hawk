# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The CuPy helpers. The host rows stand a recording stand-in for CuPy in place of the library and check what hawk asks
of it; the device rows (``gpu``) run against the installed CuPy."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
import types

import numpy as np
import pytest

import hawk
from hawk import HawkError, Mutable, Scalar


class RecordedStream:
    """Stands in for ``cupy.cuda.ExternalStream``: records its handle, its card and the scopes opened on it."""

    made: list = []

    def __init__(self, handle, device_id=-1):
        self.handle, self.device_id, self.scopes = handle, device_id, 0
        RecordedStream.made.append(self)

    def __enter__(self):
        self.scopes += 1
        return self

    def __exit__(self, *exc):
        return None


class RecordedDriver:
    """Stands in for ``cupy.cuda.driver``: the card of a stream handle comes from :attr:`cards` (a handle not in it is
    answered with a driver error), and the current context is recorded."""

    class CUDADriverError(RuntimeError):
        """The driver's error, as CuPy raises it."""

    cards: dict = {}
    current = "the caller's context"

    @classmethod
    def streamGetCtx(cls, handle):
        if handle not in cls.cards:
            raise cls.CUDADriverError(
                "CUDA_ERROR_INVALID_HANDLE: invalid resource handle"
            )
        return ("the context of card", cls.cards[handle])

    @classmethod
    def ctxGetCurrent(cls):
        return cls.current

    @classmethod
    def ctxSetCurrent(cls, context):
        cls.current = context

    @classmethod
    def ctxGetDevice(cls):
        return cls.current[1]


class RecordedDevice:
    """Stands in for ``cupy.cuda.Device``: records the cards made current; ``Device()`` is the card :attr:`current`."""

    entered: list = []
    current = 1

    def __init__(self, card=None):
        self.card = RecordedDevice.current if card is None else card
        self.id = self.card

    def __enter__(self):
        RecordedDevice.entered.append(self.card)
        return self

    def __exit__(self, *exc):
        return None


@pytest.fixture
def helpers(monkeypatch):
    """``hawk.frameworks.cupy`` imported over the stand-in library, forgotten afterwards."""
    RecordedStream.made, RecordedDevice.entered = [], []
    RecordedDriver.cards = {7: 1, 9: 0, 4242: 0}
    RecordedDriver.current = "the caller's context"
    stand_in = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            ExternalStream=RecordedStream, driver=RecordedDriver, Device=RecordedDevice
        ),
        from_dlpack=lambda x: ("from_dlpack", x),
    )
    monkeypatch.setitem(sys.modules, "cupy", stand_in)
    monkeypatch.delitem(sys.modules, "hawk.frameworks.cupy", raising=False)
    yield importlib.import_module("hawk.frameworks.cupy")
    sys.modules.pop("hawk.frameworks.cupy", None)


def test_importing_the_helpers_without_cupy_is_refused_by_name(monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", None)
    monkeypatch.delitem(sys.modules, "hawk.frameworks.cupy", raising=False)
    with pytest.raises(HawkError, match="CuPy is not installed"):
        importlib.import_module("hawk.frameworks.cupy")


def test_the_helpers_keep_no_stream_counter(helpers):
    assert not hasattr(helpers, "external_stream_stats") and not hasattr(helpers, "_STATS")


def test_a_host_array_without_a_device_is_refused_by_name(helpers):
    with pytest.raises(HawkError, match=r"to_cupy: ndarray is in host memory; pass device="):
        helpers.to_cupy(np.zeros(3))


def test_a_stream_that_is_neither_a_handle_nor_a_stream_object_is_refused_by_name(helpers):
    with pytest.raises(HawkError, match=r"hawk.Stream: str is neither a raw stream handle"):
        with helpers.user_stream("not a stream"):
            pass


def test_a_handle_used_twice_is_wrapped_once(helpers):
    """Oracle: two blocks on one handle share one wrapper; a second handle gets a second one."""
    with helpers.user_stream(7) as first:
        pass
    with helpers.user_stream(7) as again:
        pass
    with helpers.user_stream(9):
        pass
    assert again is first and first.handle == 7 and first.scopes == 2
    assert [w.handle for w in RecordedStream.made] == [7, 9]


def test_a_handle_is_bound_to_the_card_the_driver_answers_and_its_block_runs_there(
    helpers,
):
    """Oracle: the stand-in driver's table of cards; the caller's context is current again after each read."""
    with helpers.user_stream(7):
        pass
    with helpers.user_stream(9):
        pass
    assert [w.device_id for w in RecordedStream.made] == [1, 0]
    assert RecordedDevice.entered == [1, 0]
    assert RecordedDriver.current == "the caller's context"


def test_a_default_stream_word_is_the_current_cards_stream_without_a_driver_question(
    helpers,
):
    """Oracle: the stand-in driver knows no handle 0, 1 or 2 and would refuse each; the stand-in's current card is 1."""
    for word in (0, 1, 2):
        with helpers.user_stream(word) as wrapper:
            assert wrapper.device_id == 1
    assert RecordedDevice.entered == [1, 1, 1]


def test_a_handle_the_driver_answers_with_an_error_is_refused_by_name(helpers):
    with pytest.raises(
        HawkError,
        match=r"user_stream: the driver gives no device for the stream handle 0xd .*live stream",
    ):
        with helpers.user_stream(13):
            pass
    assert (
        RecordedStream.made == [] and RecordedDriver.current == "the caller's context"
    )


def test_an_object_with_a_stream_attribute_is_read_by_its_handle(helpers):
    class Theirs:
        def __cuda_stream__(self):
            return (0, 4242)

    with helpers.user_stream(Theirs()) as wrapper:
        assert wrapper.handle == 4242


@pytest.mark.gpu
def test_to_cupy_of_a_device_array_shares_its_memory():
    cupy = pytest.importorskip("cupy")
    hc = importlib.import_module("hawk.frameworks.cupy")

    device = hawk.asarray(np.arange(6.0), device="cuda:0")
    shared = hc.to_cupy(device)
    assert shared.data.ptr == cupy.from_dlpack(device).data.ptr
    np.testing.assert_array_equal(shared.get(), np.arange(6.0))


@pytest.mark.gpu
def test_to_cupy_of_a_host_array_uploads_it_to_the_named_device():
    pytest.importorskip("cupy")
    hc = importlib.import_module("hawk.frameworks.cupy")

    np.testing.assert_array_equal(hc.to_cupy(np.arange(4.0), device="cuda:0").get(), np.arange(4.0))


@pytest.mark.gpu
def test_a_user_stream_is_cupys_current_stream_inside_the_block_and_warning_free():
    """Oracle: CuPy's own ``get_current_stream`` reports the handle given."""
    cupy = pytest.importorskip("cupy")
    hc = importlib.import_module("hawk.frameworks.cupy")

    mine = cupy.cuda.Stream(non_blocking=True)
    with hc.user_stream(mine.ptr):
        assert cupy.cuda.get_current_stream().ptr == mine.ptr
    assert cupy.cuda.get_current_stream().ptr != mine.ptr


def _two_cards():
    """CuPy with two cards, or a skip."""
    cupy = pytest.importorskip("cupy")
    if cupy.cuda.runtime.getDeviceCount() < 2:
        pytest.skip("needs two CUDA devices")
    return cupy


@pytest.mark.gpu
@pytest.mark.parametrize(
    "mine,current", [(0, 1), (1, 0)], ids=["on0-current1", "on1-current0"]
)
def test_an_adopted_stream_runs_on_its_own_card_whatever_card_is_current(mine, current):
    """A stream CuPy made on card ``mine``, given while card ``current`` is current and used again later the same way.
    Oracle: NumPy's values; CuPy's own current stream and card inside the block, and the caller's card after it."""
    cupy = _two_cards()
    hc = importlib.import_module("hawk.frameworks.cupy")
    before = cupy.cuda.runtime.getDevice()
    with cupy.cuda.Device(mine):
        stream = cupy.cuda.Stream(non_blocking=True)
        x = cupy.arange(8.0)
    try:
        cupy.cuda.runtime.setDevice(current)
        with hc.user_stream(stream.ptr):
            pass
        with hc.user_stream(stream.ptr):
            inside = (cupy.cuda.runtime.getDevice(), cupy.cuda.get_current_stream().ptr)
            y = x * 2.0
        stream.synchronize()
        assert inside == (mine, stream.ptr)
        assert cupy.cuda.runtime.getDevice() == current
        np.testing.assert_array_equal(y.get(), 2.0 * np.arange(8.0))
    finally:
        cupy.cuda.runtime.setDevice(before)


@pytest.mark.gpu
@pytest.mark.parametrize("word", [0, 1, 2])
def test_a_default_stream_word_is_the_stream_of_the_card_current_when_it_is_given(word):
    """Oracle: the card CuPy has current inside each block, given once with card 1 current and once with card 0."""
    cupy = _two_cards()
    hc = importlib.import_module("hawk.frameworks.cupy")
    before = cupy.cuda.runtime.getDevice()
    seen = []
    try:
        for card in (1, 0):
            cupy.cuda.runtime.setDevice(card)
            with hc.user_stream(word) as wrapper:
                seen.append((cupy.cuda.runtime.getDevice(), wrapper.device_id))
    finally:
        cupy.cuda.runtime.setDevice(before)
    assert seen == [(1, 1), (0, 0)]


@pytest.mark.gpu
@pytest.mark.parametrize("word", [0, 1, 2])
def test_a_default_stream_word_runs_in_a_process_that_has_not_started_cuda(word):
    """The block is the first CUDA call of a fresh process. Oracle: CuPy's current card and stream inside the block."""
    pytest.importorskip("cupy")
    root = os.path.dirname(os.path.dirname(hawk.__file__))
    script = (
        "import cupy, hawk.frameworks.cupy as hc\n"
        f"with hc.user_stream({word}) as wrapper:\n"
        "    print(wrapper.device_id, cupy.cuda.runtime.getDevice(), cupy.cuda.get_current_stream().ptr == wrapper.ptr)\n"
    )
    # the child imports this tree's hawk, as the test does
    paths = [root, os.environ.get("PYTHONPATH")]
    environment = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in paths if p))
    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=environment
    )
    assert done.returncode == 0, done.stderr[-400:]
    assert done.stdout.split() == ["0", "0", "True"]


# -- a CUDA graph the caller captures with CuPy beside hawk's calls --------------------

#: How the runtime's refusal begins while a capture of a blocking stream is open, for a call that makes or reads an array.
CAPTURE_REFUSAL = "a CUDA stream capture is open and the driver's default stream"
#: How a launch is refused while a library already loaded has a capture open.
LAUNCH_REFUSAL = "hawk: a stream capture is open"
#: How the runtime refuses a launch onto a captured stream no library has current, which none of them reports.
SCOPE_REFUSAL = "eg_launch: the stream in scope is being captured"


@hawk.kernel
def scaled(x: Scalar, w: Scalar, y: Mutable[Scalar]):
    y = 2.0 * x + w


class Captured:
    """One capture by CuPy of ``filled *= 3`` on a blocking stream, with ``call`` made while it is open: inside CuPy's
    ``with stream:`` block, or after it. ``answer`` is what the call returned or raised."""

    def __init__(self, cupy, call, inside: bool) -> None:
        """Capture, make the call, end the capture."""
        self._cupy = cupy
        self._filled = cupy.arange(1.0, 9.0)
        self._stream = cupy.cuda.Stream()
        cupy.cuda.Device().synchronize()
        self._stream.begin_capture()
        with self._stream:
            cupy.multiply(self._filled, 3.0, out=self._filled)
            if inside:
                self.answer = self._answered(call)
        if not inside:
            self.answer = self._answered(call)
        self._graph = self._stream.end_capture()  # raises when the call ended the capture

    @staticmethod
    def _answered(call):
        try:
            return call()
        except Exception as refusal:  # the kind of a refusal is part of the answer
            return refusal

    def refused(self, sentence: str = CAPTURE_REFUSAL) -> bool:
        """Whether the call was refused as hawk refuses, in a text that begins with ``sentence``."""
        return isinstance(self.answer, HawkError) and str(self.answer).startswith(sentence)

    def values(self) -> np.ndarray:
        """What one launch of the captured graph leaves: three times the numbers 1 to 8, and nothing else in the graph."""
        self._graph.launch(stream=self._stream)
        self._stream.synchronize()
        return self._cupy.asnumpy(self._filled)


@pytest.fixture
def scaled_on_card(tmp_path):
    """CuPy, the plan of :func:`scaled` and its two inputs in CuPy arrays, with card 0 current for the row: the card the
    rows' own streams (``cuda:0``) and arrays are made on."""
    cupy = pytest.importorskip("cupy")
    x = np.arange(16.0)
    with cupy.cuda.Device(0):
        yield cupy, hawk.deploy(scaled, cache_dir=tmp_path), cupy.asarray(x), cupy.asarray(x[::-1].copy())


#: The values of :func:`scaled` over the two inputs, by NumPy.
SCALED = 2.0 * np.arange(16.0) + np.arange(16.0)[::-1]
TRIPLED = 3.0 * np.arange(1.0, 9.0)


@pytest.mark.gpu
@pytest.mark.parametrize("inside", [True, False], ids=["inside-the-stream-block", "after-it"])
def test_a_bind_of_cupy_arrays_leaves_an_open_capture_whole(scaled_on_card, inside):
    """Oracle: the captured graph's own values, and the plan's by NumPy once the capture has ended."""
    cupy, plan, x, w = scaled_on_card
    y = cupy.zeros(16)
    captured = Captured(cupy, lambda: plan.bind(x=x, w=w, y=y), inside)
    np.testing.assert_array_equal(captured.values(), TRIPLED)
    captured.answer.launch()
    np.testing.assert_array_equal(cupy.asnumpy(y), SCALED)


@pytest.mark.gpu
@pytest.mark.parametrize("inside", [True, False], ids=["inside-the-stream-block", "after-it"])
def test_a_launch_over_cupy_arrays_is_refused_beside_an_open_capture_which_stays_whole(
    scaled_on_card, inside
):
    """Oracle: as above; the same launch runs once the capture has ended."""
    cupy, plan, x, w = scaled_on_card
    y = cupy.zeros(16)
    bound = plan.bind(x=x, w=w, y=y)
    captured = Captured(cupy, bound.launch, inside)
    assert captured.refused(LAUNCH_REFUSAL), repr(captured.answer)
    np.testing.assert_array_equal(captured.values(), TRIPLED)
    bound.launch()
    np.testing.assert_array_equal(cupy.asnumpy(y), SCALED)


@pytest.mark.gpu
@pytest.mark.parametrize("inside", [True, False], ids=["inside-the-stream-block", "after-it"])
def test_a_plan_call_with_cupy_arrays_is_refused_beside_an_open_capture_which_stays_whole(
    scaled_on_card, inside
):
    """The call makes its output, so it is refused before a launch is reached. Oracle: as above."""
    cupy, plan, x, w = scaled_on_card
    captured = Captured(cupy, lambda: plan(x=x, w=w), inside)
    assert captured.refused(), repr(captured.answer)
    np.testing.assert_array_equal(captured.values(), TRIPLED)
    np.testing.assert_array_equal(hawk.to_numpy(plan(x=x, w=w)), SCALED)


@pytest.mark.gpu
def test_an_array_a_call_made_is_dropped_beside_an_open_capture_which_stays_whole(scaled_on_card):
    """Oracle: as above."""
    cupy, plan, x, w = scaled_on_card
    made = [plan(x=x, w=w)]
    captured = Captured(cupy, made.clear, True)
    assert captured.answer is None
    np.testing.assert_array_equal(captured.values(), TRIPLED)


class CupyGraph:
    """A captured CuPy graph as ``hawk.Graph.add(subgraph=)`` reads one: an object that says its driver graph's handle."""

    def __init__(self, graph) -> None:
        """Keep CuPy's graph alive."""
        self._graph = graph

    def raw_cuda_graph(self) -> int:
        """The handle of the captured graph."""
        return int(self._graph.graph)


@pytest.mark.gpu
@pytest.mark.parametrize(("non_blocking", "sentence"), [(False, LAUNCH_REFUSAL), (True, SCOPE_REFUSAL)])
def test_a_launch_on_a_captured_stream_is_refused_and_the_captured_graph_joins_a_hawk_graph(
    scaled_on_card, non_blocking, sentence
):
    """A capture of a non-blocking stream shows on that stream alone. The capture holds CuPy's product alone and replays right
    after the refusal; in a hawk graph it follows the launch that was refused. Oracle: NumPy's values."""
    cupy, plan, x, w = scaled_on_card
    y, z = cupy.ones(16), cupy.zeros(16)
    bound = plan.bind(x=x, w=w, y=y)
    cupy.cuda.Device().synchronize()
    stream = cupy.cuda.Stream(non_blocking=non_blocking)
    stream.begin_capture()
    try:
        with pytest.raises(HawkError) as refusal:
            with hawk.Stream(stream):
                bound.launch()
        with stream:
            cupy.multiply(y, 3.0, out=z)
    finally:  # a capture left open would refuse every later test's work
        captured = stream.end_capture()
    assert str(refusal.value).startswith(sentence)
    captured.launch(stream=stream)
    stream.synchronize()
    np.testing.assert_array_equal(cupy.asnumpy(z), np.full(16, 3.0))
    graph = hawk.Graph().add(bound)
    graph.add(subgraph=CupyGraph(captured), reads={"y": y}, writes={"z": z}, name="product").build()
    for scale in (1.0, -2.0):
        x[:] = scale * cupy.arange(16.0)
        graph.launch()
        graph.synchronize()
        want = 2.0 * scale * np.arange(16.0) + np.arange(16.0)[::-1]
        np.testing.assert_array_equal(cupy.asnumpy(y), want)
        np.testing.assert_array_equal(cupy.asnumpy(z), 3.0 * want)


def _beside(launch):
    """``launch`` made with a stream of hawk's own in scope, neither the default stream nor the one under capture."""
    stream = hawk.Stream(device="cuda:0")

    def call():
        with stream:
            return launch()

    return call


@pytest.mark.gpu
@pytest.mark.parametrize("inside", [True, False], ids=["inside-the-stream-block", "after-it"])
def test_a_launch_over_cupy_arrays_on_a_third_stream_is_refused_beside_an_open_capture_which_stays_whole(
    scaled_on_card, inside
):
    """Nothing is launched while a capture is open, whatever stream is in scope. Oracle: as above."""
    cupy, plan, x, w = scaled_on_card
    y = cupy.zeros(16)
    launch = _beside(plan.bind(x=x, w=w, y=y).launch)
    captured = Captured(cupy, launch, inside)
    assert captured.refused(LAUNCH_REFUSAL), repr(captured.answer)
    np.testing.assert_array_equal(captured.values(), TRIPLED)
    launch()
    hawk.synchronize()
    np.testing.assert_array_equal(cupy.asnumpy(y), SCALED)


@pytest.mark.gpu
@pytest.mark.parametrize("inside", [True, False], ids=["inside-the-stream-block", "after-it"])
def test_a_launch_over_hawks_own_arrays_on_a_third_stream_is_refused_beside_an_open_capture_which_stays_whole(
    scaled_on_card, inside
):
    """The rule holds for arrays the runtime orders itself too. Oracle: as above; the same launch runs afterwards."""
    cupy, plan, x, w = scaled_on_card
    own = {name: hawk.asarray(cupy.asnumpy(array), device="cuda:0") for name, array in (("x", x), ("w", w))}
    y = hawk.asarray(np.zeros(16), device="cuda:0")
    launch = _beside(plan.bind(**own, y=y).launch)
    captured = Captured(cupy, launch, inside)
    assert captured.refused(LAUNCH_REFUSAL), repr(captured.answer)
    np.testing.assert_array_equal(captured.values(), TRIPLED)
    np.testing.assert_array_equal(hawk.to_numpy(y), np.zeros(16))
    launch()
    hawk.synchronize()
    np.testing.assert_array_equal(hawk.to_numpy(y), SCALED)


@pytest.mark.gpu
@pytest.mark.parametrize("inside", [True, False], ids=["inside-the-stream-block", "after-it"])
def test_a_look_at_a_cupy_array_leaves_an_open_capture_whole(scaled_on_card, inside):
    """``hawk.import_buffer`` reads an array's layout and gives the array itself. Oracle: as above."""
    cupy, _, x, _ = scaled_on_card
    captured = Captured(cupy, lambda: hawk.import_buffer(x), inside)
    assert captured.answer is x, repr(captured.answer)
    np.testing.assert_array_equal(captured.values(), TRIPLED)


@pytest.mark.gpu
@pytest.mark.parametrize("inside", [True, False], ids=["inside-the-stream-block", "after-it"])
def test_a_copy_to_numpy_on_a_third_stream_is_refused_beside_an_open_capture_which_stays_whole(scaled_on_card, inside):
    """The copy cannot wait for CuPy's pending work, so it is refused and never reads too early. Oracle: as above."""
    cupy, _, x, _ = scaled_on_card
    copy = _beside(lambda: hawk.to_numpy(x))
    captured = Captured(cupy, copy, inside)
    assert captured.refused(), repr(captured.answer)
    np.testing.assert_array_equal(captured.values(), TRIPLED)
    np.testing.assert_array_equal(copy(), np.arange(16.0))


@pytest.mark.gpu
@pytest.mark.parametrize(("library", "code"), [("cupy", -1), ("torch", -1), ("jax", None)])
def test_the_binding_reads_the_layout_of_each_librarys_array_with_its_own_ask_for_no_ordering(library, code):
    """The code each library takes for no ordering, as the binding hands it on. Oracle: the shape and dtype given."""
    from hawk import backends

    module = pytest.importorskip(library)
    if library == "cupy":
        array = module.zeros((3, 5), dtype=np.float32)
    elif library == "torch":
        if not module.cuda.is_available():
            pytest.skip("this torch is built without CUDA")
        array = module.zeros((3, 5), dtype=module.float32, device="cuda:0")
    else:
        try:
            card = module.devices("cuda")[0]
        except RuntimeError as absent:
            pytest.skip(f"this jax has no CUDA device: {absent}")
        array = module.device_put(np.zeros((3, 5), np.float32), card)
    door = backends.host()._runtime_door()
    stated = door.array_layout(array) if code is None else door.array_layout(array, code)
    assert tuple(stated["shape"]) == (3, 5)
    assert tuple(stated["dtype"][:2]) == (2, 32)
