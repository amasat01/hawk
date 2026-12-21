# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A hawk per-sample kernel inside a torch program: :func:`function`.

``fn = function(kernel)`` is a callable over ``torch.Tensor`` planes. A call binds the
tensors into a plan of the deployed kernel and launches it on the runtime of their place:
on torch's current stream of the tensors' device, stated through :class:`hawk.Stream`
(no host sync, so it orders after earlier torch work and before later work), or on the
host for CPU tensors. A call runs on the device of its tensors whatever device is current,
and the caller's device is current again after it.

Autograd: a call whose inputs require a gradient is one ``torch.autograd.Function``
node, and its backward runs the reverse-mode kernel hawk derives
(:func:`hawk.diff.vjp`). A ``Param`` is a Python number or a one-element tensor; a
number carries no gradient, and a tensor's gradient is the cell the library sums over
the samples. A ``Param`` tensor on another device than the planes is moved to theirs by
torch. A gradient taken with ``create_graph=True`` is differentiable again, to any
depth: its backward calls the reverse kernel as a function of its own, whose backward
runs the kernel hawk derives from that one. Forward-mode AD
(:mod:`torch.autograd.forward_ad`) runs the tangent kernel hawk derives
(:func:`hawk.diff.jvp`; a carried-state kernel's is the tangent of one step, and a
terminated sample passes its tangent through), and composes with the reverse. A
tangent on an input outside ``wrt`` is refused. The transforms of ``torch.func``
(``grad``, ``vjp``, ``jvp``, ``jacrev``, ``jacfwd``, ``hessian``, ``vmap``) run through
the same kernels. Under ``vmap`` the batch folds into the sample axis, one call over
``n * batch`` samples; a kernel that sums over samples, or a batched ``Param``, runs
once for each batch entry. ``out=`` is refused under a transform. Under ``torch.compile`` a call whose planes can be
launched as they are (component-major, contiguous, one float dtype, one device, no
``out=``; a ``Param`` a number or a one-element tensor of shape ``(1,)``) is one
operator, ``hawk::launch``, with its own gradient, so ``fullgraph=True`` traces
through it. Every other call breaks the graph there and runs as eager code, which
``fullgraph=True`` refuses. A compiled region takes first-order reverse gradients
only, as torch compiles no other.

Carried state: a ``Mutable`` plane the kernel reads before it writes is an input too
and comes back as a new tensor that starts as a copy of it, so a sample the kernel
does not step (a terminated one) keeps its value and the input still holds the value
before the step. Its gradient follows hawk's one-step reverse
(:func:`hawk.diff.step_vjp`) and a terminated sample passes its incoming gradient
through unchanged. Passing the input tensor itself as ``out=`` steps in place, which
is refused when a gradient is recorded.

Planes are ``(n,)`` for a scalar, ``(width, n)`` (component-major) or ``(n, width)``
(sample-major) for a vector or matrix, one value per column for a sum over samples.
``layout=`` of :func:`function` reads or states which of the two a call is in; results,
gradients and ``out=`` are in it. A sample-major or non-contiguous input is copied with
a :class:`~hawk.errors.LayoutWarning` where no contiguous view of it exists (a
gradient comes back through the copy), ``out=`` is contiguous, and a capture takes no
call that copies. The build follows the call's
dtype, float32 or float64; a narrower float plane is cast up on the device with a
:class:`~hawk.errors.LayoutWarning`, and the gradient comes back through the cast.
Outputs are zeroed before the launch (a terminated sample stays zero); a ``Terminated``
mask the kernel finishes comes back as the last output, a copy of the input mask. A
tensor passed in ``out=`` is written in place, and torch is told so (its version
counter moves); like any in-place write it keeps the autograd history the tensor had,
so a buffer reused across recorded calls is passed as ``buffer.detach()``.

Bound plans: a call that passes every output in ``out=`` keeps its plans, one for each
set of tensors (address, shape and dtype of every plane, and the stream), the sixteen
most recently used; each holds its tensors. A call that leaves an output to be made,
or for which the bridge makes an input (a ``Param`` given as a number, a cast, a move),
binds, launches and drops its plan, so no tensor outlives the caller's references. A
set made by :meth:`TorchFunction.prepare` or launched inside a CUDA graph capture is
kept as long as the function, because the captured graph replays the plan's own
memory: keep the function alive as long as its graphs.

Capture: inside ``torch.cuda.graph`` a call needs its plans bound beforehand and its
outputs in ``out=``, and every input as a tensor the call can bind as it is (a
``Param`` as a one-element tensor, no cast). Call :meth:`TorchFunction.prepare`
(``backward=True`` for a backward inside the capture) with the same tensors on the
stream you capture, and give that stream to ``torch.cuda.graph(graph, stream=...)``.

torch is imported by this submodule only: ``import hawk`` stays torch-free.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import json
import numbers

import torch
from torch.autograd import forward_ad

from hawk.errors import HawkError

from ._bound import (
    BoundSets,
    arguments,
    bind,
    given_out,
    launch,
    reverse_of,
    sample_count,
    set_key,
)
from ._kernel_planes import call_mode, promote
from ._layout import (
    CallLayout,
    is_vector,
    sample_shape,
    warn_noncontiguous,
    warn_promoted,
)
from ._tower import LOCK, Level, finished_identity

__all__ = ["TorchFunction", "function"]

_WHO = "hawk.frameworks.torch"


def function(kernel, *, wrt=None, cache_dir=None, options=None, layout="auto"):
    """Wrap ``kernel`` as a callable over torch tensors, differentiable by autograd.

    :param kernel: a per-sample hawk kernel (``@hawk.kernel``). Its inputs may be
        ``Scalar`` / ``Vector`` / ``Matrix`` planes, ``Param`` cells and a ``Terminated``
        mask; its outputs are ``Mutable`` planes and sums over samples.
    :param wrt: names to differentiate (default: every float input it reads); ``()``
        wraps the kernel forward-only.
    :param cache_dir: where builds are kept (default: hawk's own build folder). Give one
        folder to every process that should share builds.
    :param options: the target options of the build (``{"<target id>.<key>": value}``, as
        :func:`hawk.deploy` takes them), one value for the kernel and its derivative.
    :param layout: how vector and matrix planes lie: ``"auto"`` (read from each call's
        shapes), ``"component"`` ``(width, n)`` or ``"sample"`` ``(n, width)``.
    :returns: a :class:`TorchFunction`.
    """
    return TorchFunction(
        kernel, wrt=wrt, cache_dir=cache_dir, options=options, layout=layout
    )


@functools.lru_cache(maxsize=None)
def _on_card(device) -> bool:
    """What a tensor of ``device`` states of itself: that its memory is a CUDA one."""
    return torch.empty(0, device=device).is_cuda


def _stream_of(device):
    """torch's current stream of ``device``, or ``None`` on the CPU."""
    return torch.cuda.current_stream(device) if _on_card(device) else None


def _capturing(device) -> bool:
    """Whether a CUDA graph capture records torch's current stream."""
    return _on_card(device) and torch.cuda.is_current_stream_capturing()


def _tangents(tensors) -> list:
    """The names in ``{name: tensor}`` whose tensor carries a forward-mode tangent."""
    return [
        name
        for name, tensor in tensors.items()
        if forward_ad.unpack_dual(tensor).tangent is not None
    ]


def _folded(tensor, dim, size):
    """A per-sample plane batched along ``dim`` (``None``: the same for every entry) as
    one sample axis, entry ``b`` of sample ``i`` at ``i * size + b``."""
    if dim is None:
        tensor = tensor.unsqueeze(-1).expand(*tensor.shape, size)
    else:
        tensor = tensor.movedim(dim, -1)
    return tensor.reshape(*tensor.shape[:-2], -1).contiguous()


def _dtype(sig, name, mode):
    """The torch dtype of slot ``name`` in build ``mode``."""
    return getattr(torch, sig.dtype(name, mode).name)


#: the functions a traced call names to the operator, by the key each states, held for the life
#: of the process: a compiled graph keeps only the key, and torch does not say when a compiled
#: graph dies. A key states what its function computes (:func:`_key_of`), so a graph the compiler
#: kept on disk names the same function in every process, and two functions of one key are the
#: same computation: the first made is held. A key is written when its function is made, never
#: inside a region torch traces (a write there stops the trace), and holding a function derives
#: and compiles nothing; a derivative a kept graph names is made when the graph first runs it.
_TRACED: dict[str, TorchFunction] = {}


def _derived_by(word: str, level):
    """The level made from ``level`` under ``word``, the word it is held by (:func:`_words_to`)."""
    if word == "step_vjp":
        return level.stepped()
    if word == "step_function":
        return level.step_function()
    if word == "twin":
        return level.cell_twin()
    return level.derived(word)


def _key_of(function: TorchFunction) -> str:
    """The key of ``function``, over a primal level: the kernel's name, then the digest of what
    the function computes (the traced body, its kind and index width, the inputs it
    differentiates, the build options), of where it is built (its cache folder, which a gradient
    is compiled into when first asked) and of how it is called (the layout stated, the
    positional order). Equal keys are the same computation, built in one place, in any process."""
    root = function._root
    kernel = root.kernel
    stated = [
        kernel.body_digest,
        kernel.kind,
        kernel.index_width,
        list(function.wrt),
        repr(sorted((root.options or {}).items())),
        None if root.cache_dir is None else str(root.cache_dir),
        function._layout.stated,
        list(function.inputs),
    ]
    digest = hashlib.sha256(json.dumps(stated, default=str).encode()).hexdigest()[:32]
    return f"{root.label}@{digest}"


def _function_named(key: str) -> TorchFunction:
    """The function ``key`` names: held since it was made, or, for a derivative a graph kept on
    disk names before this process made it, derived now from the function it descends from (the
    key is that function's key and the words of the levels between)."""
    function = _TRACED.get(key)
    if function is None:
        root, *words = key.split("/")
        function = _TRACED[root]
        for word in words:
            function = function._function_of(_derived_by(word, function._root))
    return function


def _launch(key: str, planes: list[torch.Tensor]) -> list[torch.Tensor]:
    """The outputs of the function ``key`` names over ``planes``, its inputs in order."""
    function = _function_named(key)
    made = function(*planes)
    return list(made) if len(function.outputs) > 1 else [made]


#: the one operator a traced call is, whatever its kernel
_LAUNCH = torch.library.custom_op("hawk::launch", mutates_args=())(_launch)


@_LAUNCH.register_fake
def _launch_shapes(key, planes):
    function = _function_named(key)
    sig = function._root.sig
    values = dict(zip(function.inputs, planes))
    n = next(v.shape[-1] for k, v in values.items() if not sig.is_cell(k))
    mode = function._mode(values)
    return [
        planes[0].new_empty(sig.shape(name, n), dtype=_dtype(sig, name, mode))
        for name in function.outputs
    ]


def _launch_context(ctx, inputs, output) -> None:
    ctx.key, planes = inputs
    # held by the context, so a backward runs after the caller dropped the function
    ctx.function = _function_named(ctx.key)
    ctx.save_for_backward(*planes)


def _launch_backward(ctx, cotangents):
    function = ctx.function
    values = dict(zip(function.inputs, ctx.saved_tensors))
    sig = function._root.sig
    device = next(v.device for k, v in values.items() if not sig.is_cell(k))
    n = next(v.shape[-1] for k, v in values.items() if not sig.is_cell(k))
    call = _Call(function, function._mode(values), device, n, {}, True, True)
    call.traced = True
    grads = function._backward(
        call,
        values,
        dict(zip(function.outputs, cotangents)),
        function.wrt,
        again=True,
    )
    return None, [grads.get(name) for name in function.inputs]


_LAUNCH.register_autograd(_launch_backward, setup_context=_launch_context)


class _Call:
    """What one forward call leaves for its backward."""

    def __init__(self, function, mode, device, n, given, recording, made) -> None:
        self.function = function
        self.mode = mode
        self.device = device
        self.n = n
        #: the caller's ``out=`` tensors by output name
        self.given = given
        self.recording = recording
        #: whether the call's plans are kept (the caller holds every output)
        self.keep = len(given) == len(function.outputs) and not made
        #: whether this is the backward of a compiled call, which calls the operator
        self.traced = False

    def over(self, n) -> _Call:
        """This call over ``n`` samples."""
        other = copy.copy(self)
        other.n = n
        return other


class _Node(torch.autograd.Function):
    """One call of a :class:`TorchFunction` as an autograd node. Its tensors are the
    inputs, then the ``out=`` tensors, which are marked as written in place."""

    @staticmethod
    def forward(call, *tensors):
        function = call.function
        values = dict(zip(function.inputs, tensors))
        given = dict(zip(call.given, tensors[len(values) :]))
        return tuple(function._run(call, values, given).values())

    @staticmethod
    def setup_context(ctx, inputs, output):
        call, *tensors = inputs
        function = call.function
        values = tensors[: len(function.inputs)]
        ctx.call = call
        # a missing tangent or cotangent arrives as None, never as a tensor of zeros:
        # a tangent on an input outside wrt is then told from none
        ctx.set_materialize_grads(False)
        ctx.mark_dirty(*tensors[len(values) :])
        sig = function._root.sig
        ctx.mark_non_differentiable(
            *(a for name, a in zip(function.outputs, output) if not sig.is_float(name))
        )
        ctx.save_for_forward(*values)
        if call.recording:
            ctx.save_for_backward(*values)

    @staticmethod
    def backward(ctx, *cotangents):
        call = ctx.call
        inputs = call.function.inputs
        values = dict(zip(inputs, ctx.saved_tensors))
        cotangents = dict(zip(call.function.outputs, cotangents))
        seeded = {n: c for n, c in cotangents.items() if c is not None}
        grads = call.function._backward(
            call,
            values,
            cotangents,
            [name for name, need in zip(inputs, ctx.needs_input_grad[1:]) if need],
            again=torch.is_grad_enabled()
            or bool(_tangents(values) or _tangents(seeded)),
        )
        return (None, *(grads.get(n) for n in inputs), *(None for _ in call.given))

    @staticmethod
    def jvp(ctx, _call, *tangents):
        function = ctx.call.function
        moving = [n for n, t in zip(function.inputs, tangents) if t is not None]
        function._check_tangents(moving)
        made = function._tangent(
            ctx.call,
            dict(zip(function.inputs, ctx.saved_tensors)),
            dict(zip(function.inputs, tangents)),
        )
        return tuple(made.get(name) for name in function.outputs)

    @staticmethod
    def vmap(info, in_dims, call, *tensors):
        return call.function._vmap(call, info.batch_size, in_dims[1:], tensors)


def _words_to(top, level) -> tuple:
    """The words (:func:`_derived_by`) that derive ``level`` from ``top``, its ancestor: each
    level holds the levels made from it under their word."""
    if level is top:
        return ()
    for word, below in top._derived.items():
        if below is not None:
            words = _words_to(below, level)
            if words is not None:
                return (word, *words)
    return None


class TorchFunction:
    """A hawk kernel as a callable over torch tensors (see :func:`function`).

    :ivar name: the kernel's name.
    :ivar inputs: the input names, in positional order.
    :ivar outputs: the output names, in return order: the kernel's own slot order, the
        ``Terminated`` mask last when :attr:`finishes_terminated`.
    :ivar wrt: the inputs that get a gradient.
    :ivar finishes_terminated: whether the kernel's body finishes its mask.
    """

    def __init__(
        self, kernel, *, wrt=None, cache_dir=None, options=None, layout="auto"
    ):
        """Read ``kernel`` as a bridge binds it; nothing is deployed until the first
        call or :meth:`prepare`."""
        with LOCK:
            root = Level(
                promote(kernel),
                wrt=wrt,
                who=_WHO,
                label=kernel.name,
                options=options,
                cache_dir=cache_dir,
            )
        declared = [n for n in kernel.planes if n in root.sig.role]
        self._adopt(root, CallLayout(_WHO, layout), declared)

    def _adopt(self, root, layout, order, key=None) -> None:
        """Be the callable over the level ``root``, whose calls ``layout`` reads, whose
        inputs are positional in ``order`` and which a traced call names by ``key`` (a
        primal's: :func:`_key_of`)."""
        self._root = root
        sig = root.sig
        self.name = root.label
        self.inputs = tuple(n for n in order if n in sig.inputs)
        self.outputs = sig.outputs
        self.finishes_terminated = sig.finishes
        differentiable = any(sig.differentiable(n) for n in sig.inputs)
        self.wrt = tuple(self._root.wrt) if differentiable else ()
        self._layout = layout
        self._plans = BoundSets()
        self._derived = {}
        self._key = _key_of(self) if key is None else key
        _TRACED.setdefault(self._key, self)

    def _function_of(self, level) -> TorchFunction:
        """The function over ``level``, a derivative of this one's kernel, made once.
        Its planes are the component-major ones this bridge holds."""
        with LOCK:
            function = self._derived.get(level)
            if function is None:
                function = object.__new__(TorchFunction)
                key = "/".join((self._key, *_words_to(self._root, level)))
                function._adopt(
                    level, CallLayout(_WHO, "component"), level.sig.inputs, key
                )
                self._derived[level] = function
            return function

    def __repr__(self) -> str:
        return (
            f"TorchFunction({self.name!r}, inputs={list(self.inputs)}, "
            f"outputs={list(self.outputs)}, wrt={list(self.wrt)})"
        )

    def __call__(self, *args, out=None, **kwargs):
        """Run the kernel on ``args`` / ``kwargs`` (tensors, in input order or by name);
        its outputs (bare when there is one).

        :param out: tensors to write the outputs into (a tuple in output order, or a
            dict by name), zeroed first; the others are made here.
        """
        if out is None and torch.compiler.is_compiling():
            planes = self._launchable(arguments(self.name, self.inputs, args, kwargs))
            if planes is not None:
                made = _LAUNCH(self._key, planes)
                return tuple(made) if len(made) > 1 else made[0]
        return self._eager(args, kwargs, out)

    def _launchable(self, values) -> list | None:
        """The planes the operator takes for a traced call over ``values``, or ``None``
        where the call needs what only eager code does (a copy, a cast, a move, a
        layout to read or refuse)."""
        sig = self._root.sig
        planes = {k: v for k, v in values.items() if not sig.is_cell(k)}
        if not all(isinstance(v, torch.Tensor) for v in planes.values()):
            return None
        first = next(iter(planes.values()))
        n, device = first.shape[-1], first.device
        floats = {
            v.dtype
            for k, v in values.items()
            if sig.is_float(k) and isinstance(v, torch.Tensor)
        }
        if len(floats) != 1 or not floats <= {torch.float32, torch.float64}:
            return None
        mode = "float32" if torch.float32 in floats else "float64"
        vectors = [k for k in planes if is_vector(sig, k)]
        stated = self._layout.stated
        if stated == "sample" or (
            stated == "auto"
            and vectors
            and all(planes[k].shape[0] == planes[k].shape[1] for k in vectors)
        ):
            return None
        if not self.wrt and any(v.requires_grad for v in planes.values()):
            return None
        made = []
        for name, value in values.items():
            want = _dtype(sig, name, mode)
            if sig.is_cell(name) and isinstance(value, numbers.Real):
                value = torch.full((1,), value, dtype=want, device=device)
            elif not (
                isinstance(value, torch.Tensor)
                and value.layout == torch.strided
                and value.is_contiguous()
                and (value.dtype, value.device) == (want, device)
                and tuple(value.shape) == sig.shape(name, n)
            ):
                return None
            made.append(value)
        return made

    @torch.compiler.disable
    def _eager(self, args, kwargs, out):
        """The call as eager code, which a compiled region breaks its graph for."""
        given = given_out(self.name, self.outputs, out)
        values, device, n, mode, made, layout = self._values(
            args, kwargs, given, may_make=lambda device: not _capturing(device)
        )
        asks = torch.is_grad_enabled() and any(
            v.requires_grad
            for k, v in values.items()
            if self._root.sig.differentiable(k)
        )
        if asks and not self.wrt:
            self._refuse_forward_only()
        recording = asks and any(values[k].requires_grad for k in self.wrt)
        self._check_out(given, values, device, n, mode, layout, recording)
        reordered = self._reordered(given, layout)
        if _capturing(device) and len(given) != len(self.outputs):
            raise HawkError(
                f"{_WHO}: {self.name!r}: a CUDA graph capture is open, so pass out= with "
                "the tensors that fn.prepare(...) returned"
            )
        direct = {k: v for k, v in given.items() if k not in reordered}
        call = _Call(self, mode, device, n, direct, recording, made)
        with torch.set_grad_enabled(recording):
            outputs = _Node.apply(call, *values.values(), *direct.values())
        outputs = self._in_layout(dict(zip(self.outputs, outputs)), layout)
        with torch.set_grad_enabled(recording):
            for name in reordered:
                outputs[name] = given[name].copy_(outputs[name])
        result = tuple(outputs.values())
        return result[0] if len(result) == 1 else result

    def prepare(self, *args, out=None, backward=False, **kwargs):
        """Deploy the kernel and bind it to these tensors before a graph capture, without
        launching, and keep the bound plan as long as the function. ``args``, ``kwargs``
        and ``out`` are those of the call; ``backward=True`` also binds the reverse
        kernel for a backward inside the capture. The plan is bound for the stream that
        is current now.

        :returns: the output tensors, as the call returns them: pass them as ``out=``.
        """
        given = given_out(self.name, self.outputs, out)
        values, device, n, mode, _made, layout = self._values(
            args, kwargs, given, may_make=lambda device: False
        )
        if _capturing(device):
            raise HawkError(
                f"{_WHO}: {self.name!r}: prepare() binds a plan, which cannot be done "
                "while a graph capture is open; call it before the capture"
            )
        if backward and not self.wrt:
            self._refuse_forward_only()
        self._check_out(given, values, device, n, mode, layout, backward)
        for name in self._reordered(self.outputs, layout):
            self._allow(False, name, "is returned sample-major", "(width, n)")
        outputs = self._outputs(given, values, device, n, mode)
        stream = _stream_of(device)
        plain = {k: v.detach() for k, v in values.items()}
        made = {k: v.detach() for k, v in outputs.items()}
        self._forward_set(plain, made, mode, device, stream, keep=True, pin=True)
        if backward:
            self._reverse_set(plain, mode, device, n, stream, keep=True, pin=True)
        result = tuple(outputs.values())
        return result[0] if len(result) == 1 else result

    def _refuse_forward_only(self):
        raise HawkError(
            f"{_WHO}: {self.name!r} was wrapped with wrt=() (forward-only): it has no "
            "derivative; wrap it without wrt=() to differentiate it, or call it under "
            "torch.no_grad()"
        )

    def _check_tangents(self, moving) -> None:
        """Refuse a forward-mode tangent on an input this function does not
        differentiate: it would be dropped."""
        if not self.wrt:
            self._refuse_forward_only()
        fixed = [name for name in moving if name not in self.wrt]
        if fixed:
            raise HawkError(
                f"{_WHO}: {self.name!r}: {fixed[0]!r} carries a tangent and is not in "
                f"wrt= {list(self.wrt)}; wrap the kernel with it in wrt="
            )

    # -- the arguments ---------------------------------------------------------------
    def _values(self, args, kwargs, given, *, may_make) -> tuple:
        """``({input: tensor}, device, sample count, float mode, made, layout)`` of a
        call, each input given once, checked against what the kernel declares and made
        component-major and contiguous. ``given`` are the ``out=`` tensors, which help
        to read the layout. ``made`` says whether the bridge made a tensor for an input,
        which ``may_make(device)`` has to allow."""
        values = arguments(self.name, self.inputs, args, kwargs)
        sig = self._root.sig
        planes = {k: v for k, v in values.items() if not sig.is_cell(k)}
        for name, tensor in (*planes.items(), *given.items()):
            self._check_tensor(name, tensor)
        devices = {str(a.device): name for name, a in planes.items()}
        if len(devices) > 1:
            raise ValueError(
                f"{self.name}: the planes of one call live on one device, got "
                f"{ {name: device for device, name in devices.items()} }"
            )
        layout = self._layout.read(
            self.name,
            sig,
            {k: v.shape for k, v in planes.items()},
            {k: v.shape for k, v in given.items()},
            stacklevel=5,
        )
        n = sample_count(self.name, sig, planes, layout)
        device = next(iter(planes.values())).device
        for name, value in values.items():
            if sig.is_cell(name) and not isinstance(value, numbers.Real):
                self._check_param(name, value)
        mode = self._mode(values)
        made = []
        allowed = may_make(device)
        for name, value in planes.items():
            reorder = layout == "sample" and is_vector(sig, name)
            dense = value.T if reorder else value
            if not dense.is_contiguous():
                if value.is_contiguous():
                    self._allow(allowed, name, "is sample-major", "(width, n)")
                else:
                    self._allow(allowed, name, "is not contiguous", "a contiguous one")
                    warn_noncontiguous(name, stacklevel=5)
                dense = dense.contiguous()
                made.append(name)
            values[name] = dense
        for name, value in values.items():
            want = _dtype(sig, name, mode)
            if not isinstance(value, torch.Tensor):
                self._allow(allowed, name, "is a number", "a one-element tensor")
                if not (sig.is_float(name) or isinstance(value, numbers.Integral)):
                    raise TypeError(f"{self.name}: {name!r} is an integer Param")
                values[name] = torch.full((1,), value, dtype=want, device=device)
                made.append(name)
                continue
            if sig.is_cell(name):
                value = value if value.shape == (1,) else value.reshape(1)
                if value.device != device:
                    self._allow(allowed, name, f"is on {value.device}", str(device))
                    value = value.to(device)
                    made.append(name)
            if value.dtype != want:
                if not sig.is_float(name):
                    raise TypeError(
                        f"{self.name}: {name!r} is {value.dtype}, expected {want}"
                    )
                have, wide = (
                    str(d).removeprefix("torch.") for d in (value.dtype, want)
                )
                self._allow(allowed, name, f"is {have}", wide)
                # past _eager, the frame torch.compiler.disable puts around it and
                # __call__
                warn_promoted(name, have, wide, stacklevel=5)
                value = value.to(want)
                made.append(name)
            values[name] = value
        return values, device, n, mode, bool(made), layout

    def _mode(self, values) -> str:
        """The float mode of a call over ``values``, read off its float tensors."""
        sig = self._root.sig
        floats = [
            (k, v.dtype)
            for k, v in values.items()
            if sig.is_float(k) and isinstance(v, torch.Tensor)
        ]
        return call_mode(f"{_WHO} {self.name}", floats, promote=True)

    def _allow(self, allowed, name, found, wanted) -> None:
        """Refuse the tensor the bridge would have to make for input ``name`` where a
        plan is bound ahead of its launch."""
        if not allowed:
            raise HawkError(
                f"{_WHO}: {self.name!r}: {name!r} {found}, and the tensor made from it "
                "cannot be bound ahead of a graph capture; pass it as " + wanted
            )

    def _check_tensor(self, name, tensor) -> None:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"{self.name}: {name!r} must be a torch.Tensor, got "
                f"{type(tensor).__name__}"
            )
        if tensor.layout != torch.strided:
            raise ValueError(
                f"{self.name}: {name!r} must be a strided tensor; pass {name}.to_dense()"
            )

    def _check_param(self, name, value) -> None:
        if not isinstance(value, torch.Tensor):
            raise TypeError(
                f"{self.name}: Param {name!r} is a number or a one-element tensor, got "
                f"{type(value).__name__}"
            )
        self._check_tensor(name, value)
        if value.numel() != 1:
            raise ValueError(
                f"{self.name}: Param {name!r} is one number, got shape "
                f"{tuple(value.shape)}"
            )

    def _check_out(self, given, values, device, n, mode, layout, recording) -> None:
        """Check each ``out=`` tensor against its output, in the call's layout, and
        against the inputs whose memory the launch would overwrite."""
        sig = self._root.sig
        for name, tensor in given.items():
            if not tensor.is_contiguous():
                raise ValueError(
                    f"{self.name}: out[{name!r}] is not contiguous; pass a contiguous "
                    "tensor to write into"
                )
            shape, dtype = sample_shape(sig, name, n, layout), _dtype(sig, name, mode)
            if (tuple(tensor.shape), tensor.device, tensor.dtype) != (
                shape,
                device,
                dtype,
            ):
                raise ValueError(
                    f"{self.name}: out[{name!r}] must be {shape} {dtype} on {device}"
                )
            carried = name in sig.state or name == sig.terminated
            for key, value in values.items():
                if self._address(tensor) != self._address(value):
                    continue
                if not (carried and key == name):
                    raise ValueError(
                        f"{self.name}: out[{name!r}] is the memory of the input "
                        f"{key!r}, which the call overwrites; pass another tensor"
                    )
                if recording or _tangents({key: value}):
                    raise ValueError(
                        f"{self.name}: out[{name!r}] is the input tensor, and the step "
                        "overwrites the value its gradient needs; pass a new tensor"
                    )

    def _address(self, tensor) -> int:
        """Where ``tensor``'s memory is, for a call that writes ``out=``."""
        try:
            return tensor.data_ptr()
        except RuntimeError as error:
            raise HawkError(
                f"{_WHO}: {self.name!r}: out= is not served under a torch.func "
                "transform, whose tensors have no memory of their own; leave it out"
            ) from error

    def _reordered(self, names, layout) -> list:
        """Those of the outputs ``names`` that a call read as ``layout`` copies to or
        from component-major."""
        sig = self._root.sig
        return [n for n in names if layout == "sample" and is_vector(sig, n)]

    def _in_layout(self, outputs, layout) -> dict:
        """The component-major ``outputs`` of a launch in the call's layout."""
        for name in self._reordered(outputs, layout):
            outputs[name] = outputs[name].T.contiguous()
        return outputs

    def _outputs(self, given, values, device, n, mode) -> dict:
        """``{output name: tensor}`` in output order: the given ones, the others made."""
        sig = self._root.sig
        outputs = {}
        for name in self.outputs:
            tensor = given.get(name)
            if tensor is None:
                tensor = torch.empty(
                    sig.shape(name, n), dtype=_dtype(sig, name, mode), device=device
                )
            outputs[name] = tensor
        return outputs

    # -- the bound sets ----------------------------------------------------------------
    def _bound(self, level, device, stream, arrays, make, *, keep, pin):
        """The bound set of ``level`` over ``arrays``: a new one that is dropped after
        its launch unless ``keep``; inside a capture it must exist already."""
        capturing = _capturing(device)
        if not (keep or capturing):
            return make()
        key = set_key(level, device, stream, arrays, torch.Tensor.data_ptr)
        entry = self._plans.get(key, None if capturing else make, pin=pin or capturing)
        if entry is None:
            raise HawkError(
                f"{_WHO}: {level.label!r} has no plan bound to these tensors on this "
                "stream, and a CUDA graph capture is open (a plan cannot be bound inside "
                "one); call fn.prepare(...) with the same tensors on the captured stream "
                "(backward=True for a backward inside the capture) before it"
            )
        return entry

    def _forward_set(self, values, outputs, mode, device, stream, *, keep, pin=False):
        """The bound kernel over the inputs ``values`` and the outputs ``outputs``. A
        carried plane is both, so the key holds the two tensors."""
        arrays = {**values, **{f"out {name}": a for name, a in outputs.items()}}
        planes = {**values, **outputs}
        return self._bound(
            self._root,
            device,
            stream,
            arrays,
            lambda: bind(self._root, mode, planes, stream),
            keep=keep,
            pin=pin,
        )

    def _reverse_set(self, values, mode, device, n, stream, *, keep, pin=False):
        """The bound reverse kernel over the primal ``values``; its cotangent and
        gradient planes are the bridge's own."""
        level = reverse_of(self._root, self.outputs)[0]
        sig = level.sig
        primals = {k: v for k, v in values.items() if k in sig.inputs}

        def make():
            planes = dict(primals)
            for name in (*sig.inputs, *sig.outputs):
                if name not in planes:
                    planes[name] = torch.zeros(
                        sig.shape(name, n),
                        dtype=_dtype(sig, name, mode),
                        device=device,
                    )
            return bind(level, mode, planes, stream)

        return self._bound(level, device, stream, primals, make, keep=keep, pin=pin)

    # -- the passes --------------------------------------------------------------------
    def _run(self, call, values, given) -> dict:
        """The forward of ``call``: its outputs, written by one launch."""
        sig = self._root.sig
        outputs = self._outputs(given, values, call.device, call.n, call.mode)
        plain = {k: v.detach() for k, v in values.items()}
        made = {k: v.detach() for k, v in outputs.items()}
        stream = _stream_of(call.device)
        entry = self._forward_set(
            plain, made, call.mode, call.device, stream, keep=call.keep
        )
        # a carried plane and the finished mask start as a copy of their input
        for name, tensor in made.items():
            if name not in sig.state and name != sig.terminated:
                tensor.zero_()
            elif tensor.data_ptr() != plain[name].data_ptr():
                tensor.copy_(plain[name])
        launch(entry)
        if call.recording:
            # derived now, so that backward derives nothing
            reverse_of(self._root, self.outputs)
        return outputs

    def _tangent(self, call, values, tangents) -> dict:
        """``{output: tangent}`` of the float outputs along the input ``tangents``, by
        a call of the function over the tangent kernel hawk derives. A carried-state
        kernel's is the tangent of its one-step function."""
        sig = self._root.sig
        level = self._root.step_function() if sig.state else self._root
        forward = self._function_of(level.derived("jvp"))
        names = level.names("jvp")
        mask = values[sig.terminated] if sig.state and sig.terminated else None
        planes = {k: v for k, v in values.items() if k in forward._root.sig.inputs}
        for name in level.wrt:
            tangent = tangents[name]
            if tangent is None:
                continue
            if mask is not None and not sig.is_cell(name):
                tangent = tangent.masked_fill(mask, 0)
            planes[names[name]] = tangent.contiguous()
        made = forward._called(planes, call)
        # the one-step function writes each carried plane under its next value's name
        step_name = {}
        if sig.state:
            step_name = {plane: o for o, plane in level.kernel.next_values.items()}
        found = {}
        for name in self.outputs:
            if name == sig.terminated or not sig.is_float(name):
                continue
            tangent = made.get(names.get(step_name.get(name, name)))
            if tangent is not None and mask is not None and name not in sig.cells:
                if name in sig.state and tangents.get(name) is not None:
                    tangent = finished_identity(
                        torch.where, mask, tangents[name], tangent
                    )
                else:
                    tangent = tangent.masked_fill(mask, 0)
            found[name] = tangent
        return found

    def _vmap(self, call, size, dims, tensors) -> tuple:
        """``(outputs, the batch axis of each)`` of ``size`` calls that ``torch.func.vmap``
        batched along ``dims``. The batch folds into the sample axis, one call; where a
        sum over samples or a batched ``Param`` would mix the entries, each entry is a
        call of its own."""
        sig = self._root.sig
        planes = list(zip(self.inputs, tensors, dims))
        if (
            sig.cells
            or sig.per_cell
            or any(dim is not None for name, _, dim in planes if sig.is_cell(name))
        ):
            rows = [
                _Node.apply(
                    call,
                    *(
                        tensor if dim is None else tensor.select(dim, i).contiguous()
                        for _, tensor, dim in planes
                    ),
                )
                for i in range(size)
            ]
            outputs = tuple(torch.stack(column) for column in zip(*rows))
            return outputs, (0,) * len(outputs)
        folded = [
            tensor if sig.is_cell(name) else _folded(tensor, dim, size)
            for name, tensor, dim in planes
        ]
        made = _Node.apply(call.over(call.n * size), *folded)
        outputs = tuple(o.reshape(*o.shape[:-1], call.n, size) for o in made)
        return outputs, tuple(o.ndim - 1 for o in outputs)

    def _backward(self, call, values, cotangents, wanted, *, again) -> dict:
        """``{input: gradient}`` for the ``wanted`` inputs in :attr:`wrt`, from the
        primal ``values`` and the ``cotangents`` of the outputs; ``again`` asks for
        gradients torch can differentiate."""
        sig = self._root.sig
        level, names, seeds = reverse_of(self._root, self.outputs)
        mask = values[sig.terminated] if sig.state and sig.terminated else None
        # the step reverse reads no mask, and a cell it sums would take a finished
        # sample's seed
        unseeded = set()
        if mask is not None and level.sig.cells:
            unseeded = {seed for seed in seeds if not level.sig.is_cell(seed)}
        reverse = self._reverse_call if again else self._reverse_launch
        fed = {seed: cotangents[output] for seed, output in seeds.items()}
        planes = reverse(call, level, values, fed, unseeded, mask)
        grads = {k: planes[names[k]] for k in wanted if k in self.wrt}
        if mask is None:
            return grads
        for name, grad in grads.items():
            if sig.is_cell(name):
                continue
            if name in sig.state and cotangents[name] is not None:
                # a finished sample did not step: its incoming gradient passes through
                grads[name] = finished_identity(
                    torch.where, mask, cotangents[name], grad
                )
            else:
                grads[name] = grad.masked_fill(mask, 0)
        return grads

    def _reverse_launch(self, call, level, values, seeds, unseeded, mask) -> dict:
        """The planes the reverse kernel ``level`` writes, by one launch of a bound set
        over the bridge's own planes: values torch does not differentiate."""
        stream = _stream_of(call.device)
        values = {k: v.detach() for k, v in values.items()}
        entry = self._reverse_set(
            values, call.mode, call.device, call.n, stream, keep=call.keep
        )
        with entry.lock:
            for name, seed in seeds.items():
                plane = entry.planes[name]
                if seed is None:
                    plane.zero_()
                    continue
                plane.copy_(seed)
                if name in unseeded:
                    plane.masked_fill_(mask, 0)
            for name in level.sig.outputs:
                entry.planes[name].zero_()
            launch(entry)
            planes = {name: entry.planes[name] for name in level.sig.outputs}
            if call.keep or _capturing(call.device):
                planes = {name: plane.clone() for name, plane in planes.items()}
        return planes

    def _reverse_call(self, call, level, values, seeds, unseeded, mask) -> dict:
        """The planes the reverse kernel ``level`` writes, by a call of the function
        over it, which torch records and differentiates as any other."""
        reverse = self._function_of(level)
        planes = {k: v for k, v in values.items() if k in level.sig.inputs}
        for name, seed in seeds.items():
            if seed is None:
                continue
            if name in unseeded:
                seed = seed.masked_fill(mask, 0)
            planes[name] = seed.contiguous()
        return reverse._called(planes, call)

    def _called(self, planes, call) -> dict:
        """``{output: tensor}`` of a call over ``planes`` in the mode, place and sample
        count of ``call``, an input they do not hold being zero."""
        sig = self._root.sig
        args = [
            planes[name]
            if name in planes
            else torch.zeros(
                sig.shape(name, call.n),
                dtype=_dtype(sig, name, call.mode),
                device=call.device,
            )
            for name in self.inputs
        ]
        if call.traced:
            made = _LAUNCH(self._key, args)
        else:
            made = self(*args)
            if len(self.outputs) == 1:
                made = (made,)
        return dict(zip(self.outputs, made))
