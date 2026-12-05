# Interoperability

hawk itself crosses exactly one boundary: binding a plane on the **host**.
Everything on the **device** crosses through
[eagle](https://amasat01.github.io/eagle/) instead — hawk compiles a device
artifact but never launches one (see
[Stop when you're done](tutorials/03_stop_when_youre_done)) — so this page
covers the host crossing in full and then hands off.

## DLPack is the contract

Every device crossing in the family is a DLPack exchange, stated once in
[raptor's interoperability page](https://amasat01.github.io/raptor/content/interop_protocols.html).
Below are hawk's own crossings.

## The host crossing: the buffer protocol, zero-copy

This page is explicitly about the runtime/binding layer itself, so its
examples spell out `hawk.runtime`/`rt.load`/`rt.run` rather than hawk's
top-level `hawk.load`/`hawk.run` doors (the same functions, re-exported).
For everyday use, call the kernel, `k(...)`; [Your first kernel](tutorials/01_your_first_kernel) teaches the build.

`hawk.runtime` binds a plane by **address**, through the Python buffer
protocol (`ctypes` over `memoryview`) — not through numpy specifically.
Any C-contiguous, writable object that exports a buffer binds the same way:
a numpy array, or the numpy view of a CPU `torch` tensor (`tensor.numpy()`,
which shares the tensor's own memory rather than copying it).

```python
import pathlib
import tempfile

import hawk
from hawk import Mutable, Param, Scalar
from hawk.artifact import build
import hawk.runtime as rt

@hawk.kernel
def scale(x: Scalar, a: Param, b: Param, y: Mutable[Scalar]):
    y = a * x + b

work_dir = pathlib.Path(tempfile.mkdtemp())
build(scale, work_dir, targets=("host",))
k = rt.load(work_dir, "scale")
```

```python
import torch

x = torch.arange(8, dtype=torch.float64)
y = torch.zeros(8, dtype=torch.float64)
rt.run(k, x=x.numpy(), a=2.0, b=1.0, y=y.numpy())
print(y)   # written in place through the shared buffer -- no copy back
# tensor([ 1.,  3.,  5.,  7.,  9., 11., 13., 15.], dtype=torch.float64)
```

Two things this binding does **not** do, both deliberate:

- It never allocates: every output plane is the caller's own, written in
  place. hawk scratch-allocates nothing a kernel writes into.
- It refuses a read-only or non-contiguous buffer outright, naming the slot
  — binding by address means a copy would silently drop a kernel's writes
  or freeze an input's later updates, so hawk never falls back to one.

## Layouts: component-major planes, sample-major views

A per-sample vector plane is **component-major**: a `Vector[3]` plane over
`N` samples is shaped `(3, N)`, one contiguous row per component. Most array
code stores per-sample vectors **sample-major**, `(N, 3)`. `hawk.runtime`
accepts a sample-major plane only when no copy is needed:

- An `(N, 3)` array whose transpose is C-contiguous (for example `x.T` of a
  contiguous `(3, N)` array) already holds the `(3, N)` bytes. It binds
  zero-copy, input or output, and the kernel's writes land in the caller's
  storage. The sample count is read from its leading axis.
- Any other `(N, 3)` array, such as a plain C-contiguous one, would need a
  copy, so it is refused, naming the argument, both shapes and the fix:
  pass `np.ascontiguousarray(x.T)`, allocate the plane as `(3, N)`, or launch
  through eagle, which copies it for you with an `eagle.LayoutWarning`.
- A square `(3, 3)` plane at `N == 3` reads both ways, as component-major
  `(3, N)` and as sample-major `(N, 3)`, so hawk will not guess: it is refused,
  naming the argument, its shape, both readings and the two fixes below. A
  square matrix head with `N == R == C` is refused the same way.

**Saying which axis holds the samples.** Both fixes are zero-copy, and neither
changes a shape that is not ambiguous:

- Per call: `hawk.run(k, ..., layout="samples_first")` (planes are `(N, 3)`) or
  `layout="samples_last"` (planes are `(3, N)`, native) resolves every ambiguous
  plane of that call. `hawk.plan(k).bind(..., layout=...)` and `Plan.run` take the same `layout=`.
- Per array: `hawk.samples_first(x)` or `hawk.samples_last(x)` wraps one
  argument. It is honoured for any shape, a marker that contradicts the shape
  is refused naming the argument, and it wins over the call's `layout=`.

`samples_first` still needs an array hawk can bind by address, so the `(N, 3)`
plane must be a free transposed view as above. The markers are shared with
eagle (`eagle.samples_first` / `eagle.samples_last`): each package accepts the
other's, since a marker is any object carrying `__raptor_samples_axis__`
(`"first"` or `"last"`) and the wrapped array as `.array`.

Scalar planes are one-dimensional and are not affected.

**One sample** is a plane whose shape is its per-sample head: a 0-d array for
a `Scalar` plane, `(3,)` for a `Vector[3]`, `(R, C)` (or the flat `(R*C,)`) for
a `Matrix[R, C]`. Its bytes are the `(3, 1)` plane, so `hawk.runtime` binds it
at its own address as a batch of one, and the kernel writes land in the
caller's 0-d or `(3,)` array. A shape that
is also a batch stays a batch: `(1,)` on a scalar plane, `(3, 1)`, `(1, 3)` and
`(3, 3)`. A call that mixes one sample with a batch is refused, naming both,
and so is a Python number bound to a plane (there is no address to bind:
pass `np.array(x)`). eagle's own entry points apply the same rule and also accept
numbers for inputs and return head-shaped results; see
[Stop when you're done](tutorials/03_stop_when_youre_done.ipynb).

## Advanced: launch the persistent entry yourself

Only needed if you launch hawk's compiled entries yourself instead of through eagle.

A stepping kernel that hawk marks `auto` also gets a `<name>_persist` entry, which runs warp-converged: the lanes of a warp claim samples together and work in chunks. If you launch it yourself, it takes the fused entry's arguments and then `hawk_next` (a `uint32` you zero), `hawk_util` (two `uint64`, or null), `hawk_steps` (a `uint32` you zero, or null), `hawk_stepsum` (a `uint64` you zero, or null) and, last, `hawk_chunk`: a `uint32` giving the steps between chunk heads. It must be a power of two; `0` runs each sample whole. Launch it with a block size that is a multiple of 32. The results agree with the fused entry's within floating-point rounding (step counts exactly), and are the same bits for any chunk.

The kernel's sidecar carries `fp64_ops_ir`: one step's 64-bit floating-point operation count, counted in the IR. It is the cost of a step, useful for choosing a chunk length; the compiler fuses and shares operations, so the machine issues fewer. Read it from `artifact.sidecar` like any other field; it is absent for a kernel that does not step.

Sidecar schema is v3: `cells` (each cell's operation and width) replaces `sample_sums`, and a split kernel adds `stages` (a cell only a later stage reads is marked `internal`). An eagle that predates v3 refuses the artifact.

## torch: a kernel inside an autograd program

`hawk.frameworks.torch.function` wraps a per-sample kernel as a callable over
torch tensors, on the CPU or on torch's current CUDA stream, with no host
synchronisation. Importing `hawk` does not import torch.

```python
from hawk.frameworks import torch as hawk_torch

fn = hawk_torch.function(drag)          # drag(v, cd, terminated) -> a
a = fn(v, cd, terminated)               # v: (3, n); cd: a number or a one-element tensor
(a * weights).sum().backward()          # fills v.grad and cd.grad
```

A scalar plane is `(n,)`. A vector or matrix plane is `(width, n)`
(component-major) or `(n, width)` (sample-major), the same for every array of a
call. `layout="auto"`, the default, reads it from the shapes and refuses a call where
nothing tells (`n` equal to `width`); `layout="component"` or `layout="sample"`
states it. Results, gradients and `out=` are in the call's layout. A sample-major or
non-contiguous input is copied with a `LayoutWarning` (`layout="component"` is the
form without copies), and `out=` is contiguous. `hawk.frameworks.warp` and
`hawk.frameworks.jax` read layouts by the same rule. A call runs in
float32 or float64; a float32 plane in a float64 call is cast up with a
`LayoutWarning`. A `Param` is a number, which carries no gradient, or a one-element
tensor. Gradients are reverse mode, for the names in `wrt=` (by default every float
input the kernel reads). With `create_graph=True` the gradient is differentiable
again, to any depth: each order runs the reverse kernel hawk derives from the one
below.
Forward-mode AD (`torch.autograd.forward_ad`) runs the tangent kernel hawk derives
and composes with the reverse. The transforms of `torch.func` (`grad`, `vjp`, `jvp`,
`jacrev`, `jacfwd`, `hessian`, `vmap`) run through the same kernels; `vmap` folds the
batch into the sample axis, or runs entry by entry where a sum over samples or a
batched `Param` would mix the entries, and `out=` is refused under a transform.
`torch.compile(fullgraph=True)` traces through a call whose planes can be launched
as they are (component-major, contiguous, one float dtype and device, no `out=`);
any other call breaks the graph and runs as eager code.
A kernel that carries state returns the stepped planes as new tensors, so the
inputs keep the values before the step. `out=` writes into your own tensors; pass
`buffer.detach()` for a buffer you reuse across recorded calls.

To record a call in `torch.cuda.graph`, bind it first on the stream you capture,
with every `Param` as a tensor and no plane to cast or copy:

```python
stream = torch.cuda.Stream()
with torch.cuda.stream(stream):
    a = fn.prepare(v, cd, terminated, backward=True)

graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph, stream=stream):
    out = fn(v, cd, terminated, out=(a,))
    grads = torch.autograd.grad((out * weights).sum(), (v, cd))
graph.replay()
```

## The device crossing: eagle

A compiled device artifact (`.ptx`/`.cubin`, from
`hawk.artifact.build(..., targets=("cuda",))`) is loaded and launched by eagle, which is where
`cupy`, CUDA `torch` tensors, Warp arrays and JAX arrays cross — through the same
DLPack contract raptor's matrix certifies. The gradients of a hawk-derived kernel
cross too: `jax.grad`, torch autograd and `wp.Tape` each read one
(`JX-GRAD-TRANSFORMS`, `T-GRAD-AUTOGRAD`, `T-GRAD-FUNC`, `WP-GRAD-TAPE`). See:

- [eagle's interoperability pages](https://amasat01.github.io/eagle/) for
  the device-side numpy/cupy/torch crossing eagle performs on hawk's
  behalf.
- A hawk bundle also carries a `host` build (a `.so` with the same sidecar). eagle runs it on a
  CPU, and a C++ program with no Python can load it; see
  [Embed a compiled kernel in your own C++ program](https://amasat01.github.io/eagle/content/userguide/cpp/c4_embed_a_kernel.html).
- [raptor's interoperability certification matrix](https://amasat01.github.io/raptor/content/interop_protocols.html)
  for the family-wide, row-cited statement of what is certified — the
  authority this page defers to for anything about the device side.

:::{admonition} JAX and other frameworks
:class: note

JAX arrays are certified for eagle's device crossings (raptor's `JX-*` rows,
Python 3.12 and newer). `tensorflow`/`keras` is DLPack-capable and foreseen,
not certified today: treat a claim that it works now as a documentation bug,
here or upstream.
:::
