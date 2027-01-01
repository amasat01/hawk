# Interoperability

hawk itself crosses exactly one boundary: binding an array on the **host**.
Everything on the **device** crosses through `hawk.deploy` and its plans instead
(see [Stop when you're done](tutorials/03_stop_when_youre_done)), so this page
covers the host crossing in full and then points to the device side.

## DLPack is the contract

Every device crossing in the family is a DLPack exchange. Below are hawk's own crossings.

## The host crossing: the buffer protocol, zero-copy

For everyday use, call the kernel, `k(...)`; [Your first kernel](tutorials/01_your_first_kernel) teaches the build.

`hawk.runtime` binds an array by **address**, through the Python buffer
protocol (`ctypes` over `memoryview`) — not through numpy specifically.
Any C-contiguous, writable object that exports a buffer binds the same way:
a numpy array, or the numpy view of a CPU `torch` tensor (`tensor.numpy()`,
which shares the tensor's own memory rather than copying it).

```python
import pathlib
import tempfile

import hawk
from hawk import Mutable, Param, Scalar

@hawk.kernel
def scale(x: Scalar, a: Param, b: Param, y: Mutable[Scalar]):
    y = a * x + b

work_dir = pathlib.Path(tempfile.mkdtemp())
hawk.build([scale], work_dir, targets=("host",))
k = hawk.load(work_dir, "scale")
```

```python
import torch

x = torch.arange(8, dtype=torch.float64)
y = torch.zeros(8, dtype=torch.float64)
hawk.run(k, x=x.numpy(), a=2.0, b=1.0, y=y.numpy())
print(y)   # written in place through the shared buffer -- no copy back
# tensor([ 1.,  3.,  5.,  7.,  9., 11., 13., 15.], dtype=torch.float64)
```

Two things this binding does **not** do, both deliberate:

- It never allocates: every output array is the caller's own, written in
  place. hawk scratch-allocates nothing a kernel writes into.
- It refuses a read-only or non-contiguous buffer outright, naming the slot
  — binding by address means a copy would silently drop a kernel's writes
  or freeze an input's later updates, so hawk never falls back to one.

## Layouts: component-major arrays, sample-major views

A per-sample vector array is **component-major**: a `Vector[3]` array over
`N` samples is shaped `(3, N)`, one contiguous row per component. Most array
code stores per-sample vectors **sample-major**, `(N, 3)`. `hawk.runtime`
accepts a sample-major array only when no copy is needed:

- An `(N, 3)` array whose transpose is C-contiguous (for example `x.T` of a
  contiguous `(3, N)` array) already holds the `(3, N)` bytes. It binds
  zero-copy, input or output, and the kernel's writes land in the caller's
  storage. The sample count is read from its leading axis.
- Any other `(N, 3)` array, such as a plain C-contiguous one, would need a
  copy, so it is refused, naming the argument, both shapes and the fix:
  pass `np.ascontiguousarray(x.T)`, or allocate the array as `(3, N)`. A launch binds by address and never copies.
- A square `(3, 3)` array at `N == 3` reads both ways, as component-major
  `(3, N)` and as sample-major `(N, 3)`, so hawk will not guess: it is refused,
  naming the argument, its shape, both readings and the two fixes below. A
  square matrix head with `N == R == C` is refused the same way.

**Saying which axis holds the samples.** Both fixes are zero-copy, and neither
changes a shape that is not ambiguous:

- Per call: `hawk.run(k, ..., layout="samples_first")` (arrays are `(N, 3)`) or
  `layout="samples_last"` (arrays are `(3, N)`, native) resolves every ambiguous
  array of that call. `hawk.plan(k).bind(..., layout=...)` and a plan call take the same `layout=`.
- Per array: `hawk.samples_first(x)` or `hawk.samples_last(x)` wraps one
  argument. It is honoured for any shape, a marker that contradicts the shape
  is refused naming the argument, and it wins over the call's `layout=`.

`samples_first` still needs an array hawk can bind by address, so the `(N, 3)`
array must be a free transposed view as above. A marker is any object carrying `__raptor_samples_axis__`
(`"first"` or `"last"`) and the wrapped array as `.array`.

Scalar arrays are one-dimensional and are not affected.

**One sample** is an array whose shape is its per-sample head: a 0-d array for
a `Scalar` array, `(3,)` for a `Vector[3]`, `(R, C)` (or the flat `(R*C,)`) for
a `Matrix[R, C]`. Its bytes are the `(3, 1)` array, so `hawk.runtime` binds it
at its own address as a batch of one, and the kernel writes land in the
caller's 0-d or `(3,)` array. A shape that
is also a batch stays a batch: `(1,)` on a scalar array, `(3, 1)`, `(1, 3)` and
`(3, 3)`. A call that mixes one sample with a batch is refused, naming both,
and so is a Python number bound to an array (there is no address to bind:
pass `np.array(x)`). `hawk.deploy` and its plans apply the same rule and also accept
numbers for inputs and return head-shaped results; see
[Stop when you're done](tutorials/03_stop_when_youre_done.ipynb).

## Advanced: launch the persistent entry yourself

Only needed if you launch hawk's compiled entries yourself instead of through `hawk.deploy`.

A stepping kernel that hawk marks `auto` also gets a `<name>_persist` entry, which runs warp-converged: the lanes of a warp claim samples together and work in chunks. If you launch it yourself, it takes the fused entry's arguments and then `hawk_next` (a `uint32` you zero), `hawk_util` (two `uint64`, or null), `hawk_steps` (a `uint32` you zero, or null), `hawk_stepsum` (a `uint64` you zero, or null) and, last, `hawk_chunk`: a `uint32` giving the steps between chunk heads. It must be a power of two; `0` runs each sample whole. Launch it with a block size that is a multiple of 32. The results agree with the fused entry's within floating-point rounding (step counts exactly), and are the same bits for any chunk.

The kernel's description carries `fp64_ops_ir`: one step's 64-bit floating-point operation count, counted in the IR. It is the cost of a step, useful for choosing a chunk length; the compiler fuses and shares operations, so the machine issues fewer. Read it from the description like any other field; it is absent for a kernel that does not step.

In the description, `cells` (each cell's operation and width) replaces `sample_sums`, and a split kernel adds `stages` (a cell only a later stage reads is marked `internal`).

## torch: a kernel inside an autograd program

`hawk.frameworks.torch.function` wraps a per-sample kernel as a callable over
torch tensors, on the CPU or on torch's current CUDA stream, with no host
synchronisation. Importing `hawk` does not import torch.

```python
from hawk import Vector
from hawk.frameworks import torch as hawk_torch


@hawk.kernel
def drag(v: Vector[3], cd: Scalar, a: Mutable[Vector[3]]):
    a = -cd * v


n = 8
v = torch.randn(3, n, dtype=torch.float64, requires_grad=True)
cd = torch.full((n,), 0.5, dtype=torch.float64, requires_grad=True)
weights = torch.ones(3, n, dtype=torch.float64)

fn = hawk_torch.function(drag)          # drag(v, cd) -> a
a = fn(v, cd)                           # v: (3, n); cd: (n,)
(a * weights).sum().backward()          # fills v.grad and cd.grad
```

A scalar array is `(n,)`. A vector or matrix array is `(width, n)`
(component-major) or `(n, width)` (sample-major), the same for every array of a
call. `layout="auto"`, the default, reads it from the shapes and refuses a call where
nothing tells (`n` equal to `width`); `layout="samples_last"` or `layout="samples_first"`
states it. Results, gradients and `out=` are in the call's layout. A sample-major or
non-contiguous input is copied with a `LayoutWarning` (`layout="samples_last"` is the
form without copies), and `out=` is contiguous. `hawk.frameworks.warp` and
`hawk.frameworks.jax` read layouts by the same rule. A call runs in
float32 or float64; a float32 array in a float64 call is cast up with a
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
`torch.compile(fullgraph=True)` traces through a call whose arrays can be launched
as they are (component-major, contiguous, one float dtype and device, no `out=`);
any other call breaks the graph and runs as eager code.
A kernel that carries state returns the stepped arrays as new tensors, so the
inputs keep the values before the step. `out=` writes into your own tensors; pass
`buffer.detach()` for a buffer you reuse across recorded calls.

A call is not recorded inside `torch.cuda.graph`: nothing hawk queues is launched while a stream capture is open, so the call
is refused by name there. Capture your torch work with `keep_graph=True` and add the graph to a hawk graph, which runs it as
one node next to hawk's own steps (`g` is a `hawk.Graph`, see [the graph model](/content/graphs/graph_model)):

```python
model = torch.nn.Linear(8, 8, device="cuda")     # your own module and input
x = torch.randn(4, 8, device="cuda")
# g is a hawk.Graph, built as on the page of the graph model
graph = torch.cuda.CUDAGraph(keep_graph=True)
with torch.cuda.graph(graph):
    out = model(x)
g.add(subgraph=graph, reads={"x": x}, writes={"out": out}, name="model")
```

## The device crossing

A compiled device artifact (`.ptx`/`.cubin`, from
`hawk.build(..., targets=("cuda",))`) is loaded and launched through `hawk.deploy`, which is where
`cupy`, CUDA `torch` tensors, Warp arrays and JAX arrays cross — through the same
DLPack contract `hawk.frameworks.BRIDGES` lists as certified. The gradients of a hawk-derived kernel
cross too: `jax.grad`, torch autograd and `wp.Tape` each read one (the evidence files of each bridge are in
`hawk.frameworks.BRIDGES`). See:

- `hawk.asarray(x, device=...)` and `hawk.to_numpy(x)` move an array across by DLPack, and a plan
  accepts NumPy, CuPy, torch, Warp and JAX arrays where they live.
- A hawk bundle also carries a `host` build (a `.so` with the same description). `hawk.load` runs it on a
  CPU, and a C++ program with no Python can load it.
- `hawk.frameworks.BRIDGES` for the statement of what is certified, bridge by bridge, with the test files
  that are its evidence — the authority this page defers to for anything about the device side.

:::{admonition} JAX and other frameworks
:class: note

JAX arrays are certified for the device crossings (`hawk.frameworks.BRIDGES`,
Python 3.12 and newer). `tensorflow`/`keras` is DLPack-capable and foreseen,
not certified today: treat a claim that it works now as a documentation bug,
here or upstream.
:::
