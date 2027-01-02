---
name: hawk
description: How to write, build, run and differentiate numerical kernels with the hawk Python package (import hawk, distribution raptor-hawk) and its compiled backends. Read it before writing or changing code that uses this package.
---

# hawk

hawk turns a Python function written for ONE sample into a compiled kernel that runs over every sample of your arrays,
and derives its forward-mode and reverse-mode derivatives. The Python package `hawk` traces and checks the kernel; a
compiled backend library builds and runs it, on the host or on a GPU.

## Install

`pip install raptor-hawk` installs the Python front end and the host backend (`raptor-backend-cpu`).
`pip install "raptor-hawk[cuda12]"` (or `[cuda13]`) adds the GPU backend, `"raptor-hawk[embedded-c]"` the C source
exporter. The host backend needs a C++23 compiler: `$HAWK_CXX`, else `$CXX`, else `g++` on `PATH` (on macOS, Homebrew's
LLVM clang). Python 3.12 or newer, NumPy 2.2.5 or newer.

## The smallest program

```python
import numpy as np

import hawk
from hawk import Mutable, Param, Scalar, Vector
from hawk.math import norm


@hawk.kernel
def scale(x: Scalar, a: Param, b: Param) -> Scalar:
    return a * x + b                 # one sample's code; the call runs it for every x


print(scale(np.arange(4.0), 2.0, 1.0))


@hawk.kernel
def speed(v: Vector[3], s: Mutable[Scalar]):
    s = norm(v)                      # assigning a Mutable writes the caller's array


v = np.array([[3.0, 0.0], [4.0, 1.0], [0.0, 0.0]])   # shape (3, n): components first, two samples
s = np.zeros(2)
speed(v, s)
print(s)
```

```text
[1. 3. 5. 7.]
[5. 1.]
```

Calling a kernel builds it on first use (seconds; the build is cached) and runs it over the arrays you pass. A returned
value comes back as a new array; a `Mutable` array is written in place. Arguments go by position or by name.

## Rules that are easy to get wrong

**Every parameter is declared.** The annotation says what the argument is for each sample; an unannotated parameter is
refused. The function's name is the kernel's name in files and the cache; a few names are reserved by the backend
(`read`, for one) and refused at the first build: choose a descriptive one.

| Declaration | What the caller passes |
|---|---|
| `Scalar` | a float array of shape `(n,)`, one value per sample |
| `Vector[W]` | a float array `(W, n)`: components first, samples last |
| `Matrix[R, C]` | a float array `(R*C, n)`, the components in row-major order; read `m[i, j]` |
| `Index` | an `int32` array `(n,)`; any other dtype is refused |
| `Param` | one Python number shared by every sample |
| `Param[Vector[W]]` | one array `(W,)` shared by every sample |
| `Table["i":8]` | one lookup array of 8 values shared by every sample, read `t.at(k)` (the index is clamped) |
| `Mutable[T]` | an output of type `T`, written in place; read before written, it holds the caller's value |
| `Grid["row", "col":4]` | nothing: the launch shape (see the grid section) |
| `-> Scalar` or `return` | nothing: hawk allocates and returns the result |

A `return` of several values (`return r, flag`) needs no `-> Scalar`: with it the kernel is refused ("the return is a
tuple"). A returned name must be new: `return x` of a parameter is refused ("use another name (x_next)").

**The body is traced once, at decoration.** Arguments inside it are symbolic values, so:

- Math comes from `hawk.math` (`sqrt`, `exp`, `norm`, `dot`, `where`, `maximum`, `clip`, `solve`, ...). Python's
  `math` and NumPy functions raise a `TypeError` on a traced value.
- `if`/`else` on a per-sample value is a select: both sides are computed and one is kept. In a lambda write
  `hawk.math.where(cond, a, b)`.
- A loop needs a trip count known at decoration: `for i in range(4):`. A `while` is refused; write
  `for _ in range(CAP):` with `if logical_not(cond): break` as its first statement.
- A plain Python function called with traced values is inlined; `print` inside the body runs once, at decoration.
- A refusal of the body fires at `@hawk.kernel`, with the file and line of the offending statement.

**Arrays are checked, never copied.** Shapes, dtypes and the sample count are checked at every call. float64 is the
default precision; float32 arrays need a float32 build, `hawk.deploy(k, precision="float32")`. A sample-major `(n, W)`
array is refused unless it is the transposed view of a `(W, n)` array, which binds without a copy. For a contiguous
`(n, W)` array the only way is `np.ascontiguousarray(v.T)`, a copy you make. `hawk.samples_first(v)` and
`layout="samples_first"` copy nothing: they name which axis holds the samples of a transposed view or of a square
array whose shape reads both ways.

**The backend follows the arrays.** NumPy arrays run on the host; arrays in device memory (CuPy, a CUDA torch tensor)
run on the GPU. A build makes every target whose backend runs on this machine; `targets=("host",)` states the list.
`hawk.targets.runs_here(target)` says whether a target runs here, and why not.

**The build is cached.** A kernel's build is stored under `$HAWK_CACHE_DIR`, else `$XDG_CACHE_HOME/hawk`, else
`~/.cache/hawk`, keyed by the kernel's definition and the build's settings. Rebuilding an unchanged kernel runs no
compiler; editing the body or changing a setting builds again.

**Errors name the thing and the way out.** Every refusal is a `hawk.HawkError`; a missing compiler or device toolchain
is its subclass `hawk.ToolchainAbsentError`. Read the message: it starts with what refused (`kernel 'name': ...`, or
`the <backend> backend refuses <step>: ...`) and ends with what to write instead.

```python
import numpy as np

import hawk
from hawk import Index, Mutable, Scalar, Table


@hawk.kernel
def lookup(k: Index, gain: Table["i":4], x: Scalar, y: Mutable[Scalar]):
    y = gain.at(k) * x


y = np.zeros(3)
gain = np.array([1.0, 2.0, 3.0, 4.0])
lookup(np.array([0, 3, 9], dtype=np.int32), gain, np.ones(3), y)
print(y)
try:
    lookup(np.array([0.0, 3.0, 9.0]), gain, np.ones(3), y)
except hawk.HawkError as refusal:
    print(refusal)
```

```text
[1. 4. 4.]
kernel 'lookup': argument 'k': expected dtype int32, got float64 — pass np.asarray(k, dtype=np.int32)
```

## Build, load and run explicitly

Calling a kernel is `hawk.deploy(kernel)(...)`. To keep a build in a folder of your own, or to run a built kernel in
another process, use the three steps:

```python
import tempfile

import numpy as np

import hawk
from hawk import Mutable, Param, Vector


@hawk.kernel
def shift(v: Vector[2], d: Param[Vector[2]], w: Mutable[Vector[2]]):
    w = v + d


folder = tempfile.mkdtemp()
hawk.build(shift, folder, targets=("host",))
loaded = hawk.load(folder, "shift")
w = np.zeros((2, 3))
hawk.run(loaded, v=np.ones((2, 3)), d=np.array([10.0, 20.0]), w=w)
print(w)
```

```text
[[11. 11. 11.]
 [21. 21. 21.]]
```

A kernel may return several values: `return r, flag`, without a `-> Scalar`, gives a tuple of arrays. `hawk.deploy` takes the build's settings
(`targets=`, `precision=`, `cache_dir=`). Look up `hawk.deploy`, `hawk.build`, `hawk.load` and `hawk.run` in
reference.jsonl.

## Derivatives

`hawk.diff.vjp(kernel, wrt=...)` derives the reverse mode and `hawk.diff.jvp(kernel, wrt=...)` the forward mode; wrap
either in `hawk.Kernel(name, ...)` to get a kernel you call like any other. The derived kernel's arrays follow two
prefixes: in reverse mode `bar_<output>` is the incoming adjoint (an input) and `bar_<input>` the gradient (written);
in forward mode `dot_<input>` is the tangent (an input) and `dot_<output>` the directional derivative (written). Print
`kernel.arg_spec` to see a kernel's arrays and their roles.

```python
import numpy as np

import hawk
from hawk import Kernel, Mutable, Param, Scalar
from hawk.diff import jvp, vjp


@hawk.kernel
def energy(x: Scalar, k: Param, e: Mutable[Scalar]):
    e = 0.5 * k * x * x


energy_vjp = Kernel("energy_vjp", vjp(energy, wrt=("x", "k")))
energy_jvp = Kernel("energy_jvp", jvp(energy, wrt=("x",)))
print(energy_vjp.arg_spec)

x = np.array([1.0, 2.0, 3.0])
bar_x, bar_k = np.zeros(3), np.zeros(3)
energy_vjp(x=x, k=2.0, bar_e=np.ones(3), bar_x=bar_x, bar_k=bar_k)
print(bar_x, bar_k.sum())

dot_e = np.zeros(3)
energy_jvp(x=x, k=2.0, dot_x=np.ones(3), dot_e=dot_e)
print(dot_e)
```

```text
(('mutable', 'bar_k'), ('mutable', 'bar_x'), ('plane_in', 'bar_e'), ('plane_in', 'x'), ('uniform', 'k'))
[2. 4. 6.] 7.0
[2. 4. 6.]
```

In `arg_spec`, a `plane_in` is a per-sample array the kernel reads, a `uniform` a `Param`, a `mutable` an output.

The gradient of a `Param` is written per sample; its total is the sum. Branches, loops with `break`, tables and linear
algebra differentiate. A kernel that reads a `Mutable` before writing it (a running value across calls) is refused by
`vjp` and `jvp`: differentiate the per-call term on its own. Look up `hawk.diff.vjp`, `hawk.diff.jvp`, `hawk.diff.tape`
(a whole stepped rollout) and `hawk.function` (a function with a derivative rule of your own) in reference.jsonl.

## Grids and sampled inputs

`Grid[...]` makes the launch a grid: one sample per point, the last label the fastest. A bare label (`"row"`) is a
size given at run time, by name or read from the arrays; `"col":4` is fixed. The body reads its coordinates as
`sample.row` and `sample.col`. A `Table` holds sampled data every sample reads at a computed position.

```python
import numpy as np

import hawk
from hawk import Grid, Mutable, Scalar, Table
from hawk.math import index


@hawk.kernel
def grid_values(sample: Grid["row", "col":4], out: Mutable[Scalar]):
    out = 10.0 * sample.row + sample.col


out = np.zeros((3, 4))
grid_values(out=out)
print(out)


@hawk.kernel
def resample(u: Scalar, samples: Table["i":5], y: Mutable[Scalar]):
    y = samples.at(index(u * 4.0, 5))    # the slot nearest below u on a grid of 5 points over [0, 1]


y = np.zeros(3)
resample(np.array([0.0, 0.5, 0.99]), np.array([0.0, 1.0, 4.0, 9.0, 16.0]), y)
print(y)
```

```text
[[ 0.  1.  2.  3.]
 [10. 11. 12. 13.]
 [20. 21. 22. 23.]]
[0. 4. 9.]
```

`hawk.math.index(x, n)` turns a float into a slot of `n` (truncated, held inside `0 .. n-1`); its gradient is one add
into the slot read. Named axes read `t.at(row=..., col=...)`. Look up `hawk.Grid`, `hawk.Table` and `hawk.math.index` in
reference.jsonl; random draws are `hawk.math.random`.

## Framework bridges

`hawk.frameworks.torch.function(kernel)` makes a kernel callable on torch tensors, with autograd through the derived
kernels; `hawk.frameworks.jax.function` does the same for JAX (inside `jit`, `grad` and `vmap`), and
`hawk.frameworks.cupy` and `hawk.frameworks.warp` take those frameworks' arrays. Each needs its framework installed;
`import hawk` imports none of them.

```python
import torch

import hawk
from hawk import Mutable, Param, Scalar
from hawk.frameworks import torch as hawk_torch


@hawk.kernel
def spring(x: Scalar, k: Param, y: Mutable[Scalar]):
    y = k * x * x


spring_t = hawk_torch.function(spring)
x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64, requires_grad=True)
y = spring_t(x, 0.5)
y.sum().backward()
print(y.detach())
print(x.grad)
```

```text
tensor([0.5000, 2.0000, 4.5000], dtype=torch.float64)
tensor([1., 2., 3.], dtype=torch.float64)
```

Tensors are `(n,)` for a scalar and `(W, n)` or `(n, W)` for a vector. A `Param` is a Python number (no gradient) or a
one-element tensor, whose gradient is the sum over the samples. Look up `hawk.frameworks.torch.function`,
`hawk.frameworks.jax.function` and `hawk.frameworks.BRIDGES` (which bridges are certified) in reference.jsonl.

## C++ kernels and the command line

hawk also derives a kernel written in C++ against the backend's headers. `hawk.write_derivative` returns the derivative
as C++ text, led by a record line that `--check` reads:

```python
import pathlib

import hawk

source = pathlib.Path("length.h")
source.write_text(
    '#include "aether/raise/real.h"\n'
    "namespace demo {\n"
    "using aether::Mutable;\nusing aether::PerSample;\nusing aether::Real;\n"
    "inline void length(PerSample<Real> x, PerSample<Real> y, Mutable<Real> out) {\n"
    "    out = aether::math::sqrt(x * x + y * y);\n"
    "}\n"
    "}\n"
)
text = hawk.write_derivative(source, "demo::length", wrt=("x",), direction="reverse")
print(text.splitlines()[5])
```

```text
AETHER_DEVICEHOST() inline void demo_length_vjp(
```

A source given as a `str` is C++ text; give a file as a `pathlib.Path`. The same from a shell, in a build:

```bash
python -m hawk derive length.h demo::length --wrt x --direction reverse -o length_vjp.h
python -m hawk derive --check length_vjp.h length.h && echo current
```

```text
current
```

`-o` rewrites the file only when its bytes differ; `--check` exits 1, printing the command that regenerates it, when the
source changed a computation. `python -m hawk cmake-dir` prints the folder of `HawkDerive.cmake`, whose `hawk_derive()`
runs the same step from CMake. Look up `hawk.write_derivative`, `hawk.derivative_is_current` and `hawk.write_kernel` in
reference.jsonl.

## Where to look things up

- `reference.jsonl`, in the installed package folder `hawk/` (the folder above this file's): one JSON object per line
  for every public name, with the keys `name`, `kind`, `sig`, `summary`, `text`, `file`, `line`. Search it by `name`
  before guessing a signature.
- `python -m hawk guide` prints this guide after one line with the paths of the guide and of the reference index in
  this install.
- `help(hawk.<name>)` prints the same text as the index; every refusal message names the way out.
- The documentation, with tutorials and how-to pages: https://amasat01.github.io/hawk/
