# Coming from NumPy and CuPy

You write vectorised NumPy: whole arrays in, whole arrays out, `np.where` instead of `if`. This page takes such a loop
and writes it as a hawk kernel, then maps your words to hawk's. It runs on the CPU.

## A vectorised NumPy loop

Six damped springs, stepped 200 times. Every line works on all six at once, and a spring that ends near rest is set
to zero at the end:

```python
import numpy as np

rng = np.random.default_rng(0)
x0 = rng.uniform(0.5, 2.0, 6)
v0 = np.zeros(6)
k, c, dt = 4.0, 0.3, 0.01


def springs(x, v):
    for _ in range(200):
        a = -k * x - c * v
        x, v = x + dt * v, v + dt * a
    return np.where(np.abs(x) < 0.3, 0.0, x)


print(springs(x0, v0))
```

```text
[-0.80173503 -0.49834582 -0.30928214  0.         -0.9474152  -1.02961791]
```

## The same loop as one sample's kernel

A hawk kernel is the function for ONE spring. Each parameter's type says whether it is one value per sample (`Scalar`)
or one value shared by all samples (`Param`), and the call runs the body for every sample. The body reads as the
NumPy code did, and the names in `hawk.math` are NumPy's:

```python
import hawk
from hawk import Param, Scalar


@hawk.kernel
def spring(x: Scalar, v: Scalar, k: Param, c: Param, dt: Param) -> Scalar:
    for _ in range(200):
        a = -k * x - c * v
        x, v = x + dt * v, v + dt * a
    return hawk.math.where(hawk.math.abs(x) < 0.3, 0.0, x)


print(spring(x0, v0, k, c, dt))
```

```text
[-0.80173503 -0.49834582 -0.30928214  0.         -0.9474152  -1.02961791]
```

The first call builds the kernel and caches the build on disk; the next call, in this process or the next, reuses
it. The whole loop runs inside the kernel, so the arrays are read once and the result written once, instead of one
pass over memory per NumPy line.

## Sums over the batch

`x.sum()` adds over all samples. In a kernel, `hawk.sum` does the same and its result goes to a `Mutable` output, one
value for the whole batch:

```python
from hawk import Mutable


@hawk.kernel
def energy(x: Scalar, total: Mutable[Scalar]):
    total = hawk.sum(x * x)


print(energy(x0), (x0 * x0).sum())
```

```text
[9.9791367] 9.979136696125426
```

## Your words, hawk's words

| in NumPy | in hawk |
|---|---|
| a function over whole arrays | a kernel: the function of one sample, run for all of them |
| a scalar broadcast against the batch | `Param`: one value that every sample reads |
| an array `(n, 3)` of vectors | an array with the samples on its last axis, `(3, n)` for a `Vector[3]`; `np.ascontiguousarray(v.T)` turns an `(n, 3)` batch into it |
| `np.where(c, a, b)` | `hawk.math.where(c, a, b)`, or a plain `if` in the kernel |
| `np.sqrt`, `np.exp`, `np.abs`, ... | `hawk.math.sqrt`, `hawk.math.exp`, `hawk.math.abs`, ... |
| `x.sum()` over the batch | `hawk.sum(x)` into a `Mutable` output |
| `out=` | a `Mutable[...]` output that the kernel writes in place |
| a CuPy array | the same kernel, unchanged: it runs where its arrays live |

## The same kernel on a GPU

Give the kernel CuPy arrays and it runs on the GPU, with no change to its source:

```python
# needs a GPU and CuPy: the same call, on the device
import cupy

print(spring(cupy.asarray(x0), cupy.asarray(v0), k, c, dt))
```

`hawk.asarray(x, device="gpu")` moves a NumPy array to the GPU without CuPy, and `hawk.to_numpy` brings any result
back.

## Where next

- [Quickstart](quickstart) and the [tutorials](tutorials): the kernel language in order.
- [Arguments and shapes](tutorials/02_arguments_and_shapes): vectors, matrices and tables as inputs.
- [Use hawk with CuPy and NumPy](bridges/use_hawk_with_cupy_numpy): what crosses without a copy.
