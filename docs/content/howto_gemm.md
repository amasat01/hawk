# Matrix products

`hawk.matmul` computes a matrix product `op(a) @ op(b)` of two row-major arrays, on the host or the device, eagerly or as a step of a graph between your kernels.

## One product

```python
import numpy as np
import hawk

a = np.random.default_rng(0).standard_normal((3, 4))
b = np.random.default_rng(1).standard_normal((4, 5))
c = hawk.matmul(a, b)                        # equals a @ b
```

`transpose_a=True` and `transpose_b=True` read the operand as its transpose (the arrays are stored as given, so an orientation costs nothing). `out=` passes your array instead of a new one, and `accumulate=True` adds the product to `out` instead of replacing it:

```python
out = np.ones((3, 5))
hawk.matmul(a, b, out=out, accumulate=True)  # out += a @ b
```

The arrays' shapes and dtype are checked by the library, and its reason for a refusal is shown as given.

## In a graph

Inside a graph builder `hawk.matmul` is recorded as a node, so the product sits between your kernels in a replayed graph (and in a captured one on a device):

```python
def build(a, b):
    g = hawk.Graph()
    g.c = hawk.matmul(a, b)
    return g

g = hawk.Graph.builder(build)(a, b)
g.launch()
a += 1.0                                     # a replay reads the arrays as they are then
g.launch()
```

## A kernel that is a product

A kernel that is one dense two-operand contraction (a sum over one loop of `w.at(...) * f.at(...)`, one output per sample) can run as a matrix product instead of its own loop. Whether it does is the library's decision for the device and scalar type, not a build setting: `contraction=` is refused by name. `hawk.artifact.describe` states the choice in its `contractions` member (the `route`, `gemm` or `direct`, and the shapes of the `products`). On a device the values of a `gemm` route are within a few ulp of the kernel's own loop, not the same bits; two runs on one device and one library build give the same bits.

`hawk.reverse` finds the route's adjoint on its own: the two gradient products add into the gradient arrays, so a table read by several launches gets the sum.
