# Coming from PyTorch

You know tensors, autograd and `.to(device)`. This page writes one small model in PyTorch and in hawk, side by side,
and then maps your words to hawk's. It runs on the CPU.

## The same model and its gradient, in PyTorch

A batch of inputs, one output per input, and the gradient from `backward`:

```python
import torch

x_t = torch.linspace(-1.0, 1.0, 5, dtype=torch.float64, requires_grad=True)
y_t = torch.tanh(2.0 * x_t + 0.5)
y_t.sum().backward()
print(y_t.detach())
print(x_t.grad)
```

```text
tensor([-0.9051, -0.4621,  0.4621,  0.9051,  0.9866], dtype=torch.float64)
tensor([0.3614, 1.5729, 1.5729, 0.3614, 0.0532], dtype=torch.float64)
```

## The same model and its gradient, in hawk

A hawk kernel is written for one sample. Each parameter's type says whether it is one value per sample (`Scalar`) or
one value shared by all samples (`Param`), and the call runs it for every sample at once. The first call builds the
kernel and caches the build on disk:

```python
import numpy as np

import hawk
from hawk import Param, Scalar


@hawk.kernel
def g(x: Scalar, a: Param, b: Param) -> Scalar:
    return hawk.math.tanh(a * x + b)


x = np.linspace(-1.0, 1.0, 5)
print(g(x, 2.0, 0.5))
```

```text
[-0.90514825 -0.46211716  0.46211716  0.90514825  0.9866143 ]
```

There is no tape. `hawk.diff.vjp` derives the reverse-mode kernel from `g` itself, and `hawk.Kernel` names it so it
runs like any other kernel. It takes the inputs of `g` and a seed `bar_out` (the adjoint of the output `out`, the
`grad_outputs` of autograd), and returns `bar_x`, the gradient with respect to `x` for every sample:

```python
g_vjp = hawk.Kernel("g_vjp", hawk.diff.vjp(g, wrt=("x",)))
print(g_vjp(x=x, a=2.0, b=0.5, bar_out=np.ones(5), bar_x=np.zeros(5)))
```

```text
[0.36141328 1.57289547 1.57289547 0.36141328 0.05318445]
```

## Your words, hawk's words

| in PyTorch | in hawk |
|---|---|
| a tensor | an array: NumPy on the CPU, or an array from any library that exports DLPack |
| a batch dimension | nothing to add: the kernel is one sample's function, and every `Scalar` or `Vector` input is per sample |
| a batched tensor `(n, 3)` | an array with the samples on its last axis, `(3, n)` for a `Vector[3]`; `np.ascontiguousarray(v.T)` turns an `(n, 3)` batch into it |
| `torch.compile(f)` | `@hawk.kernel`; the first call builds and caches, `hawk.deploy(k)` builds ahead of time |
| autograd, `backward()` | `hawk.diff.vjp(k, wrt=...)`, a kernel of its own; `hawk.diff.jvp` for forward mode |
| `torch.where(c, a, b)` | `hawk.math.where(c, a, b)`, or a plain `if` in the kernel |
| `out=` or an in-place op | a `Mutable[...]` output that the kernel writes in place |
| `.to("cuda")` | `hawk.asarray(x, device="gpu")`: the array decides where a launch runs |

The device line needs a GPU. The kernel is the same; only the array moves:

```python
# needs a GPU: the same call, on the device
x_gpu = hawk.asarray(x, device="gpu")
print(hawk.to_numpy(g(x_gpu, 2.0, 0.5)))
```

## Keep your PyTorch program

You do not have to leave PyTorch to use a kernel. `hawk.frameworks.torch.function` turns a kernel into a torch
function: it takes and returns tensors, and `backward` works through it:

```python
from hawk.frameworks import torch as hawk_torch

g_torch = hawk_torch.function(g, wrt=("x",))
x_t = torch.linspace(-1.0, 1.0, 5, dtype=torch.float64, requires_grad=True)
g_torch(x_t, 2.0, 0.5).sum().backward()
print(x_t.grad)
```

```text
tensor([0.3614, 1.5729, 1.5729, 0.3614, 0.0532], dtype=torch.float64)
```

## Where next

- [Use hawk with PyTorch](bridges/use_hawk_with_torch): a whole training loop with one line changed, `torch.compile`,
  and what crosses without a copy.
- [Quickstart](quickstart) and the [tutorials](tutorials): the kernel language in order.
- [Gradients, backward](tutorials/04_gradients_backward): `vjp` in full.
