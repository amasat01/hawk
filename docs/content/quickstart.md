# Quickstart

The shortest path from install to a first answer: one kernel, built for
the CPU, run, and read back. New words (array, kernel kind, ...) are in the
[glossary](glossary).

Install first (`pip install raptor-hawk matplotlib` for the CPU route; see [installation](installation)).
Then write a kernel. It is a plain Python function decorated
`@hawk.kernel`; each parameter's type says what role it plays for every
sample, and `return` is the output:

```python
import hawk
import numpy as np
from hawk import Param, Scalar


@hawk.kernel
def scale(x: Scalar,              # a per-sample input
          a: Param, b: Param      # a shared constant: one value for the run
          ) -> Scalar:            # optional, and checked: what the body returns
    return a * x + b              # the output, one value per sample


x = np.linspace(0.0, 7.0, 8)
scale(x, 2.0, 1.0)                # call it: the first call builds and caches it
```

The printed answer, as recorded in the
[first tutorial's](tutorials/01_your_first_kernel) executed run:

```text
array([ 1.,  3.,  5.,  7.,  9., 11., 13., 15.])
```

That is `2x + 1` for every `x`, on the CPU because `x` is a NumPy array. Give it a
CuPy array and it runs on the GPU, with no change to its source. A kernel can return a
tuple, a list or a dict, and can update a `Mutable` in place:
[every form, executed](examples/06_every_form_of_a_kernel). Building a kernel yourself
(`hawk.build`, `hawk.load`, `hawk.run`) is what the tutorials start from.

## A million samples

The same call takes any number of samples; the kernel is not built again:

```python
x = np.linspace(0.0, 1.0, 1_000_000)
y = scale(x, 2.0, 1.0)
print(y.shape, y[-1])
```

```text
(1000000,) 3.0
```

## Its gradient

`hawk.diff.vjp` derives a second kernel that computes the gradient, and `Kernel` names it so it
runs like any other ([Gradients, backward](tutorials/04_gradients_backward) teaches it). Here the
gradient of `y` with respect to `x` is `a` for every sample:

```python
from hawk import Kernel
from hawk.diff import vjp

scale_vjp = Kernel("scale_vjp", vjp(scale, wrt=("x",)))
grad = scale_vjp(a=2.0, bar_out=np.ones_like(x), bar_x=np.zeros_like(x))
print(grad)
```

```text
[2. 2. 2. ... 2. 2. 2.]
```

## Into PyTorch

`hawk.frameworks.torch.function` makes the kernel a callable over tensors, and the gradient is
the one hawk derives ([the bridge](bridges/index) has the rest):

```python
import torch
from hawk.frameworks import torch as hawk_torch

xt = torch.linspace(0.0, 1.0, 5, dtype=torch.float64, requires_grad=True)
yt = hawk_torch.function(scale)(xt, 2.0, 1.0)
yt.sum().backward()
print(xt.grad)
```

```text
tensor([2., 2., 2., 2., 2.], dtype=torch.float64)
```

## Where next

- [Tutorials](tutorials): nine notebooks that build on each other,
  starting with this kernel in full.
- {doc}`hawk in your domain <vocabulary>`: declare your own kernel family, derivative and
  tape.
- [How-to guides](examples): one task per notebook.
