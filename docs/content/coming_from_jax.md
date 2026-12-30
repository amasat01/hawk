# Coming from JAX

You know `jit`, `vmap` and `grad`. This page writes one small model in JAX and in hawk, side by side, and then maps
your words to hawk's. It runs on the CPU.

## The same model, twice

In JAX you write the function for one value and `vmap` it over the batch, then `jit` it:

```python
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def f(x, a, b):
    return jnp.tanh(a * x + b)


xs = jnp.linspace(-1.0, 1.0, 5)
f_batch = jax.jit(jax.vmap(f, in_axes=(0, None, None)))
print(f_batch(xs, 2.0, 0.5))
```

```text
[-0.90514825 -0.46211716  0.46211716  0.90514825  0.9866143 ]
```

In hawk the function is also written for one sample, and it is already batched: each parameter's type says whether it
is one value per sample (`Scalar`) or one value shared by all samples (`Param`). The first call builds the kernel and
caches the build on disk, so there is no `jit` and no `vmap` to add:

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

## The same gradient, twice

In JAX, `grad` of the one-value function, mapped over the batch:

```python
df_batch = jax.jit(jax.vmap(jax.grad(f), in_axes=(0, None, None)))
print(df_batch(xs, 2.0, 0.5))
```

```text
[0.36141328 1.57289547 1.57289547 0.36141328 0.05318445]
```

In hawk, `hawk.diff.vjp` derives the reverse-mode kernel from `g` itself, and `hawk.Kernel` names it so it runs like
any other kernel. It takes the inputs of `g` and a seed `bar_out` (the adjoint of the output `out`), and returns
`bar_x`, the gradient with respect to `x` for every sample:

```python
g_vjp = hawk.Kernel("g_vjp", hawk.diff.vjp(g, wrt=("x",)))
print(g_vjp(x=x, a=2.0, b=0.5, bar_out=np.ones(5), bar_x=np.zeros(5)))
```

```text
[0.36141328 1.57289547 1.57289547 0.36141328 0.05318445]
```

## Your words, hawk's words

| in JAX | in hawk |
|---|---|
| `jax.jit(f)` | `@hawk.kernel`; the first call builds and caches, `hawk.deploy(k)` builds ahead of time |
| `jax.vmap(f)` over the batch axis | nothing to add: the kernel is one sample's function, and every `Scalar` or `Vector` input is per sample |
| `in_axes=None` | `Param`: one value that every sample reads |
| a batched array `(n, 3)` | an array with the samples on its last axis, `(3, n)` for a `Vector[3]`; `np.ascontiguousarray(v.T)` turns an `(n, 3)` batch into it |
| `jax.grad`, `jax.vjp` | `hawk.diff.vjp(k, wrt=...)`, a kernel of its own |
| `jax.jvp` | `hawk.diff.jvp(k, wrt=...)` |
| `jnp.where(c, a, b)` | `hawk.math.where(c, a, b)`, or a plain `if` in the kernel |
| `lax.while_loop` until a condition holds | a `Terminated` mask and `hawk.until_done`: each sample stops on its own |
| `jax.device_put(x, device)` | `hawk.asarray(x, device="gpu")`: the array decides where a launch runs |
| a returned, immutable `jax.Array` | the return value, or a `Mutable[...]` output that the kernel writes in place |

The device line needs a GPU. The kernel is the same; only the array moves:

```python
# needs a GPU: the same call, on the device
x_gpu = hawk.asarray(x, device="gpu")
print(hawk.to_numpy(g(x_gpu, 2.0, 0.5)))
```

## Keep your JAX program

You do not have to leave JAX to use a kernel. `hawk.frameworks.jax.function` turns a kernel into a JAX function, and
`jit` and `grad` work through it:

```python
from hawk.frameworks import jax as hawk_jax

g_jax = hawk_jax.function(g, wrt=("x",))
print(jax.jit(jax.grad(lambda x: g_jax(x, 2.0, 0.5).sum()))(xs))
```

```text
[0.36141328 1.57289547 1.57289547 0.36141328 0.05318445]
```

## Where next

- [Use hawk with JAX](bridges/use_hawk_with_jax): a whole training loop with one line changed, and what crosses
  without a copy.
- [Quickstart](quickstart) and the [tutorials](tutorials): the kernel language in order.
- [Gradients, backward](tutorials/04_gradients_backward): `vjp` in full.
