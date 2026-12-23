# Fourier transforms

`hawk.fft` runs a transform on the CPU (pocketfft) or the GPU (cuFFT), eagerly or as a step of a graph beside your kernels. It allocates nothing when a recorded graph replays.

## Data layout

hawk has no complex dtype. Complex data is a `float32` or `float64` array whose last axis has extent 2 (real part, imaginary part). `axes` count the data axes only; the trailing 2 is not one. A NumPy complex array is refused by name: pass a float view of (re, im) pairs.

`norm` is NumPy's: `"backward"` (the default: forward unscaled, inverse scaled by `1/n`), `"forward"` or `"ortho"`.

## Complex to complex

```python
import numpy as np
import hawk

x = np.random.default_rng(0).uniform(-1, 1, (4, 8, 2))   # 4 signals of 8 points, (re, im)
y = hawk.fft.c2c(x, axes=(1,))     # same as np.fft.fft(x[..., 0] + 1j * x[..., 1], axis=1)
back = hawk.fft.c2c(y, axes=(1,), inverse=True)           # equals x
```

The leading axis is the batch: every row is its own transform. `out=` passes your array instead of a new one. Pass an array in device memory (`hawk.asarray(x, device="cuda:0")`, or a CuPy, torch or DLPack array) to run on the GPU; `x` and `out` must be on the same device.

## Real signals

`r2c` takes a real array and writes the half spectrum, `n // 2 + 1` points along the last of `axes`. `c2r` goes back.

```python
r = np.random.default_rng(1).uniform(-1, 1, (4, 8))
half = hawk.fft.r2c(r, axes=(1,))           # shape (4, 5, 2)
again = hawk.fft.c2r(half, axes=(1,))       # equals r
```

## In a graph

Inside a graph builder each call is recorded as a node:

```python
def build(r):
    g = hawk.Graph()
    g.half = hawk.fft.r2c(r, axes=(1,))
    g.back = hawk.fft.c2r(g.half, axes=(1,))
    return g

g = hawk.Graph.builder(build)(r)
g.launch()                                  # g.back equals r
```

## Derivatives

A transform is linear. `adjoint=True` runs the transpose of the transform under the real inner product of the stored values, the step that carries a cotangent back through it; `hawk.reverse` pulls a recorded transform back through the same rule. See [Gradients through a graph](/content/graphs/tutorial_gradients_through_a_graph).

## cuFFT on the GPU

The CPU path needs nothing extra. The GPU path is served by the cuda backend (`raptor-backend-cuda`, installed with the `cuda12` or `cuda13` extra), which opens cuFFT the first time a plan is built.
