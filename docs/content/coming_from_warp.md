# Coming from Warp

You know `@wp.kernel`, `wp.tid()` and `wp.launch`. This page writes one Warp kernel and the hawk kernel that does the
same work, side by side, then shows what hawk adds: a stop that is part of the kernel, and the gradient of the whole
run. Both run on the CPU here.

## The task

Four balls dropped from different heights, each moving sideways at its own speed. Each ball stops when it reaches the
ground; we want how far each one travelled:

```python
import numpy as np

G, DT, N, STEPS = 9.81, 0.02, 4, 200
y0 = np.array([2.0, 5.0, 10.0, 20.0])  # starting heights
vx0 = np.array([1.0, -2.0, 0.5, 3.0])  # sideways speeds
```

## In Warp

A Warp kernel runs once per thread. It reads its index with `wp.tid()`, keeps a `done` flag of its own and returns early
once its ball has landed; the loop over steps is yours:

```python
import warp as wp

wp.config.log_level = wp.LOG_WARNING
wp.init()


@wp.kernel
def warp_step(x: wp.array(dtype=wp.float64), y: wp.array(dtype=wp.float64),
              vx: wp.array(dtype=wp.float64), vy: wp.array(dtype=wp.float64),
              done: wp.array(dtype=wp.int32), g: wp.float64, dt: wp.float64):
    i = wp.tid()
    if done[i] == 1:
        return
    vy[i] = vy[i] - g * dt
    x[i] = x[i] + vx[i] * dt
    y[i] = y[i] + vy[i] * dt
    if y[i] <= wp.float64(0.0):
        done[i] = 1


x_w = wp.zeros(N, dtype=wp.float64, device="cpu")
y_w = wp.array(y0, dtype=wp.float64, device="cpu")
vx_w = wp.array(vx0, dtype=wp.float64, device="cpu")
vy_w = wp.zeros(N, dtype=wp.float64, device="cpu")
done_w = wp.zeros(N, dtype=wp.int32, device="cpu")
for _ in range(STEPS):
    wp.launch(warp_step, dim=N, inputs=[x_w, y_w, vx_w, vy_w, done_w, G, DT], device="cpu")
print(x_w.numpy())
```

```text
[ 0.64 -2.    0.71  6.06]
```

## In hawk

A hawk kernel is one sample's step, with no index to read. Each parameter's type says its role: `Scalar` is one value
per sample, `Param` one value shared by all, `Mutable` the state the step updates, and `Terminated` the stop. A sample
whose `terminated` is set is left as it is from then on; you write no flag test and no early return.
`hawk.simulate` runs the step until every sample has stopped:

```python
import hawk
from hawk import Mutable, Param, Scalar, Terminated


@hawk.kernel
def fall(vx: Scalar, g: Param, dt: Param, terminated: Terminated,
         x: Mutable[Scalar], y: Mutable[Scalar], vy: Mutable[Scalar]):
    vy = vy - g * dt
    x = x + vx * dt
    y = y + vy * dt
    terminated = y <= 0.0


run = hawk.simulate(fall, vx=vx0, g=G, dt=DT, x=np.zeros(N), y=y0.copy(), vy=np.zeros(N), max_steps=STEPS)
print(run.x, run.status)
```

```text
[ 0.64 -2.    0.71  6.06] done
```

Inside a step, a name reads the value it was last given: `y = y + vy * dt` reads the `vy` written on the line above,
as in the Warp kernel.

## The gradient of the whole run

Run the same model with `record=True`, and `hawk.reverse` gives the gradient of the final state with respect to every
input, through every step each sample took before it stopped. Here it is the gradient of the distance with respect to the
sideways speed, which is each ball's time in the air:

```python
recorded = hawk.simulate(fall, vx=vx0, g=G, dt=DT, x=np.zeros(N), y=y0.copy(), vy=np.zeros(N), max_steps=STEPS,
                         record=True)
grads = hawk.reverse(recorded.record, {"x": np.ones(N)})
print(grads["vx"])
```

```text
[0.64 1.   1.42 2.02]
```

## Your words, hawk's words

| in Warp | in hawk |
|---|---|
| `@wp.kernel` | `@hawk.kernel` |
| `i = wp.tid()` and `x[i]` | nothing to add: the kernel is one sample's function and reads `x` |
| `wp.array` arguments | `Scalar`, `Vector[...]` (per sample), `Param` (shared), `Mutable[...]` (written) |
| a `done` flag and an early `return` | a `Terminated` argument |
| a Python loop of `wp.launch` | `hawk.simulate`, or `hawk.until_done(...).run()` |
| `wp.Tape` | `record=True` and `hawk.reverse` |
| `device="cuda:0"` | the array decides: `hawk.asarray(x, device="gpu")` puts it on the device |

## Where next

- [Use hawk with Warp](bridges/use_hawk_with_warp): a hawk kernel and a Warp kernel over the same arrays.
- [Stop when you are done](tutorials/03_stop_when_youre_done): `Terminated` and `hawk.simulate` in full.
- [Run a loop until every sample is done](howto_run_loop): what a run reports.
