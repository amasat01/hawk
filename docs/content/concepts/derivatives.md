# Derivatives

You never write a derivative by hand. `hawk.diff` reads your kernel and writes a second kernel that computes the derivative of the first. The new kernel is an ordinary kernel, so it builds and runs wherever yours does.

This page is about **forward mode**, the same idea as `jax.jvp`. You give a direction in which the inputs move, and the derived kernel tells you how the outputs move along it. The derivative is worked out from the operations in your kernel. It is not a finite difference, so there is no step size to choose.

## A first derivative

`hawk.diff.jvp(kernel, wrt=...)` takes the kernel and the names of the inputs to differentiate along. It returns what the derived kernel computes, and `hawk.Kernel` makes a kernel of it:

```python
import hawk
from hawk import Kernel, Mutable, Scalar, Vector
from hawk.math import dot


@hawk.kernel
def energy(v: Vector[3], out: Mutable[Scalar]):
    out = 0.5 * dot(v, v)


energy_jvp = Kernel("energy_jvp", hawk.diff.jvp(energy, wrt=("v",)))
```

The derived kernel reads everything `energy` reads, plus the direction of each input, which it names `dot_<input>`. It writes the derivative of each output, named `dot_<output>`. Here `energy_jvp` takes `v` and `dot_v`, and writes `out` and `dot_out`.

Call `energy_jvp(v=v, dot_v=dot_v)` as you would call `energy`. The result for `out` is the derivative of `energy` at `v` along `dot_v`. hawk's tests check the rule of every operation against central differences.

If you want the outputs and their derivatives from one launch, `hawk.diff.with_derivative(kernel, wrt=("v",))` is one kernel that writes both. It reads `dot_v` beside the inputs of `kernel` and writes the outputs of `kernel` and `dot_<output>`. It is a plain kernel, so a `hawk.Graph` builder can use it as a step like any other.

## What is exact

The forward derivative follows a few rules at the places where a derivative is not obvious. These are tested one by one.

- **A sample that is already terminated gets a derivative of exactly zero.** The other samples in the same launch are not affected.
- **At a tie, the first operand wins.** For `min(a, b)` and `max(a, b)` with `a == b`, the derivative follows `a`. The derivative of `abs` at zero is `+1`.
- **The derivative of a step is exactly zero.** A value chosen by `if x < t` is a staircase in `t`, so its derivative is zero, and so is that of a constant picked by a comparison. If you need the derivative to see the switch, use `jump=`, below.

Some forms are refused by name rather than differentiated wrongly. A refusal says which form it is and what to write instead; see [errors and refusals](../reference/errors-and-refusals.md).

## One step at a time: step_jvp

A kernel that updates its state in place, a `Mutable` value, is one step of a rollout. `hawk.diff.step_jvp(kernel)` is the forward derivative of one such step. It commits each state `x` and its tangent `dot_x` together, so the tangent is carried from launch to launch beside the state, and it needs no tape.

```python
from hawk import Param, Terminated


@hawk.kernel(steps=1)
def decay(a: Param, terminated: Terminated, x: Mutable[Scalar]):
    x = x * a
    terminated = x < 0.5


forward = hawk.diff.step_jvp(decay)  # reads a, dot_a, x, dot_x; commits x and dot_x
```

Seed `dot_<input>` before the first launch, then launch `forward` like any step kernel: `hawk.steps(forward, K)`, or paced by `hawk.until_done`. A sample that terminates keeps its tangent, as it keeps its state. A kernel that declares `jump=` is refused here.

`hawk.diff.step_function(kernel)` is the same step as a pure function. It reads every carried value as it was before the step and writes `<name>_next`. It is an ordinary kernel named `<kernel>_step`, so `jvp` differentiates it like any other.

For a kernel `hawk.steps(kernel, K)`, `jvp` gives `hawk.steps(step_jvp(kernel), K)`. `with_derivative` refuses such a kernel, by name: take `jvp` of it instead.

## A recorded program

`hawk.diff.jvp` also takes a graph builder, a function decorated with `@hawk.Graph.builder`. Anything else that is callable is refused by name.

```python
tangent_step = hawk.diff.jvp(program)
graph = tangent_step(x, y, s, t, tangents={"x": dx})  # built; graph() replays the program with its tangents
graph.tangent_of(t)  # the tangent of any array of the program
```

You give the tangent of an array parameter by the parameter's name in `tangents=`. Every other float array of the program gets a tangent of zeros. A builder takes no `wrt=`: asking for one is refused.

The forward derivative records the program again. A launch of a kernel becomes the launch that computes its outputs and tangents together. Conditionals and forks keep their structure and their tests.

## Sensitivities at an event

Some programs integrate for themselves, find the time `t*` where an event `g(x, t, p) = 0` happens, reset the state there, `x+ = R(x-, t, p)`, and carry on with another rate `f+`. Between events the program carries its own derivatives. At the event it needs a correction, and `hawk.diff.event_jvp` builds one kernel that computes it.

```python
@hawk.kernel
def floor(height: Scalar, terminated: Terminated):
    terminated = height <= 0.0


@hawk.kernel
def bounce(speed: Mutable[Scalar], restitution: Param):
    speed = -restitution * speed


block = hawk.diff.event_jvp(
    floor, state={"height": "rate_height", "speed": "rate_speed"}, reset=bounce
)
```

- `condition` (here `floor`) is a kernel that states the event as `terminated = <one comparison>`. A condition with several guards is refused: build one block per event.
- `state` maps each state to the array that holds its rate.
- `time` names the time array. Its rate is one. Leave it out when neither the condition nor the reset reads it.
- `reset` is a kernel that commits the state after the event. A state it does not commit is unchanged.
- The rates are read from the arrays `state` names. With `rate_switches=True` they are read from `<rate>_before` and `<rate>_after` instead. Or give `rate_before=` and `rate_after=` as kernels that commit those rates, and the block works them out itself.

With `gdot = g_x . f- + g_t`, the block computes:

```
dot_t_event = -(g_x . dot_x- + g_t dot_t- + g_p . dot_p) / gdot
dot_x+      = R_x dot_x- + R_t dot_t- + R_p dot_p + (R_x f- + R_t - f+) dot_t_event
```

It reads `dot_<name>` for each input in `wrt` and writes `dot_<state>` for the state after the event, plus `dot_t_event` and `event_grazing`.

**Read `event_grazing`.** Where `gdot` is zero to within a few units in the last place, the correction does not exist. The block sets `event_grazing` for that sample and writes zero corrections there. The block also does not check that `g` is zero at the state it is given. The event is your statement.

Call the block once for each event that fires, in time order. It carries nothing from one launch to the next.

## jump=: a derivative that sees a branch

`@hawk.kernel(jump=<width>)` turns the comparisons of a kernel into a smoothed switch for the derivative. A sample close to a switch passes on the jump between the two branches, weighted by an Epanechnikov kernel. Samples further away cost one comparison. The kernel itself computes what it always did.

- A number is the width, in the units of the compared values.
- A name, as in `jump="h"`, reads the width from a `Param[Scalar]`, so changing it needs no rebuild.
- `jump="auto"` picks the width of each comparison from the spread of the compared values in the batch.
- A sample is near a switch when the compared values differ by less than `sqrt(5)` times the width. Beyond that, the switch contributes exactly zero, and the derivative says nothing about it.
- When a switched value goes on to reach another comparison, a `break` or a nonlinear function, the derivative is taken by drawing one switch and running the other side. The integer input `jump_seed` (default `0`) picks the draw.

After a launch, `jump_report()` of the bound plan says how many samples lay near each switch, one row per switch. Look at it if a derivative is zero when you did not expect that.

```python
bound = hawk.deploy(derived).bind(**arrays)
bound.launch()
print(bound.jump_report())  # (JumpSwitch(rule='(x < t)', samples=5000, near=0, width=0.04),)
```

For a switch inside a `for`, `samples` and `near` are `None`. Some forms are refused by name with `jump=`, for example `==` and `!=` on a differentiated value.

## Loops and filled arrays

A `for` differentiates, a nested `for` included. In forward mode the inner loop carries its tangents. An inner loop may leave early on a `break`, each sample on its own turn.

An array that you fill element by element (`out[0] = ...`, or a store in a loop) differentiates when the body stores every element before it reads one. These are refused with the message "read before it is assigned": a partial fill, a read of an element not yet stored, a store under a one-sided `if`, and an index the trace cannot compute.

## Groups of lanes

The derivative of a kernel with a `hawk.group` is a kernel with the same group: the same lanes, phases and barriers. Each floating-point scratch array gets a tangent `dot_<name>` of the same size. `g.sum` and a scan are linear, so their tangent is the sum or scan of the tangents. `g.min` and `g.max` take the tangent of the lane that holds the result, the first in rank order among equals. A lane that holds NaN never wins. `g.any`, `g.all`, `g.rank`, `g.size` and integer scratch carry no tangent.
