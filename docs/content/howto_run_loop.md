# Run a loop until every sample is done

`hawk.until_done(model, max_steps=n, ...)` makes the loop and `.run()` runs it. `hawk.simulate(...)` makes it, runs it once and returns the state. There is no third spelling: what an older release called `run_until_done(plan, ...)` is `hawk.until_done(plan, ...).run()`, and it returns the same report.

```python
import numpy as np

import hawk
from hawk import Mutable, Param, Scalar


@hawk.kernel(steps=1)
def step(terminated: hawk.Terminated, x: Mutable[Scalar], v: Mutable[Scalar]):
    x = x + 0.01 * v
    v = v - 0.01
    terminated = x <= 0.0


n = 6
x = np.linspace(1.0, 2.0, n)
v = np.zeros(n)

report = hawk.until_done(step, max_steps=10_000, x=x.copy(), v=v.copy()).run()
result = hawk.simulate(step, max_steps=10_000, x=x.copy(), v=v.copy())     # result.x, result.report
```

## What a run reports

`run()` returns a `RunReport`: the samples `n` and how many `finished`, the `launches` and `steps` the library counted, the `compactions` and `reorders` of the active set, the samples `mapped`, `done`, the wall clock `wall_s`, and from the library `build_s`, `slot_fill` (the share of launch slots that held a live sample) and `mode`.

`runner.figures()` is the one read of how the loop was set up: its `mode` and the launch it resolved (`block`, `chunk`, `grid`; `-1` where the loop has none), and for a reverse the `steps_reverse` choice, `reverse_passes` and `reverse_bitwise`.

## A state after every step

`history=True`, or a step interval `k`, keeps the state arrays after every step, or every `k`-th, as `(rows, ...)` arrays: row 0 is the start, row `i` the state after `i * k` steps, and a finished sample repeats its final state.

```python
x0, v0 = x.copy(), v.copy()
res = hawk.simulate(step, max_steps=100, history=True, x=x0, v=v0)
res.history["x"]        # shape (101, n)
```

The kernel must take one step per launch (`steps=1`). It cannot be combined with `record=`, `events=` or an active set that reorders.

## The stop inside its step

A kernel that declares `time_step=` and stops on a smooth crossing (`terminated = x <= a * t`) is stopped at the step where the rule fires. Build it with `hawk.deploy(fall, record=True, refine=True)` and run with `events="refine"` to locate the crossing inside that step:

```python
@hawk.kernel(steps=1, time="t", time_step="dt")
def fall(dt: Param, terminated: hawk.Terminated, x: Mutable[Scalar], t: Mutable[Scalar]):
    x = x - dt
    t = t + dt
    terminated = x <= 0.5 * t


t0, dt = np.zeros(n), 0.1
x0 = x.copy()
seed_x, seed_t = np.zeros(n), np.ones(n)
res = hawk.simulate(fall, max_steps=500, events="refine", record=True, t=t0, dt=dt, x=x0)
res.t_stop, res.event_status          # located time; 1 inside the step, 2 at its end, 3 no crossing
g = hawk.reverse(res.record, {"x": seed_x, "t": seed_t})
```

The time array of a finished sample holds the located time, so a seed on `t` is a seed on the stop time, and `g["t"]` is the gradient with respect to the start time. A sample with no crossing in its stop step refuses the run by name; `on_no_event="zero"` keeps its stepped stop with no event sensitivity. A grazing crossing and two stop rules crossing in one step are refused by name.

## Reading back after a reorder

A runner with `ActiveSet(every=..., reorder=...)` moves the samples while it runs to keep the live ones together. After the run every array is back in the order you bound it, so nothing has to be read back or restored. To compact or sort by hand, use `hawk.compact`, `hawk.sort` and `hawk.reorder` (see [Whole-array calls](howto_whole_array)); a runner has no verbs of its own for them.

## A map you made yourself

To run chosen samples for a fixed number of launches, with no finish, bind the two arrays of an active-set kernel yourself: `active_map` (the ids, each listed once) and `active_count` (a one-element `uint32`), or let `ActiveSet(mask=...).arrays(plan)` make them from a mask. Both bind through `plan.bind`:

```python
from hawk.ext import Guard, Kind

LISTED = Kind("listed_rows", guard=Guard(active_set=True))


@hawk.kernel(kind=LISTED, steps=1)
def listed_step(terminated: hawk.Terminated, x: Mutable[Scalar], v: Mutable[Scalar]):
    x = x + 0.01 * v
    v = v - 0.01
    terminated = x <= 0.0


done = np.array([False, True, False, True, False, False])
plan = hawk.deploy(listed_step)
bound = plan.bind(x=x, v=v, terminated=done.copy(), **hawk.ActiveSet(mask=done).arrays(plan))
for _ in range(n):
    bound.launch()
```
