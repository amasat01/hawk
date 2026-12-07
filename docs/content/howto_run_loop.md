# Run a loop until every sample is done

`hawk.until_done(model, max_steps=n, ...)` makes the loop and `.run()` runs it. `hawk.simulate(...)` makes it, runs it once and returns the state. There is no third spelling: what an older release called `run_until_done(plan, ...)` is `hawk.until_done(plan, ...).run()`, and it returns the same report.

```python
import hawk

report = hawk.until_done(step, max_steps=10_000, x=x).run()
result = hawk.simulate(step, max_steps=10_000, x=x)     # result.x, result.report
```

## What a run reports

`run()` returns a `RunReport`: the samples `n` and how many `finished`, the `launches` and `steps` the library counted, the `compactions` and `reorders` of the active set, the samples `mapped`, `done`, the wall clock `wall_s`, and from the library `build_s`, `slot_fill` (the share of launch slots that held a live sample) and `mode`.

`runner.figures()` is the one read of how the loop was set up: its `mode` and the launch it resolved (`block`, `chunk`, `grid`; `-1` where the loop has none), and for a reverse the `steps_reverse` choice, `reverse_passes` and `reverse_bitwise`.

## A state after every step

`history=True`, or a step interval `k`, keeps the state planes after every step, or every `k`-th, as `(rows, ...)` arrays: row 0 is the start, row `i` the state after `i * k` steps, and a finished sample repeats its final state.

```python
res = hawk.simulate(step, max_steps=100, history=True, x=x0, v=v0)
res.history["x"]        # shape (101, n)
```

The kernel must take one step per launch (`steps=1`). It cannot be combined with `record=`, `events=` or an active set that reorders.

## The stop inside its step

A kernel that declares `time_step=` and stops on a smooth crossing (`terminated = x <= a * t`) is stopped at the step where the rule fires. Build it with `hawk.deploy(step, record=True, refine=True)` and run with `events="refine"` to locate the crossing inside that step:

```python
res = hawk.simulate(step, max_steps=500, events="refine", record=True, t=t0, dt=dt, x=x0)
res.t_stop, res.event_status          # located time; 1 inside the step, 2 at its end, 3 no crossing
g = hawk.reverse(res.record, {"x": seed_x, "t": seed_t})
```

The time plane of a finished sample holds the located time, so a seed on `t` is a seed on the stop time, and `g["t"]` is the gradient with respect to the start time. A sample with no crossing in its stop step refuses the run by name; `on_no_event="zero"` keeps its stepped stop with no event sensitivity. A grazing crossing and two stop rules crossing in one step are refused by name.

## Reading back after a reorder

A runner with `ActiveSet(every=..., reorder=...)` moves the samples to keep the live ones together. `runner.permuted` says whether it did, and `runner.in_sample_order("x")` gives a copy of a plane in the order you bound it. To compact or sort by hand, use `hawk.compact`, `hawk.sort` and `hawk.reorder` (see [Whole-plane calls](howto_whole_plane)); a runner has no verbs of its own for them.

## A map you made yourself

To run chosen samples for a fixed number of launches, with no finish, bind the two planes of an active-set kernel yourself: `active_map` (the ids, each listed once) and `active_count` (a one-element `uint32`), or let `ActiveSet(mask=...).planes(plan)` make them from a mask. Both bind through `plan.bind`:

```python
plan = hawk.deploy(step)
bound = plan.bind(x=x, **hawk.ActiveSet(mask=done).planes(plan))
for _ in range(n):
    bound.launch()
```
