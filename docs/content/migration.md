# Migrating from the separate packages

hawk is the one Python package. The runtime, the numerics and the intermediate representation are no
longer Python packages: they are compiled backend libraries that hawk calls and you do not import. Everything
that used to be called through the runtime package (written after `import eagle`) is a hawk call now, with
one name for each thing and no alias. This page maps every old call to its hawk call, grouped by area, so a
script written against the old package can be moved line by line.

**Floors:** Python 3.12, NumPy 2.2.5, and JAX 0.12.0 for the JAX bridge (`hawk.frameworks.jax`).

## Running

| Old call | hawk call | Note |
|---|---|---|
| `eagle.deploy(k)`, `eagle.plan.auto([k], ...)` | `hawk.deploy(k)` | a list of kernels is one bundle: `hawk.deploy([k, k_jvp])` |
| `eagle.deploy(k).run(x=...)` | `hawk.deploy(k).run(x=...)` | or call the plan: `plan(x=...)` |
| `eagle.plan(plugin, structure=HostTeam)` | `hawk.plan(hawk.load(directory, name), structure=hawk.HostTeam)` | |
| `eagle.exec.HostTeam`, `HostSerial`, `DeviceKernel`, `eagle.Partition` | `hawk.HostTeam`, `hawk.HostSerial`, `hawk.DeviceKernel`, `hawk.Partition` | |
| `eagle.exec.set_host_threads(n)`, `host_threads()` | `hawk.set_host_threads(n)`, `hawk.host_threads()` | |
| `eagle.device_props()` | `hawk.device_props()` | returns `hawk.DeviceProps` |
| `eagle.AutoPlan.host()`, `.device()`, `.select(...)` | `plan.on(hawk.HostSerial)`, `plan.on(hawk.DeviceKernel)` | |
| `eagle.Busy`, `eagle.BusyGuard` | none | a second thread on a busy object waits |

## Plans and arrays

| Old call | hawk call | Note |
|---|---|---|
| `plan.bind(**planes)`, `.launch()`, `.rebind(...)` | the same calls on the plan `hawk.deploy` returns | |
| `bind(..., capacity=n)`, `bound.set_count(m)` | `plan.bind(..., capacity=n)`, `bound.set_count(m)` | a prefix lane set |
| `bound.partitions()`, `bound.entry_reports()` | `bound.partitions`, `bound.entry_reports()` | `partitions` is a property now |
| `eagle.arrays.asarray(x, device=)` | `hawk.asarray(x, device=)` | |
| `eagle.arrays.zeros(shape, dtype, device)` | `hawk.zeros(shape, "float64", device=)` | dtypes are NumPy's names as strings |
| empty arrays | `hawk.empty(shape, "float64", device=)` | |
| `eagle.pinned(shape, dtype)` | `hawk.pinned(shape, "float64", device=)` | page-locked host memory of a device |
| `eagle.to_numpy(x)` | `hawk.to_numpy(x)` | |
| `eagle.import_buffer`, `eagle.Requirements`, `eagle.BufferRefused` | `hawk.import_buffer`, `hawk.Requirements`, `hawk.BufferRefused` | |
| `eagle.banded_pack(x)`, `eagle.banded_unpack(cells)` | `hawk.banded_pack(x)`, `hawk.banded_unpack(cells)` | |
| `eagle.samples_first(x)`, `eagle.samples_last(x)` | `hawk.samples_first(x)`, `hawk.samples_last(x)` | |

## Graphs

| Old call | hawk call | Note |
|---|---|---|
| `eagle.Graph()`, `eagle.Graph.builder` | `hawk.Graph()`, `@hawk.Graph.builder` | |
| `g.add_node(step)` | `g.add(step)` | |
| `g.add_group([a, b], names)` | `with g.parallel() as p:` and one `p.branch()` per member | |
| `eagle.skippable`, `eagle.repeat_while`, `eagle.SkipGuard` | `hawk.skippable`, `hawk.repeat_while`, `hawk.SkipGuard` | |
| `eagle.opaque(fn, reads=, writes=)` | `@hawk.host_step` | |
| `g.show()`, `str(g)`, `g.edges()`, `g.schedule`, `g.to_mermaid()`, `g.to_dot()` | the same members of `hawk.Graph` | |
| `g.plot()` | `g.plot(ax)` | draws with matplotlib |
| none | `g.arrays()`, `g.node_kinds()` | what a built graph carries and the kind of each node |
| `eagle.GraphPipeline`, `eagle.GraphComposer` | `hawk.GraphPipeline`, `hawk.GraphComposer` | |
| `eagle.diff.reverse(g.record, ...)` | `hawk.reverse(g.record, ...)` | |
| `eagle.diff.Reverse(graph, vjps={label: fn})` | `hawk.host_step(...).reverse(fn)`, `hawk.function(jvp=, vjp=)` | a host step's reverse is called as `fn(value, cotangent, gradient)`; a derivative is overridden per function, not per launch label; call `hawk.reverse(record, ...)` per record |
| `eagle.diff.phase(...)` | `graph.add(runner)` | a recorded runner, refined events included, reverses inside the graph; its forward derivative inside a graph is refused by name |
| `register_node_kind(..., transpose=)` with `ReverseCtx` | none | a graph records launches; write the step as a kernel or as a host step with a reverse function; a host reverse cannot launch a plan |
| `eagle.diff.reverse(..., policy="ordered")` | none | refused by name; the default order is the supported one |
| `eagle.copy(src, into=dst)` | `dst = hawk.copy(src, dst)` | |
| `eagle.reduce(x, out, op=, policy="ordered")` | `hawk.reduce(x, "sum", contract="fixed")` | `contract=` is `"compensated"` or `"fixed"` |

## Runners and events

| Old call | hawk call | Note |
|---|---|---|
| `eagle.simulate(model, max_steps=..., **planes)` | `hawk.simulate(model, max_steps=..., **planes)` | |
| `eagle.until_done(...)`, `runner.run()`, `runner.reset()` | `hawk.until_done(...)`, `runner.run()`, `runner.reset()` | |
| `eagle.run_until_done(plan, max_steps=...)` | `hawk.until_done(plan, max_steps=...).run()` | |
| `eagle.RunReport` | `hawk.runner.RunReport` | carries `build_s`, `slot_fill` and `mode` |
| policy read-backs: `Runner.policy()`, `launch_policy()` | `runner.figures()` | for example `runner.figures()["block"]` |
| `eagle.ActiveSet(every=, reorder=)` | `hawk.ActiveSet(every=, reorder=)` | |
| `ActiveSet.compact`, `class_sort`, `epochs`, `permuted`, `in_sample_order`, `restore` | none | after a run every plane is in the order it was bound; compact or sort by hand with `hawk.compact`, `hawk.sort`, `hawk.reorder` |
| `eagle.ActiveSet(mask=).planes()` | `hawk.ActiveSet(mask=).planes(plan)` | |
| `eagle.simulate(..., history=True)` | `hawk.simulate(..., history=True)` | `res.history["x"]`; an integer keeps every k-th step |
| `eagle.simulate(..., record=True)`, `eagle.diff.reverse(record, ...)` | `hawk.simulate(..., record=True)`, `hawk.reverse(record, ...)` | |
| `events="refine"`, `on_no_event=`, `t_stop`, `event_status` | the same options of `hawk.simulate` and `hawk.until_done`; `runner.t_stop`, `runner.event_status` | refined events need `hawk.deploy(..., refine=...)` units |
| `eagle.Simulation.pipeline()` | `runner.pipeline` | |
| `g.add(runner)` | `g.add(runner)` | a runner is a step of a graph: one run to completion, reversible with the graph |

## Bridges and streams

| Old call | hawk call | Note |
|---|---|---|
| `with stream(s, device=n):` | `with hawk.Stream(s, device=n):` | |
| `eagle.Event` | `hawk.Event` | |
| `eagle.frameworks.torch.function(k)` | `hawk.frameworks.torch.function(k)` | |
| `eagle.frameworks.warp.function(k)` | `hawk.frameworks.warp.function(k)` | |
| `eagle.frameworks.jax.function(k)`, `.node(...)` | `hawk.frameworks.jax.function(k)`, `hawk.frameworks.jax.node(...)` | |
| `eagle.LayoutWarning` | `hawk.frameworks.LayoutWarning` | |
| `eagle.registry.load_manifest(path)`, `eagle.loaded` | `hawk.load(directory, kernel)` | |
| `eagle.__version__` | `hawk.__version__` | |

## Numerics

| Old call | hawk call | Note |
|---|---|---|
| `eagle.fft.c2c`, `r2c`, `c2r` | `hawk.fft.c2c`, `r2c`, `c2r` | |
| `eagle.gemm.plan.matmul_step` | `hawk.matmul` | |
| the numerics package's functions in kernels | `hawk.math` | the same vocabulary, written in the kernel |

## Embedded C

| Old call | hawk call | Note |
|---|---|---|
| `hawk.build(..., embedded_profile=EmbeddedProfile(...))` | `hawk.embedded.export(kernel, directory, profile=EmbeddedProfile(...))` | or `options={"embedded-c.profile": EmbeddedProfile(...)}`; the old keyword is refused by name |
| `targets=("c",)`, options `"c.<key>"` | `targets=("embedded-c",)`, options `"embedded-c.<key>"` | install the `embedded-c` extra; the old word is refused by name |

## Build and deploy

| Old call | hawk call | Note |
|---|---|---|
| `hawk.compile` and its submodules | none | the backend library finds, runs and caches the compiler |
| `with policy.using(...)`, `policy.fold_rows(k)` | `settings=hawk.build_settings.BuildSettings(...)` | one explicit value passed to `build`, `emit_source`, `build_bundle` |
| `hawk.primitive`, `hawk.ext.primitive` | `hawk.function(jvp=, vjp=)` | |
| `HostKernel` | `LoadedKernel` | what `hawk.load` returns |
| `hawk.artifact.plugins` | `hawk.load`, `hawk.deploy` | |

## Removed

These have no hawk call, and a script that used them just drops them:

- performance warnings;
- clearing a bound plan (`bound.clear()`): bind again instead;
- recording a launch under an active set;
- the MPI ranks (`RankPartition` and its collectives);
- the plugin registry;
- forcing a launch mode (the forced modes of the benchmark cards): the library chooses.
