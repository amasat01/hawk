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
| `eagle.deploy(k).run(x=...)` | `hawk.deploy(k)(x=...)` | or call the plan: `plan(x=...)` |
| `run(returns="cupy")`, `run(returns="torch")`, `run(returns="jax")` | `hawk.deploy(k)` runs where the arrays live | `returns=` is gone; for a NumPy array use `hawk.to_numpy(result)`; for a framework array use `cupy.from_dlpack(hawk.asarray(x, device=))`, or `hawk.frameworks.jax.function(k)(x)`, which returns a JAX array |
| `eagle.simulate(k, scalar_type=, dispatch="segmented")` | `hawk.deploy(k, precision="float32", dispatch="segmented")` | `simulate` takes arrays only and refuses both keywords by name |
| a one-sample run, `float(one)` | `one.item()`, or `float(one[0])` | the result has shape `(1,)`, not `()` |
| `Mutable[Matrix]` outputs read as `out["gram_0"]` | `out["gram"][k]` | one key holds all the matrices of the output |
| binding an array the kernel declares but never reads | the same, it is accepted and ignored | a name the kernel does not declare is refused by name |
| `eagle.plan(plugin, structure=HostTeam)` | `hawk.plan(hawk.load(directory, name), structure=hawk.HostTeam)` | |
| `eagle.exec.HostTeam`, `HostSerial`, `DeviceKernel`, `eagle.Partition` | `hawk.HostTeam`, `hawk.HostSerial`, `hawk.DeviceKernel`, `hawk.Partition` | |
| `eagle.exec.set_host_threads(n)`, `host_threads()` | `hawk.set_host_threads(n)`, `hawk.host_threads()` | |
| `eagle.device_props()` | `hawk.device_props()` | returns a read-only mapping of the members the backend states: `props["sm_count"]`, not `props.sm_count`; the `ridge_flops_per_byte(dtype)` method is gone, read the ridge members the backend states (`ridge_flops_per_byte_sp`, `ridge_flops_per_byte_dp` on the device backend) |
| `eagle.AutoPlan.host()`, `.device()`, `.select(arrays).structure` | `plan.on(hawk.HostSerial)`, `plan.on(hawk.DeviceKernel)`; `plan.bind(**arrays).backend` | the bound plan names the backend it runs on, as `hawk.backends.found()` lists it |
| `eagle.Busy`, `eagle.BusyGuard` | none | a second thread on a busy object waits |

## Plans and arrays

| Old call | hawk call | Note |
|---|---|---|
| `plan.bind(**arrays)`, `.launch()`, `.rebind(...)` | the same calls on the plan `hawk.deploy` returns | |
| `bind(..., capacity=n)`, `bound.set_count(m)` | `plan.bind(..., capacity=n)`, `bound.set_count(m)` | a prefix index set |
| `bound.partitions()`, `bound.entry_reports()` | `bound.partitions`, `bound.entry_reports()` | `partitions` is a property now |
| `eagle.arrays.asarray(x, device=)` | `hawk.asarray(x, device=)` | |
| `eagle.arrays.zeros(shape, dtype, device)` | `hawk.zeros(shape, "float64", device=)` | dtypes are NumPy's names as strings |
| `eagle.pinned(shape, dtype)` | `hawk.pinned(shape, "float64", device=)` | page-locked host memory of a device |
| `eagle.to_numpy(x)` | `hawk.to_numpy(x)` | |
| `eagle.import_buffer`, `eagle.Requirements`, `eagle.BufferRefused` | `hawk.import_buffer`, `hawk.Requirements`, `hawk.errors.BufferRequirementError` | |
| `import_buffer(obj, stream=, assume_writable=)`, `BufferView.access` | `hawk.import_buffer(obj, Requirements(...))` | it returns the array, which shares the memory, not a view; there is no `stream=`, `assume_writable=` or `access`: a buffer that does not meet the requirements is refused by name |
| `eagle.to_cupy(x)` | `cupy.from_dlpack(hawk.asarray(x, device="cuda:0"))` | the array crosses by DLPack |
| `eagle.banded_pack(x)`, `eagle.banded_unpack(cells)` | `hawk.emulated_pack(x)`, `hawk.emulated_unpack(cells)` | |
| `eagle.samples_first(x)`, `eagle.samples_last(x)` | `hawk.samples_first(x)`, `hawk.samples_last(x)` | |

## Graphs

| Old call | hawk call | Note |
|---|---|---|
| `eagle.Graph()`, `eagle.Graph.builder` | `hawk.Graph()`, `@hawk.Graph.builder` | |
| `g.add_node(step)` | `g.add(step)` | a node you define is gone: a graph records launches and host steps |
| `g.add_group([a, b], names)` | `with g.parallel() as p:` and one `p.branch()` per member | |
| `eagle.skippable(step, guard)`, `eagle.SkipGuard.nonzero(n_active)` and the guard intents | the builder's `if` on a one-element `int32` or `uint32` array | gone: the step is the body of the `if`, the guard is the array |
| `eagle.repeat_while(step, guard, max_iters=, limit=, brk=)` | the builder's `while` (or `for _ in range(cap)` with `if not c: break`, or `for i in range(n)` over a `uint32` cell), with `break` and `continue` | gone: the cap is the `range` or the `max_iters` of the loop |
| `eagle.opaque(fn, reads=, writes=, stream=, eager=)` | `@hawk.host_step` | a host step runs where a launch runs, in stream order; the captured closure, the `stream=` and the `eager=` tiers of a device graph have no spelling |
| `g.enqueue(n)` | `g.launch(n)` | a launch is queued; `g.synchronize()` returns when it has run |
| `g.update(...)` on a graph kept for reverse | build the graph again | a graph kept for reverse holds the values it was recorded with |
| `print(g)`, `g.edges()`, `g.show()`, `g.to_dot()` on a graph not yet built | `g.build()` first | they are refused until it is built |
| `composer.node_labels()`, `composer.num_nodes()` | the same on a `"conditional"` composer | a `"sequenced"` composer has no single graph: ask each member |
| `k(x, buffer=True)`, `buffer=array` in a graph | make the array and pass it as `out=`: `k(x, out=y)` | `buffer=` is refused by name; a gradient is asked by array name, not by the builder variable |
| `register_node_kind(...)` | `@hawk.host_step` | a graph records launches and host steps; to add a kind of kernel see `hawk.ext` |
| `Graph.build(backend=, device=, dispatch=)` | `hawk.asarray(device=)`, `hawk.deploy(targets=, dispatch=)` | a graph runs where its arrays live; the keywords are refused by name |
| `g.show()`, `str(g)`, `g.edges()`, `g.schedule[0]`, `g.to_mermaid()`, `g.to_dot()` | the same members of `hawk.Graph` | `g.schedule()` is a method |
| `g.plot()` | `g.plot(ax)` | draws with matplotlib |
| none | `g.arrays()`, `g.node_kinds()` | what a built graph carries and the kind of each node |
| `eagle.GraphPipeline`, `eagle.GraphComposer` | `hawk.GraphPipeline`, `hawk.GraphComposer` | |
| `eagle.diff.reverse(g.record, ...)` | `hawk.reverse(g.record, ...)` | |
| `run(..., returns="numpy")`, `simulate(..., returns="numpy")`, a direct call with `returns="numpy"`, `SimResult.returned("numpy")` | `hawk.to_numpy(plan(...))`, `hawk.to_numpy(hawk.simulate(...))` | `to_numpy` takes one array or a whole result (a mapping, a tuple or list, a result object, nested), converts each array and leaves the rest; `returns=` is gone, so an array may be named `returns` |
| `reverse(record, seeds, returns="numpy")` | `hawk.reverse(record, seeds)`, then `hawk.to_numpy(grad)` | gradients are NumPy arrays on the host; the keyword is refused by name |
| `reverse(wrt=["x"])` where `x` names the arrays of two launches | `wrt=["square.x"]` | the launch's name qualifies the array; a bare name that is ambiguous is refused with the choices |
| a plan bound by hand in a recorded graph | `hawk.deploy(k, reverse=True)` | a plan made without it has no vjp and the reverse refuses it by name |
| gradient of a graph with respect to a `Param` bound by value (`grads["a"]`) | `hawk.reverse(record, seeds)["a"]` | a 0-d array, the sum over samples and over every launch that binds the name to that number; two numbers under one name are told apart as `"<launch>.a"` |
| `record.keep()`, `record.generation` | none | a record has no private copy and no generation: it is of one launch, and `hawk.reverse` of a record the graph has since launched past is refused by name; take the gradient before the next launch (launch, reverse, launch) |
| `eagle.diff.Reverse(graph, vjps={label: fn})` | `hawk.host_step(...).reverse(fn)`, `hawk.function(jvp=, vjp=)` | a host step's reverse is called as `fn(value, cotangent, gradient)`; a derivative is overridden per function, not per launch label; call `hawk.reverse(record, ...)` per record |
| `eagle.diff.phase(...)` | `graph.add(runner)` | a recorded runner, refined events included, reverses inside the graph; its forward derivative inside a graph is refused by name |
| `g.add(hawk.diff.phase(r), name=...)` | `g.add(r)` | a runner is the node, so it takes no name: `name=` given with a runner is refused by name |
| `register_node_kind(..., transpose=)` with `ReverseCtx` | none | a graph records launches; write the step as a kernel or as a host step with a reverse function; a host reverse cannot launch a plan |
| `eagle.diff.reverse(..., policy="ordered")` | none | refused by name; the default order is the supported one |
| `eagle.copy(src, into=dst)` | `dst = hawk.copy(src, dst)` | |
| `eagle.reduce(x, out, op=, policy="ordered")` | `hawk.reduce(x, "sum", contract="fixed")` | `contract=` is `"compensated"` or `"fixed"`; `policy="compensated"` and `"auto"` are `contract="compensated"`, and `policy=` is refused by name |
| `eagle.reduce(x, out, comp=)` | `hawk.reduce(x, "sum")` | there is no companion array; `contract="compensated"` keeps the partial error inside the reduction, and `comp=` is refused by name |
| `KernelRegistry([k1, k2])["name"](...)`, `register_pattern_loader`, `UnknownPatternError` | import the kernel as a Python object, or `hawk.load(directory, "name")`, or `{k.name: hawk.deploy(k) for k in ks}` | there is no registry of launchables and no pattern loader |
| `exec.ABI_TAG_*`, `layout_sizes`, `check_layout_sizes`, `HostPluginLibrary`, `roles.classify_arg`, `sidecar.read_plane_meta`, `layout_sizes_override=` | none | the backend is a compiled library: there is no layout to probe |

## Runners and events

| Old call | hawk call | Note |
|---|---|---|
| `eagle.simulate(model, max_steps=..., **arrays)` | `hawk.simulate(model, max_steps=..., **arrays)` | |
| `eagle.until_done(...)`, `runner.run()`, `runner.reset()` | `hawk.until_done(...)`, `runner.run()`, `runner.reset()` | |
| `eagle.run_until_done(plan, max_steps=...)` | `hawk.until_done(plan, max_steps=...).run()` | |
| `eagle.RunReport` | `hawk.runner.RunReport` | carries `build_s`, `slot_fill` and `mode` |
| policy read-backs: `Runner.policy()`, `launch_policy()` | `runner.figures()` | for example `runner.figures()["block"]` |
| `eagle.ActiveSet(every=, reorder=)` | `hawk.ActiveSet(every=, reorder=)` | |
| `ActiveSet.compact`, `class_sort`, `epochs`, `permuted`, `in_sample_order`, `restore` | none | after a run every array is in the order it was bound; compact or sort by hand with `hawk.compact`, `hawk.sort`, `hawk.reorder` |
| `compaction_body(body, active, every=, finished=)` | `until_done(..., active=hawk.ActiveSet(every=))` | the cadence is the runner's; a graph built by hand records `hawk.compact(keep, out=)` as a plain node |
| `eagle.ActiveSet(mask=).arrays()` | `hawk.ActiveSet(mask=).arrays(plan)` | |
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
| `eagle.LayoutWarning` | `hawk.errors.LayoutWarning` | |
| `eagle.registry.load_manifest(path)`, `eagle.loaded` | `hawk.load(directory, kernel)` | |
| `eagle.__version__` | `hawk.__version__` | |

## Gradients of by-value parameters

The gradient of a by-value parameter (`Param`) is one number in one order, whichever call makes it.

| Before | Now | Note |
|---|---|---|
| the derivative of a promoted kernel (`hawk.diff.param_planes`) wrote a partial per 32 samples and a correction array `bar_<name>_comp` | it writes the one-element array `bar_<name>` and no correction array | the sum is made in the library's canonical order, the one `Runner.reverse` and `hawk.reverse` use, so the three give the same bits; the bits of the old grouping move within rounding |
| `hawk.reverse(graph.record, ..., wrt="p")` for a float parameter no launch reads: left out of the result without a word | refused by name: `wrt 'p' is read by no launch of the graph, so it has no gradient` | a name no launch binds at all says so too: `is bound by no launch as a value` |

## Numerics

| Old call | hawk call | Note |
|---|---|---|
| `eagle.fft.c2c`, `r2c`, `c2r` | `hawk.fft.c2c`, `r2c`, `c2r` | |
| `eagle.fft.jvp(node, tangent, out)`, `eagle.fft.vjp(node, cotangent, out)` | `hawk.diff.jvp(builder)`, `hawk.diff.vjp(builder)` over a recorded program that holds the transform | `hawk.fft` has no `jvp` or `vjp`; the transform is differentiated with the program, and `hawk.fft.c2c(x, adjoint=True)` is the transpose of one call |
| `eagle.gemm.plan.matmul_step` | `hawk.matmul` | |
| the numerics package's functions in kernels | `hawk.math` | the same vocabulary, written in the kernel |

## Embedded C

| Old call | hawk call | Note |
|---|---|---|
| `hawk.build(..., embedded_profile=EmbeddedProfile(...))` | `hawk.embedded.export(kernel, directory, profile=EmbeddedProfile(...))` | or `options={"embedded-c.profile": EmbeddedProfile(...)}`; the old keyword is no longer accepted |
| `targets=("c",)`, options `"c.<key>"` | `hawk.embedded.export(kernel, directory)`, options `"embedded-c.<key>"` | install the `embedded-c` extra; the old word is no longer special: no backend serves a target `c`, and the build refuses it by name; a build is never asked for the embedded target |

## Build and deploy

| Old call | hawk call | Note |
|---|---|---|
| `hawk.compile` and its submodules | none | the backend library finds, runs and caches the compiler |
| `with policy.using(...)`, `policy.fold_rows(k)` | `settings=hawk.build_settings.BuildSettings(...)` | one explicit value passed to `hawk.build`, `emit_source` |
| `hawk.primitive`, `hawk.ext.primitive` | `hawk.function(jvp=, vjp=)` | |
| `HostKernel` | `LoadedKernel` | what `hawk.load` returns |
| `hawk.artifact.plugins` | `hawk.load`, `hawk.deploy` | |
| `hawk._core` (`HostLibrary`, `ArgBlock`, `layout_sizes`, `build_digest`) | `hawk.load`, `hawk.runtime`, the binding | the compiled extension is gone: hawk is pure Python and reaches a backend only through its binding; `import hawk` runs no build-digest or layout check |
| `hawk._contracts` | none | the layout sizes are the backend's; hawk writes no stamps: a stored build is keyed by the library's identity |
| `build(..., device_arch="sm_90")`, same on `emit_source` | `options={"cuda.arch": "sm_90"}` | the keyword is no longer accepted |
| `build(..., literal_table=True)`, same on `emit_source` | `options={"cuda.literal_table": True}` | the keyword is no longer accepted |
| `build(..., host_profile="native")`, same on `emit_source` | `options={"host.profile": "native"}` | the keyword is no longer accepted |

## Forms hawk itself retired

A script written against an earlier hawk meets these; each is refused by name with the sentence of the replacement.

| Old form | Now | Note |
|---|---|---|
| `Accum`, `Reduce`, `all_samples(x).sum()` | `hawk.scatter(bins)[key] += term`, `total = hawk.sum(term)`, `hawk.sum(x)` | `all_samples(x)[mask].sum()` is `hawk.sum(x, where=mask)`; `x.sum(axis='samples')` is `hawk.sum(x)` |
| `hawk.primitive` | `@hawk.function(name=..., jvp=..., vjp=...)` | the same rules |
| `hawk.lane_position` | `hawk.sample_position()` | |
| `hawk.raw_device`, `hawk.RawBlock` | `hawk.native(name, reads=..., returns=..., text={target: body})` | a body in your own text for each target |
| `Kind(..., lanes=)`, `Kernel.lane_space`, `hawk.ext.listed_lanes` | `Kind(..., samples=IndexSet())`, `Kernel.sample_space`, `Kind.samples` | |
| `.planes` of a kernel or artifact, `Kernel(..., planes=)`, `reorder(planes=)` | `.arrays`, `arrays=` | the declarations, by name |
| `hawk.geometry.PLANES`, `Edge.plane` | `hawk.geometry.ARRAYS`, `Edge.array` | |
| `Plan.run(...)` | `plan(...)` | the same arguments |
| `Artifact.entries`, `hawk.artifact.Entry` | `Artifact.hit` (and `Bundle.hit`), `Artifact.seconds`, `Artifact.complaint`, `Artifact.description['targets'][target]` | whether the store answered, the compile time per target, the compiler's warnings, what the build made |
| `hawk.artifact.build_bundle` | `hawk.build` | one or more kernels into one library; one kernel's unit is `hawk.build(kernel, directory).artifacts[0]` |
| `hawk.backends.place`, `hawk.backends.reset_store` | `hawk.backends.device`, `hawk.artifact.reset(cache_dir)` | |
| `hawk.graph_builder.make_builder` | a function decorated `@hawk.Graph.builder` | |
| `hawk.runtime.through_door`, `hawk.streams.door_in_scope` | `hawk.HawkError` from every call, `hawk.streams.in_scope` | |
| a build setting as a keyword of `build` | `settings=hawk.build_settings.BuildSettings(...)` | |
| `dispatch(kind=, ...)` | `dispatch(index, branches)` | the selector is the index |
| `ext.SinkPolicy`, `ext.sink_policy`, `ext.SINK_POLICIES` | `ext.SinkContract`, `ext.sink_contract`, `ext.SINK_CONTRACTS` | |
| `precision="banded"`, `hawk.banded_pack`, `hawk.banded_unpack`, the sink contract `'banded'` | `precision="emulated"`, `hawk.emulated_pack`, `hawk.emulated_unpack`, `'emulated'` | |
| `hawk.math.select`, `vsum`, `land`, `lor`, `lnot` | `hawk.math.where(cond, a, b)`, `v.sum()` or `hawk.math.sum(v)`, `logical_and`, `logical_or`, `logical_not` | |
| `hawk.math.arg`, `real`, `lu`, `absolute`, `power` | `angle`, `floating`, `lu_factor` (read by `lu_solve`), `abs`, `pow` | |
| `hawk.Record` | `hawk.Fields` | `Fields(pos=Vector[3], mass=Scalar)` names a group of per-sample arrays |
| `hawk.empty` | `hawk.zeros(shape, dtype, device=)` | |
| `hawk.BufferRequirementError` | `hawk.errors.BufferRequirementError` | beside every other exception class |
| graph mode `'enabled'` or `'rebuild'` | `Graph.set_member_enabled`, or `mode='conditional'` | a changed routing never needs a new recording |

## Stored builds

Nothing stored has to be converted. A kernel is built again by its first call (or by `hawk.build`), and the compile cache
is only a cache: deleting its folder costs a compile and nothing else.

## Removed

These have no hawk call, and a script that used them just drops them:

- performance warnings;
- clearing a bound plan (`bound.clear()`): bind again instead;
- recording a launch under an active set;
- the MPI ranks (`RankPartition` and its collectives);
- the plugin registry;
- forcing a launch mode (the forced modes of the benchmark cards): the library chooses.
